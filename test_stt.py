"""
Isolated Speech-Recognition (STT) test app for S.O.P.H.I.A.

No Brain, no TTS/RVC, no Avatar, no Webcam, and NO commands are executed —
just you speaking into the microphone so we can isolate whether issues come from
the STT model or your microphone/audio configuration.

Usage (from C:\\projet sofia\\S.O.P.H.I.A or C:\\projet sofia):
    py -3.10 test_stt.py                 # compare Whisper small, Darija local, 3.5-transcribe, and 3-flash-preview
    py -3.10 test_stt.py --live          # test only Sophia's current Listener.transcribe() pipeline
    py -3.10 test_stt.py --no-cloud      # local models only (no Gemini API calls)
    py -3.10 test_stt.py --no-gain       # do not boost quiet microphone audio
    py -3.10 test_stt.py --save          # also save numbered clips TEMP/stt_test_N.wav
"""
import argparse
import io
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import sounddevice as sd

import config
from core import lang as langmod
from core.stt import Listener, genai_types

STRICT_STT_PROMPT = (
    "Transcribe verbatim what the speaker says. "
    "The speaker ONLY speaks Moroccan Darija (write in Arabic script), French, or English "
    "(or mixes them, e.g. Darija + French). Never output Hindi or any other language. "
    "Output ONLY the spoken words, no commentary."
)


def _to_wav_bytes(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(config.SAMPLE_RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


def _normalize(audio: np.ndarray, target_peak: float = 0.75, max_gain: float = 8.0) -> tuple[np.ndarray, float]:
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4 or peak >= target_peak:
        return audio, 1.0
    gain = min(max_gain, target_peak / peak)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32), gain


def _transcribe_gemini(client, model: str, wav_bytes: bytes) -> tuple[str, float, str | None]:
    t0 = time.time()
    try:
        resp = client.models.generate_content(
            model=model,
            contents=[
                genai_types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                STRICT_STT_PROMPT,
            ],
        )
        parts = resp.candidates[0].content.parts if resp.candidates else []
        texts = []
        for p in parts:
            at = getattr(p, "audio_transcription", None)
            if at and getattr(at, "text", None):
                texts.append(at.text.strip())
            elif getattr(p, "text", None):
                texts.append(p.text.strip())
        return " ".join(texts).strip(), time.time() - t0, None
    except Exception as e:
        return "", time.time() - t0, str(e)


from collections import deque
import math
import time
import numpy as np


def _find_wasapi_input() -> tuple[int, dict]:
    hostapis = sd.query_hostapis()
    wasapi_idx = next((i for i, a in enumerate(hostapis) if "WASAPI" in a["name"]), None)
    if wasapi_idx is None:
        raise RuntimeError("Windows WASAPI host API not found")

    try:
        def_idx = config.MIC_DEVICE if config.MIC_DEVICE is not None else sd.default.device[0]
        def_name = sd.query_devices(def_idx)["name"]
        prefix = def_name.split("(")[0].strip().lower()
    except Exception:
        def_name, prefix = "", ""

    candidates = [
        (i, d) for i, d in enumerate(sd.query_devices())
        if d["hostapi"] == wasapi_idx and d["max_input_channels"] > 0
    ]
    if not candidates:
        raise RuntimeError("No WASAPI input devices found")

    for i, d in candidates:
        if prefix and prefix in d["name"].lower():
            return i, d
    wasapi_def = hostapis[wasapi_idx].get("default_input_device", -1)
    for i, d in candidates:
        if i == wasapi_def:
            return i, d
    return candidates[0]


def _resample_to_16k(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly
        g = math.gcd(dst_sr, src_sr)
        return resample_poly(audio, dst_sr // g, src_sr // g).astype(np.float32)
    except Exception:
        pass
    if src_sr > dst_sr and src_sr % dst_sr == 0:
        factor = src_sr // dst_sr
        n = (len(audio) // factor) * factor
        return np.mean(audio[:n].reshape(-1, factor), axis=1).astype(np.float32)
    n_out = int(round(len(audio) * dst_sr / src_sr))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class RawWasapiMic:
    """Bypass Windows MME/APO audio enhancements using WASAPI exclusive channel 0."""

    def __init__(self):
        self.dev_idx, dev = _find_wasapi_input()
        self.dev_name = dev["name"]
        self.sr = int(dev["default_samplerate"])
        self.channels = min(2, int(dev["max_input_channels"]))
        self.block = int(self.sr * 0.05)  # 50 ms blocks
        self.noise_floor = 0.0
        self.start_rms = 0.015
        self._wasapi = sd.WasapiSettings(exclusive=True)

    def _open_stream(self):
        return sd.InputStream(
            device=self.dev_idx,
            samplerate=self.sr,
            channels=self.channels,
            dtype="float32",
            blocksize=self.block,
            extra_settings=self._wasapi,
        )

    def calibrate(self):
        rms_vals = []
        with self._open_stream() as stream:
            for _ in range(3):  # drop 150ms hardware startup transient
                stream.read(self.block)
            for _ in range(16):  # 0.8s room noise calibration
                data, _ = stream.read(self.block)
                mono = data[:, 0].astype(np.float32)
                mono = mono - float(np.mean(mono))
                rms_vals.append(float(np.sqrt(np.mean(mono * mono))))
        self.noise_floor = float(np.median(rms_vals)) if rms_vals else 0.0
        self.start_rms = max(0.012, self.noise_floor * 3.0)
        print(
            f"[RawMic] WASAPI exclusive ch0 [{self.dev_idx}] {self.dev_name} "
            f"@ {self.sr}Hz (ch={self.channels}) | noise={self.noise_floor:.4f} -> thresh={self.start_rms:.4f}",
            flush=True,
        )

    def record_utterance(self) -> np.ndarray | None:
        pre = deque(maxlen=6)  # 300ms pre-roll
        chunks: list[np.ndarray] = []
        speaking = False
        silent_blocks = 0
        max_silent = max(1, int(config.VAD_SILENCE_SEC / 0.05))
        max_blocks = int(20.0 / 0.05)
        stop_rms = self.start_rms * 0.6

        with self._open_stream() as stream:
            for _ in range(3):  # drop 150ms transient
                stream.read(self.block)
            while True:
                data, _ = stream.read(self.block)
                mono = data[:, 0].astype(np.float32)
                mono = mono - float(np.mean(mono))
                rms = float(np.sqrt(np.mean(mono * mono)))

                if not speaking:
                    pre.append(mono)
                    if rms >= self.start_rms:
                        speaking = True
                        chunks.extend(pre)
                        silent_blocks = 0
                else:
                    chunks.append(mono)
                    if rms < stop_rms:
                        silent_blocks += 1
                        if silent_blocks >= max_silent:
                            break
                    else:
                        silent_blocks = 0
                    if len(chunks) >= max_blocks:
                        break

        if not chunks:
            return None
        raw = np.concatenate(chunks)
        raw = raw - float(np.mean(raw))
        return _resample_to_16k(raw, self.sr, config.SAMPLE_RATE)


def _active_mic_name() -> str:
    try:
        idx = config.MIC_DEVICE if config.MIC_DEVICE is not None else sd.default.device[0]
        dev = sd.query_devices(idx)
        return f"[{idx}] {dev['name']} (sr={int(dev['default_samplerate'])})"
    except Exception as e:
        return f"unknown ({e})"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Isolated STT tester for S.O.P.H.I.A (no commands executed).")
    ap.add_argument("--live", action="store_true", help="Only run Sophia's active Listener.transcribe() pipeline")
    ap.add_argument("--no-cloud", action="store_true", help="Skip Gemini cloud STT and test local models only")
    ap.add_argument("--no-gain", action="store_true", help="Disable automatic boost for quiet mic clips")
    ap.add_argument("--raw-mic", action="store_true", help="Bypass Windows Audio Enhancements via WASAPI exclusive ch0")
    ap.add_argument("--save", action="store_true", help="Save numbered WAVs in TEMP/stt_test_N.wav (last_stt.wav is always saved)")
    ap.add_argument("--all-audio", action="store_true", help="Do not drop utterances flagged as non-speech by Silero VAD")
    ap.add_argument("--cloud-model", default="gemini-3-flash-preview", help="Extra multimodal Gemini model to compare")
    args = ap.parse_args()

    print("--- Isolated STT Test App (NO commands, NO brain, NO TTS) ---", flush=True)
    print(f"[Mic] {_active_mic_name()}", flush=True)
    listener = Listener()
    raw_mic = None
    if args.raw_mic:
        raw_mic = RawWasapiMic()
        raw_mic.calibrate()
    has_cloud = (not args.no_cloud) and (listener._gemini_client is not None)
    print(
        f"[Config] device={config.STT_DEVICE} | general={config.STT_GENERAL_MODEL} | "
        f"darija={'yes' if listener.darija else 'no'} | cloud={'yes' if has_cloud else 'no'} | "
        f"auto_gain={'off' if args.no_gain else 'on'} | mic={'raw-wasapi' if raw_mic else 'default'} | "
        f"silence_sec={config.VAD_SILENCE_SEC}",
        flush=True,
    )
    if has_cloud:
        print(f"[Note] Comparing Gemini 'gemini-3.5-transcribe' + '{args.cloud_model}' "
              f"(gemini-4-hydrogen rejects audio input).", flush=True)
    print("Speak in English, French, Darija, or mixed. Listen back to TEMP\\last_stt.wav if needed. Ctrl+C to quit.\n", flush=True)

    idx = 0
    while True:
        try:
            audio = raw_mic.record_utterance() if raw_mic else listener.record_utterance(timeout=None)
            if audio is None:
                continue
            idx += 1
            dur = len(audio) / config.SAMPLE_RATE
            rms = float(np.sqrt(np.mean(audio ** 2)))
            peak = float(np.max(np.abs(audio)))

            if args.no_gain:
                proc, gain = audio, 1.0
            else:
                proc, gain = _normalize(audio)

            vad_ok = listener.gate.has_speech(proc, config.SAMPLE_RATE)
            wav_bytes = _to_wav_bytes(proc)
            (config.TEMP / "last_stt.wav").write_bytes(wav_bytes)
            if args.save:
                (config.TEMP / f"stt_test_{idx}.wav").write_bytes(wav_bytes)

            print(
                f"=== Utterance #{idx} | {dur:.2f}s | raw_rms={rms:.4f} raw_peak={peak:.4f} | "
                f"gain={gain:.1f}x | SileroVAD={'PASS' if vad_ok else 'DROP'} ===",
                flush=True,
            )

            if not vad_ok and not args.all_audio:
                print("  (Skipped: Silero VAD saw < 0.3s of speech. Pass --all-audio to force transcription.)\n", flush=True)
                continue

            if args.live:
                t0 = time.time()
                text, lang = listener.transcribe(proc)
                print(f"  [Sophia STT] ({lang}, {time.time() - t0:.2f}s) {text!r}\n", flush=True)
                continue

            # 1) Local Whisper small (multilingual auto-detect)
            t0 = time.time()
            segs, info = listener.general.transcribe(proc, language=None, **listener._OPTS)
            segs = list(segs)
            dt_gen = time.time() - t0
            w_text = " ".join(s.text.strip() for s in segs).strip()
            probs = dict(info.all_language_probs or {})
            top_probs = ", ".join(f"{k}:{probs.get(k, 0.0):.2f}" for k in ("en", "fr", "ar"))
            min_lp = min((s.avg_logprob for s in segs), default=-1.0) if segs else -1.0
            print(
                f"  1) Whisper {config.STT_GENERAL_MODEL:5} ({dt_gen:.2f}s) "
                f"raw={info.language}:{info.language_probability:.2f} min_lp={min_lp:.2f} [{top_probs}]\n"
                f"     -> {w_text!r}",
                flush=True,
            )

            # 2) Local Darija Whisper (forced ar)
            if listener.darija:
                t0 = time.time()
                d_segs, _ = listener.darija.transcribe(proc, language="ar", **listener._OPTS)
                d_text = " ".join(s.text.strip() for s in d_segs).strip()
                print(
                    f"  2) Darija local  ({time.time() - t0:.2f}s) lang={langmod.detect(d_text) if d_text else '-'}\n"
                    f"     -> {d_text!r}",
                    flush=True,
                )

            # 3) Gemini 3.5 Transcribe (with strict EN/FR/Darija constraint)
            if has_cloud:
                g_text, dt_g, g_err = _transcribe_gemini(listener._gemini_client, "gemini-3.5-transcribe", wav_bytes)
                if g_err:
                    print(f"  3) Gemini 3.5 Transcribe ({dt_g:.2f}s) ERROR: {g_err}", flush=True)
                else:
                    g_lang = langmod.detect(g_text) if g_text else "-"
                    print(
                        f"  3) Gemini 3.5 Transcribe ({dt_g:.2f}s) lang={g_lang}\n"
                        f"     -> {g_text!r}",
                        flush=True,
                    )

                # 4) Stronger multimodal Gemini model (gemini-3-flash-preview by default)
                if args.cloud_model:
                    h_text, dt_h, h_err = _transcribe_gemini(listener._gemini_client, args.cloud_model, wav_bytes)
                    if h_err:
                        print(f"  4) {args.cloud_model} ({dt_h:.2f}s) ERROR: {h_err}", flush=True)
                    else:
                        h_lang = langmod.detect(h_text) if h_text else "-"
                        print(
                            f"  4) {args.cloud_model} ({dt_h:.2f}s) lang={h_lang}\n"
                            f"     -> {h_text!r}",
                            flush=True,
                        )
            print("", flush=True)

        except KeyboardInterrupt:
            print("\n--- STT test stopped ---", flush=True)
            break


if __name__ == "__main__":
    main()
