"""
Isolated Voice-Parrot & Soft-Voice Audition test app for S.O.P.H.I.A.

No Brain, no Avatar window, no Webcam, and NO commands are executed.
Supports:
  1. Interactive voice parrot: repeats whatever you say in Sophia's voice.
  2. Multi-voice audition (`--audition`): tests Option 1 (Soft Multilingual Edge-TTS),
     Option 2 (Local Kokoro-82M & blends), and Option 3 (Fast RVC + singing contour)
     on the "Lover Girl" lyrics (or `--say TEXT`).

Usage (from C:\\projet sofia\\S.O.P.H.I.A):
    py -3.10 test_tts.py --audition
    py -3.10 test_tts.py --audition --voice edge_ava,kokoro_blend,rvc_keruan,rvc_keruan_sing
    py -3.10 test_tts.py --audition --voice rvc --sing
    py -3.10 test_tts.py --voice kokoro_blend --say "Hello Taha"
    py -3.10 test_tts.py --voice rvc_keruan
"""
import argparse
import asyncio
from dataclasses import dataclass
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import sounddevice as sd
import soundfile as sf

import config
from core import lang as langmod
from core.stt import Listener
from core.tts import GEMINI, Voice, is_verse
from test_stt import RawWasapiMic, _normalize, _to_wav_bytes, _transcribe_gemini


LOVER_GIRL_LYRICS = (
    "I'm in a reckless fever, love-struck girl, I'd tease her. "
    "Thought I'd never be her. "
    "Quite the job you've done on me, sir. "
    "You've been hosting parties in my mind. "
    "I'm working overtime to have you in my world. "
    "Oh, what a curse it is to be a lover girl."
)


@dataclass(frozen=True)
class VoicePreset:
    id: str
    group: str
    label: str
    engine: str                     # "edge", "kokoro" or "gemini"
    voice_spec: str                 # Edge-TTS voice name or Kokoro formula ("0.7*af_bella+0.3*af_nicole")
    rate: str = "-8%"               # Edge-TTS rate
    speed: float = 0.90             # Kokoro speed
    rvc_model: str | None = None    # Filename inside RVC1006Nvidia/assets/weights
    rvc_index: str | None = None    # Relative path under RVC1006Nvidia (e.g. "logs/keruanV1.index")
    index_rate: float = 0.15
    protect: float = 0.45
    pitch: int = 0
    sing: bool = False
    formant_shift: float = 1.0      # >1.0 = shorter/younger vocal tract (e.g. 1.08 - 1.12 for 16-20yo)
    pitch_hz: float = 0.0           # target median pitch in Hz (e.g. 255.0; 0.0 = keep original)
    pitch_range: float = 1.0        # >1.0 = more expressive anime pitch inflection (e.g. 1.20)


AUDITION_PRESETS: tuple[VoicePreset, ...] = (
    # Option 1: Soft Multilingual Neural Edge-TTS (No RVC)
    VoicePreset("edge_ava", "Option 1 (Edge Multilingual, No RVC)", "Ava Multilingual (warm, natural)",
                engine="edge", voice_spec="en-US-AvaMultilingualNeural", rate="-8%"),
    VoicePreset("edge_emma", "Option 1 (Edge Multilingual, No RVC)", "Emma Multilingual (gentle, relaxed)",
                engine="edge", voice_spec="en-US-EmmaMultilingualNeural", rate="-8%"),
    VoicePreset("edge_vivienne", "Option 1 (Edge Multilingual, No RVC)", "Vivienne Multilingual (soft, warm)",
                engine="edge", voice_spec="fr-FR-VivienneMultilingualNeural", rate="-8%"),

    # Option 2: Local Kokoro-82M (models/kokoro, No RVC)
    VoicePreset("kokoro_bella", "Option 2 (Local Kokoro-82M, No RVC)", "af_bella (warm, soft)",
                engine="kokoro", voice_spec="af_bella", speed=0.90),
    VoicePreset("kokoro_nicole", "Option 2 (Local Kokoro-82M, No RVC)", "af_nicole (whisper-soft, calm)",
                engine="kokoro", voice_spec="af_nicole", speed=0.90),
    VoicePreset("kokoro_heart", "Option 2 (Local Kokoro-82M, No RVC)", "af_heart (sweet, natural)",
                engine="kokoro", voice_spec="af_heart", speed=0.90),
    VoicePreset("kokoro_blend", "Option 2 (Local Kokoro-82M, No RVC)", "70% af_bella + 30% af_nicole",
                engine="kokoro", voice_spec="0.7*af_bella+0.3*af_nicole", speed=0.90),

    # Option 3: Fast RVC (soft Kokoro af_bella source, index_rate=0.15, protect=0.45)
    VoicePreset("rvc_keruan", "Option 3 (Fast RVC on af_bella)", "keruanV1.pth (soft/gentle)",
                engine="kokoro", voice_spec="af_bella", speed=0.90,
                rvc_model="keruanV1.pth", rvc_index="logs/keruanV1.index"),
    VoicePreset("rvc_kiki", "Option 3 (Fast RVC on af_bella)", "kikiV1.pth",
                engine="kokoro", voice_spec="af_bella", speed=0.90,
                rvc_model="kikiV1.pth", rvc_index="logs/kikiV1.index"),
    VoicePreset("rvc_guanguan", "Option 3 (Fast RVC on af_bella)", "guanguanV1.pth",
                engine="kokoro", voice_spec="af_bella", speed=0.90,
                rvc_model="guanguanV1.pth", rvc_index="logs/guanguanV1.index"),
    VoicePreset("rvc_youzhan", "Option 3 (Fast RVC on af_bella)", "youzhanv2-xi.pth (no index)",
                engine="kokoro", voice_spec="af_bella", speed=0.90,
                rvc_model="youzhanv2-xi.pth", rvc_index=None, index_rate=0.0),
    VoicePreset("rvc_hutao", "Option 3 (Fast RVC on af_bella)", "HuTao48000.pth",
                engine="kokoro", voice_spec="af_bella", speed=0.90,
                rvc_model="HuTao48000.pth", rvc_index="logs/HuTao48000.index"),
    VoicePreset("rvc_2ben", "Option 3 (Fast RVC on af_bella)", "2BEN.pth",
                engine="kokoro", voice_spec="af_bella", speed=0.90,
                rvc_model="2BEN.pth", rvc_index="logs/2BEN.index"),
    VoicePreset("rvc_egirl_fast", "Option 3 (Fast RVC on af_bella)", "egirl.pth (fast tuned, index_rate=0.15)",
                engine="kokoro", voice_spec="af_bella", speed=0.90,
                rvc_model="egirl.pth", rvc_index="logs/egirl.index"),
    # Option 4: Google's natural voices (Gemini key, no RVC). voice_spec = Gemini voice name.
    VoicePreset("gemini_sulafat", "Option 4 (Gemini natural voices, No RVC)", "Sulafat (warm)", engine="gemini", voice_spec="Sulafat"),
    VoicePreset("gemini_vindemiatrix", "Option 4 (Gemini natural voices, No RVC)", "Vindemiatrix (gentle)", engine="gemini", voice_spec="Vindemiatrix"),
    VoicePreset("gemini_achernar", "Option 4 (Gemini natural voices, No RVC)", "Achernar (soft)", engine="gemini", voice_spec="Achernar"),
    VoicePreset("gemini_leda", "Option 4 (Gemini natural voices, No RVC)", "Leda (youthful)", engine="gemini", voice_spec="Leda"),
    VoicePreset("gemini_aoede", "Option 4 (Gemini natural voices, No RVC)", "Aoede (breezy)", engine="gemini", voice_spec="Aoede"),
    VoicePreset("gemini_sing", "Option 4 (Gemini, really sung)", "Sulafat, sung", engine="gemini", voice_spec="Sulafat", sing=True),

    VoicePreset("rvc_keruan_sing", "Option 3 (Fast RVC Singing Contour)", "keruanV1.pth (NSF singing contour)",
                engine="kokoro", voice_spec="af_bella", speed=0.82,
                rvc_model="keruanV1.pth", rvc_index="logs/keruanV1.index", sing=True),
)

ANIME_PRESETS: tuple[VoicePreset, ...] = (
    VoicePreset(
        "ava_rem_tuned",
        "Option 5 (16-20yo Soft Anime: Rem / Hu Tao / Megumin)",
        "Ava + Praat (formant 1.10x, 255Hz, range 1.20x — soft Rem vibe, No RVC)",
        engine="edge", voice_spec="en-US-AvaMultilingualNeural", rate="-6%",
        formant_shift=1.10, pitch_hz=255.0, pitch_range=1.20,
    ),
    VoicePreset(
        "ana_megumin_tuned",
        "Option 5 (16-20yo Soft Anime: Rem / Hu Tao / Megumin)",
        "Ana + Praat (formant 1.05x, 265Hz, range 1.25x — expressive Megumin vibe, No RVC)",
        engine="edge", voice_spec="en-US-AnaNeural", rate="-4%",
        formant_shift=1.05, pitch_hz=265.0, pitch_range=1.25,
    ),
    VoicePreset(
        "kokoro_anime_blend",
        "Option 5 (16-20yo Soft Anime: Rem / Hu Tao / Megumin)",
        "Kokoro 50% af_heart + 25% af_nicole + 25% jf_alpha + Praat 1.09x/255Hz (No RVC)",
        engine="kokoro", voice_spec="0.5*af_heart+0.25*af_nicole+0.25*jf_alpha", speed=0.92,
        formant_shift=1.09, pitch_hz=255.0, pitch_range=1.18,
    ),
    VoicePreset(
        "rvc_hutao_young",
        "Option 5 (16-20yo Soft Anime: Rem / Hu Tao / Megumin)",
        "HuTao48000.pth (pitch +4, index 0.20, Ava source — playful Hu Tao)",
        engine="edge", voice_spec="en-US-AvaMultilingualNeural", rate="-5%",
        rvc_model="HuTao48000.pth", rvc_index="logs/HuTao48000.index",
        index_rate=0.20, protect=0.45, pitch=4,
    ),
    VoicePreset(
        "rvc_keruan_rem",
        "Option 5 (16-20yo Soft Anime: Rem / Hu Tao / Megumin)",
        "keruanV1.pth (pitch +3, index 0.20, Ava source — gentle Rem)",
        engine="edge", voice_spec="en-US-AvaMultilingualNeural", rate="-6%",
        rvc_model="keruanV1.pth", rvc_index="logs/keruanV1.index",
        index_rate=0.20, protect=0.45, pitch=3,
    ),
    VoicePreset(
        "rvc_kiki_megumin",
        "Option 5 (16-20yo Soft Anime: Rem / Hu Tao / Megumin)",
        "kikiV1.pth (pitch +4, expressive range 1.25x, Ava source — Megumin)",
        engine="edge", voice_spec="en-US-AvaMultilingualNeural", rate="-5%",
        rvc_model="kikiV1.pth", rvc_index="logs/kikiV1.index",
        index_rate=0.20, protect=0.45, pitch=4, pitch_range=1.25,
    ),
)

AUDITION_PRESETS = AUDITION_PRESETS + ANIME_PRESETS


def _select_presets(voice_filter: str | None, pool: tuple[VoicePreset, ...] = AUDITION_PRESETS) -> list[VoicePreset]:
    if not voice_filter:
        return list(pool)
    tokens = [t.strip().lower() for t in voice_filter.split(",") if t.strip()]
    exact = [p for p in pool if p.id.lower() in tokens]
    if exact and len(exact) == len(tokens):
        return exact
    selected = []
    for p in pool:
        pid = p.id.lower()
        if any(tok == pid or tok in pid for tok in tokens):
            selected.append(p)
    return selected


def _load_kokoro():
    from kokoro_onnx import Kokoro
    folder = config.MODELS / "kokoro"
    return Kokoro(str(folder / "kokoro-v1.0.int8.onnx"), str(folder / "voices-v1.0.bin"))


def _resolve_kokoro_style(kokoro, spec: str):
    if "*" not in spec and "+" not in spec:
        return spec
    blend = None
    for part in spec.split("+"):
        part = part.strip()
        if "*" in part:
            w_str, name = part.split("*", 1)
            vec = float(w_str) * kokoro.get_voice_style(name.strip())
        else:
            vec = kokoro.get_voice_style(part)
        blend = vec if blend is None else (blend + vec)
    return blend


def _synth_edge_wav(text: str, voice_name: str, rate: str, out_wav: Path) -> None:
    import edge_tts

    tmp_mp3 = out_wav.with_suffix(".mp3")

    async def _gen():
        await asyncio.wait_for(edge_tts.Communicate(text, voice_name, rate=rate).save(str(tmp_mp3)), timeout=20)

    asyncio.run(_gen())
    data, sr = sf.read(str(tmp_mp3), dtype="float32", always_2d=False)
    try:
        tmp_mp3.unlink()
    except OSError:
        pass
    sf.write(str(out_wav), data, sr)
    Voice._trim_silence(str(out_wav))


def _synth_kokoro_wav(text: str, kokoro, voice_spec: str, speed: float, lang_code: str, out_wav: Path) -> None:
    style = _resolve_kokoro_style(kokoro, voice_spec)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        sentences = [text.strip()]
    chunks: list[np.ndarray] = []
    sr = 24000
    pause = None
    for idx, sent in enumerate(sentences):
        samples, sr = kokoro.create(sent, voice=style, speed=speed, lang=lang_code)
        samples = samples.astype(np.float32, copy=False)
        chunks.append(samples)
        if idx < len(sentences) - 1:
            if pause is None:
                pause = np.zeros(int(sr * 0.14), dtype=np.float32)
            chunks.append(pause)
    audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    sf.write(str(out_wav), audio, sr)


def _play_wav(path: Path) -> None:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    sd.play(data, sr)
    sd.wait()


def _apply_praat_tuning(wav_path: Path, formant_shift: float, pitch_hz: float, pitch_range: float) -> None:
    if formant_shift == 1.0 and pitch_hz <= 0.0 and pitch_range == 1.0:
        return
    import parselmouth
    from parselmouth.praat import call

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    snd = parselmouth.Sound(data.astype(np.float64), sampling_frequency=float(sr))
    out = call(snd, "Change gender", 75.0, 600.0, float(formant_shift), float(pitch_hz), float(pitch_range), 1.0)
    tuned = out.values[0].astype(np.float32)
    peak = float(np.max(np.abs(tuned)))
    if peak > 0.98:
        tuned = tuned * (0.95 / peak)
    sf.write(str(wav_path), tuned, sr)


def _synth_preset(preset: VoicePreset, text: str, lang: str, out_wav: Path, kokoro, voice: Voice | None,
                  force_sing: bool = False) -> tuple[float, float]:
    if preset.engine == "gemini":
        # spoken unless the preset (or --sing) asks for singing: singing uses the small daily quota of the full model
        t0 = time.time()
        mode = "sing" if (preset.sing or force_sing) else None
        if GEMINI.synth(text, str(out_wav), voice=preset.voice_spec, mode=mode) is None:
            raise RuntimeError("Gemini voice unavailable (no key, no network, or the quota for today is used up)")
        return time.time() - t0, 0.0
    base_wav = out_wav.with_name(out_wav.stem + "_base.wav") if preset.rvc_model else out_wav
    t0 = time.time()
    use_edge = preset.engine == "edge" or (lang in ("ar", "ary", "ary_latn") and preset.engine == "kokoro")
    if use_edge:
        edge_voice = preset.voice_spec
        if lang in ("ar", "ary", "ary_latn") and "Multilingual" not in edge_voice:
            edge_voice = config.TTS_VOICES.get(lang, config.TTS_VOICES["ar"])
        _synth_edge_wav(text, edge_voice, preset.rate, base_wav)
    else:
        k_lang = "fr-fr" if lang == "fr" else "en-us"
        _synth_kokoro_wav(text, kokoro, preset.voice_spec, preset.speed, k_lang, base_wav)
    _apply_praat_tuning(base_wav, preset.formant_shift, preset.pitch_hz, preset.pitch_range)
    tts_dt = time.time() - t0

    if not preset.rvc_model or not voice or not voice.rvc:
        return tts_dt, 0.0

    rvc_index = ""
    if preset.rvc_index:
        cand = config.RVC_DIR / preset.rvc_index
        if cand.exists():
            rvc_index = str(cand)

    t1 = time.time()
    ok = voice._rvc_convert(
        str(base_wav),
        str(out_wav),
        model=preset.rvc_model,
        index=rvc_index,
        index_rate=preset.index_rate,
        protect=preset.protect,
        f0up_key=preset.pitch,
        sing=bool(preset.sing or force_sing),
    )
    rvc_dt = time.time() - t1
    try:
        base_wav.unlink()
    except OSError:
        pass
    if not ok:
        raise RuntimeError(f"RVC conversion failed for {preset.rvc_model}")
    Voice._trim_silence(str(out_wav))
    return tts_dt, rvc_dt


def _recognize(listener: Listener, audio: np.ndarray, args) -> tuple[str, str, float]:
    t0 = time.time()
    proc, _ = (audio, 1.0) if args.no_gain else _normalize(audio)
    if not listener.gate.has_speech(proc, config.SAMPLE_RATE):
        return "", "en", time.time() - t0

    if not args.local and listener._gemini_client is not None:
        wav_bytes = _to_wav_bytes(proc)
        text, dt, err = _transcribe_gemini(listener._gemini_client, args.stt_model, wav_bytes)
        if not err and text:
            detected = langmod.detect(text)
            return text, (detected if args.lang == "auto" else args.lang), dt
        if err:
            print(f"  [STT fallback -> local] ({err})", flush=True)

    text, detected = listener.transcribe(proc)
    return text, (detected if args.lang == "auto" else args.lang), time.time() - t0


def _shutdown_voice(voice: Voice | None):
    if voice is None:
        return
    try:
        voice.interrupt()
    except Exception:
        pass
    proc = getattr(voice, "rvc", None)
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _run_audition(args, kokoro, voice: Voice | None, presets: list[VoicePreset] | None = None):
    if presets is None:
        pool = ANIME_PRESETS if args.anime else AUDITION_PRESETS
        presets = _select_presets(args.voice, pool)
    if not presets:
        known = ", ".join(p.id for p in AUDITION_PRESETS)
        raise SystemExit(f"No voice matched {args.voice!r}. Available IDs:\n  {known}")

    text = args.say or LOVER_GIRL_LYRICS
    lang = langmod.detect(text) if args.lang == "auto" else args.lang
    out_dir = config.TEMP / "voice_audition"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Text ({lang}): {text}\nOutput folder: {out_dir}\n", flush=True)
    current_group = None
    for idx, preset in enumerate(presets, 1):
        if preset.group != current_group:
            current_group = preset.group
            print(f"=== {current_group} ===", flush=True)
        out_wav = out_dir / f"{idx:02d}_{preset.id}.wav"
        try:
            tts_dt, rvc_dt = _synth_preset(preset, text, lang, out_wav, kokoro, voice, force_sing=args.sing)
            total = tts_dt + rvc_dt
            timing = f"TTS {tts_dt:.2f}s" + (f" + RVC {rvc_dt:.2f}s = {total:.2f}s" if preset.rvc_model else "")
            sing_tag = " [SING]" if (preset.sing or args.sing) and (preset.rvc_model or preset.engine == "gemini") else ""
            print(f"  [{idx:02d}] {preset.id:16s} | {preset.label}{sing_tag} | {timing} -> {out_wav.name}", flush=True)
            if not args.no_play:
                _play_wav(out_wav)
                time.sleep(0.25)
        except Exception as e:
            print(f"  [{idx:02d}] {preset.id:16s} | FAILED: {e}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Sophia Voice Parrot & Multi-Voice Soft/Singing Audition.")
    ap.add_argument("--audition", action="store_true", help="Audition Option 1/2/3 soft voices & singing on Lover Girl lyrics")
    ap.add_argument("--anime", action="store_true", help="Audition 16-20yo hyper-feminine anime presets (Rem / Hu Tao / Megumin)")
    ap.add_argument("--voice", help="Preset ID or comma/substring filter (e.g. edge_ava, kokoro_blend, rvc_keruan)")
    ap.add_argument("--sing", action="store_true", help="Apply RVC NSF singing F0 melody contour on RVC voices")
    ap.add_argument("--no-play", action="store_true", help="Render WAVs in TEMP/voice_audition without playing audio")
    ap.add_argument("--say", help="Speak one phrase (or use as audition text with --audition) and exit")
    ap.add_argument("--stt-model", default="gemini-3-flash-preview", help="Gemini STT model (default: gemini-3-flash-preview)")
    ap.add_argument("--local", action="store_true", help="Use local Whisper/Darija STT instead of Gemini cloud STT")
    ap.add_argument("--default-mic", action="store_true", help="Use Windows default mic capture instead of WASAPI raw ch0")
    ap.add_argument("--no-gain", action="store_true", help="Disable auto-gain boost before STT")
    ap.add_argument("--no-rvc", action="store_true", help="Skip RVC voice conversion (plain TTS only)")
    ap.add_argument("--lang", default="auto", choices=("auto", "en", "fr", "ar"), help="Force TTS language")
    args = ap.parse_args()

    if args.anime:
        args.audition = True
    pool = ANIME_PRESETS if args.anime else AUDITION_PRESETS
    presets = _select_presets(args.voice, pool) if (args.audition or args.voice) else []
    need_rvc = (not args.no_rvc) and (not presets or any(p.rvc_model for p in presets))
    need_kokoro = any(p.engine == "kokoro" for p in presets)
    if not need_rvc:
        config.RVC_ENABLED = False

    print("--- Sophia Voice Audition & Parrot (NO commands, NO brain, NO avatar) ---", flush=True)
    voice = Voice() if need_rvc else None
    kokoro = _load_kokoro() if need_kokoro else None

    try:
        if args.audition:
            if voice is not None:
                print("[Voice] Loading RVC server...", flush=True)
                voice.ready.wait()
            _run_audition(args, kokoro, voice, presets)
            return

        active_preset: VoicePreset | None = None
        if args.voice:
            if not presets:
                raise SystemExit(f"No voice matched {args.voice!r}.")
            active_preset = presets[0]
            print(f"[Preset] {active_preset.id} — {active_preset.label}", flush=True)

        if args.say:
            if voice is not None:
                print("[Voice] Loading Sophia's voice...", flush=True)
                voice.ready.wait()
            lang = langmod.detect(args.say) if args.lang == "auto" else args.lang
            print(f"Sophia ({lang}): {args.say}", flush=True)
            if active_preset is not None:
                out_wav = config.TEMP / f"say_{active_preset.id}.wav"
                tts_dt, rvc_dt = _synth_preset(active_preset, args.say, lang, out_wav, kokoro, voice, force_sing=args.sing)
                print(f"[Timing] TTS {tts_dt:.2f}s" + (f" + RVC {rvc_dt:.2f}s" if active_preset.rvc_model else ""), flush=True)
                if not args.no_play:
                    _play_wav(out_wav)
            else:
                if voice is None:
                    voice = Voice()
                    voice.ready.wait()
                voice.speak(args.say, lang)
                voice.wait_until_done()
            return

        listener = Listener()
        if args.local:
            listener._gemini_client = None
        raw_mic = None
        if not args.default_mic:
            try:
                raw_mic = RawWasapiMic()
                raw_mic.calibrate()
            except Exception as e:
                print(f"[Mic] Raw WASAPI unavailable ({e}); falling back to default capture.", flush=True)

        if voice is not None:
            print("[Voice] Waiting for RVC warmup to finish...", flush=True)
            voice.ready.wait()
        stt_mode = "local" if (args.local or listener._gemini_client is None) else args.stt_model
        voice_label = active_preset.id if active_preset else (config.RVC_MODEL if config.RVC_ENABLED else "Edge-TTS")
        print(
            f"[Ready] STT={stt_mode} | mic={'raw-wasapi' if raw_mic else 'default'} | voice={voice_label}",
            flush=True,
        )
        print("Speak in English, French, or Darija — Sophia will repeat your words. Ctrl+C to quit.\n", flush=True)

        while True:
            audio = raw_mic.record_utterance() if raw_mic else listener.record_utterance(timeout=None)
            if audio is None:
                continue

            text, lang, dt = _recognize(listener, audio, args)
            if not text or len(text.strip(" .,!?؟")) < 2 or re.fullmatch(r"[\W_]+", text):
                print("  (Ignored non-speech / empty clip)\n", flush=True)
                continue

            print(f"[Heard] ({lang}, {dt:.2f}s) {text}", flush=True)
            if active_preset is not None:
                out_wav = config.TEMP / "parrot_last.wav"
                tts_dt, rvc_dt = _synth_preset(active_preset, text, lang, out_wav, kokoro, voice, force_sing=args.sing)
                print(f"[Speak] TTS {tts_dt:.2f}s" + (f" + RVC {rvc_dt:.2f}s" if active_preset.rvc_model else ""), flush=True)
                _play_wav(out_wav)
            else:
                if voice is None:
                    voice = Voice()
                    voice.ready.wait()
                voice.speak(text, lang)
                voice.wait_until_done()
            time.sleep(0.35)  # let speaker reverb decay before reopening the mic
            print("", flush=True)

    except KeyboardInterrupt:
        print("\n--- Voice test stopped ---", flush=True)
    finally:
        _shutdown_voice(voice)


if __name__ == "__main__":
    main()
