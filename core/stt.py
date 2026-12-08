"""
Ears: microphone capture with a simple energy VAD, then faster-whisper.

Language handling (the fix for "Whisper goes crazy in multilingual mode"):
  1. One pass on the general model gives text + language probabilities.
  2. The language is restricted to en / fr / ar only.
  3. Arabic goes to the Darija fine-tuned model (CPU); a forbidden guess is redone with the language forced.

The general model runs on the GPU when config.STT_DEVICE == "cuda" (≈0.3 s per phrase, ~0.3 GB VRAM).
"""
import difflib
import io
import json
import os
import queue
import re
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd

import config
from core import avatar
from core import lang as langmod

try:
    import httpx
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    httpx = None
    genai = None
    genai_types = None

if config.STT_DEVICE == "cuda":
    try:
        import torch  # noqa: F401  – registers the cuBLAS / cuDNN DLL folder that CTranslate2 needs on Windows
    except Exception:
        pass
from faster_whisper import WhisperModel  # noqa: E402


class EchoGate:
    """Decides how loud the microphone must be to count as HIM while she is talking through the speakers.

    It learns how strongly her voice comes back into the mic (mic loudness / her playback loudness) and sets
    the threshold above that. With headphones nothing comes back, so the threshold stays at its normal value."""
    MARGIN = 1.8          # he must be this much louder than her loudest recent echo
    LEARN_BLOCKS = 8      # 0.4 s of her voice before interruptions are possible at all

    def __init__(self):
        self.ratios: deque = deque(maxlen=80)      # last 4 s of her playback
        self.gain = None

    def threshold(self, rms: float, ref: float, floor: float) -> float | None:
        """Speech threshold for this 50 ms block. None = still learning her echo: nothing may start yet."""
        if ref <= 1e-4:
            return floor                            # she is silent: the normal threshold
        self.ratios.append(rms / ref)
        if len(self.ratios) < self.LEARN_BLOCKS:
            return None
        self.gain = float(np.percentile(self.ratios, 90))
        return max(floor, self.gain * ref * self.MARGIN)


class MicError(RuntimeError):
    """The microphone stopped delivering sound (unplugged, taken away by Windows...)."""


class Mic:
    """The microphone, kept open from one recording to the next.

    Before, every recording opened its own stream and closed it again; closing takes 0.2 s on this PC, so
    while she talked (one short recording after another, to catch "stop") she was deaf for a quarter of
    every second. Now one stream stays open and a background callback queues the sound in 50 ms blocks:
    nothing is lost between two recordings.

      ensure()   open it if needed (False = no microphone right now; it waits before trying again)
      begin()    a new recording starts: forget what piled up, except the last half second
      read()     next block as (time it was captured, samples); MicError if the device has gone quiet
      close()    release the microphone (ears closed, exit, or after an error)
    """
    BLOCK_SEC = 0.05
    KEEP_SEC = 0.5            # how much unread sound a new recording may still use (his word may have begun)
    STALL_SEC = 1.5           # no block for this long = the device is gone
    QUEUE_SEC = 10.0          # unread sound kept at most (older blocks are dropped)

    def __init__(self, open_stream=None):
        self.block = int(self.BLOCK_SEC * config.SAMPLE_RATE)
        self._open_stream = open_stream or self._default_stream
        self._q: queue.Queue = queue.Queue(maxsize=int(self.QUEUE_SEC / self.BLOCK_SEC))
        self._lock = threading.Lock()
        self.stream = None
        self.opened = 0           # how many times a stream was opened (1 = never had to reconnect)
        self._fails = 0
        self._retry_at = 0.0

    def _default_stream(self, device, callback):
        return sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="float32",
                              blocksize=self.block, device=device, callback=callback)

    def _callback(self, indata, frames, when, status):
        item = (time.time(), indata[:, 0].copy())
        try:
            self._q.put_nowait(item)
        except queue.Full:                  # nobody is reading (she is busy answering): drop the oldest block
            try:
                self._q.get_nowait()
                self._q.put_nowait(item)
            except (queue.Empty, queue.Full):
                pass

    def _clear(self):
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    @property
    def is_open(self) -> bool:
        return self.stream is not None

    def ensure(self) -> bool:
        with self._lock:
            if self.stream is not None:
                return True
            wait = self._retry_at - time.time()
            if wait > 0:
                time.sleep(min(wait, 1.0))          # never a busy loop while there is no microphone
                if time.time() < self._retry_at:
                    return False
            error = None
            for device in dict.fromkeys((config.MIC_DEVICE, None)):     # the chosen one, then Windows' default
                stream = None
                try:
                    stream = self._open_stream(device, self._callback)
                    stream.start()
                except Exception as e:
                    error = e
                    try:
                        if stream is not None:
                            stream.close()
                    except Exception:
                        pass
                    continue
                self._clear()
                self.stream = stream
                self.opened += 1
                if self._fails or device != config.MIC_DEVICE:
                    print(f"[Ears] Microphone connected ({'default device' if device is None else device}).", flush=True)
                self._fails = 0
                return True
            self._fails += 1
            self._retry_at = time.time() + min(5.0, float(self._fails))
            if self._fails == 1:
                print(f"[Ears] No microphone ({error}). She keeps trying.", flush=True)
            return False

    def begin(self):
        keep = int(self.KEEP_SEC / self.BLOCK_SEC)
        while self._q.qsize() > keep:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def read(self):
        try:
            return self._q.get(timeout=self.STALL_SEC)
        except queue.Empty:
            raise MicError("no sound from the microphone") from None

    def close(self, retry_in: float = 0.0):
        with self._lock:
            stream, self.stream = self.stream, None
            if retry_in:
                self._retry_at = time.time() + retry_in
        if stream is not None:
            try:
                stream.abort()                      # at once (a plain stop waits 0.2 s for the last buffers)
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        self._clear()


class Listener:
    _OPTS = dict(beam_size=1, best_of=1, vad_filter=True, condition_on_previous_text=False,
                 no_speech_threshold=0.6, temperature=0.0)

    def __init__(self):
        t0 = time.time()
        device = config.STT_DEVICE
        try:
            self.general = WhisperModel(config.STT_GENERAL_MODEL, device=device,
                                        compute_type=config.STT_COMPUTE[device], cpu_threads=config.STT_THREADS)
        except Exception as e:
            print(f"[Ears] GPU unavailable ({e}); falling back to CPU.", flush=True)
            device = "cpu"
            self.general = WhisperModel(config.STT_GENERAL_MODEL, device="cpu",
                                        compute_type=config.STT_COMPUTE["cpu"], cpu_threads=config.STT_THREADS)
        self.darija = None
        if Path(config.STT_DARIJA_MODEL).exists():
            try:
                self.darija = WhisperModel(str(config.STT_DARIJA_MODEL), device=device,
                                           compute_type=config.STT_COMPUTE[device], cpu_threads=config.STT_THREADS)
            except Exception:
                self.darija = WhisperModel(str(config.STT_DARIJA_MODEL), device="cpu",
                                           compute_type=config.STT_COMPUTE["cpu"], cpu_threads=config.STT_THREADS)

        self._gemini_client = None
        api_key = getattr(config, "GEMINI_API_KEY", "") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if getattr(config, "BRAIN_PROVIDER", "gemini") == "gemini" and genai is not None and api_key:
            try:
                http_opts = {"retry_options": {"attempts": 1}}
                if httpx is not None:
                    http_opts["httpx_client"] = httpx.Client(
                        transport=httpx.HTTPTransport(local_address="0.0.0.0"),
                        timeout=6.0,
                    )
                self._gemini_client = genai.Client(api_key=api_key, http_options=http_opts)
            except Exception as e:
                print(f"[Ears] Gemini STT disabled ({e}).", flush=True)

        # Warm up: the first CUDA call otherwise costs ~10 s on the first real phrase.
        silence = np.zeros(config.SAMPLE_RATE, dtype=np.float32)
        list(self.general.transcribe(silence, language="en", beam_size=1)[0])
        print(f"[Ears] Ready in {time.time() - t0:.1f}s on {device}"
              f"{' + Darija model' if self.darija else ''}"
              f"{' + Gemini Darija/code-switch STT' if self._gemini_client else ''}.", flush=True)

        self.start_rms = config.VAD_START_RMS
        self.speaking_now = False      # True while the mic hears him talking (read by the executive)
        self.last_speech_start = 0.0   # time.time() when the last utterance began (wake-word window check)
        self.attentive = True          # False = background mode: no head tilt for every voice in the room
        self.echo_level = None         # callable → her playback loudness now (main sets it); None = no gate
        self.echo_gate = EchoGate()
        self.mic = Mic()               # one input stream for all recordings (opened at the first one)
        self.last_confidence = 1.0     # 0..1, how reliable the last transcript is (gates what she memorises)
        self._gemini_sure = ""
        from core.resident import SpeechGate
        self.gate = SpeechGate()        # Silero VAD: noise never reaches Whisper
        self._calibrate()
        self.mic.ensure()               # open now: the driver drops 0.3 s of sound just after a stream starts

    # ── Capture ───────────────────────────────────────────────────────────────
    def _calibrate(self, seconds: float = 1.0):
        try:
            audio = sd.rec(int(seconds * config.SAMPLE_RATE), samplerate=config.SAMPLE_RATE,
                           channels=1, dtype="float32", device=config.MIC_DEVICE)
            sd.wait()
            noise = float(np.sqrt(np.mean(audio ** 2)))
            self.start_rms = max(config.VAD_START_RMS, noise * 3.5)
            print(f"[Ears] Noise floor {noise:.4f} → speech threshold {self.start_rms:.4f}", flush=True)
        except Exception as e:
            print(f"[Ears] Calibration skipped: {e}", flush=True)

    def release(self):
        """Let go of the microphone (ears closed, or she is leaving). The next recording opens it again."""
        self.mic.close()

    def _echo_ref(self, at: float) -> float:
        """How loud she herself was through the speakers when this block was captured (0 = silent)."""
        if not self.echo_level:
            return 0.0
        try:
            return self.echo_level(at)
        except TypeError:                       # a plain "how loud now" function
            return self.echo_level()

    def record_utterance(self, timeout: float | None = None, max_sec: float | None = None) -> np.ndarray | None:
        """Block until speech is detected, then return it as float32 16 kHz mono. None on timeout, or when
        the microphone is missing or failed (it reconnects by itself on a later call)."""
        max_sec = max_sec or config.MAX_UTTERANCE_SEC
        silence_blocks_needed = int(config.VAD_SILENCE_SEC / 0.05)
        chunks, pre_roll = [], []
        speaking, silent_blocks = False, 0
        next_nod = 5.0                          # seconds of his speech before her first listening nod
        over = 0                                # consecutive blocks louder than her own echo
        t_start = time.time()

        mic = self.mic
        if not mic.ensure():
            return None                         # no microphone right now (ensure() already waited a moment)
        mic.begin()
        try:
            while True:
                at, mono = mic.read()
                rms = float(np.sqrt(np.mean(mono ** 2)))

                # While she talks through the speakers the bar is raised above her own echo.
                ref = self._echo_ref(at)
                thr = self.echo_gate.threshold(rms, ref, self.start_rms)
                if not speaking:
                    pre_roll.append(mono)
                    if len(pre_roll) > 6:
                        pre_roll.pop(0)
                    loud = thr is not None and rms > thr
                    over = over + 1 if loud else 0
                    if loud and (ref <= 1e-4 or over >= 3):     # over her voice: 150 ms in a row, not one click
                        speaking = True
                        self.speaking_now = True
                        self.last_speech_start = time.time()
                        if self.attentive:
                            avatar.send({"type": "listening"})  # she tilts her head and looks at him
                        chunks.extend(pre_roll)
                    elif timeout and time.time() - t_start > timeout:
                        return None
                    continue

                chunks.append(mono)
                if config.BACKCHANNEL and self.attentive and len(chunks) * 0.05 >= next_nod:
                    avatar.send({"type": "backchannel"})   # a small nod: "I'm following"
                    next_nod += 4.0
                silent_blocks = silent_blocks + 1 if rms < (thr or self.start_rms) * 0.6 else 0
                if silent_blocks >= silence_blocks_needed or len(chunks) * 0.05 >= max_sec:
                    break
        except Exception as e:
            # unplugged headset, Windows switched the device, driver error: drop what was being recorded,
            # let go of the dead stream, and the next call connects again (to the default device if need be)
            print(f"[Ears] Microphone problem ({e}); reconnecting.", flush=True)
            mic.close(retry_in=0.5)
            return None
        finally:
            # whatever happened above, she must not stay "hearing him": that would silence touch reactions,
            # her own initiative and the voice cache for good, and leave the avatar's head tilted
            if speaking:
                self.speaking_now = False
                avatar.send({"type": "listening_done"})
        audio = np.concatenate(chunks)
        if len(audio) < config.MIN_UTTERANCE_SEC * config.SAMPLE_RATE:
            return None
        return audio

    # ── Recognition ───────────────────────────────────────────────────────────
    @staticmethod
    def _best_allowed(all_probs) -> str:
        probs = dict(all_probs or {})
        allowed = {code: probs.get(code, 0.0) for code in config.STT_LANGS}
        return max(allowed, key=allowed.get)

    def _transcribe_gemini(self, audio: np.ndarray) -> tuple[str, str] | None:
        """Transcribe Moroccan Darija, French, English, or mixed speech using Gemini."""
        if self._gemini_client is None or genai_types is None:
            return None
        try:
            pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(config.SAMPLE_RATE)
                wf.writeframes(pcm)
            prompt = (
                "Transcribe this voice message verbatim. The assistant being addressed is named Sophia "
                "(write it 'Sophia' in Latin text, 'صوفيا' in Arabic text). "
                "The speaker speaks Moroccan Darija, French, or English "
                "(often mixing Darija with French/English). Write Moroccan Darija in Arabic script. "
                "Also rate how sure you are of the words: \"low\" for faint, noisy, cut-off or guessed speech. "
                "Output ONLY valid JSON: {\"lang\": \"ary\"|\"fr\"|\"en\"|\"ar\", \"text\": \"...\", \"sure\": \"high\"|\"medium\"|\"low\"}. "
                "If there is no intelligible speech, output {\"lang\": \"none\", \"text\": \"\"}."
            )
            resp = self._gemini_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[genai_types.Part.from_bytes(data=buf.getvalue(), mime_type="audio/wav"), prompt],
            )
            raw = (resp.text or "").strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return None
            data = json.loads(m.group(0))
            lang = str(data.get("lang", "")).strip()
            text = str(data.get("text", "")).strip()
            if lang == "none" or not text:
                return "", "en"
            if lang not in ("en", "fr", "ar", "ary", "ary_latn"):
                lang = langmod.detect(text)
            self._gemini_sure = str(data.get("sure", "")).lower()
            return text, lang
        except Exception as e:
            print(f"[Ears] Gemini STT fallback ({e})", flush=True)
            return None

    @staticmethod
    def _clarity(audio: np.ndarray) -> float:
        """0..1 from the recording itself: speech has loud syllables and quiet gaps (a wide loudness range),
        a faint voice or steady noise does not. 6 dB of range or less = 0, 20 dB or more = 1."""
        frame = 320                                       # 20 ms at 16 kHz
        n = len(audio) // frame
        if n < 10:
            return 0.0
        rms = np.sqrt(np.mean(audio[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
        loud, quiet = np.percentile(rms, 90), np.percentile(rms, 10)
        range_db = 20 * np.log10(max(loud, 1e-9) / max(quiet, 1e-9))
        return float(np.clip((range_db - 6) / 14, 0.0, 1.0))

    def transcribe(self, audio: np.ndarray) -> tuple[str, str]:
        """Return (text, lang) where lang is one of our five codes."""
        segments, info = self.general.transcribe(audio, language=None, **self._OPTS)
        segments = list(segments)
        probs = dict(info.all_language_probs or {})
        iso = self._best_allowed(info.all_language_probs)
        ar_prob = probs.get("ar", 0.0)
        min_logprob = min((s.avg_logprob for s in segments), default=-1.0) if segments else -1.0
        # How far to trust this transcript (decides what she memorises, see config.MEMORY_MIN_CONFIDENCE):
        #   clarity   – does a voice stand out in the recording, or is it faint / buried in noise
        #   whisper   – Whisper's own token probabilities. Even clean speech scores about -0.4 on the small
        #               model, so they only move the score a little: -0.45 (the routing limit below) → 0.70
        mean_logprob = sum(s.avg_logprob for s in segments) / len(segments) if segments else -1.0
        clarity = 0.5 + 0.5 * self._clarity(audio)
        whisper_score = float(np.clip(0.70 + (mean_logprob + 0.45) / 0.45 * 0.25, 0.3, 0.95))
        whisper_text = " ".join(s.text.strip() for s in segments).strip()
        self.last_confidence = whisper_score * clarity

        # Whisper 'small' often misclassifies Moroccan Darija as low-confidence EN/FR/MT/ES.
        # Whenever it looks like Arabic/Darija or Whisper isn't very confident, route to Gemini STT (or Darija model).
        uncertain_or_darija = (
            iso == "ar"
            or info.language not in ("en", "fr")
            or info.language_probability < 0.85
            or ar_prob >= 0.02
            or min_logprob < -0.45
        )
        if uncertain_or_darija:
            self._gemini_sure = ""
            gem = self._transcribe_gemini(audio)
            if gem is not None:
                # A second recogniser. Its own "I am sure" proves nothing (it says so for noise too), so:
                # English/French → trust it as far as it agrees with Whisper; Darija → there is no second
                # opinion, so a fixed moderate trust; and its own "low" always counts against it.
                if gem[1] in ("en", "fr") and whisper_text:
                    agree = difflib.SequenceMatcher(None, whisper_text.lower(), gem[0].lower()).ratio()
                    base = 0.45 + 0.5 * agree
                else:
                    base = 0.75
                if self._gemini_sure == "low":
                    base = min(base, 0.4)
                self.last_confidence = base * clarity
                return gem
            if self.darija:
                segments, _ = self.darija.transcribe(audio, language="ar", **self._OPTS)
                text = " ".join(s.text.strip() for s in segments).strip()
                self.last_confidence = 0.6 * clarity                    # last resort model: usable, not trusted
                return (text, langmod.detect(text)) if text else ("", "ary")

        if iso != info.language:
            segments, _ = self.general.transcribe(audio, language=iso, **self._OPTS)

        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return "", iso
        lang = langmod.detect(text) if iso == "ar" else iso
        return text, lang

    def listen(self, timeout: float | None = None, max_sec: float | None = None) -> tuple[str, str] | None:
        audio = self.record_utterance(timeout=timeout, max_sec=max_sec)
        if audio is None:
            return None
        if not self.gate.has_speech(audio, config.SAMPLE_RATE):
            return None                     # fan, keyboard, music: not speech
        t0 = time.time()
        text, lang = self.transcribe(audio)
        if text and (len(text.strip(" .,!?")) < 2 or re.fullmatch(r"[\W_]+", text)):
            return None
        if text:
            print(f"[Ears] ({lang}, {time.time() - t0:.2f}s) {text}", flush=True)
            return text, lang
        return None
