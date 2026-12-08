"""
Mouth: Edge-TTS (neural voice per language) → RVC → speakers.

Three stages run in parallel threads, so while chunk 1 plays, chunk 2 is in RVC
and chunk 3 is being fetched from Edge-TTS:

    speak()  →  [tts_q] → TTS thread → [rvc_q] → RVC thread → [play_q] → player thread

Playback goes through a sounddevice output stream: every sample is written, so
nothing is cut at the end of a word, and lip-sync is computed from the same chunks.
"""
import asyncio
import base64
import hashlib
import io
import os
import itertools
import json
import queue
import random
import re
import shutil
import subprocess
import threading
import time
import wave
from collections import deque

import numpy as np
import sounddevice as sd
import soundfile as sf

import config
from core import avatar, procs


OFFLINE_TAG = "_offline.wav"       # file suffix of audio made by the offline voice
GEMINI_TAG = "_g.wav"              # file suffix of audio made by a Gemini voice (already final: never sent through RVC)

_VERSE_MARK = re.compile("[♪♫\U0001F3B5\U0001F3B6]")          # ♪ ♫ 🎵 🎶
_VERSE_LINE = re.compile(r"[.,;:!?\n؟،]+")
_LAST_VOWELS = re.compile(r"[aeiouyà-ÿ]+[^aeiouyà-ÿ]*$")
_NOT_A_RHYME = {"ing", "ion", "y", "ly", "en", "a", "o", "u", "i"}     # grammar or too short, not rhyme


def _rhyme_key(line: str) -> str:
    """The sound a line ends on: from the last vowel group of its last word ('fever' → 'er', 'street' → 'eet')."""
    words = re.findall(r"[^\W\d_]+", line.lower())
    if not words:
        return ""
    word = words[-1]
    if len(word) > 3:
        word = re.sub(r"(es|e|s|x|t|d)$", "", word)        # mostly silent or grammatical: ville/docile, knows/rows
    word = re.sub(r"(.)\1", r"\1", word)                    # ville → vile, street → stret
    m = _LAST_VOWELS.search(word)
    key = m.group(0) if m else word[-2:]
    return "" if key in _NOT_A_RHYME else key


def is_verse(text: str) -> bool:
    """True for song lyrics or a poem: a music note anywhere, or several lines whose endings rhyme."""
    if _VERSE_MARK.search(text or ""):
        return True
    lines = [l for l in _VERSE_LINE.split(text or "") if len(l.split()) >= 3]
    if len(lines) < 4:
        return False
    keys = [_rhyme_key(l) for l in lines]
    pairs = sum(1 for i in range(len(keys)) for j in (i + 1, i + 2) if j < len(keys) and keys[i] and keys[i] == keys[j])
    return pairs >= 2 and pairs >= 0.4 * len(lines)


class PlaybackRef:
    """What she is playing right now, as a loudness curve, so the ears can tell her own voice coming back
    through the speakers from his. Thread-safe: the player writes it, the listener reads it."""
    BLOCK = 0.05          # seconds per loudness value
    LOOKBACK = 0.6        # the mic hears her late (output + room + input delay) and the room rings a little

    def __init__(self):
        self._lock = threading.Lock()
        self._env = None
        self._t0 = 0.0

    def start(self, audio, sr: int):
        n = max(1, int(sr * self.BLOCK))
        blocks = len(audio) // n
        env = np.sqrt(np.mean(audio[:blocks * n].reshape(blocks, n) ** 2, axis=1)) if blocks else np.zeros(1)
        with self._lock:
            self._env, self._t0 = env, time.time()

    def stop(self):
        """Playback was cut short: only what was really played counts (plus the room's tail)."""
        with self._lock:
            if self._env is not None:
                played = int((time.time() - self._t0) / self.BLOCK) + 1
                self._env = self._env[:played]

    def level(self, now: float | None = None) -> float:
        """Loudest she has been over the last LOOKBACK seconds (0.0 = she is silent)."""
        with self._lock:
            env, t0 = self._env, self._t0
        if env is None:
            return 0.0
        t = (now or time.time()) - t0
        hi = int(t / self.BLOCK) + 1
        lo = int((t - self.LOOKBACK) / self.BLOCK)
        if hi <= 0 or lo >= len(env):
            return 0.0
        return float(env[max(0, lo):max(0, hi)].max(initial=0.0))


PLAYBACK = PlaybackRef()

# ── Lip-sync: one message per block of sound ─────────────────────────────────────────────────────
LIP_BLOCK_SEC = 0.03                                   # 33 messages a second
LIP_BANDS = ((250, 850), (1200, 2800), (2800, 6000))   # Hz: open vowels / spread vowels (ee, ih) / hiss (s, f, sh)
_lip_cache: dict = {}                                  # (samples, rate) → (window, one mask per band)


def lip_message(seg, sr: int) -> dict:
    """What the avatar needs to shape her mouth for this block of sound:
      amplitude  loudness 0..1 (clipped), level = the raw loudness (for nods and hand beats)
      bands      how the sound's energy is shared between LIP_BANDS (three numbers adding up to 1;
                 all zero for silence), so an "ee" or an "s" can look different from an "ah".
    """
    n = len(seg)
    rms = float(np.sqrt(np.mean(seg ** 2))) if n else 0.0
    bands = [0.0, 0.0, 0.0]
    if n >= 64 and rms > 1e-4:
        key = (n, sr)
        if key not in _lip_cache:
            freqs = np.fft.rfftfreq(n, 1.0 / sr)
            _lip_cache[key] = (np.hanning(n).astype(np.float32), [(freqs >= lo) & (freqs < hi) for lo, hi in LIP_BANDS])
            if len(_lip_cache) > 16:
                _lip_cache.pop(next(iter(_lip_cache)))
        window, masks = _lip_cache[key]
        power = np.abs(np.fft.rfft(seg * window)) ** 2
        energy = [float(power[m].sum()) for m in masks]
        total = sum(energy)
        if total > 0:
            bands = [round(e / total, 3) for e in energy]
    return {"type": "lipsync", "amplitude": round(min(1.0, rms / 0.04), 3), "level": round(rms, 4), "bands": bands}


# Her mood nudges the voice: {"rate": percent points, "pitch": Hz}, added to the settings. Set by mood_voice().
PROSODY = {"rate": 0, "pitch": 0}


def mood_voice(affect: dict) -> dict:
    """Ego affect (0..1: energy, warmth, frustration...) → small prosody offsets, applied to the next sentences.
    Low energy: slower and lower; high energy: a bit faster and brighter; frustration: flatter and lower."""
    e = float(affect.get("energy", 0.6))
    w = float(affect.get("warmth", 0.6))
    f = float(affect.get("frustration", 0.1))
    rate = round(max(-8, min(8, (e - 0.6) * 25 - (f - 0.1) * 6)))
    pitch = round(max(-10, min(10, (e - 0.6) * 20 + (w - 0.6) * 8 - (f - 0.1) * 10)))
    if config.MOOD_VOICE:
        PROSODY.update(rate=rate, pitch=pitch)
    else:
        PROSODY.update(rate=0, pitch=0)
    return dict(PROSODY)


_KEPT = threading.local()      # .on = this thread is rendering a line that is kept on disk


def _edge_prosody() -> tuple[str, str]:
    """Settings rate + mood offset, as Edge-TTS strings ('-6%', '+2Hz')."""
    m = re.match(r"\s*([+-]?\d+)\s*%", config.TTS_RATE or "+0%")
    neutral = getattr(_KEPT, "on", False)       # a kept line is replayed in every mood: no mood in it
    rate = (int(m.group(1)) if m else 0) + (0 if neutral else int(PROSODY["rate"]))
    return f"{rate:+d}%", f"{0 if neutral else int(PROSODY['pitch']):+d}Hz"


class GeminiVoice:
    """Google's natural voices. One instance for the process; every model keeps its own 'do not call before'
    time, because the quota (and a free key has a small one) is counted per model."""

    def __init__(self):
        self._client = None
        self._wait: dict = {}                      # model → time.time() before which it must not be called
        self._prefix_style: set = set()            # older models: the style goes in front of the text instead
        self._rest_file = config.DATA / "voice_rest.json"
        try:                                       # a used-up quota is remembered across restarts
            self._wait = {m: t for m, t in json.loads(self._rest_file.read_text(encoding="utf-8")).items()
                          if t > time.time()}
        except Exception:
            pass
        self._lock = threading.Lock()

    def available(self) -> bool:
        return bool(config.GEMINI_API_KEY)

    def _get_client(self):
        with self._lock:
            if self._client is None:
                from google import genai
                from google.genai import types
                self._client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=20000))
            return self._client

    def _backoff(self, model: str, error: Exception):
        """A quota error says when to come back ('retryDelay': '29005s'); anything else: one minute."""
        msg = str(error)
        m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+)", msg)
        quota = "429" in msg or "RESOURCE_EXHAUSTED" in msg
        slow = isinstance(error, TimeoutError)     # usually the SDK quietly retrying a quota error
        wait = max(30, int(m.group(1))) if m else (3600 if slow else 600 if quota else 60)
        self._wait[model] = time.time() + wait
        if wait >= 600:
            try:
                self._rest_file.write_text(json.dumps({k: t for k, t in self._wait.items() if t > time.time()}),
                                           encoding="utf-8")
            except Exception:
                pass
        why = "quota used up" if quota else f"{type(error).__name__}: {msg[:60]}"
        back = f"{wait / 3600:.1f} h" if wait >= 3600 else f"{max(1, wait // 60)} min"
        print(f"[Voice] {model} unavailable ({why}); not using it for {back}.", flush=True)

    def synth(self, text: str, out_path: str, voice: str | None = None, mode: str | None = None,
              model: str | None = None) -> str | None:
        """Text → wav at out_path, or None when no model can take it right now (the caller falls back).
        mode='sing' uses the models that can hold a melody, in order."""
        if not self.available():
            return None
        if mode == "sing":
            attempts = [(m, config.GEMINI_SING_STYLE) for m in config.GEMINI_SING_MODELS]
        else:
            attempts = [(model or config.GEMINI_TTS_MODEL, config.GEMINI_TTS_STYLE)]
        for name, style in attempts:
            if time.time() < self._wait.get(name, 0.0):
                continue
            try:
                # Hard limit: the SDK can sit on a refused request for minutes, and she must not go silent.
                limit = 25 if mode == "sing" else 12
                data = self._within(limit, self._request, name, text, voice or config.GEMINI_TTS_VOICE, style)
                if len(data) < 4800:               # under 0.1 s: nothing usable came back
                    raise RuntimeError("no audio received")
                with open(out_path, "wb") as f:
                    f.write(data)
                return out_path
            except Exception as e:
                self._backoff(name, e)
        return None

    @staticmethod
    def _within(seconds: float, fn, *args):
        """Run fn(*args) but give up after `seconds` (the abandoned call ends on its own in the background)."""
        box = {}

        def run():
            try:
                box["result"] = fn(*args)
            except Exception as e:
                box["error"] = e
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(seconds)
        if worker.is_alive():
            raise TimeoutError(f"no answer in {seconds:.0f} s")
        if "error" in box:
            raise box["error"]
        return box["result"]

    @staticmethod
    def _wav(pcm: bytes) -> bytes:
        """Raw 24 kHz mono 16-bit samples → a complete wav file."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(pcm)
        return buf.getvalue()

    def _request(self, model: str, text: str, voice: str, style: str = "") -> bytes:
        """One synthesis, returned as wav file bytes.
        No style: streamed, the fast path (first audio in under a second).
        With a style: the style field of the newer models. Older ones refuse that field and take the style as
        a sentence in front of the text instead; the newer 'lite' model would read such a sentence ALOUD,
        so the prefix is only ever used for a model that refused the field."""
        if style and model not in self._prefix_style:
            try:
                return self._request_styled(model, text, voice, style)
            except Exception as e:
                if "metadata is not supported" not in str(e).lower():
                    raise
                self._prefix_style.add(model)
        from google.genai import types
        cfg = types.GenerateContentConfig(response_modalities=["AUDIO"], speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))))
        pcm = b""
        prompt = f"{style}: {text}" if style else text
        for chunk in self._get_client().models.generate_content_stream(model=model, contents=prompt, config=cfg):
            for cand in chunk.candidates or []:
                parts = cand.content.parts if cand.content and cand.content.parts else []
                for part in parts:
                    if part.inline_data and part.inline_data.data:
                        pcm += part.inline_data.data
        return self._wav(pcm)

    def _request_styled(self, model: str, text: str, voice: str, style: str) -> bytes:
        content = {"type": "text", "text": text, "annotations": [{"type": "speech_metadata", "style": style}]}
        reply = self._get_client().interactions.create(
            model=model, input=[{"type": "user_input", "content": [content]}], response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": voice}]}, timeout=40)
        audio = reply.output_audio
        return base64.b64decode(audio.data) if audio and audio.data else b""


GEMINI = GeminiVoice()


class Voice:
    def __init__(self):
        self.tts_q: queue.Queue = queue.Queue()
        self.rvc_q: queue.Queue = queue.Queue()
        self.play_q: queue.Queue = queue.Queue()
        self.playing = False
        self.current_text = ""
        self.last_spoken_end = 0.0            # time.time() when audio last stopped
        self.recent_texts: deque = deque(maxlen=8)   # what she said recently (echo guard)
        self.interrupt_flag = False
        self.generation = 0                    # bumped on interrupt; stale items are dropped
        self.rvc = None
        self.ready = threading.Event()
        self._ids = itertools.count()
        self._pending = 0
        self._lock = threading.Lock()
        self._rvc_lock = threading.Lock()      # one conversion at a time on the RVC process
        self._online_retry_at = 0.0            # the online voice failed: do not try it again before this time
        self._kokoro = None                    # offline voice, loaded the first time it is needed
        self._kokoro_lock = threading.Lock()
        self._cache: dict = {}                 # (lang group, text) → ready-to-play wav
        self._keep: dict = {}                  # (lang group, text) → where to save it the first time it is spoken
        self._rvc_ok = False                   # the last conversion really went through her voice model
        self.hold_background = None            # callable → True while a conversation is going on (set by main)
        for target in (self._tts_worker, self._rvc_worker, self._play_worker):
            threading.Thread(target=target, daemon=True).start()

    # ── Public ────────────────────────────────────────────────────────────────
    next_gesture: str | None = None      # set by main: played with the next sentence instead of the automatic one

    def speak(self, text: str, lang: str = "en", mode: str | None = None):
        """mode='sing' sings the text; left to None, verse (a song, a poem, a ♪ mark) is recognised by itself."""
        if not (text and text.strip()):
            return
        if mode is None and config.SING and is_verse(text):
            mode = "sing"
        text = _VERSE_MARK.sub("", text).strip()
        if not text:
            return
        with self._lock:
            self._pending += 1
        self.recent_texts.append(text)
        self.tts_q.put((self.generation, text, lang, mode))

    # ── Instant lines: rendered once (TTS + RVC), kept on disk, played with no delay ──────────
    @staticmethod
    def _group(lang: str) -> str:
        return "ar" if lang in ("ar", "ary", "ary_latn") else lang

    @staticmethod
    def _cache_file(lang: str, text: str, gemini: bool | None = None):
        """Where the kept recording of this line lives. The name depends on the voice settings, so a new
        voice (or pitch, or rate) records its own set and never plays the old one."""
        if gemini is None:
            gemini = config.TTS_ENGINE == "gemini" and GEMINI.available()
        if gemini:
            sig = "|".join((config.GEMINI_TTS_MODEL, config.GEMINI_TTS_VOICE, config.GEMINI_TTS_STYLE, text, "trimmed"))
        else:
            sig = "|".join(map(str, (config.TTS_VOICES.get(lang), config.TTS_RATE, config.RVC_ENABLED, config.RVC_MODEL,
                                     config.RVC_PITCH, config.RVC_INDEX_RATE, config.RVC_PROTECT, text, "trimmed")))
        folder = config.DATA / "voice_cache"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / (hashlib.md5(sig.encode("utf-8")).hexdigest() + ".wav")

    def _wait_for_quiet(self):
        """Background rendering steps aside while she talks or a conversation is going on."""
        while self.is_speaking or (self.hold_background and self.hold_background()):
            time.sleep(0.25)

    def prepare_cached(self, lines: dict, polite: bool = False):
        """lines = {"en": [...], "fr": [...], "ar": [...]}. Runs in the background once the voice is ready.
        polite=True (touch lines: many, none urgent): one line at a time, and only while nobody is talking."""
        def work():
            self.ready.wait()
            _KEPT.on = True
            made = 0
            gemini = config.TTS_ENGINE == "gemini" and GEMINI.available()
            for lang, texts in lines.items():
                for text in texts:
                    wav = self._cache_file(lang, text, gemini)
                    try:
                        if polite and not gemini and not wav.exists():
                            self._wait_for_quiet()
                        if gemini and not wav.exists():
                            # Not rendered in bulk: that would spend ~30 requests of a small daily quota at
                            # startup. The line is kept the first time she really says it (see _tts_worker).
                            self._keep[(lang, text)] = str(wav)
                            continue
                        if not wav.exists():
                            mp3 = self._tts(text, lang)
                            if mp3.endswith(OFFLINE_TAG):
                                continue              # made offline: do not keep it as her permanent line
                            if config.RVC_ENABLED:
                                if not self._rvc_convert(mp3, str(wav)):
                                    continue              # do not keep a line in the wrong voice
                            else:
                                data, sr = sf.read(mp3)
                                sf.write(str(wav), data, sr)
                            self._trim_silence(str(wav))
                            made += 1
                        self._cache[(lang, text)] = str(wav)
                    except Exception as e:
                        print(f"[Voice] could not prepare \"{text}\": {e}", flush=True)
            print(f"[Voice] {len(self._cache)} instant lines ready ({made} newly rendered).", flush=True)
        threading.Thread(target=work, daemon=True).start()

    def has_cached(self, text: str, lang: str = "en") -> bool:
        return (self._group(lang), text) in self._cache

    @staticmethod
    def _trim_silence(path: str) -> str:
        """The TTS pads short lines with over a second of silence, which would hold up the next sentence."""
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        mono = np.abs(data if data.ndim == 1 else data.mean(axis=1))
        loud = np.where(mono > max(0.02, 0.04 * float(mono.max(initial=0.0))))[0]
        if len(loud):
            start = max(0, int(loud[0]) - int(0.03 * sr))
            end = min(len(mono), int(loud[-1]) + int(0.12 * sr))
            out_path = path[:-4] + "_trim.wav" if path.lower().endswith(".mp3") else path
            sf.write(out_path, data[start:end], sr)
            return out_path
        return path

    def say_cached(self, text: str, lang: str = "en"):
        """Say a prepared line immediately; falls back to normal synthesis if it is not ready yet."""
        key = (self._group(lang), text)
        wav = self._cache.get(key)
        if not wav:
            # not recorded yet (first run, a new voice, a language added later): say it the normal way,
            # and keep that recording so the next time is instant
            if key not in self._keep:
                try:
                    self._keep[key] = str(self._cache_file(key[0], text))
                except Exception:
                    pass
            return self.speak(text, lang)
        with self._lock:
            self._pending += 1
        self.recent_texts.append(text)
        self.play_q.put((self.generation, wav, text))

    @property
    def is_speaking(self) -> bool:
        return self.playing or self._pending > 0

    def interrupt(self):
        self.generation += 1
        self.interrupt_flag = True
        for q in (self.tts_q, self.rvc_q, self.play_q):
            while True:
                try:
                    q.get_nowait()
                    self._done_one()
                except queue.Empty:
                    break

    def wait_until_done(self):
        while self.is_speaking:
            time.sleep(0.05)

    def _done_one(self):
        with self._lock:
            self._pending = max(0, self._pending - 1)

    # ── Stage 1: Edge-TTS ─────────────────────────────────────────────────────
    def _tts(self, text: str, lang: str, mode: str | None = None) -> str:
        """Text → audio file. Order: Gemini voice (when it is the engine, or to sing) → Edge voice →
        offline Kokoro voice. Each one that fails is left alone for a while before it is tried again."""
        n = next(self._ids)
        if mode != "warmup" and (config.TTS_ENGINE == "gemini" or mode == "sing"):
            path = GEMINI.synth(text, str(config.TEMP / f"tts_{n}{GEMINI_TAG}"), mode=mode)
            if path is None and mode == "sing" and config.TTS_ENGINE == "gemini":
                path = GEMINI.synth(text, str(config.TEMP / f"tts_{n}{GEMINI_TAG}"))     # cannot sing now: read it
            if path:
                return path
        if time.time() >= self._online_retry_at:
            try:
                return self._tts_online(text, lang, str(config.TEMP / f"tts_{n}.mp3"))
            except Exception as e:
                self._online_retry_at = time.time() + 60
                print(f"[Voice] online voice unreachable ({type(e).__name__}: {str(e)[:70]}); "
                      "switching to the offline voice for a minute.", flush=True)
        return self._tts_offline(text, lang, str(config.TEMP / f"tts_{n}{OFFLINE_TAG}"))

    @staticmethod
    def _tts_online(text: str, lang: str, path: str) -> str:
        import edge_tts
        voice = config.TTS_VOICES.get(lang, config.TTS_VOICES["en"])

        rate, pitch = _edge_prosody()

        async def _gen():
            await asyncio.wait_for(edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(path), timeout=12)
        asyncio.run(_gen())
        if not os.path.exists(path) or os.path.getsize(path) < 200:
            raise RuntimeError("no audio received")
        return path

    def _tts_offline(self, text: str, lang: str, path: str) -> str:
        group = self._group(lang)
        if group not in config.TTS_OFFLINE_VOICES:
            raise RuntimeError(f"no offline voice for '{group}' and the online voice is unreachable")
        with self._kokoro_lock:
            if self._kokoro is None:
                from kokoro_onnx import Kokoro
                folder = config.MODELS / "kokoro"
                self._kokoro = Kokoro(str(folder / "kokoro-v1.0.int8.onnx"), str(folder / "voices-v1.0.bin"))
            voice, code = config.TTS_OFFLINE_VOICES[group]
            samples, sr = self._kokoro.create(text, voice=voice, speed=1.0, lang=code)
        sf.write(path, samples, sr)
        return path

    def _tts_worker(self):
        while True:
            gen, text, lang, mode = self.tts_q.get()
            try:
                if gen != self.generation:
                    self._done_one()
                    continue
                t0 = time.time()
                path = self._tts(text, lang, mode)
                keep = self._keep.get((self._group(lang), text))
                if keep and path.endswith(GEMINI_TAG) and mode is None:
                    try:                               # an instant line said for the first time: keep it
                        shutil.copyfile(path, keep)
                        self._trim_silence(keep)
                        self._cache[(self._group(lang), text)] = keep
                        del self._keep[(self._group(lang), text)]
                    except Exception:
                        pass
                try:
                    path = self._trim_silence(path)
                except Exception:
                    pass
                self.rvc_q.put((gen, path, text, time.time() - t0))
            except Exception as e:
                print(f"[Voice] TTS error: {e}", flush=True)
                self._done_one()

    # ── Stage 2: RVC ──────────────────────────────────────────────────────────
    def _start_rvc(self):
        if not config.RVC_ENABLED:
            return
        rvc_python = config.RVC_DIR / "runtime" / "python.exe"
        server = config.RVC_DIR / "tools" / "infer_cli_server.py"
        args = [str(rvc_python), str(server),
                "--model", config.RVC_MODEL, "--index", str(config.RVC_INDEX),
                "--device", config.RVC_DEVICE, "--pitch", str(config.RVC_PITCH),
                "--index-rate", str(config.RVC_INDEX_RATE), "--protect", str(config.RVC_PROTECT)]
        if config.RVC_HALF:
            args.append("--half")
        # tied to this process (core/procs.py): it holds video memory, so it must never be left behind
        self.rvc = procs.launch(args, cwd=str(config.RVC_DIR), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, bufsize=1, encoding="utf-8")
        while True:
            line = self.rvc.stdout.readline()
            if not line:
                raise RuntimeError("RVC server died during startup")
            if "READY" in line:
                break
            if "ERROR" in line:
                raise RuntimeError(line.strip())

    def _rvc_convert(self, src: str, dst: str, **extra) -> bool:
        with self._rvc_lock:
            return self._rvc_convert_locked(src, dst, **extra)

    def _rvc_convert_locked(self, src: str, dst: str, **extra) -> bool:
        if not self.rvc:
            return False
        payload = {"input_path": src, "opt_path": dst}
        for k, v in extra.items():
            if v is not None:
                payload[k] = v
        self.rvc.stdin.write(json.dumps(payload) + "\n")
        self.rvc.stdin.flush()
        while True:
            line = self.rvc.stdout.readline()
            if not line:
                print("[Voice] RVC process died.", flush=True)
                self.rvc = None
                return False
            if "DONE" in line:
                return True
            if "ERROR" in line:
                print(f"[Voice] {line.strip()}", flush=True)
                return False

    def _to_wav(self, mp3: str) -> str | None:
        if mp3.endswith(GEMINI_TAG) and config.TTS_ENGINE == "gemini":
            return mp3                                   # the Gemini voice IS her voice: nothing to convert
        # engine = edge: a Gemini line (only ever a sung one) goes through her RVC voice like everything else
        out = mp3[:-4] + ".wav" if mp3.endswith(".mp3") else mp3[:-4] + "_rvc.wav"   # never onto its own source
        self._rvc_ok = False
        if self._rvc_convert(mp3, out):
            self._rvc_ok = True
            return out
        try:  # fallback: plain TTS voice
            data, sr = sf.read(mp3)
            sf.write(out, data, sr)
            return out
        except Exception as e:
            print(f"[Voice] Cannot decode TTS audio: {e}", flush=True)
            return None

    def _rvc_worker(self):
        try:
            t0 = time.time()
            self._start_rvc()
            self._to_wav(self._tts("Sophia is ready.", "en", "warmup"))   # warm the GPU kernels (never a Gemini request)
            print(f"[Voice] Ready in {time.time() - t0:.1f}s ({config.RVC_MODEL}, pitch {config.RVC_PITCH:+d}, "
                  f"index {config.RVC_INDEX_RATE}).", flush=True)
        except Exception as e:
            print(f"[Voice] RVC unavailable, using plain TTS: {e}", flush=True)
            self.rvc = None
        self.ready.set()

        while True:
            gen, mp3, text, tts_time = self.rvc_q.get()
            try:
                if gen != self.generation:
                    self._done_one()
                    continue
                t0 = time.time()
                wav = self._to_wav(mp3)
                print(f"[Voice] TTS {tts_time:.2f}s | RVC {time.time() - t0:.2f}s | \"{text[:40]}\"", flush=True)
                self._keep_spoken(mp3, wav, text)
                if wav and gen == self.generation:
                    self.play_q.put((gen, wav, text))
                else:
                    self._done_one()
            except Exception as e:
                print(f"[Voice] RVC error: {e}", flush=True)
                self._done_one()

    def _keep_spoken(self, source: str, wav: str | None, text: str):
        """An instant line that had no recording yet was just made the normal way: keep it (Edge + her voice
        model only: never a line that came out in the offline voice or missed the voice model)."""
        keys = [k for k in self._keep if k[1] == text]
        if not keys or not wav or source.endswith((OFFLINE_TAG, GEMINI_TAG)):
            return
        if config.RVC_ENABLED and not self._rvc_ok:
            return
        for key in keys:
            try:
                shutil.copyfile(wav, self._keep[key])
                self._trim_silence(self._keep[key])
                self._cache[key] = self._keep.pop(key)
            except Exception:
                pass

    # ── Stage 3: playback with lip-sync ───────────────────────────────────────
    def _play_worker(self):
        while True:
            gen, path, text = self.play_q.get()
            try:
                if gen == self.generation:
                    self._play(path, text)
            except Exception as e:
                print(f"[Voice] Playback error: {e}", flush=True)
            finally:
                self._done_one()

    def _play(self, path: str, text: str):
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        # short fade in/out kills clicks at chunk boundaries
        fade = min(int(sr * 0.01), len(audio) // 2)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            audio[:fade] *= ramp
            audio[-fade:] *= ramp[::-1]

        emotion, anim = self._emotion_for(text)
        gesture, self.next_gesture = self.next_gesture or self._gesture_for(text), None
        avatar.send({"type": "speak", "text": text, "duration": len(audio) / sr, "emotion": emotion, "anim": anim,
                     "gesture": gesture})

        self.playing = True
        self.current_text = text
        self.interrupt_flag = False
        block = max(1, int(sr * LIP_BLOCK_SEC))
        # What is written to the sound card is heard `delay` seconds later (0.2 s on this PC), so each mouth
        # message waits in `due` until its block is the one sounding. Before, the mouth ran that far ahead.
        due: deque = deque()                      # (time its block becomes audible, message)

        def send_due(now: float):
            while due and due[0][0] <= now:
                avatar.send(due.popleft()[1])

        try:
            with self._open_output(sr, block) as stream:
                delay = max(0.0, float(getattr(stream, "latency", 0.0) or 0.0))
                PLAYBACK.start(audio, sr)         # the ears use this to ignore her own voice
                cut = False
                for i in range(0, len(audio), block):
                    if self.interrupt_flag:
                        cut = True
                        break
                    seg = audio[i:i + block]
                    due.append((time.time() + delay, lip_message(seg, sr)))
                    stream.write(seg)             # returns once the card has taken it: about one block later
                    send_due(time.time())
                # the last blocks are still on their way to the speakers: her mouth follows them out
                while due and not cut:
                    if self.interrupt_flag:
                        cut = True
                        break
                    wait = due[0][0] - time.time()
                    if wait > 0:
                        time.sleep(min(wait, 0.02))
                    send_due(time.time())
                if cut:
                    avatar.send({"type": "stop_anim"})
                    PLAYBACK.stop()
                    due.clear()
                    try:
                        stream.abort()            # silence now: do not play out what is already buffered
                    except Exception:
                        pass
                # leaving the block stops the stream, which waits until everything written has been heard
        finally:
            avatar.send({"type": "lipsync", "amplitude": 0.0, "level": 0.0, "bands": [0.0, 0.0, 0.0]})
            avatar.send({"type": "speak_done"})   # this sentence is no longer audible (finished or cut short)
            self.playing = False
            self.current_text = ""
            self.last_spoken_end = time.time()

    @staticmethod
    def _open_output(sr: int, block: int):
        return sd.OutputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block)

    @staticmethod
    def _gesture_for(text: str) -> str | None:
        """A code-driven gesture that fits the sentence (the avatar animates it), or None."""
        t = " " + text.lower().strip() + " "
        start = t[:28]
        if any(w in t for w in ("you're welcome", "you are welcome", "my pleasure", "anytime", "always here for you", "de rien",
                                "avec plaisir", "je t'en prie", "بلا جميل", "العفو", "thank you", "merci")):
            return "heart"
        if any(w in t for w in ("oops", "my bad", "my mistake", "oh no", "facepalm", "oups",
                                "that failed", "didn't work", "did not work", "n'a pas marché")):
            return "facepalm"
        if any(w in start for w in (" hello", " hi ", " hi,", " hey", " bonjour", " salut", " salam", "سلام", "مرحبا",
                                    " good morning", " welcome back", " bye", " goodbye", " see you soon", " see you later",
                                    " see you tomorrow", " à bientôt", "بسلامة")):
            return "wave"
        if any(w in t for w in ("your screen", "your code", "on screen", "on the screen", "this window", "that window",
                                " opening ", " opened ", " i opened", " launching ", "ton écran", "ton code", "à l'écran",
                                "j'ouvre", "j'ai ouvert", "cette fenêtre", "الشاشة", "حليت")):
            return "point"
        if any(w in t for w in ("i don't know", "i do not know", "not sure", "no idea", "je ne sais pas", "aucune idée",
                                "ما عرفتش", "معرفتش", "who knows", " maybe ", " peut-être ")):
            return "shrug"
        if any(start.startswith(w) for w in (" no ", " no,", " no.", " non ", " non,", " nope", " لا ", " sorry", " désolé",
                                             " i can't", " i cannot", " je ne peux pas")):
            return "shake"
        if any(start.startswith(w) for w in (" yes", " yeah", " sure", " of course", " okay", " ok ", " ok,", " oui", " bien sûr",
                                             " d'accord", " exactly", " right", " done", " واخا", " نعم", " اه ")):
            return "nod"
        if text.rstrip().endswith(("?", "؟")):
            return "lean_in"
        return None

    @staticmethod
    def _emotion_for(text: str):
        t = text.lower()
        if any(w in t for w in ("sorry", "désolé", "desole", "sad", "سمح", "smh")):
            # a sad face on a plain standing loop: the clip used before (tiredofwaitingidle2) holds a stiff
            # T-pose for four seconds, and the other "tired" clip reads as impatience
            return "sad", "vrma:standing_loop.vrma:0"
        if any(w in t for w in ("victory", "we did it", "congratulations", "félicitations", "bravo", "مبروك", "mabrouk")):
            return "happy", "vrma:victorypose.vrma:0"        # a real celebration, not every exclamation mark
        if "!" in text:
            return "happy", random.choice(["vrma:standing_loop.vrma:0", "vrma:waiting.vrma:0"])
        if any(w in t for w in ("love", "like", "nice", "adore", "j'aime", "كنبغي", "زوين")):
            return "happy", "vrma:liked-JMZZ3B47.vrma:0"
        if "?" in text or "؟" in text:
            return "relaxed", "vrma:waiting.vrma:0"
        if any(w in t for w in ("hello", "hi ", "bonjour", "salut", "salam", "سلام", "مرحبا")):
            return "happy", "vrma:appearing.vrma:0"
        return "relaxed", random.choice(["vrma:standing_loop.vrma:0", "vrma:waiting.vrma:0"])
