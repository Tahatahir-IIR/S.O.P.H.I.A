"""
Central configuration for S.O.P.H.I.A.

Defaults live here; anything the user puts in settings.ini overrides them.
"""
import configparser
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
TEMP = ROOT / "TEMP"
DATA = ROOT / "data"
for _d in (OUTPUTS, MODELS, TEMP, DATA):
    _d.mkdir(parents=True, exist_ok=True)

DB_PATH = OUTPUTS / "sophia.db"
APPS_INDEX = OUTPUTS / "apps.json"
SETTINGS_FILE = ROOT / "settings.ini"

PROJECT_ROOT = ROOT.parent                     # c:\projet sofia
AVATAR_DIR = PROJECT_ROOT / "A.L.I.C.E" / "sophia-desktop-buddy"
RVC_DIR = PROJECT_ROOT / "RVC1006Nvidia"

# ── User ───────────────────────────────────────────────────────────────────────
USER_NAME = "User"
CITY = "YourCity"
CITY_LAT, CITY_LON = 0.0, 0.0

# ── Brain (Gemini API primary + Ollama offline fallback) ──────────────────────
BRAIN_PROVIDER = "gemini"   # "gemini" (cloud, fast + multilingual) or "ollama" (local)
BRAIN_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "qwen3:1.7b"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
OLLAMA_URL = "http://127.0.0.1:11434"   # not "localhost": its IPv6 fallback on Windows costs 2 s per request
BRAIN_CTX = 2048            # tokens. 2048 keeps the local fallback model at ~1.6 GB VRAM.
BRAIN_MAX_TOKENS = 90       # spoken replies are short
MAX_SENTENCES = 2           # hard cap applied after generation
BRAIN_TEMPERATURE = 0.7
BRAIN_KEEP_ALIVE = -1       # stay resident so replies are instant
HISTORY_TURNS = 6           # previous exchanges (this session) included in the prompt
MAX_FACTS_IN_PROMPT = 25
THINK_BUDGET = 700          # extra tokens System 2 may spend thinking
# What he says is only learned (facts, relations, episodes) when it was heard at least this reliably (0..1).
# Typed text counts as 1.0. Raise it if misheard speech still ends up in her memory.
MEMORY_MIN_CONFIDENCE = 0.6
# Offline voices (Kokoro, in models/kokoro) used when the online voice cannot be reached: lang → (voice, lang code)
TTS_OFFLINE_VOICES = {"en": ("af_heart", "en-us"), "fr": ("ff_siwis", "fr-fr")}
EPISODE_EVERY_MIN = 30      # summarise the conversation into an episode this often

# ── Ears (faster-whisper) ─────────────────────────────────────────────────────
STT_DEVICE = "cuda"           # "cuda" ≈ 0.3 s per phrase, "cpu" ≈ 3 s
STT_COMPUTE = {"cuda": "int8_float16", "cpu": "int8"}
STT_THREADS = 6
STT_GENERAL_MODEL = "small"                       # EN / FR / language ID
STT_DARIJA_MODEL = MODELS / "whisper-darija-ct2"  # used when Arabic is detected (always CPU)
STT_LANGS = ("en", "fr", "ar")                    # the only languages we accept
SAMPLE_RATE = 16000
MIC_DEVICE = None             # None = Windows default input
VAD_START_RMS = 0.015         # speech starts above this (auto-calibrated at boot)
VAD_SILENCE_SEC = 0.8         # silence that ends an utterance
MAX_UTTERANCE_SEC = 15
MIN_UTTERANCE_SEC = 0.4

WAKE_WORDS = ("sophia", "sofia", "sophie", "sofie", "sofiya", "sophiya", "sofya", "soufia", "sufia",
              "صوفيا", "سوفيا", "صوفية", "سوفية", "صوفي")
REQUIRE_WAKE_WORD = True       # she stays quiet in the background until she hears her name
FOLLOW_UP_SEC = 12.0           # after she answers, follow-ups need no wake word for this long
STOP_WORDS = ("stop", "wait", "hold on", "arrête", "arrete", "attends", "safi", "صافي", "سكتي", "توقف", "بركا", "baraka")
# While she talks: True = anything he says (two words or more, not her own echo) cuts her off and is answered;
# False = only the stop words above interrupt her.
BARGE_IN = True
BACKCHANNEL = True          # she nods now and then while he talks for a long time

# ── Mouth (Edge-TTS → RVC) ────────────────────────────────────────────────────
TTS_VOICES = {
    "en": "en-US-AriaNeural",
    "fr": "fr-FR-DeniseNeural",
    "ar": "ar-MA-MounaNeural",
    "ary": "ar-MA-MounaNeural",
    "ary_latn": "ar-MA-MounaNeural",
}
TTS_RATE = "+0%"
# Which voice speaks:
#   "edge"   = Edge-TTS voice (+ RVC conversion if enabled)
#   "gemini" = Google's natural voices (uses the Gemini key, no RVC). Falls back to "edge" by itself
#              whenever Google is unreachable or the quota of the key is used up.
TTS_ENGINE = "edge"
GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"      # everyday speech: fast and cheap
GEMINI_TTS_VOICE = "Sulafat"                        # see settings.ini for the other voices
GEMINI_TTS_STYLE = ""       # e.g. "warm and gentle". Empty = the voice as it is, and the fastest (a style adds ~3 s)
# Singing: verse (a song, a poem, anything marked with ♪) is sung instead of read. Only the full speech
# models can hold a melody, so these are tried in order; the free tier allows very few requests a day.
SING = True
GEMINI_SING_MODELS = ("gemini-3.8-flash-tts", "gemini-3.1-flash-tts-preview")
GEMINI_SING_STYLE = "Sing this as a soft, slow song with a clear melody, holding the long notes"   # how she sings
SING_MAX_LINES = 8          # longest verse she writes when asked to sing or recite
# The language she ANSWERS in, whatever language he speaks: "en", "fr", "ar", or "" to answer in his language.
REPLY_LANG = "en"
RVC_ENABLED = True
RVC_MODEL = "egirl.pth"
RVC_INDEX = RVC_DIR / "logs" / "egirl.index"
RVC_PITCH = 0
RVC_INDEX_RATE = 0.6        # 0 = skip the faiss index search (0.25 s/sentence); 0.45 = closer timbre (0.6 s)
RVC_PROTECT = 0.33          # 0.33 = smoother/breathier consonants, 0.5 = safer against distortion
RVC_DEVICE = "cuda:0"
RVC_HALF = True

# ── Avatar bridge ─────────────────────────────────────────────────────────────
WS_HOST, WS_PORT = "localhost", 8080
LAUNCH_AVATAR = True
CHOREOGRAPHY = True         # she acts PC actions out on screen (pokes the X, tugs a window in...) before they happen

# ── Eyes / world / behaviour / skills ─────────────────────────────────────────
EYES_ENABLED = True
EYES_INTERVAL = 2.0          # seconds between looks
EYES_CAMERA = 0
MOOD_VOICE = True           # her mood shifts her speaking speed and pitch a little
VISION = True               # 'look at this': only on his request
# "ocr" = she reads the text on his screen with Windows' own recogniser (local, no quota, ~0.2 s, text only)
# "gemini" = a screenshot goes to Gemini (can describe pictures too; uses the key's daily quota)
VISION_ENGINE = "ocr"
VISION_MODEL = "gemini-3.5-flash-lite"
GAMES = True                # 20 questions, trivia, word chain, guess the song, rock paper scissors (webcam)
WORLD_TICK = 2.0             # seconds between world-model updates
PROACTIVE_ENABLED = True     # may she speak first?
INITIATIVE = None            # 0..1; None = use state/ego.json agency.initiative
ALLOWED_COMMANDS = ["dir", "ipconfig", "ping", "whoami", "date", "time", "echo", "systeminfo", "tasklist"]


# ── settings.ini overrides ────────────────────────────────────────────────────
def _apply_settings():
    global USER_NAME, CITY, CITY_LAT, CITY_LON
    global BRAIN_PROVIDER, BRAIN_MODEL, FALLBACK_MODEL, GEMINI_API_KEY, HISTORY_TURNS, MAX_SENTENCES, BRAIN_TEMPERATURE
    global REPLY_LANG
    global TTS_ENGINE, GEMINI_TTS_MODEL, GEMINI_TTS_VOICE, GEMINI_TTS_STYLE, SING
    global TTS_RATE, RVC_MODEL, RVC_INDEX, RVC_PITCH, RVC_INDEX_RATE, RVC_PROTECT, RVC_ENABLED, RVC_DEVICE, RVC_HALF
    global STT_DEVICE, STT_GENERAL_MODEL, STT_THREADS, STT_LANGS, REQUIRE_WAKE_WORD, VAD_SILENCE_SEC, MIC_DEVICE, LAUNCH_AVATAR
    global FOLLOW_UP_SEC, WAKE_WORDS
    global EYES_ENABLED, EYES_INTERVAL, EYES_CAMERA, PROACTIVE_ENABLED, INITIATIVE, ALLOWED_COMMANDS
    global BARGE_IN, BACKCHANNEL, MOOD_VOICE, VISION, VISION_MODEL, GAMES, VISION_ENGINE, CHOREOGRAPHY

    if not SETTINGS_FILE.exists():
        return
    ini = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), interpolation=None)
    ini.read(SETTINGS_FILE, encoding="utf-8")

    def get(sec, key, cast=str, default=None):
        if ini.has_option(sec, key):
            raw = ini.get(sec, key).strip()
            if raw == "":
                return default
            if cast is bool:
                return raw.lower() in ("1", "true", "yes", "on")
            return cast(raw)
        return default

    USER_NAME = get("user", "name", default=USER_NAME)
    CITY = get("user", "city", default=CITY)
    CITY_LAT = get("user", "latitude", float, CITY_LAT)
    CITY_LON = get("user", "longitude", float, CITY_LON)

    BRAIN_PROVIDER = get("brain", "provider", default=BRAIN_PROVIDER).lower()
    BRAIN_MODEL = get("brain", "model", default=BRAIN_MODEL)
    FALLBACK_MODEL = get("brain", "fallback_model", default=FALLBACK_MODEL)
    api_key = get("brain", "gemini_api_key", default="")
    if api_key:
        GEMINI_API_KEY = api_key
        os.environ.setdefault("GEMINI_API_KEY", api_key)
    HISTORY_TURNS = get("brain", "history_turns", int, HISTORY_TURNS)
    MAX_SENTENCES = get("brain", "max_sentences", int, MAX_SENTENCES)
    BRAIN_TEMPERATURE = get("brain", "temperature", float, BRAIN_TEMPERATURE)

    for code, key in (("en", "voice_en"), ("fr", "voice_fr"), ("ar", "voice_ar")):
        v = get("voice", key)
        if v:
            TTS_VOICES[code] = v
    TTS_VOICES["ary"] = TTS_VOICES["ary_latn"] = TTS_VOICES["ar"]
    TTS_RATE = get("voice", "rate", default=TTS_RATE)
    TTS_ENGINE = get("voice", "engine", default=TTS_ENGINE).strip().lower()
    GEMINI_TTS_MODEL = get("voice", "gemini_model", default=GEMINI_TTS_MODEL)
    GEMINI_TTS_VOICE = get("voice", "gemini_voice", default=GEMINI_TTS_VOICE)
    GEMINI_TTS_STYLE = get("voice", "gemini_style", default=GEMINI_TTS_STYLE)
    SING = get("voice", "sing", bool, SING)
    reply = (get("voice", "reply_language", default=REPLY_LANG) or "").strip().lower()
    REPLY_LANG = reply if reply in ("en", "fr", "ar") else "" if reply in ("", "auto", "same") else REPLY_LANG
    RVC_MODEL = get("voice", "rvc_model", default=RVC_MODEL)
    RVC_INDEX = RVC_DIR / "logs" / (Path(RVC_MODEL).stem + ".index")
    RVC_PITCH = get("voice", "rvc_pitch", int, RVC_PITCH)
    RVC_INDEX_RATE = get("voice", "rvc_index_rate", float, RVC_INDEX_RATE)
    RVC_PROTECT = get("voice", "rvc_protect", float, RVC_PROTECT)
    RVC_ENABLED = get("voice", "rvc_enabled", bool, RVC_ENABLED)
    RVC_DEVICE = get("voice", "rvc_device", default=RVC_DEVICE)
    RVC_HALF = RVC_DEVICE.startswith("cuda")

    STT_DEVICE = get("ears", "device", default=STT_DEVICE)
    langs = get("ears", "languages")
    if langs:
        STT_LANGS = tuple(l.strip() for l in langs.split(",") if l.strip() in ("en", "fr", "ar")) or STT_LANGS
    STT_GENERAL_MODEL = get("ears", "model", default=STT_GENERAL_MODEL)
    STT_THREADS = get("ears", "cpu_threads", int, STT_THREADS)
    REQUIRE_WAKE_WORD = get("ears", "require_wake_word", bool, REQUIRE_WAKE_WORD)
    FOLLOW_UP_SEC = get("ears", "follow_up_sec", float, FOLLOW_UP_SEC)
    extra_wake = get("ears", "wake_words")
    if extra_wake:
        WAKE_WORDS = tuple(dict.fromkeys(list(WAKE_WORDS) + [w.strip().lower() for w in extra_wake.split(",") if w.strip()]))
    VAD_SILENCE_SEC = get("ears", "silence_sec", float, VAD_SILENCE_SEC)
    mic = get("ears", "mic_device")
    MIC_DEVICE = int(mic) if mic and mic.isdigit() else (mic or None)

    LAUNCH_AVATAR = get("avatar", "launch", bool, LAUNCH_AVATAR)
    CHOREOGRAPHY = get("avatar", "choreography", bool, CHOREOGRAPHY)

    EYES_ENABLED = get("eyes", "enabled", bool, EYES_ENABLED)
    EYES_INTERVAL = get("eyes", "interval", float, EYES_INTERVAL)
    EYES_CAMERA = get("eyes", "camera", int, EYES_CAMERA)
    PROACTIVE_ENABLED = get("behaviour", "enabled", bool, PROACTIVE_ENABLED)
    INITIATIVE = get("behaviour", "initiative", float, INITIATIVE)
    BARGE_IN = get("ears", "barge_in", bool, BARGE_IN)
    BACKCHANNEL = get("ears", "backchannel", bool, BACKCHANNEL)
    MOOD_VOICE = get("voice", "mood_voice", bool, MOOD_VOICE)
    VISION = get("behaviour", "vision", bool, VISION)
    VISION_MODEL = get("behaviour", "vision_model", default=VISION_MODEL)
    VISION_ENGINE = get("behaviour", "vision_engine", default=VISION_ENGINE).strip().lower()
    GAMES = get("behaviour", "games", bool, GAMES)
    cmds = get("skills", "allowed_commands")
    if cmds is not None:
        ALLOWED_COMMANDS = [c.strip() for c in cmds.split(",") if c.strip()]


_apply_settings()
