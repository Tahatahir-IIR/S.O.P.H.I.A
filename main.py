"""
S.O.P.H.I.A — entry point.

    py -3.10 main.py            voice mode (microphone → Sophia → speakers + avatar)
    py -3.10 main.py --text     text mode (type in the console; no microphone, still speaks)
    py -3.10 main.py --text --mute   text mode, silent (fastest way to test the brain)
"""
import argparse
import difflib
import random
import re
import sys
import threading
import time

import config
from core import avatar
from core.brain import Brain
from core import commands as _cmd, skills as _skl
from core import games as _games
from core import touch as _touch
from core.handed import HANDS
from core.commands import CommandResult, Commands
from core.ego import Ego
from core.executive import Executive
from core.lang import detect
from core.memory import Memory
from core.metacog import Verifier, needs_system2
from core.recall import Recall
from core.skills import Skills
from core.tools import TOOLS, to_command
from core.world import World
from core import resident

EXIT_WORDS = {"exit", "quit", "goodbye", "au revoir", "bye", "bslama", "بسلامة", "خروج"}
ECHO_GUARD_SEC = 0.8          # ignore short mic input this long after she stops talking
FEELINGS = re.compile(r"(how (do|are) you feel|how are you( doing| today)?|are you (ok|okay|happy|sad|tired)|"
                      r"comment (tu te sens|ça va|ca va|vas-tu)|tu vas bien|ça va\b|kif ?dayra|labas 3lik|wach nti labas|"
                      r"كيف دايرة|كيداير|كيدايرة|واش نتي لاباس|لاباس عليك|كيف حالك)", re.I)
THANKS = re.compile(r"\b(thank you|thanks|thank u|merci|good job|well done|bravo|love you|je t'aime|chokran|choukran)\b|شكرا|برافو|كنبغيك", re.I)
# He asks her to sing or to recite: the reply is written as verse and sung in one piece.
SING_REQUEST = re.compile(r"\b(sing|chante\w*|recite|récite\w*|lullaby|berceuse|poem|poème|poeme)\b"
                          r"|غني|غنّي|قصيدة", re.I)
CORRECTION = re.compile(r"^(no|nope|not that|wrong|stop|non|pas ça|pas ca|la|lla|machi hadi|ماشي هادي|لا)(?=[\s,.!]|$)", re.I)
_FIRST_CHUNK_SPLIT = re.compile(r"^(.{25,70}?[,;:،])\s+(.+)$")


def _split_first_chunk(sentence: str) -> list[str]:
    """Split a long first sentence at a comma so her first words come out sooner."""
    m = _FIRST_CHUNK_SPLIT.match(sentence)
    return [m.group(1), m.group(2)] if m else [sentence]


def _is_echo(text: str, voice) -> bool:
    """True if the transcript is just Sophia hearing herself through the speakers."""
    if not voice:
        return False
    if time.time() - voice.last_spoken_end < ECHO_GUARD_SEC and len(text.split()) <= 3:
        return True
    low = text.lower().strip(" .!?")
    for said in voice.recent_texts:
        s = said.lower()
        if len(low) > 6 and low in s:
            return True
        if difflib.SequenceMatcher(None, low, s).ratio() > 0.6:
            return True
    return False


# What she says when he touches her avatar lives in core/touch.py (with her mood's own variants).
# Here: every line of every mood, per reaction and language.
TOUCH_LINES = _touch.flat()


# What she says the instant a command is recognised, before (or instead of) the brain's sentence.
# Rendered once through TTS + RVC at startup and cached, so they play with no delay.
ACKS = {
    "do":    {"en": ["On it.", "Right away.", "Done.", "There you go."],
              "fr": ["Je m'en occupe.", "Tout de suite.", "C'est fait.", "Voilà."],
              "ar": ["واخا، دابا.", "صافي.", "هاهو."]},
    "check": {"en": ["Let me check.", "One moment."],
              "fr": ["Je regarde.", "Un instant."],
              "ar": ["نشوف.", "تسنى شوية."]},
    "wait":  {"en": ["One second.", "Working on it."],
              "fr": ["Une seconde.", "Je m'en occupe."],
              "ar": ["ثانية.", "واخا، دابا."]},
    # called by name alone ("Sophia?"): she answers and waits for the request
    "wake":  {"en": ["Yes?", "I'm listening.", "Mm?"],
              "fr": ["Oui ?", "Je t'écoute."],
              "ar": ["نعم؟", "قول.", "اه؟"]},
}
# Actions whose result needs no sentence when they work: the acknowledgement is the whole answer.
QUIET_ACTIONS = {"open", "close", "play", "music_toggle", "mute", "screenshot", "wallpaper", "type", "press", "hotkey",
                 "click", "scroll", "switch", "volume", "track", "search", "note", "perch", "handed_open"}
# Handled, but nothing was done to the PC (no verifier, no avatar action).
PASSIVE = {"feelings", "recall", "remember", "forget", "time", "reminders", "screen", "refused", "look", "perch",
           "handed", "handed_open"}
BRAIN_DOWN = {"en": "Sorry, I lost my train of thought. Can you say that again?",
              "fr": "Pardon, j'ai perdu le fil. Tu peux répéter ?",
              "ar": "سمح ليا، تلفت ليا الفكرة. عاود عافاك؟"}
ACTION_TIMEOUT_SEC = 25        # longest she waits for one action before telling him it failed
# The action went through, but the result has a catch he must hear (so no bare "Done.").
NEEDS_WORDS = re.compile(r"(still open|tell him|unsaved|ask what he meant)", re.I)
LOOKUPS = {"time", "weather", "news", "joke", "recall", "reminders", "screen", "read_file", "run", "look", "handed"}
FAILED = re.compile(r"(failed|could not|couldn't|not be reached|offline|unavailable|did not manage|refused)", re.I)


# The regex handlers are instant but literal: "open X" takes everything after the verb as the target.
# Sentences with several steps, or with filler words inside the target, go to the brain instead,
# which picks the right tool(s). Phrases only the regex path can do are never deferred.
_JOINER = re.compile(r"\b(and|then|after that|et|puis|ensuite|w|ou)\b|,| و | ثم ", re.I)
_FILLER = re.compile(r"\b(for me|please|pls|some|something|a bit|a little|moi|svp|stp|s'il te pla[iî]t|quelque chose|un peu|"
                     r"liya|lia|lya|3afak|afak|chi|shi|chwiya|chwia)\b|ليا|عافاك|شي|شوية", re.I)
_GREEDY = (_cmd.OPEN, _cmd.PLAY, _skl.SWITCH, _skl.SEARCH)
_REGEX_ONLY = (_skl.PRESS, _skl.RUN, _skl.READ_FILE, _skl.CLICK, _skl.REMIND_AT, _cmd.CLOSE, _cmd.FORCE_CLOSE)   # no tool for these


def _needs_brain(text: str) -> bool:
    """True when the brain should choose the action rather than the literal regex handlers."""
    t = text.strip().rstrip("?.!؟").strip()
    if any(rx.match(t) for rx in _REGEX_ONLY) or _skl.CLOSE_WINDOW.match(t.lower()):
        return False                                   # keep them literal
    if _JOINER.search(t):
        return True
    for rx in _GREEDY:
        m = rx.match(t)
        if m:
            target = m.group(1)
            return bool(_FILLER.search(target)) or len(target.split()) > 4
    return False


def _wake_regex() -> re.Pattern:
    names = "|".join(sorted((re.escape(w) for w in config.WAKE_WORDS), key=len, reverse=True))
    # optional call-out before her name: "hey Sophia", "ok Sophia", Darija "a Sophia" / "يا صوفيا"
    return re.compile(rf"(?:\b(?:hey|hi|ok|okay|yo|dis|eh|ya|a)\s+|يا\s*|أ\s+)?(?<!\w)(?:{names})(?!\w)", re.I)


class Session:
    """What the conversation loop shares with the background threads (touch reactions, world ticker,
    executive). Everything here is read and written under `lock`; nothing per-turn lives here."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reply_lang = config.REPLY_LANG or "en"   # language of her last reply (touch lines use it)
        self.last_action_time = 0.0                    # when she last did something on the PC
        self.last_ack = None                           # last acknowledgement line, to avoid repeating it
        self.wake_rx = None                            # compiled wake-word pattern
        self.phase = None                              # None | "thinking" | "working:<action>" (status hint)
        self.eyes = None                               # perception.Eyes, for webcam games

    def get(self, name):
        with self.lock:
            return getattr(self, name)

    def set(self, name, value):
        with self.lock:
            setattr(self, name, value)


SESSION = Session()
GAMES = _games.Games()

# ── her state, shown as a small hint next to the avatar ──
STATUS_LABELS = ("closed", "muted", "background", "attentive", "hearing", "thinking", "working", "speaking", "away")


def _status_of(deafened: bool, muted: bool, hearing: bool, speaking: bool, phase: str | None, away: bool,
               attentive: bool) -> tuple[str, str | None]:
    """(state, detail). Most important first: ears closed beats everything, his voice beats hers."""
    if deafened:
        return "closed", None
    if hearing:
        return "hearing", None
    if speaking:
        return "speaking", None
    if phase and phase.startswith("working"):
        return "working", phase.split(":", 1)[1] if ":" in phase else None
    if phase == "thinking":
        return "thinking", None
    if muted:
        return "muted", None
    if away:
        return "away", None
    return ("attentive" if attentive else "background"), None


def _is_barge_in(heard: str, voice) -> bool:
    """While she talks: is this him cutting in (True), or her own voice / noise coming back (False)?"""
    words = heard.strip(" .,!?").split()
    if not config.BARGE_IN or len(words) < 2:
        return False
    if _is_echo(heard, voice):
        return False
    low = heard.lower().strip(" .!?")
    current = (getattr(voice, "current_text", "") or "").lower()
    if low and (low in current or difflib.SequenceMatcher(None, low, current).ratio() > 0.5):
        return False                                   # a piece of the sentence she is saying right now
    return True


def _game_turn(text: str, lang: str, voice) -> tuple[str, bool] | None:
    """If this line starts, plays or ends a game: (note for the brain, game ends after this reply). Else None."""
    if not config.GAMES:
        return None
    if GAMES.active and _games.STOP.search(text):
        GAMES.stop()
        return "He wants to stop the game. Say okay in one short, warm sentence.", True
    first = False
    if not GAMES.active:
        if not GAMES.start(text):
            return None
        first = True
        print(f"[Games] started {GAMES.kind}", flush=True)
    if GAMES.kind == "rock_paper_scissors":
        return _rps_turn(lang, voice, first)
    return GAMES.note(text, first=first)


def _rps_turn(lang: str, voice, first: bool) -> tuple[str, bool]:
    """She counts down out loud, looks through the webcam at the moment of 'shoot', and plays her move."""
    eyes = SESSION.get("eyes")
    if eyes is None:
        GAMES.stop()
        return ("He wants rock paper scissors, but your webcam eyes are off so you cannot see his hand. Say so in one "
                "sentence and offer 20 questions, trivia, word chain or guess the song instead.", True)
    countdown = "Okay, hand up where I can see it. Rock, paper, scissors, shoot!" if first else "Rock, paper, scissors, shoot!"
    if voice:
        voice.speak(countdown, lang, mode="speak")
        voice.wait_until_done()
    else:
        print(f"Sophia: {countdown}", flush=True)
        time.sleep(1.2)
    snap = eyes.look_now(timeout=2.5)
    shapes = [s for s in snap.get("hand_shapes", []) if s]
    his = shapes[0] if shapes else None
    mine, note = GAMES.rps_round(his)
    print(f"[Games] rock paper scissors: he {his}, she {mine}", flush=True)
    avatar.send({"type": "gesture", "name": {"rock": "nod", "paper": "wave", "scissors": "point"}[mine]})
    return note, False


def _strip_wake(text: str) -> str | None:
    """If he addressed her by name, return the request without her name ('' = name only); else None.
    Her name must open or close the sentence, so talking ABOUT her to someone else does not wake her."""
    rx = SESSION.get("wake_rx")
    if rx is None:
        rx = _wake_regex()
        SESSION.set("wake_rx", rx)
    for m in rx.finditer(text):
        before = text[:m.start()].split()
        after = text[m.end():].split()
        if len(before) <= 2 or len(after) <= 1:
            rest = (text[:m.start()] + " " + text[m.end():]).strip(" ,.!?;:-،؟")
            return re.sub(r"\s{2,}", " ", rest)
    return None


def _ack(voice, lang: str, kind: str) -> str:
    """Pick an acknowledgement, say it instantly if there is a voice, and return its text."""
    group = "ar" if lang in ("ar", "ary", "ary_latn") else lang
    pool = ACKS[kind].get(group) or ACKS[kind]["en"]
    with SESSION.lock:
        text = random.choice([p for p in pool if p != SESSION.last_ack] or pool)
        SESSION.last_ack = text
    if voice:
        voice.say_cached(text, lang)
    return text


def _end_thinking(voice, patience: float = 20.0):
    """Her thinking pose ends when her first word SOUNDS, not when the words are merely ready.

    The answer's text is finished about a second before its first sentence has been synthesised, so telling
    the avatar "done thinking" right away left her standing idle and silent in between. The avatar drops
    the pose by itself when a sentence starts ('speak'); this only sends "done" at that moment, or as soon
    as it is clear that nothing will be spoken (muted, synthesis failed, interrupted)."""
    def waiting() -> bool:
        return bool(voice) and bool(getattr(voice, "is_speaking", False)) and not getattr(voice, "playing", False)

    if not waiting():
        avatar.send({"type": "thinking_done"})
        return

    def watch():
        deadline = time.time() + patience
        while waiting() and time.time() < deadline:
            time.sleep(0.05)
        avatar.send({"type": "thinking_done"})
    threading.Thread(target=watch, daemon=True).start()


def respond(text: str, lang: str, brain: Brain, commands: Commands, memory: Memory, voice, speaker=None,
            ego: Ego | None = None, skills: Skills | None = None, world: World | None = None, executive=None,
            verifier: Verifier | None = None, confidence: float = 1.0):
    """Full pipeline for one utterance: ego → skills/commands → brain (System 1 or 2) → voice → memory → verify."""
    if executive:
        executive.busy.acquire()
    SESSION.set("phase", "thinking")
    try:
        return _respond(text, lang, brain, commands, memory, voice, speaker, ego, skills, world, verifier, confidence)
    finally:
        SESSION.set("phase", None)
        if executive:
            executive.busy.release()


def _respond(text, lang, brain, commands, memory, voice, speaker, ego, skills, world, verifier=None, confidence=1.0):
    memory.log_event("heard", {"lang": lang, "len": len(text)})
    heard_lang = lang                                # the language he used
    lang = config.REPLY_LANG or lang                 # the language she answers in (settings: [voice] reply_language)
    SESSION.set("reply_lang", lang)
    if world:
        world.last_interaction = time.time()
    avatar.send({"type": "thinking"})
    if CORRECTION.match(text):
        if verifier:
            verifier.user_corrected()
        if ego and time.time() - SESSION.get("last_action_time") < 20:
            ego.on_correction()
    if ego:
        ego.on_user_speech(text, heard_lang)
    if voice and THANKS.search(text):
        voice.next_gesture = "heart"                 # grateful: hand on her heart as she answers

    t0 = time.time()
    sentences = []
    spoken_ack = None
    acted = [False]                                  # did the brain run tools this turn

    def run_command(line: str):
        """One command phrase through the regex handlers (skills first, then commands)."""
        return (skills.handle(line, lang) if skills else None) or commands.handle(line, lang)

    def after_action(result, line: str):
        """Bookkeeping for something she actually did: verifier, ego, avatar. Returns True if it failed."""
        failed = bool(result.note) and bool(FAILED.search(result.note))
        if result.name not in PASSIVE:
            SESSION.set("last_action_time", time.time())
            if verifier:
                verifier.schedule(result, line)      # checks a few seconds later, updates ego + outcomes
            elif ego:
                ego.on_action(result.name, not failed)
        return failed

    game = _game_turn(text, lang, voice)
    held = HANDS.turn(text) if game is None else None    # "open it / read it / summarise it": the file he dropped on her
    if game is not None:
        result = CommandResult(False)                    # the brain plays; the game note is its instruction
    elif held is not None:
        result = held
    elif ego and FEELINGS.search(text):
        result = CommandResult(True, "feelings", note=ego.describe_feelings())
    elif skills is not None and brain.using_gemini and _needs_brain(text):
        result = CommandResult(False)                    # several steps or loose phrasing: the brain picks the tools
    else:
        # Fast path: the regex handlers. They return at once when nothing matches, so anything still
        # running after a moment is a real action in progress (network, typing): acknowledge it now.
        box = {}

        def fast_path():
            try:
                import comtypes
                comtypes.CoInitialize()               # volume control (COM) needs this on a new thread
            except Exception:
                pass
            box["r"] = run_command(text)

        worker = threading.Thread(target=fast_path, daemon=True)
        worker.start()
        worker.join(0.15)
        if worker.is_alive():
            avatar.send({"type": "action", "name": "busy", "phase": "start"})
            SESSION.set("phase", "working")
            # Slow because she is acting it out on screen (walking to the window, tugging it in): "On it."
            # A real wait (network, a long text to type) keeps "One second."
            spoken_ack = _ack(voice, lang, "do" if avatar.choreographing() else "wait")
            worker.join(ACTION_TIMEOUT_SEC)
        if worker.is_alive():                            # hung subprocess / dead network: give up on it
            result = CommandResult(True, "timeout", note="what he asked for is taking far too long and has not "
                                   "finished, so it probably failed; tell him you could not complete it")
        else:
            result = box.get("r") or CommandResult(False)   # None = the handler crashed

    failed = False
    if result.handled and result.name != "feelings":
        failed = after_action(result, text)
        if not result.direct and result.name not in PASSIVE:
            avatar.send({"type": "action", "name": result.name, "phase": "fail" if failed else "start"})
            if not failed:
                avatar.send({"type": "action", "name": result.name, "phase": "done"})

    if result.handled and result.direct:
        sentences = [result.direct]
        if voice:
            voice.speak(result.direct, lang)
    elif result.handled and result.name in QUIET_ACTIONS and not failed and not NEEDS_WORDS.search(result.note or ""):
        # It is done and there is nothing to add: a short instant line, no trip to the brain.
        spoken_ack = spoken_ack or _ack(voice, lang, "do")
        sentences = [spoken_ack]
        brain.note_exchange(text, spoken_ack, lang)
    else:
        note = result.note if result.handled else None
        if game is not None:
            note = game[0]
        elif note is None:
            note = HANDS.hint()                          # still holding what he dropped on her
        if result.handled and not spoken_ack and not failed and result.name not in ("feelings", "refused"):
            # fills the silence while the brain words the answer
            spoken_ack = _ack(voice, lang, "check" if result.name in LOOKUPS else "do")
        verse = bool(config.SING and not result.handled and game is None and SING_REQUEST.search(text))
        sung_riddle = game is not None and GAMES.pop_sing()     # guess the song: this reply is sung
        verse = verse or sung_riddle
        slow, why = (False, "") if result.handled or verse or game is not None else needs_system2(text)
        if slow:
            print(f"[Metacog] System 2 ({why})", flush=True)
            if voice:
                voice.speak({"fr": "Laisse-moi réfléchir.", "ar": "خليني نفكر."}.get(lang, "Let me think."), lang)

        def run_tool_calls(calls):
            """The brain chose actions (any phrasing, any language, several at once)."""
            lines = [c for c in (to_command(n, a) for n, a in calls) if c]
            print(f"[Tools] {calls} → {lines}", flush=True)
            if not lines:
                return None, None
            avatar.send({"type": "action", "name": lines[0].split()[0], "phase": "start"})
            SESSION.set("phase", "working:" + lines[0].split()[0])
            ack = _ack(voice, lang, "do")
            notes, any_failed, all_quiet = [], False, True
            for line in lines:
                r = run_command(line)
                if not r.handled:
                    notes.append(f"you did not manage to do '{line}'")
                    any_failed = True
                    continue
                any_failed = after_action(r, line) or any_failed
                all_quiet = all_quiet and r.name in QUIET_ACTIONS and not NEEDS_WORDS.search(r.note or "")
                if r.note:
                    notes.append(r.note)
            acted[0] = True
            SESSION.set("phase", "thinking")
            avatar.send({"type": "action", "name": lines[0].split()[0], "phase": "fail" if any_failed else "done"})
            if all_quiet and not any_failed:
                return None, ack                         # done, nothing to add
            return "; ".join(notes), ack

        use_tools = not result.handled and not slow and not verse and game is None and skills is not None
        try:
            for sentence in brain.reply_stream(text, lang, system_note=note, speaker=speaker, think=slow,
                                               tools=TOOLS if use_tools else None,
                                               on_tool_calls=run_tool_calls if use_tools else None, verse=verse):
                chunks = _split_first_chunk(sentence) if not sentences else [sentence]
                if not sentences:
                    print(f"[Brain] first words in {time.time() - t0:.2f}s", flush=True)
                sentences.append(sentence)
                if voice and not verse:
                    for chunk in chunks:
                        voice.speak(chunk, lang)   # spoken while the next sentence is still being generated
        except Exception as e:
            # Gemini dropped and the local model is not running: say so instead of going silent
            print(f"[Brain] no brain available ({type(e).__name__}: {str(e)[:80]})", flush=True)
            if not sentences:
                sorry = BRAIN_DOWN.get("ar" if lang.startswith("ar") else lang, BRAIN_DOWN["en"])
                sentences.append(sorry)
                if voice:
                    voice.speak(sorry, lang, mode="speak")
        if verse and voice and sentences:
            voice.speak(" ".join(sentences), lang, mode="sing")   # one piece, so the melody carries through
        if sung_riddle and sentences:
            ask = {"fr": "Alors, c'est quelle chanson ?"}.get(lang, "So, which song is it?")
            if voice:
                voice.speak(ask, lang, mode="speak")
            sentences.append(ask)
        if not sentences and brain.session and brain.session[-1]["role"] == "assistant":
            sentences = [brain.session[-1]["content"]]   # the acknowledgement was the whole reply
    reply = " ".join(sentences)

    _end_thinking(voice)
    if ego:
        avatar.set_mood(ego.state["affect"])      # posture follows how she feels
        if voice:
            from core.tts import mood_voice
            mood_voice(ego.state["affect"])       # ...and so does her voice, from the next sentence on
    if game is not None:
        GAMES.after_reply(reply)
        if game[1]:
            print(f"[Games] {GAMES.kind or 'game'} over", flush=True)
            GAMES.stop()
    print(f"Sophia: {reply}", flush=True)

    memory.add_turn("user", text, heard_lang, speaker, conf=confidence)
    memory.add_turn("assistant", reply, lang)

    if not result.handled and not acted[0] and game is None:   # commands and games rarely reveal durable facts
        if confidence >= config.MEMORY_MIN_CONFIDENCE:
            threading.Thread(target=_learn, args=(brain, memory, text, reply), daemon=True).start()
        else:
            # a misheard sentence must not become a permanent "fact" about him
            print(f"[Memory] not learning from this line (heard with confidence {confidence:.2f})", flush=True)
    return reply


def _learn(brain: Brain, memory: Memory, text: str, reply: str):
    """Runs in the background after a reply: durable facts and relationships between people."""
    for fact in brain.extract_facts(text, reply):
        memory.add_fact(fact)
    for a, r, b in brain.extract_relations(text):
        memory.add_relation(a, r, b)


def _trusted(turns: list[dict]) -> list[dict]:
    """Keep only exchanges whose user line was heard reliably: a low-confidence line is removed together
    with her answer to it (she was answering something he never said)."""
    kept, keep = [], True
    for t in turns:
        if t["role"] == "user":
            conf = t.get("conf")
            keep = (1.0 if conf is None else conf) >= config.MEMORY_MIN_CONFIDENCE
        if keep:
            kept.append(t)
    return kept


def _consolidate(brain: Brain, memory: Memory, world: World, final: bool = False):
    """Turn the conversation since the last episode into an episode + lesson (every 30 min and at exit)."""
    since = memory.last_episode_turn()
    turns = memory.turns_since(since)
    turns = _trusted(turns)                              # drop misheard exchanges before they become "memories"
    users = [t for t in turns if t["role"] == "user"]
    if len(users) < (1 if final else 3):
        return
    try:
        summary, lesson, mood = brain.summarise_episode(turns)
        if not summary or summary.strip(" .").lower() == "none":
            return                                       # nothing reliable was said
        people = sorted({t.get("speaker") or config.USER_NAME for t in users} | set(world.state.get("present", []) if world else []))
        memory.add_episode(turns[0]["ts"], turns[-1]["ts"], summary, lesson, people, mood,
                           users[-1]["lang"], turns[0]["id"], turns[-1]["id"])
        if lesson:
            memory.add_outcome("conversation", None, "episode lesson", lesson)
    except Exception as e:
        print(f"[Memory] consolidation failed: {e}", flush=True)


class Touch:
    """He touched her avatar: the avatar names the reaction, this decides what she feels, says and does.
    Runs on its own thread (one per touch), never on the conversation loop."""

    def __init__(self, ego, voice=None, executive=None, listener=None, brain=None, memory=None, on_interrupt=None):
        self.ego, self.voice, self.executive, self.listener = ego, voice, executive, listener
        self.brain, self.memory, self.on_interrupt = brain, memory, on_interrupt
        self.picker = _touch.Picker()
        self.last_line_at = 0.0
        self._lock = threading.Lock()

    def _can_speak(self) -> bool:
        return bool(self.voice) and not getattr(config, "MUTED", False)

    def _hearing(self) -> bool:
        return bool(self.listener and getattr(self.listener, "speaking_now", False))

    def _busy(self) -> bool:
        return bool(self.executive and self.executive.busy.locked())

    def __call__(self, reaction: str):
        reaction = str(reaction)
        if reaction not in _touch.KNOWN:
            return                                        # a reaction from a newer avatar: ignore it
        if reaction == "interrupt":
            # poked while she talks = "stop", exactly like the stop word
            if self.voice and self.voice.is_speaking:
                print("[Sophia] Interrupted (he poked her).", flush=True)
                self.voice.interrupt()
                if self.on_interrupt:
                    self.on_interrupt()
            return
        self.ego.on_touch(reaction)
        avatar.set_mood(self.ego.state["affect"])
        if not self._can_speak():
            return
        if config.GAMES and reaction in _touch.HINT_POKES and GAMES.active and self._hint():
            return
        # never talk over a conversation; "busy" is the one line meant for the moment she is thinking
        if self.voice.is_speaking or self._hearing() or (self._busy() and reaction != "busy"):
            return
        with self._lock:
            gap = _touch.URGENT_GAP if reaction in _touch.URGENT else _touch.LINE_GAP
            if time.time() - self.last_line_at < gap:
                return
            lang = SESSION.get("reply_lang")
            line = self.picker.pick(reaction, lang, self.ego.state["affect"])
            if not line:
                return
            self.last_line_at = time.time()
        self.voice.say_cached(line, lang)                 # recorded in her voice beforehand: no delay

    def _hint(self) -> bool:
        """During a game a poke asks for a hint. True = handled here (even if she could not answer now)."""
        if self.brain is None or self.voice.is_speaking or self._hearing():
            return False
        if self.executive and not self.executive.busy.acquire(blocking=False):
            return True                                   # she is already answering him: the poke is dropped
        try:
            note = GAMES.hint_note()
            if not note:
                return False                              # nothing to hint at (rock paper scissors): a normal poke
            lang = SESSION.get("reply_lang")
            SESSION.set("phase", "thinking")
            avatar.send({"type": "thinking"})
            said = []
            try:
                for sentence in self.brain.reply_stream("(he pokes you on the screen)", lang, system_note=note):
                    said.append(sentence)
                    self.voice.speak(sentence, lang, mode="speak")
            except Exception as e:
                print(f"[Games] no hint ({type(e).__name__}: {str(e)[:80]})", flush=True)
            reply = " ".join(said)
            print(f"[Games] hint {GAMES.hints}: {reply}", flush=True)
            if reply and self.memory:
                self.memory.add_turn("assistant", reply, lang)
            return True
        finally:
            SESSION.set("phase", None)
            _end_thinking(self.voice)
            if self.executive:
                self.executive.busy.release()


def take_drop(paths, text, ego, voice=None, executive=None, listener=None, brain=None, memory=None) -> str | None:
    """He dragged a file (or text, or a link) onto her. She keeps it in her hands (core/handed.py) and offers
    to open, read or summarise it. Returns her line, or None when nothing usable was dropped."""
    item = HANDS.take(paths, text)
    if not item:
        return None
    print(f"[Hands] he handed her {item['label']}" + (f" (+{item['count'] - 1} more)" if item["count"] > 1 else ""),
          flush=True)
    ego.on_handed(item["label"])
    avatar.set_mood(ego.state["affect"])
    lang = SESSION.get("reply_lang")
    line = HANDS.offer(lang)
    if brain is not None:
        brain.note_exchange(f"(he drags {item['label']} onto you and lets go)", line, lang)
    if memory is not None:
        memory.log_event("handed", {"kind": item["kind"], "name": item["name"], "count": item["count"]})
    busy = bool(executive and executive.busy.locked())
    hearing = bool(listener and getattr(listener, "speaking_now", False))
    if voice and not getattr(config, "MUTED", False) and not voice.is_speaking and not busy and not hearing:
        voice.speak(line, lang, mode="speak")             # mid-conversation she takes it silently; the brain knows
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true", help="type instead of speaking")
    ap.add_argument("--mute", action="store_true", help="do not synthesize speech")
    ap.add_argument("--no-avatar", action="store_true")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    resident.start_log()
    print("--- S.O.P.H.I.A starting ---", flush=True)

    if args.no_avatar:
        config.LAUNCH_AVATAR = False
    avatar.start()

    recall = Recall(lazy=True)
    memory = Memory(recall=recall)
    ego = Ego()
    ego.on_session_start()
    world = World()
    brain = Brain(memory, ego, world)
    if not brain.using_gemini:
        resident.ensure_ollama()
    commands = Commands(memory)
    print(f"[Ego] {ego.age_text()}, mood: {ego.mood_word()}, wants: {ego.strongest_drive()}", flush=True)
    avatar.set_mood(ego.state["affect"])

    voice = None
    if not args.mute:
        from core.tts import Voice
        voice = Voice()
        voice.prepare_cached({lang: sorted({t for kind in ACKS.values() for t in kind.get(lang, [])})
                              for lang in ("en", "fr", "ar")})

    threading.Thread(target=brain.warmup, daemon=True).start()

    listener = None
    if not args.text:
        from core.stt import Listener
        listener = Listener()

    if voice and not voice.ready.is_set():
        # The voice model takes ~30 s to warm up. She listens and thinks meanwhile; anything she says
        # before it is ready is simply queued and spoken the moment it is.
        print("[Voice] warming up in the background (her first words may be a little late)...", flush=True)

    # ── eyes, world ticks, proactive executive, skills ──
    executive = Executive(world, ego, brain, voice, memory)
    executive.enabled = config.PROACTIVE_ENABLED and not args.text
    verifier = Verifier(memory, ego, executive)

    # ── touch: he pokes / pets / carries her avatar with the mouse, or drops a file on her ──
    last_reply = 0.0          # when she last answered him (opens the follow-up window)

    def _poked_quiet():
        nonlocal last_reply
        last_reply = time.time()                      # still in conversation: no wake word for what follows

    avatar.on_touch = Touch(ego, voice, executive, listener, brain, memory, on_interrupt=_poked_quiet)
    avatar.on_drop = lambda paths, text: take_drop(paths, text, ego, voice, executive, listener, brain, memory)
    if voice is not None:
        # Her touch lines, recorded once in her own voice so a poke is answered at once. Only the languages
        # she answers in; rendered one at a time in the background, and never while anyone is talking.
        voice.hold_background = lambda: executive.busy.locked() or bool(listener and listener.speaking_now)
        langs = [config.REPLY_LANG] if config.REPLY_LANG else list(config.STT_LANGS)
        voice.prepare_cached(_touch.all_lines(langs), polite=True)
    if listener is not None:
        executive.user_speaking = lambda: listener.speaking_now
        if voice is not None:
            from core.tts import PLAYBACK
            listener.echo_level = PLAYBACK.level     # so her own voice from the speakers is not taken for his
    skills = Skills(executive, memory)
    eyes = None
    if config.EYES_ENABLED:
        from core.perception import Eyes
        eyes = Eyes(interval=config.EYES_INTERVAL, camera=config.EYES_CAMERA)
        SESSION.set("eyes", eyes)

    asleep = [False]

    def _ticker():
        while True:
            try:
                snap = eyes.snapshot() if eyes else None
                events = world.update(snap)
                if snap and snap.get("ok"):
                    face = snap.get("user_face")      # eye contact: she looks toward where he sits
                    avatar.send({"type": "user_face", "x": face[0], "y": face[1]} if face
                                else {"type": "user_face", "seen": False})
                ago = world.state.get("user_seen_ago")
                away = bool(world.state.get("eyes_ok")) and not world.state.get("user_present") and ago is not None and ago > 300
                if away != asleep[0]:
                    asleep[0] = away
                    avatar.send({"type": "sleep", "value": away})
                for ev in events:
                    print(f"[World] {ev}", flush=True)
                    if ev in ("user_arrived",) or ev.startswith("returned_after:"):
                        ego.on_user_arrived(config.USER_NAME)
                    elif ev.startswith("person_arrived:"):
                        ego.on_user_arrived(ev.split(":", 1)[1])
                executive.tick(events)
            except Exception as e:
                print(f"[World] tick error: {e}", flush=True)
            time.sleep(config.WORLD_TICK)
    threading.Thread(target=_ticker, daemon=True).start()

    # episodes every EPISODE_EVERY_MIN, embedding backfill once the embedder is up
    def _consolidator():
        last = time.time()
        backfilled = False
        while True:
            time.sleep(30)
            if not backfilled and recall.ok:
                n = memory.embed_missing()
                backfilled = True
                if n:
                    print(f"[Recall] embedded {n} older memories", flush=True)
            if time.time() - last > config.EPISODE_EVERY_MIN * 60:
                last = time.time()
                if not (executive.busy.locked()):
                    _consolidate(brain, memory, world)
    threading.Thread(target=_consolidator, daemon=True).start()

    # tray icon + settings hot reload
    stop_flag = {"quit": False}
    tray = resident.Tray(on_mute=lambda m: setattr(config, "MUTED", m),
                         on_deafen=lambda d: avatar.state.__setitem__("deafened", d),
                         on_quit=lambda: stop_flag.__setitem__("quit", True))
    resident.SettingsWatcher(on_change=lambda: setattr(executive, "initiative",
                             float(config.INITIATIVE or ego.state["agency"].get("initiative", 0.5))))
    resident.write_autostart_script()

    print(f"--- Sophia online. Brain: {brain.model} ({brain.provider}) | mode: {'text' if args.text else 'voice'} | "
          f"eyes: {'on' if eyes else 'off'} | proactive: {'on' if executive.enabled else 'off'} | "
          f"wake word: {'on' if config.REQUIRE_WAKE_WORD and not args.text else 'off'} ---", flush=True)

    def in_conversation() -> bool:
        """Follow-ups need no wake word for FOLLOW_UP_SEC after she last spoke or answered."""
        last = max(last_reply, voice.last_spoken_end if voice else 0.0)
        started = listener.last_speech_start if listener else time.time()
        return last > 0 and started - last < config.FOLLOW_UP_SEC

    def _status_loop():
        last = None
        while not stop_flag["quit"]:
            try:
                away = bool(world.state.get("eyes_ok")) and not world.state.get("user_present") \
                    and (world.state.get("user_seen_ago") or 0) > 60
                state, detail = _status_of(
                    deafened=avatar.is_deafened(), muted=bool(getattr(config, "MUTED", False)),
                    hearing=bool(listener and listener.speaking_now), speaking=bool(voice and voice.is_speaking),
                    phase=SESSION.get("phase"), away=away,
                    attentive=bool(args.text or not config.REQUIRE_WAKE_WORD or in_conversation()))
                if voice and time.time() < getattr(voice, "_online_retry_at", 0) and detail is None:
                    detail = "offline voice"
                if (state, detail) != last:
                    last = (state, detail)
                    avatar.send({"type": "status", "state": state, "detail": detail})
            except Exception as e:
                print(f"[Status] {e}", flush=True)
            time.sleep(0.15)
    threading.Thread(target=_status_loop, daemon=True).start()

    def _windows_loop():
        """Tells the avatar where the window he is using is (so she can go and sit on its top edge), and,
        while she sits on one, follows that window five times a second."""
        from core import perception
        candidate, perch_hwnd, was_perched, last_sent = None, None, False, 0.0
        while not stop_flag["quit"]:
            perched = False
            try:
                perched = bool(avatar.state.get("perched"))
                if perched and not was_perched:
                    perch_hwnd = candidate               # the window she was last told about is the one she chose
                if perched:
                    avatar.send({"type": "perch_rect", "rect": perception.window_rect(perch_hwnd)})
                was_perched = perched
                if time.time() - last_sent >= 2.0:
                    last_sent = time.time()
                    hwnd, rect = perception.perchable_foreground()
                    if not perched:
                        candidate = hwnd
                    w, h = perception.screen_size()
                    avatar.send({"type": "windows", "fg": rect, "screen": {"w": w, "h": h}})
            except Exception as e:
                print(f"[Windows] {e}", flush=True)
            time.sleep(0.2 if perched else 0.5)
    if not args.no_avatar:
        threading.Thread(target=_windows_loop, daemon=True).start()

    while not stop_flag["quit"]:
        try:
            confidence = 1.0                     # typed text is certain; speech sets its own below
            if args.text:
                text = input("\nYou: ").strip()
                if not text:
                    continue
                lang = detect(text)
                if ("ar" if lang in ("ar", "ary", "ary_latn") else lang) not in config.STT_LANGS:
                    lang = config.STT_LANGS[0]
            else:
                if avatar.is_deafened():
                    listener.release()           # ears closed: the microphone is really let go
                    time.sleep(0.5)
                    continue
                # While she speaks: a stop word stops her; anything else he says (not her echo) cuts in.
                barged = False
                if voice and voice.is_speaking:
                    heard = listener.listen(timeout=1, max_sec=2.5)
                    if not heard:
                        continue
                    if any(w in heard[0].lower() for w in config.STOP_WORDS) \
                            and not any(w in voice.current_text.lower() for w in config.STOP_WORDS):
                        print("[Sophia] Interrupted.", flush=True)
                        voice.interrupt()
                        last_reply = time.time()           # still in conversation: no wake word for what follows
                        continue
                    if not _is_barge_in(heard[0], voice):
                        continue
                    print(f"[Sophia] He cut in ({heard[0]!r}); she stops and listens.", flush=True)
                    voice.interrupt()
                    more = listener.listen(timeout=1.2)     # the rest of his sentence, if he kept talking
                    text = heard[0] + (" " + more[0] if more else "")
                    lang = heard[1]
                    confidence = getattr(listener, "last_confidence", 1.0)
                    barged = True
                if not barged:
                    if config.REQUIRE_WAKE_WORD:
                        # background mode: no head tilt for every voice in the room
                        listener.attentive = in_conversation()
                    heard = listener.listen(timeout=None)
                    if not heard:
                        continue
                    text, lang = heard
                    confidence = getattr(listener, "last_confidence", 1.0)
                    if _is_echo(text, voice):
                        print("[Ears] (ignored: that was her own voice)", flush=True)
                        continue
                if config.REQUIRE_WAKE_WORD and not barged:
                    rest = _strip_wake(text)
                    if rest is None:
                        if not in_conversation():
                            print("[Ears] (not for her: no wake word)", flush=True)
                            continue
                        confidence *= 0.85           # no name: probably a follow-up, possibly not meant for her
                    elif not rest:
                        # just her name: answer and keep listening for the actual request
                        avatar.send({"type": "listening"})
                        if voice and not getattr(config, "MUTED", False):
                            _ack(voice, config.REPLY_LANG or lang, "wake")
                        last_reply = time.time()
                        continue
                    else:
                        text = rest

            if text.lower().strip("?.! ") in EXIT_WORDS:
                if voice:
                    bye = config.REPLY_LANG or lang
                    voice.speak({"fr": "À bientôt.", "en": "See you soon."}.get(bye, "بسلامة."), bye)
                    voice.wait_until_done()
                break

            speaker = None
            if world.state.get("eyes_ok") and not world.state.get("user_present") and world.state.get("present"):
                speaker = world.state["present"][0]      # someone known, but not him, is at the screen
            respond(text, lang, brain, commands, memory, voice if not getattr(config, "MUTED", False) else None,
                    speaker=speaker, ego=ego, skills=skills, world=world, executive=executive, verifier=verifier,
                    confidence=confidence)
            last_reply = time.time()

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[System error] {e}", flush=True)
            time.sleep(0.5)

    if listener is not None:
        listener.release()
    _consolidate(brain, memory, world, final=True)
    ego.save()
    avatar.stop()                     # the avatar she launched leaves with her (core/procs.py also covers a crash)
    print("--- Sophia offline ---")


if __name__ == "__main__":
    main()
