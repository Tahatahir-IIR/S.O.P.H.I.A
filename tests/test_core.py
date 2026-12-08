"""
Fast offline tests for Sophia's logic. No microphone, no network, no GPU, and nothing is really
opened, closed or typed: every PC action is replaced by a recording stub.

    cd S.O.P.H.I.A
    py -3.10 -m pytest tests -q          (about 25 seconds)

Covers: language detection, command and skill regexes, the brain's tools, the regex/brain routing,
the wake word, memory (including the confidence gate), the speech → gesture/animation mapping and
the conversation pipeline in main._respond with a fake brain.
"""
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import config  # noqa: E402

config.LAUNCH_AVATAR = False

from core import avatar, commands as cmod, lang as langmod, skills as smod, tools as toolmod  # noqa: E402
from core.commands import CommandResult, Commands  # noqa: E402
from core.memory import Memory  # noqa: E402
from core.skills import Skills  # noqa: E402

import main  # noqa: E402

DONE: list = []      # every stubbed action that "ran"
SENT: list = []      # every message sent to the avatar


class Mem:
    """Memory stand-in that accepts anything and records add_turn calls."""

    def __init__(self):
        self.turns = []

    def add_turn(self, role, text, lang="en", speaker=None, conf=1.0):
        self.turns.append((role, text, conf))

    def __getattr__(self, name):
        return lambda *a, **kw: []


class FakeCommands(Commands):
    """Real regex dispatch, real _open/_close decision logic where a test asks for it, no side effects."""

    def __init__(self):
        self.memory, self.last_opened, self.apps = Mem(), None, {}
        self.slow = 0.0

    def _open(self, target):
        DONE.append(("open", target))
        if target == "brokenapp":
            return "You tried to launch brokenapp but it failed: not found"
        self.last_opened = target
        return f"You opened {target}"

    def _close(self, target, force=False):
        DONE.append(("close", target, force))
        if target == "word":
            return ("You asked word to close but it is still open, most likely asking him about unsaved work. "
                    "You did not force it; tell him, and that he can say 'force close word' if he really wants it gone")
        return f"You closed {target}"

    def _play_youtube(self, song):
        DONE.append(("play", song))
        time.sleep(self.slow)
        return f"You started playing '{song}' on YouTube"

    def _weather(self): DONE.append(("weather",)); return "Weather in Rabat right now: 21 degrees Celsius"
    def _news(self): DONE.append(("news",)); return "Top headlines: A | B | C"
    def _joke(self): DONE.append(("joke",)); return "Tell this joke in your own words: ..."
    def _wallpaper(self): DONE.append(("wallpaper",)); return "You changed the wallpaper to 'x'"
    def _key(self, vk): DONE.append(("key", vk))


class FakeSkills(Skills):
    def __init__(self):
        self.executive, self.memory, self.last_windows = None, None, []

    def _type(self, text): DONE.append(("type", text)); return CommandResult(True, "type", note=f'You typed "{text}"')
    def _press(self, spec): DONE.append(("press", spec)); return CommandResult(True, "press", note=f"You pressed {spec}")
    def _hotkey(self, *a): DONE.append(("hotkey", a[:-1])); return CommandResult(True, "hotkey", note=a[-1])
    def _click(self, kind, x, y): DONE.append(("click", kind)); return CommandResult(True, "click", note="You clicked")
    def _scroll(self, d, n): DONE.append(("scroll", d, n)); return CommandResult(True, "scroll", note=f"You scrolled {d}")
    def _switch(self, target): DONE.append(("switch", target)); return CommandResult(True, "switch", note=f"You brought '{target}' to the front")
    def _volume_set(self, pct): DONE.append(("volume_set", pct)); return CommandResult(True, "volume", note=f"You set the volume to {pct} percent")
    def _volume_step(self, up, by): DONE.append(("volume_step", up, by)); return CommandResult(True, "volume", note="You turned the volume")
    def _track(self, which): DONE.append(("track", which)); return CommandResult(True, "track", note=f"You skipped to the {which} track")
    def _search(self, q): DONE.append(("search", q)); return CommandResult(True, "search", note=f"You opened a web search for '{q}'")
    def _read_file(self, path): DONE.append(("read_file", path)); return CommandResult(True, "read_file", note="You opened it")
    def _note(self, text): DONE.append(("note", text)); return CommandResult(True, "note", note=f"You wrote this in his notes: '{text}'")
    def _remind(self, n, unit, text, lang): DONE.append(("remind", n, unit, text)); return CommandResult(True, "reminder_set", note=f"You set a reminder ('{text}')")
    def _remind_at(self, h, m, ampm, text, lang): DONE.append(("remind_at", h, m, text)); return CommandResult(True, "reminder_set", note="You set a reminder")
    def _list_reminders(self): DONE.append(("reminders",)); return CommandResult(True, "reminders", note="he has no pending reminders")
    def _run(self, cmd): DONE.append(("run", cmd)); return CommandResult(True, "run", note=f"You ran '{cmd}'")
    def _screen(self): DONE.append(("screen",)); return CommandResult(True, "screen", note="the active window is code")
    def _look(self, q): DONE.append(("look", q)); return CommandResult(True, "look", note="you just looked at his screen. What you saw: a TypeError on line 12.")


class FakeBrain:
    """Records what the pipeline asks of the brain; can be told to answer with tool calls."""
    using_gemini = True

    def __init__(self, calls=None, text="Sure thing."):
        self.calls, self.text = calls, text
        self.asked, self.session, self.noted = [], [], []

    def reply_stream(self, user_text, lang, system_note=None, speaker=None, think=False, tools=None, on_tool_calls=None,
                     verse=False):
        self.verse = verse
        self.asked.append({"text": user_text, "lang": lang, "note": system_note, "tools": bool(tools)})
        if self.calls and on_tool_calls:
            note, spoken = on_tool_calls(self.calls)
            if note:
                yield "Here is how it went."
            elif spoken:
                self.session.append({"role": "assistant", "content": spoken, "lang": lang})
            return
        yield self.text

    def note_exchange(self, user_text, reply, lang):
        self.noted.append((user_text, reply))

    def extract_facts(self, text, reply): self.learned = True; return []
    def extract_relations(self, text): return []


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    DONE.clear()
    SENT.clear()
    monkeypatch.setattr(avatar, "send", lambda payload: SENT.append(payload))
    monkeypatch.setattr(cmod.os, "system", lambda c: DONE.append(("os.system", c)) or 0)
    monkeypatch.setattr(Commands, "_launch", staticmethod(lambda cmd: DONE.append(("launch", cmd))))   # no real app starts
    monkeypatch.setattr(config, "REPLY_LANG", "en")
    # never let a test take a real screenshot or send anything to Gemini
    from core import vision
    monkeypatch.setattr(vision, "look", lambda question, timeout=25.0: pytest.fail("a test called the real vision.look"))
    monkeypatch.setattr(vision, "_screenshot_jpeg", lambda *a, **k: pytest.fail("a test took a real screenshot"))
    monkeypatch.setattr(vision, "_grab", lambda *a, **k: pytest.fail("a test grabbed the real screen"))
    monkeypatch.setattr(main.GAMES, "kind", None)                      # no game leaks from one test to the next
    # nothing a test "drops on her" is really opened, and nothing stays in her hands for the next test
    from core import handed
    handed.HANDS.release()
    monkeypatch.setattr(handed, "_startfile", lambda p: DONE.append(("startfile", p)))
    monkeypatch.setattr(handed, "_reveal", lambda p: DONE.append(("reveal", p)))
    monkeypatch.setattr(handed, "_open_url", lambda u: DONE.append(("url", u)))
    yield


@pytest.fixture
def skills():
    return FakeSkills()


@pytest.fixture
def commands():
    return FakeCommands()


def run(skills, commands, line, lang="en"):
    return skills.handle(line, lang) or commands.handle(line, lang)


def say(text, brain, skills, commands, lang="en", memory=None, confidence=1.0):
    return main._respond(text, lang, brain, commands, memory or Mem(), None, None, None, skills, None, None, confidence)


def actions():
    return [(m["name"], m["phase"]) for m in SENT if m.get("type") == "action"]


# ───────────────────────────── source hygiene ─────────────────────────────
def test_no_control_characters_in_sources():
    """A literal backspace inside a regex (written as \\b in a non-raw string) silently never matches."""
    for path in [ROOT / "main.py", ROOT / "config.py", *sorted((ROOT / "core").glob("*.py"))]:
        text = path.read_text(encoding="utf-8")
        bad = sorted({hex(ord(c)) for c in text if ord(c) < 32 and c not in "\n\r\t"})
        assert not bad, f"{path.name} contains control characters {bad}"


def test_user_name_is_not_hardcoded_in_prompts():
    for name in ("brain.py", "executive.py", "tts.py"):
        code = (ROOT / "core" / name).read_text(encoding="utf-8")
        code = re.sub(r'""".*?"""', "", code, flags=re.S)          # docstrings may mention him
        code = re.sub(r"#.*", "", code)
        assert "Taha" not in code, f"core/{name} has the user's name hardcoded; use config.USER_NAME"


# ───────────────────────────── language ─────────────────────────────
@pytest.mark.parametrize("text,expected", [
    ("open chrome please", "en"),
    ("quelle heure est-il maintenant", "fr"),
    ("شنو كتعرفي على المغرب", {"ary", "ar"}),
    ("labas 3lik, kif dayra lyoum", {"ary_latn", "ary"}),
])
def test_language_detection(text, expected):
    got = langmod.detect(text)
    assert got in (expected if isinstance(expected, set) else {expected})


# ───────────────────────────── commands (regex path) ─────────────────────────────
@pytest.mark.parametrize("line,name,did", [
    ("open chrome", "open", ("open", "chrome")),
    ("ouvre spotify", "open", ("open", "spotify")),
    ("7el chrome", "open", ("open", "chrome")),
    ("close notepad", "close", ("close", "notepad", False)),
    ("ferme chrome", "close", ("close", "chrome", False)),
    ("force close notepad", "close", ("close", "notepad", True)),
    ("kill chrome", "close", ("close", "chrome", True)),
    ("play daft punk", "play", ("play", "daft punk")),
    ("what's the weather like", "weather", ("weather",)),
    ("tell me a joke", "joke", ("joke",)),
    ("change the wallpaper", "wallpaper", ("wallpaper",)),
])
def test_command_dispatch(skills, commands, line, name, did):
    r = run(skills, commands, line)
    assert r.handled and r.name == name
    assert did in DONE


def test_time_and_small_commands(skills, commands):
    assert run(skills, commands, "what time is it").name == "time"
    assert run(skills, commands, "quelle heure est-il", "fr").name == "time"
    assert run(skills, commands, "mute").name == "mute"
    assert run(skills, commands, "pause the music").name == "music_toggle"
    assert run(skills, commands, "take a screenshot").name == "screenshot"
    assert not run(skills, commands, "how was your day").handled


def test_close_it_means_the_last_opened_app(skills, commands):
    run(skills, commands, "open spotify")
    run(skills, commands, "close it")
    assert ("close", "spotify", False) in DONE


def test_remember_rewrites_to_third_person(commands):
    assert commands._third_person("my favourite game is Hades") == f"{config.USER_NAME}'s favourite game is Hades"
    assert commands._third_person("I am a student") == f"{config.USER_NAME} is a student"


def test_open_never_guesses_a_web_address(monkeypatch):
    """'open <misheard word>' used to open https://www.<word>.com."""
    opened, launched = [], []
    monkeypatch.setattr(cmod.webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(Commands, "_launch", staticmethod(lambda cmd: launched.append(cmd)))
    monkeypatch.setattr(cmod.shutil, "which", lambda name: None)
    c = Commands.__new__(Commands)
    c.memory, c.last_opened, c.apps = Mem(), None, {"obs studio": r"C:\Apps\obs.lnk"}

    note = c._open("dopper shot")
    assert "could not find" in note and not opened and not launched and c.last_opened is None
    assert main.FAILED.search(note)                               # she will say so instead of "Done."

    assert "youtube.com" in c._open("youtube") and opened[-1] == "https://youtube.com"
    assert "github.com/torvalds" in c._open("github.com/torvalds") and opened[-1] == "https://github.com/torvalds"
    assert "launched" in c._open("obs") and launched                # fuzzy match in his app index
    assert c.last_opened == "obs"


def test_app_matching_uses_whole_words():
    """Substring matching once launched Git's 'sh' for the misheard phrase 'dopper shot'."""
    c = Commands.__new__(Commands)
    c.apps = {"sh": "sh.exe", "go": "go.exe", "git": "git.exe", "obs studio": "obs.lnk",
              "visual studio code": "Code.exe", "visual studio 2022": "devenv.exe", "blender": "blender.exe"}
    for misheard in ("dopper shot", "the shot", "going home", "take it", "github desktop pro max"):
        assert c._find_app(misheard) is None, misheard
    assert c._find_app("obs") == "obs.lnk"
    assert c._find_app("visual studio code") == "Code.exe"
    assert c._find_app("blender") == "blender.exe"
    assert c._find_app("git") == "git.exe"


def test_local_model_can_call_tools(monkeypatch):
    """With Ollama as the brain she used to only talk; now a tool call from it runs the action."""
    from core import brain as bmod
    b = bmod.Brain.__new__(bmod.Brain)
    b.url, b.model, b.fallback_model, b.provider, b.client = "http://x/api/chat", "qwen3:1.7b", "qwen3:1.7b", "ollama", None
    b.session, b._tool_calls, b.memory, b.ego, b.world = [], [], Mem(), None, None
    sent = {}

    class Resp:
        def __init__(self, data): self.data = data
        def raise_for_status(self): pass
        def json(self): return self.data

    def post(url, json=None, **kw):
        sent.update(json)
        return Resp({"message": {"content": "", "tool_calls": [
            {"function": {"name": "set_volume", "arguments": {"percent": 30}}},
            {"function": {"name": "open_app", "arguments": '{"name": "spotify"}'}}]}})
    monkeypatch.setattr(bmod.requests, "post", post)
    text, calls = b._ollama_tool_round([{"role": "user", "content": "x"}], toolmod.TOOLS)
    assert calls == [("set_volume", {"percent": 30}), ("open_app", {"name": "spotify"})] and text == ""
    assert sent["tools"][0]["type"] == "function" and "parameters" in sent["tools"][0]["function"]

    def broken(url, json=None, **kw):
        raise ConnectionError("ollama is not running")
    monkeypatch.setattr(bmod.requests, "post", broken)
    assert b._ollama_tool_round([{"role": "user", "content": "x"}], toolmod.TOOLS) == ("", [])


def test_close_reports_what_really_happened(monkeypatch):
    c = Commands.__new__(Commands)
    c.memory, c.last_opened, c.apps = Mem(), None, {}
    killed = []
    monkeypatch.setattr(cmod.os, "system", lambda cmd: killed.append(cmd) or 0)

    monkeypatch.setattr(Commands, "_pids", staticmethod(lambda exe: []))
    note = c._close("notepad")
    assert "not running" in note and not killed and main.FAILED.search(note)

    # still running after a polite request (a save prompt): never forced, and she must tell him
    monkeypatch.setattr(Commands, "_pids", staticmethod(lambda exe: [4242]))
    monkeypatch.setattr(cmod.time, "sleep", lambda s: None)
    clock = iter(range(0, 1000, 1))
    monkeypatch.setattr(cmod.time, "time", lambda: next(clock))
    note = c._close("notepad")
    assert "still open" in note and "did not force" in note
    assert not any("/F" in k for k in killed)
    assert main.NEEDS_WORDS.search(note) and not main.FAILED.search(note)


# ───────────────────────────── skills ─────────────────────────────
@pytest.mark.parametrize("line,did", [
    ("volume 40", ("volume_set", 40)),
    ("set volume to 75%", ("volume_set", 75)),
    ("volume up by 20", ("volume_step", True, 20)),
    ("max volume", ("volume_set", 100)),
    ("next track", ("track", "next")),
    ("type hello world", ("type", "hello world")),
    ("press ctrl and s", ("press", "ctrl and s")),
    ("switch to chrome", ("switch", "chrome")),
    ("search python asyncio", ("search", "python asyncio")),
    ("note buy milk", ("note", "buy milk")),
    ("remind me in 10 minutes to call mom", ("remind", 10, "minute", "call mom")),
    ("timer 5 minutes", ("remind", 5, "minute", "your timer is up")),
    ("scroll down 3", ("scroll", "down", 3)),
    ("show desktop", ("hotkey", ("win", "d"))),
])
def test_skill_dispatch(skills, commands, line, did):
    r = run(skills, commands, line)
    assert r.handled
    assert did in DONE


def test_destructive_requests_are_refused(skills, commands):
    for line in ("delete everything in documents", "shutdown the computer", "run del /s /q C:\\", "format the disk"):
        DONE.clear()
        r = run(skills, commands, line)
        assert r.handled and r.name == "refused", line
        assert not DONE, line


# ───────────────────────────── brain tools ─────────────────────────────
TOOL_CASES = [
    ("open_app", {"name": "Spotify"}, "open"), ("play_music", {"query": "lofi beats"}, "play"),
    ("media_control", {"action": "pause"}, "music_toggle"), ("media_control", {"action": "resume"}, "music_toggle"),
    ("media_control", {"action": "next"}, "track"), ("media_control", {"action": "previous"}, "track"),
    ("media_control", {"action": "mute"}, "mute"), ("media_control", {"action": "unmute"}, "mute"),
    ("set_volume", {"percent": 35}, "volume"), ("change_volume", {"direction": "up"}, "volume"),
    ("change_volume", {"direction": "down", "amount": 25}, "volume"), ("switch_window", {"name": "chrome"}, "switch"),
    ("web_search", {"query": "python asyncio"}, "search"), ("type_text", {"text": "hello world"}, "type"),
    ("set_reminder", {"minutes": 15, "text": "call mom"}, "reminder_set"), ("set_timer", {"minutes": 5}, "reminder_set"),
    ("take_note", {"text": "buy milk"}, "note"), ("remember_fact", {"fact": "my favourite colour is red"}, "remember"),
    ("get_info", {"kind": "weather"}, "weather"), ("get_info", {"kind": "news"}, "news"),
    ("get_info", {"kind": "time"}, "time"), ("get_info", {"kind": "joke"}, "joke"),
    ("get_info", {"kind": "screen"}, "screen"), ("get_info", {"kind": "reminders"}, "reminders"),
    ("take_screenshot", {}, "screenshot"), ("show_desktop", {}, "hotkey"), ("change_wallpaper", {}, "wallpaper"),
    ("look_at_screen", {"question": "what is this error"}, "look"),
]


@pytest.mark.parametrize("tool,args,expected", TOOL_CASES)
def test_every_tool_maps_to_a_working_command(skills, commands, tool, args, expected):
    line = toolmod.to_command(tool, args)
    assert line, f"{tool} produced no command"
    r = run(skills, commands, line)
    assert r.handled and r.name == expected, f"{tool} → {line!r} → {r.name}"


def test_all_declared_tools_are_covered_and_safe():
    declared = {t["name"] for t in toolmod.TOOLS}
    assert declared == {c[0] for c in TOOL_CASES}
    # the brain must never be handed these: a wrong guess could lose his work
    assert not declared & {"close_app", "force_close", "press_keys", "click", "run_command", "lock_pc", "delete_file"}
    for t in toolmod.TOOLS:
        assert t["type"] == "function" and t["description"] and t["parameters"]["type"] == "object"


def test_tool_arguments_are_sanitised():
    assert toolmod.to_command("open_app", {}) is None
    assert toolmod.to_command("no_such_tool", {"x": 1}) is None
    assert toolmod.to_command("set_volume", {"percent": "loud"}) == "volume 50"
    assert toolmod.to_command("set_volume", {"percent": 900}) == "volume 100"
    assert toolmod.to_command("type_text", {"text": "a\nb"}) == "type a b"
    assert len(toolmod.to_command("web_search", {"query": "x" * 999})) < 200


# ───────────────────────────── routing: regex or brain ─────────────────────────────
@pytest.mark.parametrize("text,brain_decides", [
    ("open chrome", False), ("volume 40", False), ("play daft punk", False), ("close it", False),
    ("next track", False), ("what time is it", False), ("open visual studio code", False),
    ("press ctrl and s", False), ("close chrome and spotify", False), ("force close word", False),
    ("remind me at 18:30 to call mom and dad", False), ("run pip list", False),
    ("7ell liya youtube", True), ("mets Spotify et monte un peu le son", True),
    ("open spotify and turn the volume up", True), ("play something calm for me", True),
    ("ouvre chrome et cherche la météo", True), ("open youtube please", True),
    ("how are you today", False),
])
def test_routing(text, brain_decides):
    assert main._needs_brain(text) is brain_decides


# ───────────────────────────── wake word ─────────────────────────────
@pytest.mark.parametrize("text,expected", [
    ("Sophia open chrome", "open chrome"),
    ("hey Sophia, what time is it", "what time is it"),
    ("open chrome Sophia", "open chrome"),
    ("Sophia", ""),
    ("Sofia?", ""),
    ("open chrome", None),
    ("I was telling my friend about Sophia and how she can open my apps", None),
])
def test_wake_word(text, expected):
    assert main._strip_wake(text) == expected


# ───────────────────────────── regexes in main ─────────────────────────────
def test_main_regexes():
    assert main.FEELINGS.search("how are you feeling") and main.FEELINGS.search("ça va")
    assert not main.FEELINGS.search("open chrome") and not main.FEELINGS.search("ça vaut combien")
    assert main.THANKS.search("thank you Sophia") and main.THANKS.search("merci beaucoup") and main.THANKS.search("شكرا")
    assert not main.THANKS.search("thanksgiving dinner")
    assert main.CORRECTION.match("no, not that") and not main.CORRECTION.match("nothing special")
    assert main.FAILED.search("You tried to launch x but it failed") and not main.FAILED.search("You opened chrome")


def test_acknowledgements_do_not_repeat():
    said = [main._ack(None, "en", "do") for _ in range(12)]
    assert all(a != b for a, b in zip(said, said[1:]))
    assert main._ack(None, "fr", "do") in main.ACKS["do"]["fr"]
    assert main._ack(None, "ary", "do") in main.ACKS["do"]["ar"]


# ───────────────────────────── memory ─────────────────────────────
@pytest.fixture
def memory(tmp_path):
    return Memory(db_path=tmp_path / "test.db")


def test_memory_turns_keep_their_confidence(memory):
    memory.add_turn("user", "open chrome", "en", conf=0.92)
    memory.add_turn("assistant", "Done.", "en")
    memory.add_turn("user", "take it it's a shot and to dopper", "en", conf=0.31)
    turns = memory.turns_since(0)
    assert [round(t["conf"], 2) for t in turns] == [0.92, 1.0, 0.31]


def test_memory_facts_and_forget(memory):
    assert memory.add_fact("Taha's favourite game is Hades", source="explicit")
    assert not memory.add_fact("Taha's favourite game is Hades")           # no duplicates
    assert any("Hades" in f for f in memory.all_facts())
    assert memory.forget("Hades") == 1
    assert not memory.all_facts()


def test_memory_upgrades_an_old_database(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, ts TEXT, role TEXT, text TEXT, lang TEXT, speaker TEXT)")
    con.execute("INSERT INTO turns(ts, role, text, lang, speaker) VALUES ('2026-01-01T10:00:00', 'user', 'old line', 'en', 'x')")
    con.commit()
    con.close()
    m = Memory(db_path=path)
    m.add_turn("user", "new line", "en", conf=0.4)
    assert [t["conf"] for t in m.turns_since(0)] == [1.0, 0.4]             # old rows count as certain


def test_memory_is_safe_across_threads(memory):
    errors = []

    def work(i):
        try:
            for j in range(25):
                memory.add_turn("user", f"line {i}-{j}", "en")
                memory.log_event("test", {"i": i})
        except Exception as e:  # pragma: no cover
            errors.append(e)
    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(memory.turns_since(0)) == 150


def test_misheard_exchanges_never_reach_an_episode():
    turns = [
        {"role": "user", "text": "open chrome", "conf": 0.9}, {"role": "assistant", "text": "Done."},
        {"role": "user", "text": "take it it's a shot and to dopper", "conf": 0.3},
        {"role": "assistant", "text": "You should take a break."},          # her answer to nonsense goes too
        {"role": "user", "text": "old row without a score", "conf": None}, {"role": "assistant", "text": "Yes."},
    ]
    kept = [t["text"] for t in main._trusted(turns)]
    assert kept == ["open chrome", "Done.", "old row without a score", "Yes."]


def test_consolidate_skips_unreliable_conversations(tmp_path):
    m = Memory(db_path=tmp_path / "c.db")
    for i in range(4):
        m.add_turn("user", f"garbled {i}", "en", conf=0.2)
        m.add_turn("assistant", "Hm?", "en")

    class B:
        asked = False

        def summarise_episode(self, turns):
            B.asked = True
            return "none", None, None
    main._consolidate(B(), m, None)
    assert not B.asked and not m.recent_episodes(3)                        # nothing trustworthy: not even asked

    for i in range(3):
        m.add_turn("user", f"clear {i}", "en", conf=0.95)
        m.add_turn("assistant", "Ok.", "en")
    main._consolidate(B(), m, None)
    assert B.asked and not m.recent_episodes(3)                            # the brain said "none": nothing stored


# ───────────────────────────── speech → body ─────────────────────────────
def test_speech_animation_mapping():
    from core.tts import Voice
    emo, ges = Voice._emotion_for, Voice._gesture_for
    long_line = "This is a long sentence that goes on for quite a while about nothing in particular, really it does."
    samples = ["What are you working on?", long_line, "That is great!", "Hello there.", "I am sorry about that.", "Okay."] * 15
    clips = {emo(t)[1] for t in samples}
    assert not any("fullturn" in c for c in clips), "she must not spin around mid-sentence"
    assert "vrma:tiredofwaitingidle.vrma:0" not in clips, "a question is not impatience"
    assert emo("That is great!")[1] != "vrma:victorypose.vrma:0", "one exclamation mark is not a victory"
    assert emo("Bravo, we did it.")[1] == "vrma:victorypose.vrma:0"
    assert emo("That is great!")[0] == "happy"

    assert ges("Hello Taha.") == "wave" and ges("You're welcome.") == "heart"
    assert ges("Yes, it's done.") == "nod" and ges("No, I can't.") == "shake"
    assert ges("I don't know.") == "shrug" and ges("What is it?") == "lean_in"
    assert ges("Okay, opening Chrome for you.") == "point" and ges("Oops, that failed.") == "facepalm"
    assert ges("I can see your code has an error.") == "point"             # 'see you' must not wave
    assert ges("The weather is fine.") is None


def test_touch_and_ack_lines_add_no_big_animation():
    from core.tts import Voice
    lines = [t for kinds in (main.TOUCH_LINES, main.ACKS) for group in kinds.values() for pool in group.values() for t in pool]
    for text in lines:
        assert Voice._emotion_for(text)[1] in ("vrma:standing_loop.vrma:0", "vrma:waiting.vrma:0"), text


def test_converted_audio_never_overwrites_its_source():
    from core.tts import OFFLINE_TAG, Voice
    seen = {}
    v = Voice.__new__(Voice)
    v._rvc_convert = lambda src, dst: seen.update(src=src, dst=dst) or True
    assert v._to_wav("C:/t/tts_3.mp3") == "C:/t/tts_3.wav"
    out = v._to_wav("C:/t/tts_4" + OFFLINE_TAG)
    assert out != "C:/t/tts_4" + OFFLINE_TAG and out.endswith(".wav")


# ───────────────────────────── the conversation pipeline ─────────────────────────────
def test_simple_command_answers_instantly_without_the_brain(skills, commands):
    brain = FakeBrain()
    t0 = time.time()
    reply = say("open chrome", brain, skills, commands)
    assert time.time() - t0 < 1.0
    assert ("open", "chrome") in DONE and reply in main.ACKS["do"]["en"]
    assert not brain.asked and brain.noted == [("open chrome", reply)]     # no LLM call, but she remembers it
    assert actions() == [("open", "start"), ("open", "done")]


def test_failed_command_is_explained_not_acknowledged(skills, commands):
    brain = FakeBrain(text="That one is missing.")
    reply = say("open brokenapp", brain, skills, commands)
    assert reply == "That one is missing." and brain.asked[0]["note"].endswith("not found")
    assert actions() == [("open", "fail")]


def test_result_with_a_catch_is_spoken(skills, commands):
    """Word did not close because it is asking to save: 'Done.' would be a lie."""
    brain = FakeBrain(text="Word wants to know about your unsaved work.")
    reply = say("close word", brain, skills, commands)
    assert reply.startswith("Word wants") and "still open" in brain.asked[0]["note"]


def test_slow_action_gets_an_immediate_acknowledgement(skills, commands):
    commands.slow = 0.6
    brain = FakeBrain()
    reply = say("play daft punk", brain, skills, commands)
    assert reply in main.ACKS["wait"]["en"] and ("play", "daft punk") in DONE
    assert actions()[0] == ("busy", "start") and actions()[-1] == ("play", "done")


def test_hung_action_cannot_freeze_the_turn(skills, commands, monkeypatch):
    monkeypatch.setattr(main, "ACTION_TIMEOUT_SEC", 0.3)
    commands.slow = 3.0
    brain = FakeBrain(text="That is taking too long, I could not finish it.")
    t0 = time.time()
    reply = say("play daft punk", brain, skills, commands)
    assert time.time() - t0 < 2.0, "the turn waited for the hung action"
    assert reply.startswith("That is taking too long") and "could not complete" in brain.asked[0]["note"]
    assert ("timeout", "fail") in actions()


def test_brain_tools_run_several_steps(skills, commands):
    brain = FakeBrain(calls=[("open_app", {"name": "spotify"}), ("change_volume", {"direction": "up"})])
    reply = say("mets Spotify et monte un peu le son", brain, skills, commands, lang="fr")
    assert DONE == [("open", "spotify"), ("volume_step", True, 10)]
    assert reply in main.ACKS["do"]["en"], "replies are always in the configured reply language"
    assert brain.asked[0]["tools"] and brain.asked[0]["lang"] == "en"
    assert actions() == [("open", "start"), ("open", "done")]


def test_brain_tools_report_failures(skills, commands):
    brain = FakeBrain(calls=[("open_app", {"name": "brokenapp"})])
    reply = say("could you open brokenapp for me please", brain, skills, commands)
    assert reply == "Here is how it went." and actions()[-1] == ("open", "fail")


def test_plain_chat_uses_no_tools_result(skills, commands):
    brain = FakeBrain(text="Quiet enough until you spoke.")
    reply = say("how was your day", brain, skills, commands)
    assert reply == "Quiet enough until you spoke." and not DONE and not actions()


def test_reply_language_setting(skills, commands, monkeypatch):
    brain = FakeBrain()
    say("comment tu vas", brain, skills, commands, lang="fr")
    assert brain.asked[-1]["lang"] == "en"
    monkeypatch.setattr(config, "REPLY_LANG", "")
    say("comment tu vas", brain, skills, commands, lang="fr")
    assert brain.asked[-1]["lang"] == "fr"


def test_misheard_speech_is_not_learned(skills, commands, monkeypatch):
    learned = []
    monkeypatch.setattr(main, "_learn", lambda brain, memory, text, reply: learned.append(text))
    mem = Mem()
    say("take it it's a shot and to dopper I'll make it", FakeBrain(), skills, commands, memory=mem, confidence=0.4)
    time.sleep(0.1)
    assert not learned, "a low-confidence transcript was sent to fact extraction"
    assert ("user", "take it it's a shot and to dopper I'll make it", 0.4) in mem.turns

    say("my sister Meriem is visiting tomorrow evening", FakeBrain(), skills, commands, memory=mem, confidence=0.9)
    time.sleep(0.1)
    assert learned == ["my sister Meriem is visiting tomorrow evening"]


def test_session_state_is_shared_safely():
    s = main.Session()
    errors = []

    def work():
        try:
            for i in range(500):
                s.set("last_action_time", float(i))
                s.get("reply_lang")
        except Exception as e:  # pragma: no cover
            errors.append(e)
    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert not hasattr(main.respond, "acted") and not hasattr(main.respond, "last_lang"), "no state on functions"


def test_avatar_send_survives_a_dead_connection(monkeypatch):
    import asyncio
    monkeypatch.undo()                                   # the real avatar.send for this test

    class DeadSocket:
        async def send(self, msg):
            raise ConnectionError("window closed")

    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    dead = DeadSocket()
    avatar._clients.add(dead)
    avatar._loop = loop
    try:
        avatar.send({"type": "thinking"})                # must not raise
        time.sleep(0.2)
        assert dead not in avatar._clients, "a dead avatar connection was kept"
    finally:
        avatar._clients.discard(dead)
        loop.call_soon_threadsafe(loop.stop)
        avatar._loop = None


# ───────────────────────────── natural voice + singing ─────────────────────────────
POEM = ("The kettle hums a tune it barely knows, the window keeps the rain outside in rows. "
        "I count the lights that flicker down the street, and tap a little rhythm with my feet.")


class RecordingVoice:
    """Stands in for core.tts.Voice in the pipeline: records what she was asked to say and how."""
    next_gesture = None

    def __init__(self):
        self.said = []

    def speak(self, text, lang="en", mode=None):
        self.said.append((text, mode))

    def say_cached(self, text, lang="en"):
        self.said.append((text, "cached"))


def _bare_voice():
    import itertools
    import queue
    from collections import deque
    from core.tts import Voice
    v = Voice.__new__(Voice)
    v.tts_q, v._lock, v._pending, v.generation = queue.Queue(), threading.Lock(), 0, 0
    v.recent_texts, v._ids, v._online_retry_at = deque(maxlen=8), itertools.count(100), 0.0
    return v


def test_verse_is_recognised_and_ordinary_speech_is_not():
    from core.tts import is_verse
    assert is_verse(POEM)
    assert is_verse("La pluie descend sur les toits de la ville, le soir s'installe, tranquille et docile. "
                    "Je compte les heures au bord de la nuit, et le silence doucement me suit.")
    assert is_verse("\u266a La la, good morning.")
    for plain in ("Done. It is just sitting there in the background now.",
                  "I opened Chrome for you, the volume is at forty percent, your reminder is set for six, "
                  "and the weather in Casablanca is twenty one degrees with a little wind.",
                  "Top headlines: the government is announcing a new budget, the national team is preparing for the "
                  "final, markets are rising after the decision, and heavy rain is expected in the north."):
        assert not is_verse(plain), plain
    canned = [t for kinds in (main.TOUCH_LINES, main.ACKS) for g in kinds.values() for pool in g.values() for t in pool]
    assert not [t for t in canned if is_verse(t)]


def test_speak_sings_verse_and_reads_everything_else(monkeypatch):
    v = _bare_voice()
    v.speak("Opening Chrome for you.", "en")
    v.speak(POEM, "en")
    v.speak("\u266a Good night, sleep tight. \u266a", "en")
    v.speak("\u266a", "en")                                             # nothing left to say: nothing queued
    queued = [v.tts_q.get_nowait() for _ in range(3)]
    assert [(q[1], q[3]) for q in queued] == [("Opening Chrome for you.", None), (POEM, "sing"),
                                              ("Good night, sleep tight.", "sing")]
    assert v.tts_q.empty()
    monkeypatch.setattr(config, "SING", False)
    v.speak(POEM, "en")
    assert v.tts_q.get_nowait()[3] is None                              # [voice] sing = false


def test_gemini_engine_falls_back_to_the_edge_voice(monkeypatch):
    from core import tts
    v = _bare_voice()
    asked = []
    v._tts_online = lambda text, lang, path: asked.append("edge") or path

    monkeypatch.setattr(config, "TTS_ENGINE", "gemini")
    monkeypatch.setattr(tts.GEMINI, "synth", lambda text, out, voice=None, mode=None, model=None: asked.append(("gemini", mode)) or out)
    assert v._tts("Hello.", "en").endswith(tts.GEMINI_TAG) and asked == [("gemini", None)]

    asked.clear()                                                        # quota used up / offline: None
    monkeypatch.setattr(tts.GEMINI, "synth", lambda text, out, voice=None, mode=None, model=None: asked.append(("gemini", mode)) and None)
    assert v._tts("Hello.", "en").endswith(".mp3") and asked == [("gemini", None), "edge"]

    asked.clear()                                                        # cannot sing right now: read it instead
    v._tts(POEM, "en", "sing")
    assert asked == [("gemini", "sing"), ("gemini", None), "edge"]

    asked.clear()                                                        # edge engine: Gemini only to sing
    monkeypatch.setattr(config, "TTS_ENGINE", "edge")
    v._tts("Hello.", "en")
    v._tts(POEM, "en", "sing")
    assert asked == ["edge", ("gemini", "sing"), "edge"]


def test_gemini_audio_goes_through_rvc_only_when_rvc_is_her_voice(monkeypatch):
    from core.tts import GEMINI_TAG, Voice
    v = Voice.__new__(Voice)
    monkeypatch.setattr(config, "TTS_ENGINE", "gemini")
    v._rvc_convert = lambda src, dst: pytest.fail("a Gemini voice was sent through RVC")
    assert v._to_wav("C:/t/tts_7" + GEMINI_TAG) == "C:/t/tts_7" + GEMINI_TAG

    monkeypatch.setattr(config, "TTS_ENGINE", "edge")         # a sung line: converted into her RVC voice
    converted = []
    v._rvc_convert = lambda src, dst: converted.append((src, dst)) or True
    out = v._to_wav("C:/t/tts_8" + GEMINI_TAG)
    assert converted == [("C:/t/tts_8" + GEMINI_TAG, out)] and out != "C:/t/tts_8" + GEMINI_TAG


def test_gemini_quota_error_rests_only_that_model(monkeypatch, tmp_path):
    from core.tts import GeminiVoice
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GEMINI_SING_MODELS", ("full-model", "older-model"))
    monkeypatch.setattr(config, "GEMINI_TTS_MODEL", "lite-model")
    g = GeminiVoice()
    g._rest_file, g._wait = tmp_path / "rest.json", {}                   # never the real file
    calls = []

    def request(model, text, voice, style):
        calls.append((model, style, voice))
        if model == "full-model":
            raise RuntimeError("429 RESOURCE_EXHAUSTED. {'quotaValue': '10', 'retryDelay': '29005s'}")
        return GeminiVoice._wav(b"\x00\x01" * 24000)
    g._request = request
    out = str(tmp_path / "a_g.wav")

    assert g.synth(POEM, out, mode="sing") == out                        # full model refused → the older one sang
    assert [c[0] for c in calls] == ["full-model", "older-model"]
    assert calls[1][1] == config.GEMINI_SING_STYLE and calls[1][2] == config.GEMINI_TTS_VOICE
    assert g._wait["full-model"] - time.time() > 28000                   # it said when to come back

    calls.clear()
    assert g.synth(POEM, out, mode="sing") == out and [c[0] for c in calls] == ["older-model"]   # no wasted call
    calls.clear()
    assert g.synth("Hello.", out, voice="Leda") == out and calls == [("lite-model", config.GEMINI_TTS_STYLE, "Leda")]

    import soundfile as sf
    assert sf.info(out).samplerate == 24000 and sf.info(out).frames == 24000

    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    calls.clear()
    assert g.synth("Hello.", out) is None and not calls                  # no key: never calls out

    # a used-up quota is remembered by the next start of the program
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "voice_rest.json").write_text((tmp_path / "rest.json").read_text())
    assert GeminiVoice()._wait.get("full-model", 0) - time.time() > 28000


def test_instant_lines_are_kept_the_first_time_they_are_spoken(tmp_path):
    """With a Gemini voice nothing is pre-rendered at startup (that would eat the daily quota)."""
    import queue
    from core.tts import GEMINI_TAG, GeminiVoice
    v = _bare_voice()
    v.rvc_q, v._cache = queue.Queue(), {}
    keep = tmp_path / "kept.wav"
    v._keep = {("en", "On it."): str(keep)}
    made = []

    def fake_tts(text, lang, mode=None):
        path = tmp_path / f"line_{len(made)}{GEMINI_TAG}"
        path.write_bytes(GeminiVoice._wav(b"\x00\x20" * 12000))
        made.append((text, mode))
        return str(path)
    v._tts = fake_tts
    v._trim_silence = lambda path: path
    threading.Thread(target=v._tts_worker, daemon=True).start()
    v.speak("On it.", "en")
    v.speak("Something else entirely.", "en")
    v.rvc_q.get(timeout=3)
    v.rvc_q.get(timeout=3)
    assert keep.exists() and v._cache == {("en", "On it."): str(keep)} and not v._keep
    assert made == [("On it.", None), ("Something else entirely.", None)]


def test_startup_warmup_never_spends_a_gemini_request(monkeypatch):
    from core import tts
    v = _bare_voice()
    monkeypatch.setattr(config, "TTS_ENGINE", "gemini")
    monkeypatch.setattr(tts.GEMINI, "synth", lambda *a, **k: pytest.fail("warm-up used the Gemini quota"))
    v._tts_online = lambda text, lang, path: path
    assert v._tts("Sophia is ready.", "en", "warmup").endswith(".mp3")


def test_a_stuck_voice_request_is_abandoned(monkeypatch, tmp_path):
    """The SDK can sit on a refused request for minutes; she must fall back instead of going silent."""
    from core.tts import GeminiVoice
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    g = GeminiVoice()
    g._rest_file, g._wait = tmp_path / "rest.json", {}
    with pytest.raises(TimeoutError):
        g._within(0.2, time.sleep, 3)
    assert g._within(1, lambda a, b: a + b, 2, 3) == 5
    with pytest.raises(ValueError):
        g._within(1, int, "x")

    g._within = lambda seconds, fn, *args: (_ for _ in ()).throw(TimeoutError("no answer in 12 s"))
    t0 = time.time()
    assert g.synth("Hello.", str(tmp_path / "x_g.wav")) is None and time.time() - t0 < 1
    assert g._wait[config.GEMINI_TTS_MODEL] - time.time() > 3000          # left alone for an hour


def test_style_is_never_put_in_front_of_the_text_unless_the_model_demands_it():
    """The 'lite' voice model read a style sentence ALOUD when it was placed before the text."""
    from core.tts import GeminiVoice
    g = GeminiVoice()
    sent = []

    class Models:
        def generate_content_stream(self, model, contents, config):
            sent.append((model, contents))
            return iter(())
    g._client = type("C", (), {"models": Models()})()

    g._request_styled = lambda model, text, voice, style: b"styled"
    assert g._request("new-model", "Done.", "Sulafat", "warm") == b"styled" and not sent

    def refuses(model, text, voice, style):
        raise RuntimeError("400 Speech metadata is not supported for this model.")
    g._request_styled = refuses
    g._request("old-model", "Done.", "Sulafat", "Sing this softly")
    assert sent == [("old-model", "Sing this softly: Done.")] and "old-model" in g._prefix_style

    sent.clear()
    g._request("any-model", "Done.", "Sulafat", "")                      # no style: the text and nothing else
    assert sent == [("any-model", "Done.")]


def test_asked_to_sing_she_sings_one_piece(skills, commands):
    brain = FakeBrain()
    lines = ["The rain is soft tonight,", "the screen is glowing bright.", "I keep the hours for you,", "until the sky is blue."]
    brain.reply_stream_lines = lines

    def stream(user_text, lang, system_note=None, speaker=None, think=False, tools=None, on_tool_calls=None, verse=False):
        brain.asked.append({"note": system_note, "tools": bool(tools), "verse": verse})
        yield from lines
    brain.reply_stream = stream
    voice = RecordingVoice()
    reply = main._respond("sing me something", "en", brain, commands, Mem(), voice, None, None, skills, None, None, 1.0)
    assert reply == " ".join(lines)
    assert voice.said == [(" ".join(lines), "sing")], "the verse must be sung as ONE piece, not line by line"
    assert brain.asked[0]["verse"] and not brain.asked[0]["tools"]


def test_playing_music_is_not_a_request_to_sing(skills, commands):
    for text in ("play a song by daft punk", "open the song folder", "next track"):
        assert not main.SING_REQUEST.search(text), text
    for text in ("sing me something", "chante-moi une chanson", "recite a poem about rain"):
        assert main.SING_REQUEST.search(text), text
    voice = RecordingVoice()
    brain = FakeBrain()
    say("play daft punk", brain, skills, commands)
    assert ("play", "daft punk") in DONE and not brain.asked


# ───────────────────────────── interactivity: status, barge-in, games, vision, mood voice, world ─────────────────────────────
def test_status_priorities():
    s = main._status_of
    base = dict(deafened=False, muted=False, hearing=False, speaking=False, phase=None, away=False, attentive=False)
    assert s(**base) == ("background", None)
    assert s(**{**base, "attentive": True}) == ("attentive", None)
    assert s(**{**base, "away": True, "attentive": True}) == ("away", None)
    assert s(**{**base, "muted": True, "away": True}) == ("muted", None)
    assert s(**{**base, "phase": "thinking", "muted": True}) == ("thinking", None)
    assert s(**{**base, "phase": "working:open"}) == ("working", "open")
    assert s(**{**base, "phase": "working"}) == ("working", None)
    assert s(**{**base, "speaking": True, "phase": "thinking"}) == ("speaking", None)   # she talks while still thinking
    assert s(**{**base, "hearing": True, "speaking": True}) == ("hearing", None)        # his voice wins over hers
    assert s(**{**base, "deafened": True, "hearing": True}) == ("closed", None)         # ears closed beats everything
    assert set(main.STATUS_LABELS) >= {"closed", "muted", "background", "attentive", "hearing", "thinking",
                                       "working", "speaking", "away"}


def test_status_phase_follows_the_turn(skills, commands):
    seen = []

    class B(FakeBrain):
        def reply_stream(self, *a, **k):
            seen.append(main.SESSION.get("phase"))
            yield "Sure."
    main.respond("how was your day", "en", B(), commands, Mem(), None, skills=skills)
    assert seen == ["thinking"] and main.SESSION.get("phase") is None

    commands.slow = 0.4                                   # a slow action shows as "working"
    phases = []
    real = commands._play_youtube

    def play(song):
        phases.append(main.SESSION.get("phase"))
        return real(song)
    commands._play_youtube = play
    main.respond("play daft punk", "en", FakeBrain(), commands, Mem(), None, skills=skills)
    time.sleep(0.05)
    assert main.SESSION.get("phase") is None


class SpeakingVoice:
    current_text = "Mm, that sounds exhausting. Come sit for a minute."
    recent_texts = ["Hey, you're back.", "Mm, that sounds exhausting. Come sit for a minute."]
    last_spoken_end = 0.0


def test_barge_in_decision(monkeypatch):
    v = SpeakingVoice()
    assert main._is_barge_in("actually can you open chrome", v)
    assert main._is_barge_in("no wait, I meant spotify", v)
    assert not main._is_barge_in("come sit for a minute", v), "her own sentence coming back through the mic"
    assert not main._is_barge_in("exhausting come sit", v), "a fragment of what she is saying"
    assert not main._is_barge_in("hm", v), "one word is not enough to cut her off"
    monkeypatch.setattr(config, "BARGE_IN", False)
    assert not main._is_barge_in("actually can you open chrome", v)
    assert "wait" in config.STOP_WORDS and "hold on" in config.STOP_WORDS


def test_mood_changes_her_voice(monkeypatch):
    from core import tts
    monkeypatch.setattr(config, "TTS_RATE", "-6%")
    monkeypatch.setattr(config, "MOOD_VOICE", True)
    assert tts.mood_voice({"energy": 0.6, "warmth": 0.6, "frustration": 0.1}) == {"rate": 0, "pitch": 0}
    assert tts._edge_prosody() == ("-6%", "+0Hz")
    low = tts.mood_voice({"energy": 0.2, "warmth": 0.4, "frustration": 0.5})
    assert low["rate"] < 0 and low["pitch"] < 0
    assert tts._edge_prosody()[0] == f"{-6 + low['rate']:+d}%"
    high = tts.mood_voice({"energy": 0.95, "warmth": 0.9, "frustration": 0.0})
    assert high["rate"] > 0 and high["pitch"] > 0
    extreme = tts.mood_voice({"energy": 5, "warmth": 5, "frustration": -5})
    assert extreme == {"rate": 8, "pitch": 10}                     # never more than a nudge
    monkeypatch.setattr(config, "MOOD_VOICE", False)
    assert tts.mood_voice({"energy": 0.1}) == {"rate": 0, "pitch": 0}


def test_look_requests_route_to_vision(skills, commands):
    for line in ("look at this", "what's this error", "can you see my screen", "what's on my screen",
                 "what's wrong with this", "regarde ça"):
        DONE.clear()
        r = run(skills, commands, line)
        assert r.handled and r.name == "look", line
        assert DONE and DONE[0][0] == "look"
    DONE.clear()
    assert run(skills, commands, "what windows are open").name == "screen"     # a window list, no screenshot
    assert run(skills, commands, "look up the weather").name != "look"


def test_vision_off_never_looks(skills, commands, monkeypatch):
    monkeypatch.setattr(config, "VISION", False)
    r = run(skills, commands, "look at this")
    assert not (r.handled and r.name == "look")


def test_real_look_handler_without_connection(monkeypatch):
    """Default engine: she reads the screen locally and points; nothing readable → the window list."""
    from core import vision
    s = Skills.__new__(Skills)
    s.executive, s.memory, s.last_windows = None, None, []
    s._windows = lambda: [(1, "main.py - Code", "code")]
    monkeypatch.setattr(config, "VISION_ENGINE", "ocr")
    monkeypatch.setattr(vision, "read", lambda q: None)
    r = s._look("what's this error")
    assert r.name == "look" and "could not read" in r.note and "main.py" in r.note

    seen = {"text": "x = 1\n>> NameError: name 'foo' is not defined", "window": "code: main.py", "lines": 2,
            "target": {"text": "NameError: name 'foo' is not defined", "x": 0.1, "y": 0.5, "w": 0.3, "h": 0.02}}
    monkeypatch.setattr(vision, "read", lambda q: seen)
    r = s._look("what's this error")
    sent = [(m["type"], m.get("name")) for m in SENT]
    assert "NameError" in r.note and "pointing at this line" in r.note and ("gesture", "lean_in") in sent
    point = [m for m in SENT if m["type"] == "point_at"][-1]
    assert (point["x"], point["y"], point["w"], point["h"]) == (0.1, 0.5, 0.3, 0.02)

    SENT.clear()                                                # nothing worth pointing at: she just reads
    monkeypatch.setattr(vision, "read", lambda q: {**seen, "target": None})
    assert "pointing" not in s._look("look at this").note and not [m for m in SENT if m["type"] == "point_at"]

    monkeypatch.setattr(config, "VISION_ENGINE", "gemini")      # optional engine; local reading if Gemini cannot
    monkeypatch.setattr(vision, "look", lambda q, timeout=25.0: "A picture of a cat.")
    assert "picture of a cat" in s._look("what is this").note
    monkeypatch.setattr(vision, "look", lambda q, timeout=25.0: None)
    assert "NameError" in s._look("what is this").note


def test_vision_needs_a_key(monkeypatch):
    from core import vision
    importlib_reload = __import__("importlib").reload
    real = importlib_reload(vision)                           # the real function, not the test guard
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(real, "_screenshot_jpeg", lambda *a, **k: pytest.fail("screenshot taken without a key"))
    assert real.look("what is this") is None


# ── games ──
def _hand(fingers):
    """Synthetic 21-point hand, wrist at the bottom; fingers = which of index/middle/ring/little are stretched."""
    import numpy as np
    pts = np.zeros((21, 2))
    pts[0] = (100, 200)
    xs = {1: 70, 5: 80, 9: 100, 13: 120, 17: 135}
    for base in (1, 5, 9, 13, 17):
        pts[base] = (xs[base], 150)
    for finger, (pip, tip) in enumerate(((6, 8), (10, 12), (14, 16), (18, 20))):
        x = xs[(5, 9, 13, 17)[finger]]
        pts[pip] = (x, 125)
        pts[pip + 1] = (x, 110 if fingers[finger] else 140)
        pts[tip] = (x, 90 if fingers[finger] else 155)
    pts[2], pts[3], pts[4] = (75, 170), (70, 160), (68, 150)
    return pts


def test_hand_shapes():
    from core.games import hand_shape
    assert hand_shape(_hand([0, 0, 0, 0])) == "rock"
    assert hand_shape(_hand([1, 1, 1, 1])) == "paper"
    assert hand_shape(_hand([1, 1, 0, 0])) == "scissors"
    assert hand_shape(_hand([1, 0, 0, 0])) is None          # pointing: not a move
    assert hand_shape([[0, 0]] * 5) is None


def test_game_start_and_stop_phrases():
    g = _games_mod().Games()
    assert g.start("let's play 20 questions") == "twenty_questions" and g.secret
    assert g.start("can we play trivia") == "trivia"
    assert g.start("let's play rock paper scissors") == "rock_paper_scissors"
    assert g.start("wanna play a game?") in ("twenty_questions", "trivia", "word_chain", "guess_the_song")
    assert g.start("play daft punk") is None and g.start("let's play some music") is None
    assert _games_mod().STOP.search("stop the game") and _games_mod().STOP.search("on arrête")


def _games_mod():
    from core import games
    return games


def test_twenty_questions_keeps_the_secret_and_the_count():
    g = _games_mod().Games()
    g.start("let's play 20 questions")
    g.secret = "a penguin"
    note, ends = g.note("let's play 20 questions", first=True)
    assert "a penguin" in note and "Never say it" in note and not ends
    note, ends = g.note("is it an animal?")
    assert "question 1 of 20" in note and not ends
    note, ends = g.note("is it a penguin?")
    assert ends and "guessed it" in note
    g.start("let's play 20 questions")
    g.secret = "a guitar"
    g.note("x", first=True)
    for _ in range(19):
        assert not g.note("is it big?")[1]
    note, ends = g.note("is it red?")
    assert ends and "question 20" in note and "a guitar" in note
    g.start("let's play 20 questions")
    note, ends = g.note("I give up")
    assert ends and "gave up" in note


def test_word_chain_checks_his_word():
    g = _games_mod().Games()
    g.start("let's play word chain")
    g.note("x", first=True)
    g.last_her_word, g.used_words = "apple", ["apple"]      # pin the random opener for this test
    g.after_reply("We take turns... Let's begin with apple.")
    note, ends = g.note("elephant")
    assert not ends and "'t'" in note
    g.after_reply("Tiger, your turn.")
    note, ends = g.note("rabbit")
    assert not ends
    g.after_reply("Tomato!")
    note, ends = g.note("banana")                            # must start with "o"
    assert ends and "does not start with 'o'" in note


def test_trivia_scores_and_ends_after_five():
    g = _games_mod().Games()
    g.start("let's play trivia")
    g.note("x", first=True)
    for answer, reply in (("paris", "Correct. Next..."), ("1990", "Not quite. It was 1989."), ("mars", "Correct!"),
                          ("blue", "Correct.")):
        assert not g.note(answer)[1]
        g.after_reply(reply)
    assert g.score[0] == 3
    note, ends = g.note("everest")
    assert ends and "he had 3 correct" in note


def test_rock_paper_scissors_round_and_score(monkeypatch):
    games = _games_mod()
    g = games.Games()
    g.start("let's play rock paper scissors")
    monkeypatch.setattr(games.random, "choice", lambda seq: "scissors")
    mine, note = g.rps_round("rock")
    assert mine == "scissors" and "his win" in note and g.score == [1, 0]
    mine, note = g.rps_round("paper")
    assert "your win" in note and g.score == [1, 1]
    mine, note = g.rps_round(None)
    assert "could not see his hand" in note and g.score == [1, 1]


def test_game_turn_in_the_pipeline(skills, commands, monkeypatch):
    main.GAMES.stop()
    asked = []

    class B(FakeBrain):
        def reply_stream(self, user_text, lang, system_note=None, speaker=None, think=False, tools=None,
                         on_tool_calls=None, verse=False):
            asked.append({"note": system_note, "tools": bool(tools)})
            yield "I have something in mind."
    say("let's play 20 questions", B(), skills, commands)
    assert main.GAMES.kind == "twenty_questions" and "20 questions" in asked[-1]["note"] and not asked[-1]["tools"]
    say("open chrome", B(), skills, commands)               # inside a game this is a question, not a command
    assert ("open", "chrome") not in DONE and "question 1 of 20" in asked[-1]["note"]
    say("stop the game", B(), skills, commands)
    assert not main.GAMES.active
    say("open chrome", B(), skills, commands)
    assert ("open", "chrome") in DONE                         # back to normal


def test_rps_in_the_pipeline_uses_a_fresh_webcam_look(skills, commands, monkeypatch):
    main.GAMES.stop()

    class Eyes:
        looked = 0

        def look_now(self, timeout=3.0):
            Eyes.looked += 1
            return {"ok": True, "hand_shapes": [None, "paper"], "ts": time.time()}
    monkeypatch.setattr(main.SESSION, "eyes", Eyes())
    monkeypatch.setattr(_games_mod().random, "choice", lambda seq: "rock")
    brain = FakeBrain(text="Paper wraps rock. Fine, you win this one.")
    voice = RecordingVoice()
    voice.wait_until_done = lambda: None
    main._respond("let's play rock paper scissors", "en", brain, commands, Mem(), voice, None, None, skills, None, None, 1.0)
    assert Eyes.looked == 1 and voice.said[0][0].endswith("shoot!")
    assert "he showed paper, you played rock: his win" in brain.asked[-1]["note"]
    main.GAMES.stop()


def test_rps_without_webcam(skills, commands, monkeypatch):
    main.GAMES.stop()
    monkeypatch.setattr(main.SESSION, "eyes", None)
    brain = FakeBrain(text="I can't see you right now.")
    say("let's play rock paper scissors", brain, skills, commands)
    assert "webcam eyes are off" in brain.asked[-1]["note"] and not main.GAMES.active


def test_games_off(skills, commands, monkeypatch):
    main.GAMES.stop()
    monkeypatch.setattr(config, "GAMES", False)
    assert main._game_turn("let's play 20 questions", "en", None) is None


# ── world + executive ──
def test_world_new_events_and_quiet_media(monkeypatch):
    from core import perception, world as wmod
    w = wmod.World()
    fg = {"app": "valorant", "title": "VALORANT", "fullscreen": True, "category": "game"}
    monkeypatch.setattr(perception, "foreground", lambda: dict(fg))
    monkeypatch.setattr(perception, "idle_seconds", lambda: 1.0)
    monkeypatch.setattr(perception, "system", lambda: {"cpu": 1.0, "battery": None, "plugged": None})
    w.update(None)
    fg.update(app="code", title="main.py", fullscreen=False, category="work")
    assert "game_ended:valorant" in w.update(None)
    assert w.interruptible()
    fg.update(app="chrome", title="YouTube - lofi", category="media")
    w.update(None)
    assert not w.interruptible(), "she must stay quiet over a video"
    fg.update(app="code", category="work")
    w._activity_started = time.time() - 95 * 60
    w._last_active = time.time()
    assert "work_streak" in w.update(None)
    assert "work_streak" not in w.update(None)               # once per stretch


def test_greeting_remembers_last_time(tmp_path):
    import datetime
    from core.executive import Executive
    m = Memory(db_path=tmp_path / "e.db")
    now = datetime.datetime.now().isoformat(timespec="seconds")
    m.add_episode(now, now, "He was fixing the eye tracker's blink detection.", None, ["Taha"], "focused", "en", 1, 2)

    class Ego:
        state = {"agency": {"initiative": 0.5}}
    ex = Executive.__new__(Executive)
    ex.memory = m
    text = ex._last_time()
    assert "eye tracker" in text and "earlier today" in text and "ONE short question" in text
    ex.memory = Memory(db_path=tmp_path / "empty.db")
    assert ex._last_time() == ""


def test_executive_reacts_to_game_end_and_work_streak():
    from core.executive import Executive

    class World:
        state = {"foreground": {"app": "code"}, "part_of_day": "evening", "system": {}, "last_interaction_sec": 5}

        def interruptible(self):
            return True

        def prompt_text(self):
            return ""
    ex = Executive.__new__(Executive)
    ex.world, ex.voice, ex.memory = World(), None, None
    ex.enabled, ex.initiative, ex.last_fired, ex.reminders = True, 0.5, {}, []
    ex._lock, ex.user_speaking, ex.lang = threading.Lock(), (lambda: False), "en"
    fired = []
    ex._speak = lambda name, reason, lang: fired.append((name, reason))
    ex.tick(["game_ended:valorant"])
    assert fired[-1][0] == "after_game" and "valorant" in fired[-1][1]
    ex.tick(["work_streak"])
    assert fired[-1][0] == "work_checkin" and "code" in fired[-1][1]
    ex.tick(["game_ended:valorant"])
    assert len(fired) == 2                                     # cooldown: not twice in an hour


def test_word_chain_opener_is_known_and_checked():
    g = _games_mod().Games()
    g.start("let's play word chain")
    note, _ = g.note("let's play word chain", first=True)
    opener = g.last_her_word
    assert opener in _games_mod().OPENERS and f"'{opener}'" in note
    g.after_reply("We take turns with words. Let's begin with " + opener + ".")   # explanation: nothing read from it
    assert g.last_her_word == opener
    wrong = "zebra" if opener[-1] != "z" else "apple"
    note, ends = g.note(wrong)
    assert ends and f"does not start with '{opener[-1]}'" in note


def test_no_brain_she_apologises_instead_of_going_silent(skills, commands):
    class Down(FakeBrain):
        def reply_stream(self, *a, **k):
            raise ConnectionError("Gemini dropped and Ollama is not running")
            yield
    voice = RecordingVoice()
    reply = main._respond("how was your day", "en", Down(), commands, Mem(), voice, None, None, skills, None, None, 1.0)
    assert reply == main.BRAIN_DOWN["en"] and voice.said == [(main.BRAIN_DOWN["en"], "speak")]


# ───────────────────────────── batch 8: local reading, echo gate, sung riddles, sitting on windows ─────────────────────────────
def _line(text, y, x=40.0, w=None, h=20.0):
    return {"text": text, "x": x, "y": float(y), "w": float(w or 9 * len(text)), "h": h}


def test_vision_picks_the_line_to_point_at():
    from core import vision
    lines = [_line("def load(path):", 40), _line("    return json.loads(f.read())", 70),
             _line("Traceback (most recent call last):", 200), _line('File "main.py", line 4, in load', 230),
             _line("NameError: name 'json' is not defined", 260), _line("PS C:\\project>", 290)]
    assert vision.find_target(lines, "what's this error")["text"].startswith("NameError")
    assert vision.find_target(lines, "look at this")["text"].startswith("NameError")
    assert vision.find_target(lines, "what does the load function do")["text"] == "def load(path):"
    calm = [_line("Shopping list", 10), _line("milk and bread", 40), _line("call the dentist", 70)]
    assert vision.find_target(calm, "look at this") is None
    assert vision.find_target(calm, "what about the dentist")["text"] == "call the dentist"
    excerpt = vision._excerpt(lines, lines[4])
    assert ">> NameError" in excerpt and "Traceback" in excerpt
    assert len(vision._excerpt([_line("x" * 100, i * 20) for i in range(100)], None)) <= 1400


def test_vision_puts_split_lines_back_together():
    from core import vision
    parts = [_line("NameError:", 100, x=40, w=110), _line("name 'json' is not defined", 101, x=165, w=280),
             _line("other column", 100, x=1200, w=130), _line("next row", 130, x=40, w=90)]
    merged = vision._merge_rows(parts)
    assert [m["text"] for m in merged] == ["NameError: name 'json' is not defined", "other column", "next row"]
    assert merged[0]["x"] == 40 and merged[0]["w"] == 405


def test_vision_read_gives_screen_fractions(monkeypatch):
    from core import vision
    from PIL import Image
    monkeypatch.undo()                                          # the real functions, with the screen faked below
    monkeypatch.setattr(vision, "_grab", lambda: (Image.new("RGB", (2000, 1000)), (500, 200, 1500, 800), "code: main.py"))
    monkeypatch.setattr(vision, "_ocr", lambda img: [_line("all good here", 50), _line("ValueError: bad input", 100, x=100, w=300, h=20)]
                        if img.size == (1000, 600) else pytest.fail("she must read only the window he is using"))
    seen = vision.read("what's wrong")
    assert seen["window"] == "code: main.py" and seen["lines"] == 2
    assert seen["target"] == {"text": "ValueError: bad input", "x": 0.3, "y": 0.3, "w": 0.15, "h": 0.02}
    monkeypatch.setattr(vision, "_ocr", lambda img: (_ for _ in ()).throw(RuntimeError("no recogniser")))
    assert vision.read("what's wrong") is None


# ── her own voice from the speakers ──
def test_playback_reference_follows_what_she_plays():
    import numpy as np
    from core.tts import PlaybackRef
    ref = PlaybackRef()
    assert ref.level() == 0.0
    sr = 16000
    audio = np.concatenate([np.full(sr, 0.2, dtype=np.float32), np.zeros(sr, dtype=np.float32)])   # 1 s loud, 1 s silent
    ref.start(audio, sr)
    t0 = ref._t0
    assert abs(ref.level(t0 + 0.5) - 0.2) < 1e-3
    assert abs(ref.level(t0 + 1.3) - 0.2) < 1e-3, "the room still rings just after she stops"
    assert ref.level(t0 + 1.9) == 0.0 and ref.level(t0 + 5) == 0.0
    ref.start(audio, sr)
    ref._t0 = time.time() - 0.3
    ref.stop()                                                  # interrupted after 0.3 s
    assert ref.level(ref._t0 + 2.0) == 0.0


def test_echo_gate_ignores_her_voice_but_hears_him():
    import numpy as np
    from core.stt import EchoGate
    rng = np.random.default_rng(1)
    floor, coupling = 0.015, 0.5                                # loud speakers: half of her level reaches the mic

    def run(mic, ref):
        gate, over, starts = EchoGate(), 0, []
        for i, (m, r) in enumerate(zip(mic, ref)):
            thr = gate.threshold(float(m), float(r), floor)
            loud = thr is not None and m > thr
            over = over + 1 if loud else 0
            if loud and (r <= 1e-4 or over >= 3):
                starts.append(i)
        return starts, gate
    ref = np.full(200, 0.2)                                     # she talks for 10 s
    echo = coupling * ref * rng.uniform(0.3, 1.0, 200)          # her voice in the mic: up to 0.10, far above the floor
    assert (echo > floor).all()
    starts, gate = run(echo, ref)
    assert not starts, "her own voice from the speakers was taken for him"
    assert 0.4 < gate.gain <= 0.5

    him = echo.copy()
    him[100:130] += 0.3                                         # he talks over her, clearly louder
    starts, _ = run(him, ref)
    assert starts and 102 <= starts[0] <= 104, "he should be heard within 150-200 ms"

    quiet_ref = np.zeros(50)                                    # she is silent: the normal threshold, at once
    starts, _ = run(np.concatenate([np.full(10, 0.001), np.full(40, 0.05)]), quiet_ref)
    assert starts[0] == 10

    headphones, _ = run(np.concatenate([np.full(100, 0.0005), np.full(30, 0.03)]), np.full(130, 0.2))
    assert headphones and 102 <= headphones[0] <= 104           # nothing comes back: a normal voice still cuts in


def test_echo_check_tool_logic():
    import numpy as np
    from tools import echo_check
    ref = np.full(120, 0.2)
    mic = 0.5 * ref * np.linspace(0.5, 1.0, 120)
    assert echo_check.run_gate(mic, ref, 0.015) == []
    mic[60:90] += 0.4
    hits = echo_check.run_gate(mic, ref, 0.015)
    assert hits and 62 <= hits[0] <= 64


# ── guess the song: a sung riddle, never the real words ──
def test_guess_the_song_flow(monkeypatch):
    games = _games_mod()
    g = games.Games()
    monkeypatch.setattr(games.random, "choice", lambda seq: seq[0])
    assert g.start("let's play guess the song") == "guess_the_song"
    note, ends = g.note("let's play guess the song", first=True)
    title, artist, _ = games.SONGS[0]
    assert title in note and "own words" in note and "sing" in note and not ends
    assert g.pop_sing() and not g.pop_sing()                    # sung once
    note, _ = g.note("is it thriller?")
    assert "wrong" in note and "guess 1 of 3" in note and not g.pop_sing()
    note, _ = g.note("i think it's " + title.lower())
    assert "he got it" in note and g.score[0] == 1 and g.song is None
    note, _ = g.note("that was fun")
    assert "another one" in note and not g.pop_sing()
    note, _ = g.note("another one")
    assert g.song is not None and g.song[0] != title and g.pop_sing()      # a new song, not the same again
    for _ in range(2):
        g.note("no idea, madonna?")
    note, _ = g.note("still no idea, abba?")
    assert "third wrong guess" in note and g.song is None
    for t, a, pattern in games.SONGS:
        assert re.search(pattern, t, re.I), f"the pattern for {t} does not match its own title"


def test_sung_riddle_in_the_pipeline(skills, commands, monkeypatch):
    main.GAMES.stop()
    lines = ["A night of dancing on the floor,", "a story told and something more.", "A stranger's eyes, a sudden claim,",
             "a rhythm that became a name."]
    asked = []

    class B(FakeBrain):
        def reply_stream(self, user_text, lang, system_note=None, speaker=None, think=False, tools=None,
                         on_tool_calls=None, verse=False):
            asked.append({"note": system_note, "verse": verse})
            yield from (lines if verse else ["Not that one. It came out in the eighties."])
    voice = RecordingVoice()
    reply = main._respond("let's play guess the song", "en", B(), commands, Mem(), voice, None, None, skills, None, None, 1.0)
    assert asked[0]["verse"] and voice.said == [(" ".join(lines), "sing"), ("So, which song is it?", "speak")]
    assert reply.endswith("So, which song is it?")
    voice.said.clear()
    main._respond("is it africa?" if main.GAMES.song[0] != "Africa" else "is it imagine?", "en", B(), commands, Mem(),
                  voice, None, None, skills, None, None, 1.0)
    assert not asked[-1]["verse"] and voice.said[0][1] is None            # a clue is spoken, not sung
    main.GAMES.stop()


# ── sitting on windows ──
def test_sit_and_get_down_commands(skills, commands):
    for line in ("sit on this window", "come sit here", "sit down", "perch on the window", "assieds-toi"):
        SENT.clear()
        r = run(skills, commands, line)
        assert r.handled and r.name == "perch" and SENT[-1] == {"type": "perch_now"}, line
    for line in ("get down", "come down", "hop off", "descends"):
        SENT.clear()
        assert run(skills, commands, line).name == "perch" and SENT[-1] == {"type": "perch_off"}, line
    assert run(skills, commands, "sit tight and open chrome").name != "perch"
    assert "perch" in main.QUIET_ACTIONS and "perch" in main.PASSIVE


def test_sit_command_answers_with_a_short_line_and_no_action_animation(skills, commands):
    brain = FakeBrain()
    reply = say("sit on this window", brain, skills, commands)
    assert reply in main.ACKS["do"]["en"] and not brain.asked and not actions()


def test_avatar_reports_perching():
    import asyncio
    import json

    class Sock:
        def __init__(self, messages): self.messages = messages
        async def send(self, msg): pass
        def __aiter__(self): return self
        async def __anext__(self):
            if not self.messages:
                raise StopAsyncIteration
            return self.messages.pop(0)
    avatar.state["perched"] = False
    asyncio.run(avatar._handler(Sock([json.dumps({"type": "perch", "value": True})])))
    assert avatar.state["perched"] is True
    asyncio.run(avatar._handler(Sock([json.dumps({"type": "perch", "value": False})])))
    assert avatar.state["perched"] is False


def test_lock_screen_is_not_a_game(monkeypatch):
    from core import perception

    class Proc:
        def __init__(self, pid): pass
        def name(self): return "LockApp.exe"
    monkeypatch.setattr(perception.psutil, "Process", Proc)
    monkeypatch.setattr(perception.win32gui, "GetForegroundWindow", lambda: 1)
    monkeypatch.setattr(perception.win32gui, "GetWindowText", lambda h: "Windows Default Lock Screen")
    monkeypatch.setattr(perception.win32process, "GetWindowThreadProcessId", lambda h: (1, 99))
    monkeypatch.setattr(perception.win32gui, "GetWindowRect", lambda h: (0, 0, 2560, 1600))
    monkeypatch.setattr(perception.win32gui, "GetWindowLong", lambda h, i: 0)
    fg = perception.foreground()
    assert fg["category"] == "idle" and not fg["fullscreen"]


def test_window_rect_rules(monkeypatch):
    from core import perception as p
    g = p.win32gui
    monkeypatch.setattr(p, "screen_size", lambda: (2560, 1600))
    monkeypatch.setattr(g, "IsWindow", lambda h: True)
    monkeypatch.setattr(g, "IsWindowVisible", lambda h: True)
    monkeypatch.setattr(g, "IsIconic", lambda h: False)
    monkeypatch.setattr(g, "GetWindowPlacement", lambda h: (0, p.win32con.SW_SHOWNORMAL, 0, 0, 0))
    monkeypatch.setattr(g, "GetWindowRect", lambda h: (200, 300, 1400, 1100))
    assert p.window_rect(5) == {"l": 200, "t": 300, "r": 1400, "b": 1100}
    monkeypatch.setattr(g, "GetWindowPlacement", lambda h: (0, p.win32con.SW_SHOWMAXIMIZED, 0, 0, 0))
    assert p.window_rect(5) is None                                       # maximised: no edge to sit on
    monkeypatch.setattr(g, "GetWindowPlacement", lambda h: (0, p.win32con.SW_SHOWNORMAL, 0, 0, 0))
    monkeypatch.setattr(g, "IsIconic", lambda h: True)
    assert p.window_rect(5) is None                                       # minimised
    monkeypatch.setattr(g, "IsIconic", lambda h: False)
    monkeypatch.setattr(g, "GetWindowRect", lambda h: (0, 0, 2560, 1600))
    assert p.window_rect(5) is None                                       # fullscreen
    monkeypatch.setattr(g, "GetWindowRect", lambda h: (3000, 300, 4000, 900))
    assert p.window_rect(5) is None                                       # on another monitor
    monkeypatch.setattr(g, "IsWindow", lambda h: False)
    assert p.window_rect(5) is None and p.window_rect(None) is None       # closed


# ───────────────────────────── touch: instant lines, mood, games, memory ─────────────────────────────
class TouchVoice(RecordingVoice):
    """RecordingVoice + what main.Touch looks at: is she speaking, and interrupt()."""

    def __init__(self, speaking=False):
        super().__init__()
        self.is_speaking, self.interrupted = speaking, 0

    def interrupt(self):
        self.interrupted += 1
        self.is_speaking = False


def _ego(tmp_path):
    from core.ego import Ego
    return Ego(tmp_path / "ego.json")


def _toucher(tmp_path, **kw):
    import types
    voice = kw.pop("voice", None) or TouchVoice()
    executive = types.SimpleNamespace(busy=threading.Lock())
    t = main.Touch(_ego(tmp_path), voice, executive, kw.pop("listener", None), kw.pop("brain", None),
                   kw.pop("memory", None), kw.pop("on_interrupt", None))
    return t, voice, executive


def test_touch_lines_fit_her_mood_and_never_repeat():
    from core import touch
    calm = {"frustration": 0.1, "warmth": 0.6, "pride": 0.3}
    glad = dict(calm, warmth=0.85)
    stung = dict(calm, frustration=0.5, warmth=0.85)            # frustration wins over warmth
    assert (touch.tone_of(calm), touch.tone_of(glad), touch.tone_of(stung), touch.tone_of(None)) == \
        ("plain", "warm", "sharp", "plain")
    p = touch.Picker()
    for reaction in ("poke_head", "pet", "heart", "tickle"):
        sets = touch.LINES[reaction]
        assert p.pick(reaction, "en", glad) in sets["warm"]["en"]
        assert p.pick(reaction, "en", stung) in sets["sharp"]["en"]
        assert p.pick(reaction, "en", calm) in sets["plain"]["en"]
    assert p.pick("dizzy", "en", stung) in touch.LINES["dizzy"]["plain"]["en"]      # no mood set: the plain one
    assert p.pick("poke_head", "ary", calm) in touch.LINES["poke_head"]["plain"]["ar"]
    assert p.pick("poke_head", "fr", calm) in touch.LINES["poke_head"]["plain"]["fr"]
    assert p.pick("not_a_reaction", "en", calm) is None
    for reaction in touch.LINES:                                 # never the same line twice in a row
        for mood in (calm, glad, stung):
            said = [p.pick(reaction, "en", mood) for _ in range(25)]
            assert all(a != b for a, b in zip(said, said[1:])), (reaction, said[:4])
    # every reaction of the contract is known, and has English, French and Arabic lines
    contract = {"poke_head", "tickle", "hop", "pet", "annoyed", "dizzy", "high_five", "carried", "wake", "interrupt",
                "busy", "wobble", "pet_long", "pet_stop", "poke_back", "snub", "high_five_miss", "hand_hold", "thrown",
                "thrown_hard", "heart", "catch", "hair", "cheek", "shoulder", "arm", "chest", "feet", "dropped", "pinch"}
    assert contract == touch.KNOWN
    for reaction, by_lang in main.TOUCH_LINES.items():
        assert {"en", "fr", "ar"} <= set(by_lang), reaction
        for lines in by_lang.values():
            assert all(l and "!" not in l and "?" not in l and len(l) < 60 for l in lines), (reaction, lines)
    every = touch.all_lines(["en", "ary"])
    assert set(every) == {"en", "ar"} and "Ow." in every["en"] and len(every["en"]) > 80


def test_touch_plays_a_recorded_line_at_once_and_not_over_a_conversation(tmp_path, monkeypatch):
    from core import touch
    t, voice, executive = _toucher(tmp_path)
    t("poke_head")
    assert len(voice.said) == 1 and voice.said[0][1] == "cached"            # the instant path, not a synthesis
    assert voice.said[0][0] in main.TOUCH_LINES["poke_head"]["en"]
    assert any(m.get("type") == "mood" for m in SENT)                        # her posture follows
    t("tickle")
    assert len(voice.said) == 1                                              # too soon after the last line
    t.last_line_at = time.time() - 0.8
    t("tickle")
    assert len(voice.said) == 1                                              # 0.8 s: still too soon for a plain one
    t("dizzy")
    assert len(voice.said) == 2                                              # ...but not for an urgent one
    t.last_line_at = 0
    voice.is_speaking = True
    t("pet")
    assert len(voice.said) == 2                                              # she is talking: no line on top
    voice.is_speaking = False
    executive.busy.acquire()
    t("pet")
    assert len(voice.said) == 2                                              # she is answering him: silent
    t("busy")
    assert voice.said[-1][0] in main.TOUCH_LINES["busy"]["en"]               # the one line made for that moment
    executive.busy.release()
    t.last_line_at = 0
    before = dict(t.ego.state["affect"])
    t("made_up_reaction")
    assert len(voice.said) == 3 and t.ego.state["affect"] == before          # unknown: ignored safely
    monkeypatch.setattr(config, "MUTED", True, raising=False)
    t("pet")
    assert len(voice.said) == 3 and t.ego.state["touch"]["days"]             # muted: felt and counted, not said
    monkeypatch.setattr(config, "MUTED", False, raising=False)
    hearing = _toucher(tmp_path, listener=__import__("types").SimpleNamespace(speaking_now=True))
    hearing[0]("pet")
    assert hearing[1].said == []                                             # he is speaking: she stays quiet
    assert touch.LINE_GAP < 3.5 and touch.URGENT_GAP < touch.LINE_GAP


def test_a_poke_while_she_talks_stops_her(tmp_path):
    stopped = []
    t, voice, _ = _toucher(tmp_path, voice=TouchVoice(speaking=True), on_interrupt=lambda: stopped.append(1))
    t("interrupt")
    assert voice.interrupted == 1 and stopped == [1] and voice.said == []
    assert not t.ego.state["touch"]["days"]                                  # a stop button, not a touch
    t("interrupt")
    assert voice.interrupted == 1 and stopped == [1]                         # she was not talking: nothing to stop


def test_a_poke_during_a_game_asks_for_a_hint(tmp_path):
    brain, mem = FakeBrain(text="It is an animal."), Mem()
    t, voice, executive = _toucher(tmp_path, brain=brain, memory=mem)
    try:
        assert main.GAMES.start("let's play 20 questions") == "twenty_questions"
        secret = main.GAMES.secret
        t("poke_head")
        note = brain.asked[-1]["note"]
        assert "hint 1 of 3" in note and secret in note and "does not count" in note
        assert voice.said == [("It is an animal.", "speak")]                  # the brain's hint, no touch line
        assert mem.turns == [("assistant", "It is an animal.", 1.0)]
        assert main.GAMES.turns == 0 and not executive.busy.locked()         # not one of his twenty questions
        t("hop")                                                              # the skirt is not a hint button
        assert voice.said[-1][1] == "cached" and len(brain.asked) == 1
        t("cheek"); t("hair")
        assert "hint 3 of 3" in brain.asked[-1]["note"]
        t("tickle")
        assert "already had his three hints" in brain.asked[-1]["note"] and secret not in brain.asked[-1]["note"]
        # she is answering him: the poke is dropped, no second brain call on top
        executive.busy.acquire()
        n = len(brain.asked)
        t("poke_head")
        assert len(brain.asked) == n
        executive.busy.release()
        # each game words its own hint; rock paper scissors has none, so a poke is just a poke
        g = main.GAMES
        g.stop(); g.kind, g.started = "trivia", time.time()
        assert "without saying the answer" in g.hint_note() and "new question" in g.hint_note()
        g.stop(); g.kind, g.started, g.last_her_word = "word_chain", time.time(), "lemon"
        assert "'n'" in g.hint_note()
        g.stop(); g.kind, g.started = "guess_the_song", time.time()
        assert "no song is running" in g.hint_note() and g.hints == 0
        g.song = ("Imagine", "John Lennon", r"\bimagine\b")
        h = g.hint_note()
        assert "never say the title" in h and "not a wrong guess" in h and g.tries == 0
        g.stop(); g.kind, g.started = "rock_paper_scissors", time.time()
        assert g.hint_note() is None
        said = len(voice.said)
        t.last_line_at = 0
        t("poke_head")
        assert len(voice.said) == said + 1 and voice.said[-1][1] == "cached"
        g.stop()
        assert g.hint_note() is None                                          # no game: nothing to hint at
    finally:
        main.GAMES.stop()


def test_instant_lines_are_recorded_once_per_voice(tmp_path, monkeypatch):
    """Touch lines go through the real voice once, land in a folder keyed by the voice settings, and are
    then played straight from disk."""
    import queue
    from core import tts
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "TTS_ENGINE", "edge")
    monkeypatch.setattr(config, "RVC_ENABLED", True)

    def voice():
        v = _bare_voice()
        v.rvc_q, v.play_q, v._cache, v._keep = queue.Queue(), queue.Queue(), {}, {}
        v.ready, v.playing, v._rvc_ok, v.hold_background = threading.Event(), False, False, None
        v.ready.set()
        v.made = []

        def fake_tts(text, lang, mode=None):
            v.made.append(text)
            src = tmp_path / f"src_{len(v.made)}_{id(v)}.mp3"
            src.write_bytes(b"mp3")
            return str(src)
        v._tts = fake_tts
        v._rvc_convert = lambda src, dst, **kw: Path(dst).write_bytes(b"RIFFfake") > 0
        v._trim_silence = lambda path: path
        return v

    def wait(v, n):
        for _ in range(200):
            if len(v._cache) >= n:
                return
            time.sleep(0.02)

    lines = {"en": ["Ow.", "That tickles."]}
    v = voice()
    v.prepare_cached(lines, polite=True)
    wait(v, 2)
    assert sorted(v.made) == ["Ow.", "That tickles."] and v.has_cached("Ow.") and not v.has_cached("Ow.", "fr")
    files = sorted(tmp_path.glob("voice_cache/*.wav"))
    assert len(files) == 2
    v.say_cached("Ow.", "en")                                    # a hit: straight to the player, no synthesis
    assert v.play_q.get_nowait()[1] == v._cache[("en", "Ow.")] and v.tts_q.empty()

    again = voice()                                              # next start: nothing is rendered again
    again.prepare_cached(lines, polite=True)
    wait(again, 2)
    assert again.made == [] and len(again._cache) == 2

    monkeypatch.setattr(config, "RVC_PITCH", config.RVC_PITCH + 2)    # a new voice setting: its own recordings
    changed = voice()
    changed.prepare_cached(lines, polite=True)
    wait(changed, 2)
    assert sorted(changed.made) == ["Ow.", "That tickles."] and len(list(tmp_path.glob("voice_cache/*.wav"))) == 4

    # a line that was never prepared: said the normal way once, kept, instant from then on
    miss = voice()
    miss.say_cached("Boing.", "en")
    assert miss.tts_q.get_nowait()[1] == "Boing." and miss.play_q.empty()
    made = tmp_path / "made.wav"
    made.write_bytes(b"RIFFreal")
    miss._keep_spoken("x.mp3", str(made), "Boing.")
    assert not miss.has_cached("Boing.")                         # the voice model did not confirm: not kept
    miss._rvc_ok = True
    miss._keep_spoken("x" + tts.OFFLINE_TAG, str(made), "Boing.")
    assert not miss.has_cached("Boing.")                         # the offline voice is never kept as hers
    miss._keep_spoken("x.mp3", str(made), "Boing.")
    assert miss.has_cached("Boing.") and Path(miss._cache[("en", "Boing.")]).read_bytes() == b"RIFFreal"
    miss.say_cached("Boing.", "en")
    assert miss.play_q.get_nowait()[2] == "Boing." and miss.tts_q.empty()

    # polite rendering waits while a conversation is going on
    monkeypatch.setattr(config, "RVC_PITCH", config.RVC_PITCH + 5)
    busy = voice()
    talking = [True]
    busy.hold_background = lambda: talking[0]
    busy.prepare_cached(lines, polite=True)
    time.sleep(0.6)
    assert busy.made == []
    talking[0] = False
    wait(busy, 2)
    assert len(busy.made) == 2

    # a recorded line carries no mood: it is replayed in every mood
    monkeypatch.setattr(config, "TTS_RATE", "-6%")
    monkeypatch.setitem(tts.PROSODY, "rate", 5)
    monkeypatch.setitem(tts.PROSODY, "pitch", 7)
    assert tts._edge_prosody() == ("-1%", "+7Hz")
    tts._KEPT.on = True
    try:
        assert tts._edge_prosody() == ("-6%", "+0Hz")
    finally:
        tts._KEPT.on = False


def test_touch_history_is_remembered_and_reaches_the_brain(tmp_path):
    import datetime
    from core.ego import Ego, TOUCH_DAYS_KEPT
    e = _ego(tmp_path)
    assert e.touch_text() == "" and "touch on screen" not in e.inner_state_text()
    for r in ("poke_head", "hair", "tickle", "pet", "pet_long", "pet_stop", "high_five", "interrupt", "whatever"):
        e.on_touch(r)
    now = time.time()
    for _ in range(40):
        e._log_touch("poke_head", now - 86400)
    text = e.touch_text()
    assert "today he poked her 3 times" in text and "petted her head 1 time" in text and "high-fived her 1 time" in text
    assert "yesterday he poked her 40 times" in text
    assert "touch on screen: today he poked her 3 times" in e.inner_state_text()        # the brain sees it
    e.state["touch"]["last"]["pet"] = now - 6 * 86400
    del e.state["touch"]["days"][datetime.date.today().isoformat()]["pet"]
    assert "he has not petted her head for 6 days" in e.touch_text()
    e.save()
    assert Ego(tmp_path / "ego.json").touch_text() == e.touch_text()                    # survives a restart
    for d in range(30):
        e._log_touch("pet", now - d * 86400)
    assert len(e.state["touch"]["days"]) == TOUCH_DAYS_KEPT                             # old days are dropped

    # what the touches do to her mood
    def after(*reactions):
        x = Ego(tmp_path / f"ego_{'_'.join(reactions)}.json")
        base = dict(x.state["affect"])
        for r in reactions:
            x.on_touch(r)
        return {k: x.state["affect"][k] - base[k] for k in base}
    assert after("pet_long")["warmth"] > after("pet")["warmth"] > 0
    assert after("thrown_hard")["frustration"] > after("annoyed")["frustration"] > after("poke_back")["frustration"] > 0
    assert after("heart")["warmth"] > 0 and after("high_five")["warmth"] > 0 and after("hand_hold")["warmth"] > 0
    assert after("high_five_miss")["warmth"] < 0
    assert all(abs(v) < 1e-9 for v in after("whatever", "interrupt").values())


# ───────────────────────────── a file dropped onto her ─────────────────────────────
def _drop(tmp_path, paths=None, text=None, **kw):
    voice = kw.pop("voice", None) or TouchVoice()
    brain = kw.pop("brain", None) or FakeBrain()
    line = main.take_drop(paths or [], text, _ego(tmp_path), voice, brain=brain, memory=Mem(), **kw)
    return line, voice, brain


def test_a_dropped_file_stays_in_her_hands(tmp_path, skills, commands):
    from core import handed
    notes = tmp_path / "meeting_notes-v2.txt"
    notes.write_text("Budget meeting. The launch moves to March. Karim owns the demo.", encoding="utf-8")
    line, voice, brain = _drop(tmp_path, [str(notes)])
    assert line == "meeting notes v2, a text file. Want me to open it, read it, or summarise it?"
    assert voice.said == [(line, "speak")] and brain.noted[-1][1] == line and "meeting_notes-v2.txt" in brain.noted[-1][0]
    assert handed.HANDS.current()["path"] == str(notes)

    brain = FakeBrain(text="It moves the launch to March.")
    say("okay, summarise it for me", brain, skills, commands)
    note = brain.asked[-1]["note"]
    assert "The launch moves to March" in note and "Summarise it" in note and not brain.asked[-1]["tools"]
    say("what does the document say about Karim", brain, skills, commands)
    assert "Karim owns the demo" in brain.asked[-1]["note"] and "Answer what he asked" in brain.asked[-1]["note"]

    say("how are things going with you today", brain, skills, commands)      # small talk: she still holds it
    assert "still holding the file 'meeting_notes-v2.txt'" in brain.asked[-1]["note"]

    reply = say("open it", brain, skills, commands)
    assert DONE[-1] == ("startfile", str(notes)) and reply in main.ACKS["do"]["en"]      # done, no brain needed
    assert ("handed_open", "start") not in actions()

    say("what's this error", brain, skills, commands)                        # about the screen, not the file
    assert DONE[-1][0] == "look"

    for _ in range(handed.HOLD_TURNS):                                        # a few turns later she has put it down
        say("tell me something nice", brain, skills, commands)
    assert handed.HANDS.current() is None and brain.asked[-1]["note"] is None
    say("read it", brain, skills, commands)
    assert brain.asked[-1]["note"] is None


def test_what_she_can_and_cannot_read(tmp_path, monkeypatch, skills, commands):
    import zipfile
    from core import handed, vision
    brain = FakeBrain()

    def ask(sentence="read it"):
        say(sentence, brain, skills, commands)
        return brain.asked[-1]["note"]

    # right after the drop a bare "what is this" means the thing she holds
    code = tmp_path / "tool.weird"
    code.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
    _drop(tmp_path, [str(code)])
    assert "alpha = 1" in ask("what is this") and "Tell him what it is" in brain.asked[-1]["note"]

    # a long file: the beginning and the end, within the budget
    long = tmp_path / "long.log"
    long.write_text("START " + "x" * 60000 + " THE END", encoding="utf-8")
    _drop(tmp_path, [str(long)])
    note = ask()
    assert "START" in note and "THE END" in note and "[...]" in note and "skimmed" in note
    assert len(note) < handed.BUDGET + 900

    # Word documents are read from their own zip, no library needed
    docx = tmp_path / "letter.docx"
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", "<w:document><w:body><w:p><w:r><w:t>Dear Sir,</w:t></w:r></w:p>"
                                         "<w:p><w:r><w:t>Tom &amp; Jerry agree.</w:t></w:r></w:p></w:body></w:document>")
    _drop(tmp_path, [str(docx)])
    assert "Dear Sir,\nTom & Jerry agree." in ask("summarise the document")

    # a picture goes through the local text recognition (no screenshot, nothing uploaded)
    from PIL import Image
    png = tmp_path / "shot.png"
    Image.new("RGB", (40, 20), "white").save(png)
    monkeypatch.setattr(vision, "_ocr", lambda img: [{"text": "TypeError: x is None"}, {"text": "line 12"}])
    line, _, _ = _drop(tmp_path, [str(png)])
    assert "a picture" in line
    assert "TypeError: x is None\nline 12" in ask() and "small mistakes" in brain.asked[-1]["note"]
    monkeypatch.setattr(vision, "_ocr", lambda img: [])
    _drop(tmp_path, [str(png)])
    assert "no readable text" in ask() and "Its content" not in brain.asked[-1]["note"]

    # things she cannot read: she says why, and can still open them
    blob = tmp_path / "data.bin"
    blob.write_bytes(bytes(range(256)) * 20)
    _drop(tmp_path, [str(blob)])
    assert "cannot read this kind of file (.bin)" in ask()
    monkeypatch.setattr(handed, "MAX_BYTES", 100)
    _drop(tmp_path, [str(long)])
    assert "too big to read" in ask()
    monkeypatch.setattr(handed, "MAX_BYTES", 25 * 1024 * 1024)
    gone = tmp_path / "gone.txt"
    gone.write_text("soon deleted", encoding="utf-8")
    _drop(tmp_path, [str(gone)])
    gone.unlink()
    assert "not there any more" in ask()
    bad = tmp_path / "broken.pdf"                                  # a broken PDF is refused politely
    bad.write_bytes(b"%PDF-1.4 not really a pdf")
    _drop(tmp_path, [str(bad)])
    assert "PDF" in ask() and "Its content" not in brain.asked[-1]["note"]

    # a program is never started by voice: she shows it in its folder instead
    bat = tmp_path / "setup.bat"
    bat.write_text("echo hi", encoding="utf-8")
    _drop(tmp_path, [str(bat)])
    say("open it", brain, skills, commands)
    assert DONE[-1] == ("reveal", str(bat)) and ("startfile", str(bat)) not in DONE
    assert "did not run it" in brain.asked[-1]["note"]

    # a folder, several files, text, a link, nothing
    line, _, _ = _drop(tmp_path, [str(tmp_path)])
    assert line.startswith("The folder ") and "tool.weird" in ask("what is in the folder")
    line, _, _ = _drop(tmp_path, [str(code), str(long), str(docx)])
    assert line.startswith("3 files. I am holding the first one, tool")
    assert "He dropped 3 files" in ask()
    line, _, _ = _drop(tmp_path, text="Remember to water the plants on Friday.")
    assert line.startswith("Some text.") and "water the plants" in ask("read it to me")
    say("open it", brain, skills, commands)
    assert "nothing to open" in brain.asked[-1]["note"]
    line, _, _ = _drop(tmp_path, text="https://example.org/page?x=1")
    assert line == "A link to example.org. Want me to open it?"
    say("open it", brain, skills, commands)
    assert DONE[-1] == ("url", "https://example.org/page?x=1")
    assert "cannot read web pages" in ask("read it")
    handed.HANDS.release()
    assert _drop(tmp_path, ["C:/no/such/file.txt", "relative.txt", 5])[0] is None
    assert _drop(tmp_path, text="   ")[0] is None and handed.HANDS.current() is None

    # French and Darija offers; "never mind" puts it down
    _drop(tmp_path, [str(code)])
    assert handed.HANDS.offer("fr").endswith("Je l'ouvre, je le lis ou je le résume ?")
    assert handed.HANDS.offer("ary").startswith("tool.")
    say("never mind", brain, skills, commands)
    assert handed.HANDS.current() is None


def test_she_takes_a_file_quietly_in_mid_conversation_and_games_come_first(tmp_path, skills, commands):
    import types
    from core import handed
    f = tmp_path / "plan.md"
    f.write_text("# Plan\nShip on Monday.", encoding="utf-8")
    line, voice, brain = _drop(tmp_path, [str(f)], voice=TouchVoice(speaking=True))
    assert line and voice.said == [] and brain.noted                         # she is talking: no line, but she knows
    busy = types.SimpleNamespace(busy=threading.Lock())
    busy.busy.acquire()
    assert _drop(tmp_path, [str(f)], executive=busy)[1].said == []
    assert _drop(tmp_path, [str(f)], listener=types.SimpleNamespace(speaking_now=True))[1].said == []
    try:
        say("let's play 20 questions", brain, skills, commands)
        say("can you read it", brain, skills, commands)                      # a game turn, not the file
        assert "20 questions" in brain.asked[-1]["note"] and "Ship on Monday" not in brain.asked[-1]["note"]
    finally:
        main.GAMES.stop()
    assert handed.HANDS.current() is not None


def test_avatar_passes_touches_and_drops_on(monkeypatch):
    import asyncio
    import json
    got, done = [], threading.Event()

    class Socket:
        def __init__(self, messages):
            self.messages = messages

        async def send(self, m):
            pass

        def __aiter__(self):
            async def gen():
                for m in self.messages:
                    yield m
            return gen()

    monkeypatch.setattr(avatar, "on_touch", lambda r: got.append(("touch", r)))
    monkeypatch.setattr(avatar, "on_drop", lambda paths, text: (got.append(("drop", paths, text)), done.set()))
    monkeypatch.setattr(avatar, "_mood", None)
    asyncio.run(avatar._handler(Socket([
        json.dumps({"type": "touch", "reaction": "pet_long"}),
        "not json at all",
        json.dumps({"type": "drop", "paths": "C:/x.txt"}),                    # malformed: paths must be a list
        json.dumps({"type": "drop", "paths": ["C:/a.txt", 7, "C:/b.txt"], "text": None}),
    ])))
    done.wait(2)
    time.sleep(0.05)
    assert ("touch", "pet_long") in got
    assert ("drop", ["C:/a.txt", "C:/b.txt"], None) in got


# ───────────────────── audit fixes: microphone, playback timing, processes, idle clock ─────────────────────
class FakeInput:
    """Stands for sounddevice.InputStream in callback mode: the test feeds the blocks itself."""

    def __init__(self, device, callback):
        self.device, self.callback, self.started, self.closed = device, callback, False, False

    def start(self):
        self.started = True

    def abort(self):
        pass

    def close(self):
        self.closed = True

    def feed(self, level: float, blocks: int = 1):
        import numpy as np
        for _ in range(blocks):
            self.callback(np.full((800, 1), level, dtype=np.float32), 800, None, None)


def _ears(open_stream=None):
    """A Listener without the speech models: just what record_utterance needs."""
    from core import stt
    made = []

    def factory(device, callback):
        made.append(FakeInput(device, callback))
        return made[-1]
    ears = stt.Listener.__new__(stt.Listener)
    ears.start_rms, ears.speaking_now, ears.attentive, ears.last_speech_start = 0.02, False, True, 0.0
    ears.echo_level, ears.echo_gate = None, stt.EchoGate()
    ears.mic = stt.Mic(open_stream or factory)
    return ears, made       # in these tests timeout=-1 means "give up at the first quiet block" (no real waiting)


def test_a_dead_microphone_never_leaves_her_hearing_him(monkeypatch):
    ears, made = _ears()
    ears.mic.STALL_SEC = 0.05
    assert ears.mic.ensure() and made[0].started
    made[0].feed(0.3, 4)                         # he starts talking... and the headset is unplugged
    assert ears.record_utterance(timeout=5) is None
    assert ears.speaking_now is False            # before: stuck True for good (touch, initiative, cache all waited on it)
    assert [m["type"] for m in SENT] == ["listening", "listening_done"]
    assert made[0].closed and not ears.mic.is_open
    # the next call connects again by itself, and works
    assert ears.mic.ensure() and len(made) == 2 and ears.mic.opened == 2
    made[1].feed(0.0, 3)
    assert ears.record_utterance(timeout=-1) is None and ears.speaking_now is False


def test_one_microphone_stream_serves_every_recording():
    import numpy as np
    ears, made = _ears()
    assert ears.mic.ensure()
    for _ in range(3):                           # the barge-in loop: one short recording after another
        made[0].feed(0.0, 2)
        assert ears.record_utterance(timeout=-1) is None
    assert len(made) == 1 and ears.mic.opened == 1 and not made[0].closed
    # what piled up while she was busy: only the last half second is still used
    made[0].feed(0.0, 40)
    ears.mic.begin()
    assert ears.mic._q.qsize() == 10
    # a whole utterance (arriving while she listens), with the pre-roll in front of it
    def he_speaks():
        time.sleep(0.05)
        made[0].feed(0.3, 12)
        made[0].feed(0.0, int(config.VAD_SILENCE_SEC / 0.05) + 2)
    threading.Thread(target=he_speaks, daemon=True).start()
    audio = ears.record_utterance(timeout=1)
    assert audio is not None and len(audio) >= 12 * 800 and float(np.abs(audio).max()) > 0.2
    assert [m["type"] for m in SENT] == ["listening", "listening_done"] and ears.speaking_now is False
    # ears closed: the microphone is really let go, and comes back on the next recording
    ears.release()
    assert made[0].closed and not ears.mic.is_open
    # the queue never grows without limit while nobody reads
    assert ears.mic.ensure()
    made[1].feed(0.0, 400)
    assert ears.mic._q.qsize() == int(ears.mic.QUEUE_SEC / ears.mic.BLOCK_SEC)


def test_no_microphone_at_all_waits_instead_of_spinning(monkeypatch):
    from core import stt
    tries, naps = [], []

    def broken(device, callback):
        tries.append(device)
        raise OSError("no input device")
    monkeypatch.setattr(config, "MIC_DEVICE", 3)
    monkeypatch.setattr(stt.time, "sleep", lambda s: naps.append(s))
    ears, _ = _ears(open_stream=broken)
    assert ears.record_utterance(timeout=1) is None
    assert tries == [3, None]                    # the chosen device, then Windows' default one
    assert ears.record_utterance(timeout=1) is None and ears.record_utterance(timeout=1) is None
    assert tries == [3, None] and len(naps) == 2 and all(0 < n <= 1.0 for n in naps)   # waited, did not hammer
    assert ears.speaking_now is False and SENT == []


def test_echo_reference_is_asked_for_the_moment_the_block_was_captured():
    ears, made = _ears()
    asked = []
    ears.echo_level = lambda at=None: asked.append(at) or 0.0
    assert ears.mic.ensure()
    made[0].feed(0.0, 2)
    ears.record_utterance(timeout=-1)
    assert asked and all(isinstance(a, float) and abs(a - time.time()) < 5 for a in asked)
    ears.echo_level = lambda: 0.0                # an older "how loud now" function still works
    made[0].feed(0.0, 2)
    assert ears.record_utterance(timeout=-1) is None


class FakeOutput:
    """Stands for sounddevice.OutputStream: takes each block in real time and reports a fixed delay."""

    def __init__(self, sr, latency, on_write=None):
        self.sr, self.latency, self.on_write = sr, latency, on_write
        self.writes, self.aborted, self.stopped = [], False, False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.stopped = True

    def write(self, seg):
        self.writes.append(time.time())
        time.sleep(len(seg) / self.sr)
        if self.on_write:
            self.on_write(len(self.writes))

    def abort(self):
        self.aborted = True


def _player(tmp_path, monkeypatch, seconds=0.3, latency=0.15, on_write=None):
    import numpy as np
    import soundfile as sf
    from core import tts
    sr = 8000
    t = np.arange(int(sr * seconds)) / sr
    wav = tmp_path / "line.wav"
    sf.write(str(wav), (0.2 * np.sin(2 * np.pi * 500 * t)).astype(np.float32), sr)
    voice = tts.Voice.__new__(tts.Voice)
    voice.playing, voice.current_text, voice.interrupt_flag, voice.last_spoken_end = False, "", False, 0.0
    out = FakeOutput(sr, latency, on_write)
    voice._open_output = lambda rate, block: out
    stamped = []
    monkeypatch.setattr(avatar, "send", lambda m: stamped.append((time.time(), m)))
    return voice, out, stamped, str(wav)


def test_her_mouth_waits_for_the_sound_and_speak_done_ends_the_sentence(tmp_path, monkeypatch):
    voice, out, stamped, wav = _player(tmp_path, monkeypatch)
    voice._play(wav, "Timing.")
    kinds = [m["type"] for _, m in stamped]
    assert kinds[0] == "speak" and kinds[-1] == "speak_done" and kinds.count("speak_done") == 1
    live = [(t, m) for t, m in stamped if m["type"] == "lipsync" and m["level"] > 0]
    assert len(live) == len(out.writes)                       # one message per block of sound
    # each message leaves when its block is HEARD: the write time plus the device's delay
    late = [t - w for (t, _), w in zip(live, out.writes)]
    assert min(late) >= 0.15 - 0.005 and max(late) < 0.15 + 0.08, late
    assert all(len(m["bands"]) == 3 and m["bands"][0] > 0.9 for _, m in live[1:-1])   # a 500 Hz tone: the low band
    assert stamped[-2][1] == {"type": "lipsync", "amplitude": 0.0, "level": 0.0, "bands": [0.0, 0.0, 0.0]}
    assert out.stopped and not out.aborted and voice.playing is False
    # speak_done comes after the last block has sounded, not when it was handed to the sound card
    assert stamped[-1][0] >= out.writes[-1] + 0.15 - 0.005


def test_an_interrupted_sentence_is_cut_at_once_and_still_reports_speak_done(tmp_path, monkeypatch):
    voice, out, stamped, wav = _player(tmp_path, monkeypatch, seconds=1.0,
                                       on_write=lambda n: n == 4 and setattr(voice, "interrupt_flag", True))
    t0 = time.time()
    voice._play(wav, "A long sentence.")
    kinds = [m["type"] for _, m in stamped]
    assert len(out.writes) == 4 and out.aborted and time.time() - t0 < 0.5     # not the whole second
    assert "stop_anim" in kinds and kinds.count("speak_done") == 1 and kinds[-1] == "speak_done"
    assert voice.playing is False and voice.current_text == ""


def test_lip_message_tells_vowels_from_hiss():
    import numpy as np
    from core.tts import LIP_BLOCK_SEC, lip_message
    sr = 40000
    t = np.arange(int(sr * LIP_BLOCK_SEC)) / sr

    def tone(hz):
        return (0.1 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    assert lip_message(tone(500), sr)["bands"] == [1.0, 0.0, 0.0]
    assert lip_message(tone(2000), sr)["bands"] == [0.0, 1.0, 0.0]
    assert lip_message(tone(4500), sr)["bands"] == [0.0, 0.0, 1.0]
    mixed = lip_message(tone(500) + tone(4500), sr)
    assert abs(sum(mixed["bands"]) - 1) < 0.01 and mixed["bands"][1] < 0.05 and 0 < mixed["amplitude"] <= 1
    silent = lip_message(np.zeros(len(t), dtype=np.float32), sr)
    assert silent["bands"] == [0.0, 0.0, 0.0] and silent["amplitude"] == 0.0
    assert 20 <= 1 / LIP_BLOCK_SEC <= 40                                        # messages per second


def test_thinking_ends_when_her_first_word_sounds(monkeypatch):
    import types

    def done():
        return [m for m in SENT if m.get("type") == "thinking_done"]
    main._end_thinking(None)                                  # muted: at once
    assert len(done()) == 1
    main._end_thinking(types.SimpleNamespace(is_speaking=False, playing=False))   # nothing to say: at once
    assert len(done()) == 2
    voice = types.SimpleNamespace(is_speaking=True, playing=False)   # words ready, voice still being made
    main._end_thinking(voice)
    time.sleep(0.15)
    assert len(done()) == 2                                   # she keeps her thinking pose meanwhile
    voice.playing = True                                      # first sound
    time.sleep(0.2)
    assert len(done()) == 3
    stuck = types.SimpleNamespace(is_speaking=True, playing=False)   # the voice never comes: not for ever
    main._end_thinking(stuck, patience=0.1)
    time.sleep(0.3)
    assert len(done()) == 4


def test_idle_clock_survives_the_tick_counter_wrapping():
    import ctypes
    from core import perception

    def signed(v):
        return ctypes.c_int(v).value                          # how ctypes hands GetTickCount over
    assert perception._tick_gap(signed(0x90000000), 0x90000000 - 5000) == 5000   # after 24.9 days of uptime
    assert perception._tick_gap(100, 0xFFFFFFFF - 99) == 200                     # across the 49.7 day wrap
    assert perception._tick_gap(5000, 2000) == 3000
    assert perception.idle_seconds() >= 0.0


def test_children_are_tied_to_her_and_stopped_with_her(tmp_path, monkeypatch):
    import asyncio
    import subprocess
    from core import procs
    # a real, harmless child: tied on Windows, and stop() ends it (twice is fine)
    child = procs.launch([sys.executable, "-c", "import time; time.sleep(30)"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert child in procs._owned and child.poll() is None
    if os.name == "nt":
        assert procs._job_handle() and procs.adopt(child) in (True, False)
    procs.stop(child)
    assert child.poll() is not None and child not in procs._owned
    procs.stop(child)
    procs.stop(None)
    # the avatar: Electron itself when installed, npm otherwise; nothing at all when it is switched off
    launched = []
    monkeypatch.setattr(avatar, "_serve", lambda: asyncio.sleep(0))
    monkeypatch.setattr(procs, "launch", lambda args, **kw: launched.append((args, kw)) or "proc")
    monkeypatch.setattr(procs, "stop", lambda p, wait=2.0: launched.append(("stop", p)))
    monkeypatch.setattr(config, "AVATAR_DIR", tmp_path)
    monkeypatch.setattr(config, "LAUNCH_AVATAR", False)
    avatar.start()
    assert launched == []
    monkeypatch.setattr(config, "LAUNCH_AVATAR", True)
    monkeypatch.setenv("ELECTRON_RUN_AS_NODE", "1")
    avatar.start()
    assert launched[0][0][-1] == "start" and "npm" in launched[0][0][0]
    assert "ELECTRON_RUN_AS_NODE" not in launched[0][1]["env"] and "shell" not in launched[0][1]
    exe = tmp_path / "node_modules" / "electron" / "dist" / "electron.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    avatar.start()
    assert launched[1][0] == [str(exe), "."] and launched[1][1]["cwd"] == str(tmp_path)
    avatar.stop()
    assert launched[-1] == ("stop", "proc") and avatar._proc is None
    avatar.stop()                                             # nothing launched any more: harmless
    time.sleep(0.1)


# ───────────────────────────── choreography: the PC acts when her hand lands ─────────────────────────────
class _FakeSocket:
    """An avatar connection that says the given things and hangs up."""

    def __init__(self, messages):
        self.messages = messages

    async def send(self, message):
        pass

    def __aiter__(self):
        async def said():
            for m in self.messages:
                yield m
        return said()


def _connected(monkeypatch):
    """Make the bridge believe an avatar is connected (avatar.send is already a recorder)."""
    import types
    monkeypatch.setattr(avatar, "_clients", {object()})
    monkeypatch.setattr(avatar, "_loop", types.SimpleNamespace(is_closed=lambda: False))


def test_choreograph_never_waits_without_an_avatar(monkeypatch):
    t0 = time.time()
    assert avatar.choreograph("close", {"l": 0, "t": 0, "r": 800, "b": 600}) == 0
    assert time.time() - t0 < 0.05 and not SENT            # nothing sent, nothing waited for
    _connected(monkeypatch)
    monkeypatch.setattr(config, "CHOREOGRAPHY", False)      # switched off in settings.ini
    assert avatar.choreograph("open") == 0 and not SENT and not avatar.choreographing()


def test_choreograph_waits_for_her_hand_then_lets_the_action_go(monkeypatch):
    import asyncio
    import json
    _connected(monkeypatch)
    rect = {"l": 100, "t": 50, "r": 900, "b": 700}
    seen = {}

    def avatar_side():
        deadline = time.time() + 2
        while time.time() < deadline and not SENT:
            time.sleep(0.005)
        seen["busy"] = avatar.choreographing()
        time.sleep(0.15)                                    # she walks over and winds up...
        asyncio.run(avatar._handler(_FakeSocket([           # ...and her finger lands
            json.dumps({"type": "choreograph_hit", "id": 987654}),      # (not the one waited for: ignored)
            json.dumps({"type": "choreograph_hit", "id": SENT[0]["id"]}),
        ])))

    threading.Thread(target=avatar_side, daemon=True).start()
    t0 = time.time()
    cid = avatar.choreograph("close", rect, {"target": "notepad"})
    waited = time.time() - t0
    assert cid and 0.12 < waited < 1.5, waited
    msg = SENT[0]
    assert msg["type"] == "choreograph" and msg["id"] == cid and msg["action"] == "close"
    assert msg["targetRect"] == rect and msg["meta"] == {"target": "notepad"}
    assert seen["busy"] is True and not avatar.choreographing() and not avatar._choreo_waiting
    avatar.choreograph_end(cid, rect=rect)
    assert SENT[-1] == {"type": "choreograph_end", "id": cid, "rect": rect}
    avatar.choreograph_end(0)                               # nothing was acted out: nothing to end
    assert len(SENT) == 2


def test_choreograph_gives_up_after_the_timeout_and_the_action_still_runs(monkeypatch):
    _connected(monkeypatch)
    t0 = time.time()
    assert avatar.choreograph("scroll", timeout=0.2) == 0   # a frozen avatar never holds an action back for long
    assert 0.18 < time.time() - t0 < 1.0 and not avatar._choreo_waiting
    assert set(avatar.CHOREO_TIMEOUT) == {"close", "open", "search", "type", "minimize", "scroll"}
    monkeypatch.setattr(avatar, "_clients", set())
    with avatar.choreography("type") as acted:             # and with nobody there the body runs at once
        pass
    assert acted == 0


def _recording_choreograph(monkeypatch, events, cid=7):
    monkeypatch.setattr(avatar, "choreograph", lambda action, target_rect=None, meta=None, timeout=None:
                        events.append(("choreograph", action, target_rect, meta)) or cid)


def test_close_pokes_the_x_before_the_window_is_asked_to_close(monkeypatch):
    import win32gui
    events, rect = [], {"l": 10, "t": 20, "r": 810, "b": 620}
    _recording_choreograph(monkeypatch, events)
    monkeypatch.setattr(win32gui, "IsWindow", lambda h: True)
    monkeypatch.setattr(win32gui, "PostMessage", lambda h, msg, w, l: events.append(("WM_CLOSE", h)))
    alive = iter([[42]])                                    # running when asked, gone afterwards
    monkeypatch.setattr(Commands, "_pids", staticmethod(lambda exe: next(alive, [])))
    monkeypatch.setattr(Commands, "_app_windows", staticmethod(lambda pids: [111]))
    monkeypatch.setattr(Commands, "_poke_target", staticmethod(lambda hwnds: rect))
    c = Commands.__new__(Commands)
    c.memory, c.last_opened, c.apps = Mem(), None, {}
    assert c._close("notepad") == "You closed notepad"
    assert events == [("choreograph", "close", rect, {"target": "notepad", "force": False}), ("WM_CLOSE", 111)]
    # an app that is not running is not acted out at all
    events.clear()
    assert "not running" in c._close("notepad") and events == []


def test_open_tugs_the_window_in_before_it_launches_and_never_for_nothing(monkeypatch):
    events = []
    _recording_choreograph(monkeypatch, events)
    monkeypatch.setattr(cmod.webbrowser, "open", lambda url: events.append(("browser", url)))
    monkeypatch.setattr(Commands, "_launch", staticmethod(lambda cmd: events.append(("launch", cmd))))
    monkeypatch.setattr(cmod.shutil, "which", lambda name: None)
    c = Commands.__new__(Commands)
    c.memory, c.last_opened, c.apps = Mem(), None, {"obs studio": r"C:\Apps\obs.lnk"}
    c._open("youtube")
    c._open("obs")
    c._open("notepad")
    assert [e[:2] for e in events] == [("choreograph", "open"), ("browser", "https://youtube.com"),
                                       ("choreograph", "open"), ("launch", 'start "" "C:\\Apps\\obs.lnk"'),
                                       ("choreograph", "open"), ("launch", "start notepad.exe")]
    events.clear()
    assert "could not find" in c._open("flurbleglorp") and events == []     # nothing to open: no tug


def test_search_type_scroll_and_desktop_are_acted_out_first(monkeypatch):
    import types
    events = []
    _recording_choreograph(monkeypatch, events, cid=0)      # (0 = no avatar: no follow-up thread, the old pause)
    monkeypatch.setattr(avatar, "choreograph_end", lambda cid, **extra: events.append(("end", cid)))
    monkeypatch.setattr(smod.webbrowser, "open", lambda url: events.append(("browser", url)))
    monkeypatch.setattr(smod.time, "sleep", lambda s: events.append(("sleep", s)))
    monkeypatch.setattr(smod, "pyautogui", types.SimpleNamespace(
        write=lambda text, interval=0: events.append(("write", text)),
        scroll=lambda n: events.append(("scroll", n)),
        hotkey=lambda *keys: events.append(("hotkey", keys))))
    s = Skills()
    assert s._search("vrm ik").name == "search"
    assert s._type("hello").name == "type"
    assert s._scroll("down", 3).name == "scroll"
    assert s.handle("show desktop", "en").name == "hotkey"
    kinds = [e[0] if e[0] != "choreograph" else "choreograph:" + e[1] for e in events]
    assert kinds == ["choreograph:search", "browser",
                     "choreograph:type", "sleep", "write", "end",
                     "choreograph:scroll", "scroll",
                     "choreograph:minimize", "hotkey"]
    assert events[0][3] == {"query": "vrm ik"} and events[2][3]["chars"] == 5
    assert events[6][3] == {"direction": "down", "amount": 3} and events[7] == ("scroll", -360)


def test_close_this_window_never_closes_another_one_that_came_to_the_front(monkeypatch):
    import types
    events = []
    front = iter([500, 600])                                # his window, then a different one after the poke
    monkeypatch.setattr(Skills, "_foreground", staticmethod(lambda: next(front, 600)))
    monkeypatch.setattr(avatar, "window_target", lambda hwnd: {"l": 0, "t": 0, "r": 800, "b": 600})
    _recording_choreograph(monkeypatch, events, cid=3)
    monkeypatch.setattr(smod, "win32gui", types.SimpleNamespace(
        IsWindow=lambda h: True, PostMessage=lambda h, msg, w, l: events.append(("WM_CLOSE", h))))
    monkeypatch.setattr(smod, "win32con", types.SimpleNamespace(WM_CLOSE=16))
    monkeypatch.setattr(smod, "pyautogui", types.SimpleNamespace(hotkey=lambda *k: events.append(("hotkey", k))))
    r = Skills().handle("close this window", "en")
    assert r.handled and events[0][:2] == ("choreograph", "close") and events[1:] == [("WM_CLOSE", 500)]
    # the same window still in front: plain Alt+F4, as before
    events.clear()
    monkeypatch.setattr(Skills, "_foreground", staticmethod(lambda: 500))
    Skills().handle("close this window", "en")
    assert events[1:] == [("hotkey", ("alt", "f4"))]


def test_apps_start_detached_from_her_console(monkeypatch):
    """Discord printed its own logs into the middle of the 'You:' prompt: it had inherited her console."""
    seen = {}
    monkeypatch.undo()                                       # the real _launch, with Popen recorded
    monkeypatch.setattr(cmod.subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, **kw))
    Commands._launch("start discord:")
    assert seen["cmd"] == "start discord:" and seen["shell"] is True
    assert seen["stdout"] is seen["stderr"] is seen["stdin"] is cmod.subprocess.DEVNULL
    assert seen["creationflags"] == getattr(cmod.subprocess, "CREATE_NO_WINDOW", 0)


# ───────────────────────────── eye tracker: the geometric gaze model ─────────────────────────────
# A simulated person, camera and screen (tools/gaze_sim.py): no webcam, no MediaPipe model run.
def test_eye_measures_in_the_head_frame_ignore_how_the_head_is_turned():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from tools.gaze_geo import pose_features, unforeshorten
    seen = []
    for yaw, pitch, roll in ((0, 0, 0), (0.5, 0, 0), (0, 0.4, 0), (0, 0, 0.35), (-0.45, 0.25, -0.3)):
        R = Rotation.from_euler("yxz", [yaw, pitch, roll]).as_matrix()

        def picture(v):                                    # a vector of the head's frontal plane, as the camera sees it
            c = R @ np.array([v[0], v[1], 0.0])
            return np.array([c[0], -c[1]])                 # picture y points down
        assert np.allclose(unforeshorten(R, picture((3.0, -1.5))), (3.0, -1.5), atol=1e-9)
        a = {"mid": np.array([400.0, 300.0]), "mid_v": np.array([400.0, 300.0]) + picture((0, 2)),
             "iris": np.array([400.0, 300.0]) + picture((4, 1)), "top": np.array([400.0, 300.0]) + picture((0, 6)),
             "bot": np.array([400.0, 300.0]) + picture((0, -6))}
        b = {k: v + picture((100, 0)) for k, v in a.items()}
        seen.append(pose_features(R, (1.0, 2.0, -50.0), a, b)[12:])       # the six eye measures
    assert np.allclose(seen, seen[0], atol=1e-9)           # the same eye, the same numbers, at every angle
    assert np.allclose(seen[0], [0.04, -0.01, 0.04, -0.01, 0.12, 0.12])   # in units of the distance between the eyes
    # seen edge-on there is nothing to undo: it must not blow up
    edge = Rotation.from_euler("y", np.pi / 2).as_matrix()
    assert np.isfinite(unforeshorten(edge, (1.0, 1.0))).all()


@pytest.fixture(scope="module")
def gaze_session():
    """One simulated calibration with the camera well off to the side, fitted by both models."""
    pytest.importorskip("mediapipe")
    import numpy as np
    from tools import eye_tracker as et
    from tools.gaze_geo import GeoGazeModel
    from tools.gaze_sim import PLACEMENTS, Scene
    sc = Scene(seed=3, **PLACEMENTS["camera 35 cm to the left, turned 35 deg"])
    Fd, Td = sc.dots(frames=10)
    Fh, Th = sc.head_phase(frames=24)
    F, T = np.vstack([Fd, Fh]), np.vstack([Td, Th])
    ridge = et.GazeModel()
    ridge.fit(F, T, sc.screen)
    geo = GeoGazeModel()
    geo.fit(F, T, sc.screen, ppcm=sc.g[6])
    return {"scene": sc, "F": F, "T": T, "ridge": ridge, "geo": geo, "et": et}


def test_geometric_gaze_holds_when_the_head_moves_and_the_camera_is_beside_the_screen(gaze_session):
    import numpy as np
    s = gaze_session
    sc, geo, ridge = s["scene"], s["geo"], s["ridge"]
    Ft, Tt = sc.test(n=200)                                # random screen points from random head poses
    e_geo = float(np.median(np.linalg.norm(geo.predict_batch(Ft) - Tt, axis=1)))
    e_ridge = float(np.median(np.linalg.norm(ridge.predict_batch(Ft) - Tt, axis=1)))
    assert e_geo < 130, e_geo                              # under 1.8 cm on a 2560 px wide, 34.6 cm screen
    assert e_geo < 0.5 * e_ridge, (e_geo, e_ridge)         # the older model is several times further off
    # it found where the screen really is: about 30 cm to the camera's right, and turned
    c = geo.g[3:6]
    assert abs(c[0] - 30.0) < 8 and abs(c[1] + 4.0) < 6, c
    assert "to the right of the camera" in geo.describe()
    # one frame or many: the same answer
    assert np.allclose(geo.predict(Ft[0]), geo.predict_batch(Ft[:3])[0])
    # looking away from the screen (head turned right round) gives a far-off point, not a crash
    back = Ft[0].copy()
    back[13:22] = (np.diag([-1.0, 1.0, -1.0]) @ back[13:22].reshape(3, 3)).ravel()
    assert np.isfinite(geo.predict(back)).all()


def test_gaze_calibration_is_saved_with_its_kind_and_click_learning_works_on_both(gaze_session, tmp_path, capsys):
    import numpy as np
    s = gaze_session
    et, geo, ridge, F, T = s["et"], s["geo"], s["ridge"], s["F"], s["T"]
    # click learning: the pointer is 150 px off to the right everywhere; a few clicks pull it back
    for model in (geo, ridge):
        adapter = et.ClickAdapter()
        for i in (0, 40, 90, 130, 200, 249):
            adapter.add(F[i], model.predict(F[i]) - np.array([150.0, 0.0]), model)
        fixed = adapter.correct(model.predict(F[60]), model.screen)
        assert abs((fixed - model.predict(F[60]))[0] + 150) < 25 and abs((fixed - model.predict(F[60]))[1]) < 25
    # a correction is kept with the calibration (twice: they add up), and survives save / load
    before = geo.predict_batch(F[:50])
    shift = np.array([[40.0, -20.0], [0.0, 0.0], [0.0, 0.0]])
    geo.bake(shift)
    geo.bake(shift)
    assert np.allclose(geo.predict_batch(F[:50]), before + [80.0, -40.0], atol=1e-6)
    stretch = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 0.0]])       # 100 px wider per screen width
    geo.bake(stretch)
    p1 = before + [80.0, -40.0]
    assert np.allclose(geo.predict_batch(F[:50])[:, 0], p1[:, 0] + 100.0 * (p1[:, 0] - 1280) / 2560, atol=1e-6)
    path = tmp_path / "calib.npz"
    geo.save(path)
    loaded = et.load_calibration(path)
    assert loaded.kind == "geo" and loaded.ready and loaded.screen == (2560, 1600)
    assert np.allclose(loaded.predict_batch(F[:50]), geo.predict_batch(F[:50]))
    geo.post = None                                           # (leave the shared model as it was fitted)
    ridge.save(path)
    again = et.load_calibration(path)
    assert again.kind == "ridge" and np.allclose(again.predict_batch(F[:50]), ridge.predict_batch(F[:50]))
    # a calibration from before the geometric model (13 features) is refused, not misread
    np.savez(path, mu=ridge.mu, sd=ridge.sd, W=ridge.W, screen=np.array([2560, 1600]), error_px=1.0,
             sigma=np.array([1.0, 1.0]), n_features=13)
    assert not et.load_calibration(path).ready and "recalibrate" in capsys.readouterr().out
    assert not et.load_calibration(tmp_path / "none.npz").ready


def test_the_head_step_of_the_calibration_visits_several_places():
    pytest.importorskip("mediapipe")
    from tools import eye_tracker as et
    places = {seg[0] for seg in et.HEAD_PLAN}
    assert len(places) >= 5 and (0.5, 0.5) in places          # one place alone cannot pin the geometry down
    assert et.HEAD_PHASE_S == sum(seg[2] for seg in et.HEAD_PLAN) and 15 <= et.HEAD_PHASE_S <= 40
    turned = et._turned_check_points(2560, 1600)
    assert len(turned) == 4 and all("HEAD" in cue for _, cue in turned)


def test_the_whole_calibration_runs_on_a_simulated_person_and_keeps_the_better_model(monkeypatch, tmp_path, capsys):
    """The real calibrate() with a fake camera, clock and window: a simulated person looks at every dot it
    draws and moves their head as it asks. Nothing is shown, no camera is opened, his files are not touched."""
    pytest.importorskip("mediapipe")
    import types
    import numpy as np
    from tools import eye_tracker as et
    from tools.gaze_sim import PLACEMENTS, Scene
    SW, SH = 640, 400
    sc = Scene(seed=5, screen=(SW, SH), ppcm=18.5, **PLACEMENTS["camera below the screen, tilted up"])
    clock = {"t": 1000.0}
    state = {"dot": None, "started": False, "phase": "dots"}

    class Camera:
        def read(self):
            clock["t"] += 0.05                                   # 20 frames a second
            return True, np.zeros((4, 4, 3), np.uint8)

    class Tracker:
        def __init__(self):
            self.model, self.adapter = et.GazeModel(), et.ClickAdapter()
            self.filter = types.SimpleNamespace(reset=lambda: None)

        def process(self, frame, now=None):
            if state["dot"] is None:
                return {"face": True, "blink": False, "feats": np.zeros(et.N_FEATURES), "gaze": None}
            t = clock["t"]
            still = state["phase"] == "dots"
            k = 0.02 if still else 1.0                           # the head moves in steps 2 and 3 only
            f = sc.observe(state["dot"], k * 0.42 * np.sin(t * 1.9), k * 0.28 * np.sin(t * 1.3 + 1.0), k * 0.1 * np.sin(t),
                           (k * 4.0 * np.sin(t * 0.7), k * 2.0 * np.sin(t * 1.1), -55.0 + k * 6.0 * np.sin(t * 0.5)))
            return {"face": True, "blink": False, "feats": f, "gaze": None}

    tracker = Tracker()
    first_model = tracker.model
    # the head is still while the 13 dots are followed, and moves from the head step on
    t_dots = clock["t"] + 0.8 + 13 * (et.TRAVEL_S + et.SETTLE_S + et.COLLECT_S) + 2.0

    def imshow(name, img):
        red = np.argwhere((img[:, :, 2] == 255) & (img[:, :, 1] == 0) & (img[:, :, 0] == 0))    # the dot to look at
        state["dot"] = (float(red[:, 1].mean()), float(red[:, 0].mean())) if len(red) else None
        state["phase"] = "dots" if clock["t"] < t_dots else "head"

    def wait_key(ms=0):
        if not state["started"]:
            state["started"] = True
            return 32                                            # SPACE: start
        return 13 if tracker.model is not first_model else 255   # ENTER on the preview: keep it

    monkeypatch.setattr(et.cv2, "imshow", imshow)
    monkeypatch.setattr(et.cv2, "waitKey", wait_key)
    for name in ("namedWindow", "setWindowProperty", "destroyWindow"):
        monkeypatch.setattr(et.cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(et, "time", types.SimpleNamespace(time=lambda: clock["t"]))
    monkeypatch.setattr(et, "screen_size", lambda: (SW, SH))
    monkeypatch.setattr(et, "screen_ppcm", lambda: 18.5)
    monkeypatch.setattr(et, "CALIB_FILE", tmp_path / "eye_calib.npz")
    monkeypatch.setattr(et, "SAMPLES_FILE", tmp_path / "eye_calib_samples.npz")

    assert et.calibrate(tracker, Camera(), 3) is True
    out = capsys.readouterr().out
    print(out)                                                   # (shown with pytest -s)
    assert "using the geometric (3D) model" in out, out
    saved = et.load_calibration(tmp_path / "eye_calib.npz")
    assert saved.kind == "geo" and saved.screen == (SW, SH)
    d = np.load(tmp_path / "eye_calib_samples.npz")
    assert d["F"].shape[1] == et.N_FEATURES and len(d["VT"]) == 9          # 5 check dots + 4 with the head turned
    assert float(d["e_geo"]) < float(d["e_ridge"])
    assert len({tuple(t) for t in d["T"][int(d["n_dots"]):]}) == 5         # the head step's five places
    # and the pointer it leaves behind is right from other head poses too
    Ft, Tt = sc.test(n=150)
    err = float(np.median(np.linalg.norm(tracker.model.predict_batch(Ft) - Tt, axis=1)))
    assert err < 0.06 * SW, err


# ───────────────────────────── finger tracker (its own program: tools/finger_tracker.py) ─────────────────────────────
def _finger_hand(index="out", others="curled", thumb="out", tilt=0.0):
    """A synthetic right hand, palm to the camera, fingers up: (21, 3) metres. index / others: 'out' or
    'curled'; thumb: 'out' (stuck out sideways) or 'down' (on the side of the hand); tilt: the whole hand
    leaned back by that many radians (the top of the hand away from the camera)."""
    import numpy as np
    w = np.zeros((21, 3))

    def finger(first, x, bent):
        p = np.array([x, 0.09, 0.0])
        w[first] = p
        angle = 0.0
        for k, length in enumerate((0.04, 0.025, 0.02)):
            angle += np.radians(80.0) if bent else 0.0
            p = p + length * np.array([0.0, np.cos(angle), -np.sin(angle)])
            w[first + 1 + k] = p

    finger(5, -0.025, index == "curled")
    finger(9, 0.0, others == "curled")
    finger(13, 0.02, others == "curled")
    finger(17, 0.04, others == "curled")
    w[1], w[2], w[3] = (-0.03, 0.02, 0.0), (-0.05, 0.04, 0.0), (-0.07, 0.05, 0.0)
    w[4] = (-0.085, 0.06, 0.0) if thumb == "out" else (-0.02, 0.085, -0.02)
    if tilt:
        c, s = np.cos(tilt), np.sin(tilt)
        w = w @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
    return w


def _finger_picture(world, at=(640.0, 400.0), px_per_m=1300.0):
    import numpy as np
    return np.column_stack([at[0] + world[:, 0] * px_per_m, at[1] - world[:, 1] * px_per_m])


def test_a_pointing_hand_is_told_from_an_open_hand_and_a_fist():
    from tools import finger_point as fp
    assert fp.is_pointing(_finger_hand("out", "curled"))
    assert fp.is_pointing(_finger_hand("out", "curled", tilt=0.6))          # leaned back: still pointing (3D angles)
    assert not fp.is_pointing(_finger_hand("out", "out"))                   # open hand
    assert not fp.is_pointing(_finger_hand("curled", "curled"))             # fist
    assert fp.curl(_finger_hand(), fp.INDEX) < 5 and fp.curl(_finger_hand(), fp.MIDDLE) > 150
    assert fp.thumb_gap(_finger_hand(thumb="out")) > fp.FingerPointer.THUMB_UP
    assert fp.thumb_gap(_finger_hand(thumb="down")) < fp.FingerPointer.THUMB_DOWN
    # the size of the hand in the picture: 13 px per cm, and still that when the hand leans back
    for tilt in (0.0, 0.5):
        w = _finger_hand(tilt=tilt)
        assert abs(fp.px_per_cm(_finger_picture(w), w) - 13.0) < 0.4
    o = fp.observe(_finger_picture(_finger_hand()), _finger_hand())
    assert o["pointing"] and o["thumb"] > 0.58 and abs(o["tip"][0] - (640 - 0.025 * 1300)) < 1e-6


def _finger_feed(pointer, world, at, seconds, t0, anchor=None, px_per_m=1300.0, fps=30):
    """Hold the hand at one place for a while; returns (the last result, the time after)."""
    from tools import finger_point as fp
    out, t = None, t0
    for _ in range(int(seconds * fps)):
        t += 1.0 / fps
        out = pointer.update(None if world is None else fp.observe(_finger_picture(world, at, px_per_m), world), t, anchor)
    return out, t


def test_the_pointer_starts_where_it_is_told_and_follows_his_fingertip():
    from tools import finger_point as fp
    p = fp.FingerPointer((2560, 1600), ppcm=80.0)
    hand = _finger_hand()
    assert p.update(None, 0.0)["point"] is None                     # no hand: no pointer
    r, t = _finger_feed(p, hand, (640, 400), 0.5, 0.0, anchor=(1800.0, 500.0))
    assert r["state"] == "following" and r["point"] == (1800.0, 500.0)      # it appears at the anchor (the mouse cursor)
    # the fingertip goes 2 cm to the right (26 px in the picture): the pointer goes 2 * 1.8 cm = 288 px
    r, t = _finger_feed(p, hand, (666, 400), 1.2, t, anchor=(100.0, 100.0))        # (the anchor no longer matters)
    assert abs(r["point"][0] - 2088.0) < 12 and abs(r["point"][1] - 500.0) < 2, r
    # ...and 1 cm up
    r, t = _finger_feed(p, hand, (666, 387), 1.2, t)
    assert abs(r["point"][1] - 356.0) < 10, r
    # a hand twice as far away looks half the size and moves half the pixels: the same pointer travel
    far = fp.FingerPointer((2560, 1600), ppcm=80.0)
    r2, t2 = _finger_feed(far, hand, (640, 400), 0.5, 0.0, anchor=(1800.0, 500.0), px_per_m=650.0)
    r2, t2 = _finger_feed(far, hand, (653, 400), 1.2, t2, px_per_m=650.0)
    assert abs(r2["point"][0] - 2088.0) < 12, r2
    # a still finger gives a still pointer, even with a pixel of jitter on the fingertip
    import numpy as np
    rng, seen = np.random.default_rng(0), []
    for _ in range(60):
        t += 1 / 30
        seen.append(p.update(fp.observe(_finger_picture(hand, (666 + rng.normal(0, 0.6), 387 + rng.normal(0, 0.6))), hand), t)["point"])
    assert np.ptp(np.array(seen[20:]), axis=0).max() < 12            # px on a 2560 px screen
    # it stops at the edge of the screen and comes straight back
    r, t = _finger_feed(p, hand, (1200, 387), 1.0, t)
    assert r["point"][0] == 2559.0
    r, t = _finger_feed(p, hand, (1187, 387), 0.8, t)
    assert r["point"][0] < 2500


def test_relaxing_the_hand_parks_the_pointer_and_pointing_again_carries_on():
    from tools import finger_point as fp
    p = fp.FingerPointer((2560, 1600), ppcm=80.0)
    r, t = _finger_feed(p, _finger_hand(), (640, 400), 0.5, 0.0, anchor=(1000.0, 800.0))
    r, t = _finger_feed(p, _finger_hand(), (700, 400), 1.0, t)
    parked = r["point"]
    assert parked[0] > 1500
    r, t = _finger_feed(p, _finger_hand("out", "out"), (700, 400), 0.3, t)         # open hand...
    assert r["state"] == "held" and r["point"] == parked
    r, t = _finger_feed(p, _finger_hand("out", "out"), (500, 420), 0.5, t)         # ...moved back across the picture
    assert r["point"] == parked                                      # the pointer did not go with it
    r, t = _finger_feed(p, _finger_hand(), (500, 420), 0.4, t, anchor=(50.0, 50.0))
    assert r["state"] == "following" and r["point"] == parked        # carries on from there, not from the anchor
    r, t = _finger_feed(p, _finger_hand(), (513, 420), 1.0, t)
    assert abs(r["point"][0] - (parked[0] + 144.0)) < 10
    # hand gone for a few seconds: the pointer goes away, and the next pointing starts afresh
    r, t = _finger_feed(p, None, None, 1.0, t)
    assert r["state"] == "held" and r["point"] is not None
    r, t = _finger_feed(p, None, None, 2.0, t)
    assert r["state"] == "idle" and r["point"] is None
    r, t = _finger_feed(p, _finger_hand(), (640, 400), 0.5, t)                     # no anchor given: the middle of the screen
    assert r["point"] == (1280.0, 800.0)
    # a hand that is not pointing never takes the pointer (scratching his nose, a wave)
    q = fp.FingerPointer((2560, 1600), ppcm=80.0)
    r, _ = _finger_feed(q, _finger_hand("out", "out"), (640, 400), 2.0, 0.0, anchor=(10.0, 10.0))
    assert r["point"] is None and r["state"] == "idle"


def test_a_thumb_tap_clicks_once_where_the_pointer_was():
    from tools import finger_point as fp
    p = fp.FingerPointer((2560, 1600), ppcm=80.0)
    r, t = _finger_feed(p, _finger_hand(thumb="out"), (640, 400), 1.0, 0.0, anchor=(1200.0, 700.0))
    here = r["point"]
    clicks, points = 0, []
    for k in range(12):                                              # thumb down; the hand jolts 4 px as it lands
        t += 1 / 30
        r = p.update(fp.observe(_finger_picture(_finger_hand(thumb="down"), (644, 403)), _finger_hand(thumb="down")), t)
        clicks += r["click"]
        points.append(r["point"])
    assert clicks == 1                                               # held down: still one click
    assert all(pt == here for pt in points)                          # ...and it lands where he was pointing
    r, t = _finger_feed(p, _finger_hand(thumb="out"), (644, 403), 0.5, t)          # thumb up again: no jump, no click
    assert not r["click"] and abs(r["point"][0] - here[0]) < 3
    r, t = _finger_feed(p, _finger_hand(thumb="down"), (644, 403), 0.2, t)
    assert p._pressed                                                # a second tap is a second click
    # a thumb that was never stuck out (he points with it tucked in) never clicks by itself
    q = fp.FingerPointer((2560, 1600), ppcm=80.0)
    total = 0
    t = 0.0
    for _ in range(60):
        t += 1 / 30
        total += q.update(fp.observe(_finger_picture(_finger_hand(thumb="down")), _finger_hand(thumb="down")), t)["click"]
    assert total == 0 and q.state == "following"


def test_the_finger_tracker_is_its_own_program_and_the_eye_tracker_knows_nothing_of_it():
    pytest.importorskip("mediapipe")
    import numpy as np
    from tools import eye_tracker as et
    from tools import finger_point as fp
    from tools import finger_tracker as ft
    # two programs: nothing of the finger in the eye tracker (no hotkey, no hand model, no mode)...
    assert not any("finger" in name.lower() for name in dir(et))
    assert "finger" not in (ROOT / "tools" / "eye_tracker.py").read_text(encoding="utf-8").lower()
    assert "finger" not in (ROOT / "start_eyes.bat").read_text(encoding="utf-8").lower()
    # ...and nothing of the gaze in the finger's: no face model, no calibration, no gaze model
    code = (ROOT / "tools" / "finger_tracker.py").read_text(encoding="utf-8") + (ROOT / "tools" / "finger_point.py").read_text(encoding="utf-8")
    for word in ("EyeTracker", "GazeModel", "calibrate(", "FaceLandmarker", "gaze_geo", "load_calibration"):
        assert word not in code, word
    assert "tools.finger_tracker" in (ROOT / "start_finger.bat").read_text(encoding="utf-8")
    # the hand model loads and runs
    hands = ft.FingerTracker()
    blank = np.full((360, 640, 3), 90, np.uint8)
    assert hands.process(blank, now=hands._t0 + 0.1) is None        # no hand in the picture
    assert hands.process(blank, now=hands._t0 + 0.1) is None        # the same instant twice: no crash
    # the camera view marks the finger, with or without a hand, without touching the frame's size
    hand = _finger_hand()
    obs = {**fp.observe(_finger_picture(hand, (320, 200)), hand), "pts": _finger_picture(hand, (320, 200))}
    ui = {"gain": 1.8, "mouse": True, "overlay": True, "snap": False, "msg": "hello"}
    out = ft.draw_live(blank, obs, {"state": "following"}, 30.0, ui)
    assert out.shape == blank.shape and (out != 90).any() and (blank == 90).all()
    assert ft.draw_live(blank, None, {"state": "idle"}, 30.0, ui).shape == blank.shape
    # while the hand is relaxed the pointer can be parked at the real cursor (mouse mode), not while following
    p = fp.FingerPointer((2560, 1600), ppcm=80.0)
    r, t = _finger_feed(p, hand, (640, 400), 0.5, 0.0, anchor=(1000.0, 800.0))
    p.park((5.0, 5.0))
    assert p.pos[0] == 1000.0
    r, t = _finger_feed(p, _finger_hand("out", "out"), (640, 400), 0.3, t)
    p.park((300.0, 9999.0))
    r, t = _finger_feed(p, hand, (640, 400), 0.4, t)
    assert r["state"] == "following" and r["point"] == (300.0, 1599.0)


def test_the_finger_tracker_loop_moves_the_cursor_with_his_finger_and_clicks_on_a_thumb_tap(monkeypatch):
    """The real finger_tracker.run() loop on a fake camera with a scripted hand: no window, no camera, and
    the cursor and the click are recorders (his real mouse is not touched)."""
    pytest.importorskip("mediapipe")
    import queue
    import numpy as np
    from tools import eye_tracker as et
    from tools import finger_point as fp
    from tools import finger_tracker as ft
    N = 90

    class Camera:
        n = 0

        def isOpened(self): return True
        def release(self): pass

        def read(self):
            Camera.n += 1
            time.sleep(0.012)                                     # (the pointer's timings are in real seconds)
            return (Camera.n <= N), np.full((360, 640, 3), 70, np.uint8)

    class Hand:                                                   # points, slides right, then taps the thumb
        calls = 0

        def process(self, frame, now=None):
            Hand.calls += 1
            k = Hand.calls
            world = _finger_hand(thumb="out" if k < 70 else "down")
            pts = _finger_picture(world, (250.0 + min(k, 60) * 1.5, 180.0), px_per_m=900.0)
            return {**fp.observe(pts, world), "pts": pts}

    class Overlay:
        seen: list = []

        def __init__(self, sw, sh): pass
        def set(self, **kw): Overlay.seen.append(kw)
        def close(self): pass

    class Watcher:
        def __init__(self): self.events = queue.SimpleQueue()
        def stop(self): pass

    class NoFace:                                                 # the finger tracker must never start the eye tracker
        def __init__(self, *a, **k): raise AssertionError("the finger tracker created an EyeTracker")

    moved, clicks = [], []
    monkeypatch.setattr(et, "open_camera", lambda index: Camera())
    monkeypatch.setattr(et, "EyeTracker", NoFace)
    monkeypatch.setattr(et, "calibrate", lambda *a, **k: pytest.fail("the finger tracker asked for a calibration"))
    monkeypatch.setattr(ft, "FingerTracker", Hand)
    monkeypatch.setattr(et, "GazeOverlay", Overlay)
    monkeypatch.setattr(et, "InputWatcher", Watcher)
    monkeypatch.setattr(et, "_dpi_aware", lambda: None)
    monkeypatch.setattr(et, "screen_size", lambda: (1280, 800))
    monkeypatch.setattr(et, "screen_ppcm", lambda: 40.0)
    monkeypatch.setattr(et, "move_cursor", lambda x, y: moved.append((x, y)))
    monkeypatch.setattr(et, "left_click", lambda: clicks.append(moved[-1]))
    monkeypatch.setattr(et, "cursor_pos", lambda: (300, 200))
    monkeypatch.setattr(ft.cv2, "waitKey", lambda ms=0: 255)
    monkeypatch.setattr(ft.cv2, "getWindowProperty", lambda *a: 1.0)
    for name in ("imshow", "namedWindow", "resizeWindow", "destroyAllWindows", "destroyWindow"):
        monkeypatch.setattr(ft.cv2, name, lambda *a, **k: None)

    assert ft.run(snap=False, mouse=True) == 0
    assert Hand.calls == N
    shown = [o for o in Overlay.seen if o["show"]]
    assert shown and all(o["color"] == ft.FOLLOWING for o in shown)   # the pointer is on screen while he points
    assert shown[0]["point"] == (300.0, 200.0)                     # it starts at the mouse cursor
    xs = [x for x, _ in moved]
    assert len(moved) > 30 and xs[-1] > xs[0] + 150                # the cursor went right with the finger
    assert len(clicks) == 1                                        # one thumb tap, one click...
    assert abs(clicks[0][0] - xs[-1]) < 2                          # ...where the pointer had come to rest
