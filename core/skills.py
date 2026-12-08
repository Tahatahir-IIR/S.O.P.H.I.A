"""
Real PC-control skills. Each returns a CommandResult (see core/commands.py) with a system note
the brain phrases in character, or None when the sentence is not for this skill.

    type / write "…"        types text into the focused window
    press <keys>            hotkeys: ctrl s, alt f4, win d, enter, escape, tab…
    click / double click / right click   at the mouse position (or "click at x y")
    scroll up|down [n]
    switch to <app>         brings a window whose title/process matches to the front
    minimize everything / show desktop
    close this window
    volume 40 / volume up|down [by 20] / max volume
    next track / previous track
    search <query>          web search in the browser
    read file <path>        reads the first lines of a text file aloud
    note <text>             appends to outputs/notes.md
    remind me in 10 minutes to …  /  timer 5 minutes  /  remind me at 18:30 to …
    what are my reminders
    run <command>           only commands whitelisted in settings.ini [skills] allowed_commands
    what's on my screen     foreground window + a list of open windows

Nothing destructive runs without his spoken yes: delete/format/shutdown are refused here on purpose.
"""
import datetime
import os
import re
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import quote

import config
from core import avatar
from core.commands import CommandResult

try:
    import pyautogui
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0.02
except Exception:  # pragma: no cover
    pyautogui = None
try:
    import win32gui
    import win32con
    import win32process
    import psutil
except Exception:  # pragma: no cover
    win32gui = win32con = win32process = psutil = None

NOTES_FILE = config.OUTPUTS / "notes.md"
ALLOWED_COMMANDS: list[str] = getattr(config, "ALLOWED_COMMANDS", [])

TYPE = re.compile(r"^(?:type|write|écris|ecris|tape|kteb)\s+(.+)$", re.I)
PRESS = re.compile(r"^(?:press|hit|appuie(?: sur)?|9ess)\s+(.+)$", re.I)
CLICK = re.compile(r"^(double[- ]?click|right[- ]?click|click|clique)(?:\s+at\s+(\d+)[ ,]+(\d+))?$", re.I)
SCROLL = re.compile(r"^scroll\s+(up|down)(?:\s+(\d+))?$", re.I)
SWITCH = re.compile(r"^(?:switch to|go to|focus|bring up|montre|affiche)\s+(.+)$", re.I)
MINIMIZE = re.compile(r"(minimi[sz]e (everything|all)|show (the )?desktop|hide everything|réduis tout)", re.I)
# She goes to sit on the top edge of the window he is using / comes back down.
PERCH_ON = re.compile(r"^(?:come (?:and )?)?(?:sit|perch)(?: down)?(?: (?:here|up there|on top|"
                      r"on (?:this|that|the|my) (?:window|app|screen)))?$|"
                      r"^(?:assieds[- ]toi|viens t'asseoir)(?: (?:ici|là|sur (?:la|cette|ma) fenêtre))?$", re.I)
PERCH_OFF = re.compile(r"^(?:get|come|climb|hop|jump) (?:down|off)(?: from there| now)?$|^(?:re)?descends(?: de là)?$", re.I)
CLOSE_WINDOW = re.compile(r"^(close (this|the) window|ferme (cette|la) fenêtre|sed had lfenetre)$", re.I)
VOLUME_SET = re.compile(r"^(?:set )?volume (?:to )?(\d{1,3})(?: ?%| percent)?$", re.I)
VOLUME_STEP = re.compile(r"^(?:turn (?:it |the volume )?|volume )?(up|down|louder|quieter|lower|higher)(?: the volume)?(?: by (\d{1,3}))?$", re.I)
VOLUME_MAX = re.compile(r"^(max(imum)? volume|volume max|full volume)$", re.I)
TRACK = re.compile(r"^(next|previous|skip)( (track|song))?$", re.I)
SEARCH = re.compile(r"^(?:search(?: for| the web for)?|google|cherche|9elleb 3la)\s+(.+)$", re.I)
READ_FILE = re.compile(r"^(?:read|open and read|lis)(?: the)?(?: file)?\s+(.+\.(?:txt|md|py|json|log|csv|ini))$", re.I)
NOTE = re.compile(r"^(?:note|take a note|write down|note that|prends note|sejjel)[:\s]+(.+)$", re.I)
REMIND_IN = re.compile(r"^(?:remind me|rappelle[- ]moi|fekkerni)\s+in\s+(\d+)\s*(second|sec|minute|min|hour|h)s?\s*(?:to|that|de|que)?\s*(.*)$", re.I)
REMIND_AT = re.compile(r"^(?:remind me|rappelle[- ]moi|fekkerni)\s+at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*(?:to|that|de|que)?\s*(.*)$", re.I)
TIMER = re.compile(r"^(?:set a |start a )?timer(?: for)?\s+(\d+)\s*(second|sec|minute|min|hour|h)s?$", re.I)
REMINDERS = re.compile(r"(what are my reminders|list (my )?reminders|any reminders|mes rappels)", re.I)
RUN = re.compile(r"^(?:run|execute|lance la commande)\s+(.+)$", re.I)
LOOK = re.compile(r"(look at (this|that|it|my screen|the screen|what i'?m doing)|can you see (this|that|my screen)|"
                  r"what'?s on my screen|what am i looking at|"
                  r"what do you see|check (my|the|this) screen|what('?s| is) (wrong|going on) (here|with this)|"
                  r"what('?s| is) (this|that) error|read (this|that|my screen)|regarde (ça|ca|ceci|mon écran|l'écran)|"
                  r"tu vois (ça|ca|mon écran)|qu'est-ce que tu vois)", re.I)
SCREEN = re.compile(r"(what'?s on my screen|what am i looking at|which window|what windows are open|qu'est-ce qu'il y a à l'écran)", re.I)
DESTRUCTIVE = re.compile(r"\b(delete|erase|format|shutdown|shut down|restart|reboot|rm -rf|del /|supprime|efface|éteins|redémarre)\b", re.I)

KEY_ALIASES = {"control": "ctrl", "windows": "win", "super": "win", "return": "enter", "esc": "escape",
               "spacebar": "space", "del": "delete", "plus": "+", "and": None}


class Skills:
    def __init__(self, executive=None, memory=None):
        self.executive = executive
        self.memory = memory
        self.last_windows: list[tuple[int, str]] = []

    # ── entry ─────────────────────────────────────────────────────────────────
    def handle(self, text: str, lang: str) -> CommandResult | None:
        t = text.strip().rstrip("?.!").strip()
        low = t.lower()

        if DESTRUCTIVE.search(low) and (RUN.match(t) or low.startswith(("delete", "erase", "format", "shut", "restart", "reboot", "supprime", "efface"))):
            return CommandResult(True, "refused", note="he asked for something destructive; you refuse gently and ask him to do it himself or confirm explicitly by voice with the exact words 'yes do it'")

        if PERCH_ON.match(low):
            avatar.send({"type": "perch_now"})
            return CommandResult(True, "perch", note="You went to sit on top of the window he is using")
        if PERCH_OFF.match(low):
            avatar.send({"type": "perch_off"})
            return CommandResult(True, "perch", note="You came back down from the window")
        m = TYPE.match(t)
        if m:
            return self._type(m.group(1).strip().strip('"“”'))
        m = PRESS.match(t)
        if m:
            return self._press(m.group(1))
        m = CLICK.match(low)
        if m:
            return self._click(m.group(1), m.group(2), m.group(3))
        m = SCROLL.match(low)
        if m:
            return self._scroll(m.group(1), int(m.group(2) or 5))
        if MINIMIZE.search(low):
            return self._show_desktop()
        if CLOSE_WINDOW.match(low):
            return self._close_window()
        m = SWITCH.match(t)
        if m:
            return self._switch(m.group(1).strip())
        m = VOLUME_SET.match(low)
        if m:
            return self._volume_set(int(m.group(1)))
        if VOLUME_MAX.match(low):
            return self._volume_set(100)
        m = VOLUME_STEP.match(low)
        if m and ("volume" in low or "louder" in low or "quieter" in low):
            up = m.group(1) in ("up", "louder", "higher")
            return self._volume_step(up, int(m.group(2) or 10))
        m = TRACK.match(low)
        if m:
            return self._track(m.group(1))
        m = SEARCH.match(t)
        if m:
            return self._search(m.group(1))
        m = READ_FILE.match(t)
        if m:
            return self._read_file(m.group(1))
        m = NOTE.match(t)
        if m:
            return self._note(m.group(1))
        m = REMIND_IN.match(t)
        if m:
            return self._remind(int(m.group(1)), m.group(2), m.group(3) or "reminder", lang)
        m = TIMER.match(low)
        if m:
            return self._remind(int(m.group(1)), m.group(2), "your timer is up", lang)
        m = REMIND_AT.match(t)
        if m:
            return self._remind_at(int(m.group(1)), int(m.group(2) or 0), m.group(3), m.group(4) or "reminder", lang)
        if REMINDERS.search(low):
            return self._list_reminders()
        m = RUN.match(t)
        if m:
            return self._run(m.group(1))
        if config.VISION and LOOK.search(low):
            return self._look(t)
        if SCREEN.search(low):
            return self._screen()
        return None

    # ── helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _need_gui():
        return pyautogui is not None

    def _type(self, text: str) -> CommandResult:
        if not self._need_gui():
            return CommandResult(True, "type", note="typing is unavailable (pyautogui missing)")
        # She leans in and air-types; the real typing starts when her hands come up and she is told when
        # it ends, so her fingers stop with the last letter. Without an avatar: the old short pause.
        with avatar.choreography("type", meta={"chars": len(text), "duration": round(len(text) * 0.035, 2)}) as acted:
            if not acted:
                time.sleep(0.3)
            pyautogui.write(text, interval=0.01)
        return CommandResult(True, "type", note=f"You typed \"{text[:40]}\" into the active window")

    def _press(self, spec: str) -> CommandResult:
        if not self._need_gui():
            return CommandResult(True, "press", note="key presses are unavailable")
        keys = []
        for k in re.split(r"[\s+]+", spec.lower()):
            k = KEY_ALIASES.get(k, k)
            if k:
                keys.append(k)
        if not keys:
            return CommandResult(True, "press", note="no key understood")
        pyautogui.hotkey(*keys) if len(keys) > 1 else pyautogui.press(keys[0])
        return CommandResult(True, "press", note=f"You pressed {'+'.join(keys)}")

    def _hotkey(self, *args) -> CommandResult:
        *keys, note = args
        if not self._need_gui():
            return CommandResult(True, "hotkey", note="key presses are unavailable")
        pyautogui.hotkey(*keys)
        return CommandResult(True, "hotkey", note=note)

    @staticmethod
    def _foreground():
        try:
            return win32gui.GetForegroundWindow() if win32gui else None
        except Exception:
            return None

    def _show_desktop(self) -> CommandResult:
        """Win+D, when her two hands have pushed everything down."""
        avatar.choreograph("minimize", meta={"all": True})
        return self._hotkey("win", "d", "You showed the desktop")

    def _close_window(self) -> CommandResult:
        """Alt+F4 on the window he is using, when her finger lands on its [X]."""
        hwnd = self._foreground()
        acted = avatar.choreograph("close", avatar.window_target(hwnd), {"target": "this window"})
        if acted and hwnd and self._foreground() != hwnd:
            # another window came to the front while she walked over: Alt+F4 would now close the wrong one
            try:
                if win32gui.IsWindow(hwnd):
                    win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                return CommandResult(True, "hotkey", note="You closed the active window")
            except Exception:
                return CommandResult(True, "hotkey", note="You could not close the window: it went away first")
        return self._hotkey("alt", "f4", "You closed the active window")

    def _click(self, kind: str, x, y) -> CommandResult:
        if not self._need_gui():
            return CommandResult(True, "click", note="clicking is unavailable")
        pos = (int(x), int(y)) if x and y else None
        kind = kind.replace("-", " ").replace(" ", "")
        if kind.startswith("double"):
            pyautogui.doubleClick(*pos) if pos else pyautogui.doubleClick()
        elif kind.startswith("right"):
            pyautogui.rightClick(*pos) if pos else pyautogui.rightClick()
        else:
            pyautogui.click(*pos) if pos else pyautogui.click()
        return CommandResult(True, "click", note=f"You {kind}ed" + (f" at {pos}" if pos else " where the mouse is"))

    def _scroll(self, direction: str, n: int) -> CommandResult:
        if not self._need_gui():
            return CommandResult(True, "scroll", note="scrolling is unavailable")
        avatar.choreograph("scroll", meta={"direction": direction, "amount": n})    # a flick of her wrist
        pyautogui.scroll(120 * n if direction == "up" else -120 * n)
        return CommandResult(True, "scroll", note=f"You scrolled {direction}")

    def _windows(self) -> list[tuple[int, str, str]]:
        out = []
        if not win32gui:
            return out

        def cb(h, _):
            if win32gui.IsWindowVisible(h):
                title = win32gui.GetWindowText(h)
                if title:
                    app = ""
                    try:
                        _, pid = win32process.GetWindowThreadProcessId(h)
                        app = psutil.Process(pid).name().lower().replace(".exe", "")
                    except Exception:
                        pass
                    out.append((h, title, app))
        win32gui.EnumWindows(cb, None)
        return out

    def _switch(self, target: str) -> CommandResult:
        tl = target.lower()
        for h, title, app in self._windows():
            if tl in title.lower() or tl in app or app.startswith(tl.replace(" ", "")):
                try:
                    if win32gui.IsIconic(h):
                        win32gui.ShowWindow(h, win32con.SW_RESTORE)
                    # Windows refuses SetForegroundWindow from a background process unless we send an ALT first
                    if pyautogui:
                        pyautogui.press("alt")
                    win32gui.SetForegroundWindow(h)
                    return CommandResult(True, "switch", note=f"You brought '{title[:40]}' to the front")
                except Exception as e:
                    return CommandResult(True, "switch", note=f"You tried to switch to {target} but Windows refused: {e}")
        return CommandResult(True, "switch", note=f"You could not find an open window called {target}")

    # volume via pycaw (exact) with a keyboard fallback
    def _endpoint(self):
        try:
            from pycaw.pycaw import AudioUtilities
            return AudioUtilities.GetSpeakers().EndpointVolume
        except Exception:
            return None

    def _volume_set(self, pct: int) -> CommandResult:
        pct = max(0, min(100, pct))
        ep = self._endpoint()
        if ep is not None:
            ep.SetMasterVolumeLevelScalar(pct / 100.0, None)
            if pct > 0:
                ep.SetMute(0, None)
            return CommandResult(True, "volume", note=f"You set the volume to {pct} percent")
        if pyautogui:
            for _ in range(50):
                pyautogui.press("volumedown")
            for _ in range(pct // 2):
                pyautogui.press("volumeup")
            return CommandResult(True, "volume", note=f"You set the volume to about {pct} percent")
        return CommandResult(True, "volume", note="volume control is unavailable")

    def _volume_step(self, up: bool, by: int) -> CommandResult:
        ep = self._endpoint()
        if ep is not None:
            cur = ep.GetMasterVolumeLevelScalar() * 100
            new = max(0, min(100, cur + (by if up else -by)))
            ep.SetMasterVolumeLevelScalar(new / 100.0, None)
            return CommandResult(True, "volume", note=f"You turned the volume {'up' if up else 'down'} to {int(new)} percent")
        if pyautogui:
            for _ in range(max(1, by // 2)):
                pyautogui.press("volumeup" if up else "volumedown")
            return CommandResult(True, "volume", note=f"You turned the volume {'up' if up else 'down'}")
        return CommandResult(True, "volume", note="volume control is unavailable")

    def _track(self, which: str) -> CommandResult:
        if not pyautogui:
            return CommandResult(True, "track", note="media keys are unavailable")
        pyautogui.press("prevtrack" if which == "previous" else "nexttrack")
        return CommandResult(True, "track", note=f"You skipped to the {'previous' if which == 'previous' else 'next'} track")

    def _search(self, q: str) -> CommandResult:
        # She leans in and air-types the query; the page opens as her fingers start.
        acted = avatar.choreograph("search", meta={"query": q[:80]})
        webbrowser.open(f"https://www.google.com/search?q={quote(q)}")
        if acted:
            # Once the browser is in front, tell her where it is: she reads it, then points at the results.
            def browser_is_up():
                time.sleep(1.5)
                avatar.choreograph_end(acted, rect=avatar.window_target(self._foreground()), screen=avatar._screen())
            threading.Thread(target=browser_is_up, daemon=True).start()
        return CommandResult(True, "search", note=f"You opened a web search for '{q}'")

    def _read_file(self, path: str) -> CommandResult:
        p = Path(path.strip('"'))
        if not p.is_absolute():
            for base in (Path.home() / "Desktop", Path.home() / "Documents", Path.home(), config.ROOT):
                if (base / p).exists():
                    p = base / p
                    break
        if not p.exists():
            return CommandResult(True, "read_file", note=f"You could not find a file called {path}")
        try:
            text = p.read_text(encoding="utf-8", errors="replace")[:600].replace("\n", " ")
            return CommandResult(True, "read_file", note=f"You opened {p.name}; read its beginning aloud in your own words, briefly: \"{text}\"")
        except Exception as e:
            return CommandResult(True, "read_file", note=f"You could not read {p.name}: {e}")

    def _note(self, text: str) -> CommandResult:
        NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(NOTES_FILE, "a", encoding="utf-8") as f:
            f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} — {text}\n")
        return CommandResult(True, "note", note=f"You wrote this in his notes: '{text}'")

    def _remind(self, n: int, unit: str, text: str, lang: str) -> CommandResult:
        secs = n * (3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1)
        if self.executive:
            self.executive.add_reminder(secs, text, lang)
        when = (datetime.datetime.now() + datetime.timedelta(seconds=secs)).strftime("%H:%M")
        return CommandResult(True, "reminder_set", note=f"You set a reminder for {when} ('{text}'); confirm it in one short sentence")

    def _remind_at(self, hour: int, minute: int, ampm, text: str, lang: str) -> CommandResult:
        if ampm:
            if ampm.lower() == "pm" and hour < 12:
                hour += 12
            if ampm.lower() == "am" and hour == 12:
                hour = 0
        now = datetime.datetime.now()
        when = now.replace(hour=hour % 24, minute=minute, second=0, microsecond=0)
        if when <= now:
            when += datetime.timedelta(days=1)
        if self.executive:
            self.executive.add_reminder((when - now).total_seconds(), text, lang)
        return CommandResult(True, "reminder_set", note=f"You set a reminder for {when:%H:%M} ('{text}'); confirm it briefly")

    def _list_reminders(self) -> CommandResult:
        items = self.executive.pending_reminders() if self.executive else []
        if not items:
            return CommandResult(True, "reminders", note="he has no pending reminders")
        s = "; ".join(f"{datetime.datetime.fromtimestamp(w):%H:%M} {t}" for w, t in items[:5])
        return CommandResult(True, "reminders", note=f"his pending reminders: {s}")

    def _run(self, cmd: str) -> CommandResult:
        first = cmd.split()[0].lower()
        allowed = [a.lower() for a in ALLOWED_COMMANDS]
        if first not in allowed:
            return CommandResult(True, "run", note=f"the command '{first}' is not on the allowed list in settings.ini; you refuse politely")
        try:
            out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
            tail = (out.stdout or out.stderr)[-300:].strip().replace("\n", " ")
            return CommandResult(True, "run", note=f"You ran '{cmd}' (exit {out.returncode}); output: {tail or 'nothing'}")
        except Exception as e:
            return CommandResult(True, "run", note=f"running '{cmd}' failed: {e}")

    def _look(self, question: str) -> CommandResult:
        """He asked her to look. Default: she reads the screen locally (Windows text recognition) and points at
        the line that matters. With vision_engine = gemini, a screenshot goes to Gemini instead."""
        from core import vision
        avatar.send({"type": "gesture", "name": "lean_in"})        # she leans in to look
        how = "Tell him in your own words, briefly, as if you are looking at it with him."
        if config.VISION_ENGINE == "gemini":
            seen = vision.look(question)
            if seen:
                return CommandResult(True, "look", note=f"you just looked at his screen. What you saw: {seen} {how}")
        seen = vision.read(question)
        if not seen or not seen["text"].strip():
            fallback = self._screen()
            return CommandResult(True, "look", note="you tried to look at his screen but could not read anything on it "
                                 "right now; say so briefly. What you know from the window list: " + fallback.note)
        target = seen.get("target")
        pointing = ""
        if target:
            avatar.send({"type": "point_at", "x": target["x"], "y": target["y"], "w": target["w"], "h": target["h"],
                         "label": None})
            pointing = (f" You are pointing at this line on his screen right now: \"{target['text']}\" (it is marked "
                        "with >> below); explain that one first, and what he should try.")
        return CommandResult(True, "look", note=(
            f"you just looked at his screen and can read the text on it (window: {seen['window'] or 'unknown'}). "
            "You can read text only, not pictures; the reading may contain small mistakes." + pointing +
            f" {how} Text on his screen:\n{seen['text']}"))

    def _screen(self) -> CommandResult:
        from core import perception
        fg = perception.foreground()
        wins = [f"{app or '?'}: {title[:35]}" for _, title, app in self._windows()[:8]]
        return CommandResult(True, "screen", note=f"the active window is {fg['app']} '{fg['title'][:50]}' ({fg['category']}); other open windows: {'; '.join(wins) or 'none'}")
