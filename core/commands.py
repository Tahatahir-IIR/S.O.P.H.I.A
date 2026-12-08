"""
Instant system commands, matched by multilingual regex before the brain is consulted.

Each handler returns a CommandResult:
  handled      – True if a command matched
  note         – a short English description of what was done; the brain turns it
                 into an in-character spoken reply in the user's language
  direct       – if set, speak this text immediately instead of asking the brain
"""
import datetime
import json
import glob
import os
import re
import shutil
import subprocess
import time
import urllib.request
import webbrowser
from dataclasses import dataclass
from urllib.parse import quote

import requests

import config
from core import avatar

try:
    import win32api
    import win32con
except ImportError:  # keeps the module importable in a text-only test
    win32api = win32con = None


@dataclass
class CommandResult:
    handled: bool = False
    name: str = ""
    note: str | None = None
    direct: str | None = None


# ── Triggers (English / French / Darija latin / Darija & Arabic script) ───────
OPEN = re.compile(r"^(?:open|launch|start|ouvre|ouvrir|lance|7el|hel|7ell|حل|افتح|شغل|شعل)\s+(.+)$", re.I)
CLOSE = re.compile(r"^(?:close|ferme|quitte|sed|sdd|سد|اغلق|أغلق|سدي)\s+(.+)$", re.I)
# Forcing is a separate, explicit request: it ends the process at once and unsaved work is lost.
FORCE_CLOSE = re.compile(r"^(?:force[- ]?(?:close|quit|kill)|kill|force la fermeture de|tue)\s+(.+)$", re.I)
PLAY = re.compile(r"^(?:play|joue|mets|met|khdm|khddem|شغل لي|شغلي|شغل)\s+(.+)$", re.I)
TIME = re.compile(r"(what time|the time|quelle heure|l'heure|wa9t|lwa9t|ch7al f (?:l)?wa9t|الوقت|شحال فالوقت|كم الساعة|الساعة)", re.I)
WEATHER = re.compile(r"(weather|météo|meteo|temps qu'il fait|jaw|ljaw|الجو|الطقس)", re.I)
NEWS = re.compile(r"\b(news|headlines|actualités|actualites|infos|akhbar|lakhbar|الأخبار|الاخبار|أخبار)\b", re.I)
MUSIC_TOGGLE = re.compile(r"(pause|resume|play) (the )?(music|musique|song|chanson|lmosi9a|الموسيقى)|(pause|reprends) la musique|w9ef lmosi9a", re.I)
MUTE = re.compile(r"\b(mute|unmute|coupe le son|remets le son|sekket|sket|سكت الصوت|كتم)\b", re.I)
SCREENSHOT = re.compile(r"(screenshot|capture d'écran|capture ecran|screen shot|tswira l screen|لقطة شاشة|سكرين)", re.I)
LOCK = re.compile(r"(lock (my )?(pc|computer|screen)|verrouille|sed lpc|9fel|قفل|سد البيسي)", re.I)
WALLPAPER = re.compile(r"(wallpaper|fond d'écran|fond d'ecran|khalfiya|الخلفية)", re.I)
JOKE = re.compile(r"(tell me a joke|a joke|une blague|nokta|goul nokta|نكتة|نكته)", re.I)
REMEMBER = re.compile(r"^(?:remember that|remember|souviens[- ]toi que|rappelle[- ]toi que|note que|3qel|3qal|تذكري أن|تذكري|عقلي)\s+(.+)$", re.I)
FORGET = re.compile(r"^(?:forget|oublie|nsa|nsay|انسي|انسى)\s+(.+)$", re.I)
WHAT_DO_YOU_KNOW = re.compile(r"(what do you (?:know|remember) about me|qu'est-ce que tu sais sur moi|ach ka?t3rfi 3liya|شنو كتعرفي عليا)", re.I)

APP_URIS = {
    "steam": "steam://open/main", "discord": "discord:", "calculator": "calc.exe", "calc": "calc.exe",
    "notepad": "notepad.exe", "edge": "msedge.exe", "chrome": "chrome.exe", "settings": "ms-settings:",
    "spotify": "spotify:", "explorer": "explorer.exe", "terminal": "wt.exe", "powershell": "powershell.exe",
    "calculatrice": "calc.exe", "navigateur": "chrome.exe", "paramètres": "ms-settings:",
}
SITES = {
    "youtube": "youtube.com", "gmail": "mail.google.com", "google": "google.com", "github": "github.com",
    "facebook": "facebook.com", "instagram": "instagram.com", "twitter": "x.com", "x": "x.com",
    "whatsapp": "web.whatsapp.com", "netflix": "netflix.com", "reddit": "reddit.com", "chatgpt": "chatgpt.com",
    "stack overflow": "stackoverflow.com", "stackoverflow": "stackoverflow.com", "wikipedia": "wikipedia.org",
    "linkedin": "linkedin.com", "twitch": "twitch.tv", "amazon": "amazon.com", "maps": "google.com/maps",
    "google maps": "google.com/maps", "drive": "drive.google.com", "google drive": "drive.google.com",
    "translate": "translate.google.com", "gemini": "gemini.google.com", "claude": "claude.ai",
    "hespress": "hespress.com", "outlook": "outlook.live.com", "telegram": "web.telegram.org",
}
_DOMAIN = re.compile(r"^(?:https?://)?[\w-]+(?:\.[\w-]+)+(?:/\S*)?$")
APP_EXES = {
    "chrome": "chrome.exe", "notepad": "notepad.exe", "calculator": "calc.exe", "calc": "calc.exe",
    "spotify": "Spotify.exe", "discord": "Discord.exe", "edge": "msedge.exe", "microsoft edge": "msedge.exe",
    "steam": "steam.exe", "settings": "SystemSettings.exe", "explorer": "explorer.exe", "vscode": "Code.exe",
    "code": "Code.exe", "word": "WINWORD.EXE", "excel": "EXCEL.EXE", "powerpoint": "POWERPNT.EXE",
}


class Commands:
    def __init__(self, memory):
        self.memory = memory
        self.last_opened: str | None = None
        self.apps = self._load_apps()

    @staticmethod
    def _load_apps() -> dict:
        try:
            with open(config.APPS_INDEX, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    # ── Entry point ───────────────────────────────────────────────────────────
    def handle(self, text: str, lang: str) -> CommandResult:
        t = text.strip().rstrip("?.!؟").strip()
        low = t.lower()

        m = REMEMBER.match(t)
        if m:
            fact = self._third_person(m.group(1).strip())
            self.memory.add_fact(fact, source="explicit")
            return self._done("remember", f"{config.USER_NAME} asked you to remember something about HIM and you saved it: '{fact}'")

        m = FORGET.match(t)
        if m:
            n = self.memory.forget(m.group(1).strip())
            return self._done("forget", f"You deleted {n} memory entries matching '{m.group(1).strip()}'")

        if WHAT_DO_YOU_KNOW.search(low):
            facts = self.memory.all_facts()
            note = ("You remember these facts about him: " + " ".join(facts[-15:])) if facts else \
                   "You do not have any stored facts about him yet."
            return self._done("recall", note)

        if TIME.search(low):
            now = datetime.datetime.now().strftime("%H:%M")
            return self._done("time", f"The current time is {now}")

        if WEATHER.search(low):
            return self._done("weather", self._weather())

        if NEWS.search(low):
            return self._done("news", self._news())

        if MUSIC_TOGGLE.search(low):
            self._key(getattr(win32con, "VK_MEDIA_PLAY_PAUSE", None))
            return self._done("music_toggle", "You toggled music play/pause")

        if MUTE.search(low):
            self._key(getattr(win32con, "VK_VOLUME_MUTE", None))
            return self._done("mute", "You toggled the system mute")

        if SCREENSHOT.search(low):
            os.system("start ms-screenclip:")
            return self._done("screenshot", "You opened the screenshot tool")

        if LOCK.search(low):
            self._done("lock", "")
            os.system("rundll32.exe user32.dll,LockWorkStation")
            return CommandResult(True, "lock", direct="Locking now.")

        if WALLPAPER.search(low) and re.search(r"(change|chang|switch|new|bdel|بدل|غير)", low):
            return self._done("wallpaper", self._wallpaper())

        if JOKE.search(low):
            return self._done("joke", self._joke())

        m = OPEN.match(t)
        if m:
            target = m.group(1).strip().lower()
            return self._done("open", self._open(target))

        m = FORCE_CLOSE.match(t)
        if m:
            return self._done("close", self._close(self._it(m.group(1)), force=True))

        m = CLOSE.match(t)
        if m:
            return self._done("close", self._close(self._it(m.group(1))))

        m = PLAY.match(t)
        if m:
            return self._done("play", self._play_youtube(m.group(1).strip()))

        return CommandResult(False)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _done(self, name: str, note: str) -> CommandResult:
        self.memory.log_event("command", {"name": name})
        return CommandResult(True, name, note or None)

    @staticmethod
    def _third_person(fact: str) -> str:
        """'my favourite game is X' → 'Taha's favourite game is X' so facts read well in the prompt."""
        u = config.USER_NAME
        rules = [(r"^(?:i am|i'm|je suis|ana)\b", f"{u} is"), (r"^i have\b|^j'ai\b", f"{u} has"),
                 (r"^i\b|^je\b|^j'", f"{u}"), (r"^my\b|^mon\b|^ma\b|^mes\b|^dyali\b", f"{u}'s")]
        for pat, rep in rules:
            if re.match(pat, fact, re.I):
                return re.sub(pat, rep, fact, count=1, flags=re.I)
        return fact

    @staticmethod
    def _key(vk):
        if win32api and vk is not None:
            win32api.keybd_event(vk, 0, 0, 0)

    def _it(self, target: str) -> str:
        """'close it' → the last thing she opened."""
        target = target.strip().lower()
        if target in ("it", "that", "ça", "ca", "hadi", "هادي") and self.last_opened:
            return self.last_opened
        return target

    def _open(self, target: str) -> str:
        """Open an app or a site. Never guesses a web address from an unknown word: a misheard
        'open <something>' used to land on https://www.<something>.com."""
        if target in APP_URIS:
            self.last_opened = target
            avatar.choreograph("open", meta={"target": target, "kind": "app"})   # she tugs it onto the screen first
            self._launch(f"start {APP_URIS[target]}")
            return f"You opened {target}"
        path = self.apps.get(target) or self._find_app(target)
        if not path and len(target) > 2:
            path = shutil.which(target) or shutil.which(target.replace(" ", ""))
        if path:
            avatar.choreograph("open", meta={"target": target, "kind": "app"})
            try:
                self._launch(f'start "" "{path}"')
                self.last_opened = target
                return f"You launched the application {target}"
            except Exception as e:
                return f"You tried to launch {target} but it failed: {e}"
        site = SITES.get(target) or SITES.get(target.replace(" ", ""))
        if not site and _DOMAIN.match(target):
            site = re.sub(r"^https?://", "", target)
        if site:
            avatar.choreograph("open", meta={"target": target, "kind": "site"})
            webbrowser.open(f"https://{site}")
            self.last_opened = target
            return f"You opened the website {site} in the browser"
        return (f"You could not find an app or a known website called '{target}' on this PC, so you opened nothing. "
                "Tell him, and ask what he meant or offer to search the web for it")

    @staticmethod
    def _launch(cmd: str):
        """Start an app through the shell, detached from her console: Electron apps (Discord...) attach to
        their parent's console and printed their logs into the middle of his 'You:' prompt."""
        null = subprocess.DEVNULL
        subprocess.Popen(cmd, shell=True, stdin=null, stdout=null, stderr=null,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _find_app(self, target: str) -> str | None:
        """Match what he said against his app index by WHOLE WORDS ('obs' → 'obs studio', 'vs code' →
        'visual studio code'). Substring matching used to launch 'sh' for 'dopper shot'."""
        words = set(re.findall(r"[^\W_]+", target.lower()))
        if not words:
            return None
        best = None
        for name, path in self.apps.items():
            name_words = set(re.findall(r"[^\W_]+", name.lower()))
            if not name_words or len(name) < 3:
                continue
            if words <= name_words or (name_words <= words and len(name_words) * 2 >= len(words)):
                score = (len(name_words ^ words), len(name))          # fewest extra words, then shortest name
                if best is None or score < best[0]:
                    best = (score, path)
        return best[1] if best else None

    @staticmethod
    def _pids(exe: str) -> list:
        try:
            import psutil
            return [p.pid for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == exe.lower()]
        except Exception:
            return []

    @staticmethod
    def _app_windows(pids: list) -> list:
        """The visible, titled top-level windows of these processes, front-most first."""
        found = []
        try:
            import win32gui
            import win32process

            def each(hwnd, _):
                if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd):
                    if win32process.GetWindowThreadProcessId(hwnd)[1] in pids:
                        found.append(hwnd)
            win32gui.EnumWindows(each, None)
        except Exception:
            return []
        return found

    @staticmethod
    def _poke_target(hwnds: list) -> dict | None:
        """The rectangle of the window whose [X] she pokes: the one he is using if it is one of them,
        else the front-most that is on the screen. None = nothing to walk to (she gestures where she is)."""
        try:
            import win32gui
            fg = win32gui.GetForegroundWindow()
        except Exception:
            fg = None
        for hwnd in ([fg] if fg in hwnds else []) + list(hwnds):
            rect = avatar.window_target(hwnd)
            if rect:
                return rect
        return None

    def _close(self, target: str, force: bool = False) -> str:
        """Ask the app to close the normal way (it can still prompt to save). Only an explicit
        'force close' / 'kill' ends the process, and the answer always says what really happened."""
        exe = APP_EXES.get(target, target if target.lower().endswith(".exe") else f"{target}.exe")
        pids = self._pids(exe)
        if not pids:
            return f"You could not close {target}: it is not running"
        # She walks over and pokes the window's [X] first; the close below fires when her finger lands
        # (at once when no avatar is connected, or after a short timeout if it does not answer).
        hwnds = self._app_windows(pids)
        avatar.choreograph("close", self._poke_target(hwnds), {"target": target, "force": bool(force)})
        if force:
            os.system(f'taskkill /IM "{exe}" /F >nul 2>&1')
            time.sleep(0.4)
            if self._pids(exe):
                return f"You tried to force {target} to close but it could not be stopped"
            return f"You force-closed {target}; anything unsaved in it is gone"
        asked = 0
        try:
            import win32con
            import win32gui

            for hwnd in hwnds:
                if win32gui.IsWindow(hwnd):                     # (it may have gone while she walked over)
                    win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                    asked += 1
        except Exception:
            asked = 0
        if not asked:                                   # no window to ask (background app): polite taskkill
            os.system(f'taskkill /IM "{exe}" >nul 2>&1')
        deadline = time.time() + 2.5
        while time.time() < deadline:
            if not self._pids(exe):
                return f"You closed {target}"
            time.sleep(0.15)
        return (f"You asked {target} to close but it is still open, most likely asking him about unsaved work. "
                f"You did not force it; tell him, and that he can say 'force close {target}' if he really wants it gone")

    @staticmethod
    def _play_youtube(song: str) -> str:
        try:
            url = f"https://www.youtube.com/results?search_query={quote(song)}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            html = urllib.request.urlopen(req, timeout=5).read().decode()
            ids = re.findall(r"watch\?v=([a-zA-Z0-9_-]{11})", html)
            webbrowser.open(f"https://www.youtube.com/watch?v={ids[0]}" if ids else url)
            return f"You started playing '{song}' on YouTube"
        except Exception as e:
            return f"You could not reach YouTube to play '{song}': {e}"

    @staticmethod
    def _weather() -> str:
        try:
            url = (f"https://api.open-meteo.com/v1/forecast?latitude={config.CITY_LAT}&longitude={config.CITY_LON}"
                   "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code")
            c = requests.get(url, timeout=5).json()["current"]
            return (f"Weather in {config.CITY} right now: {round(c['temperature_2m'])} degrees Celsius, "
                    f"humidity {c['relative_humidity_2m']} percent, wind {round(c['wind_speed_10m'])} km/h")
        except Exception as e:
            return f"The weather service could not be reached ({e})"

    @staticmethod
    def _news() -> str:
        try:
            import feedparser
            feed = feedparser.parse("https://www.hespress.com/feed")
            heads = [e.title for e in feed.entries[:3]]
            return "Top Hespress headlines: " + " | ".join(heads)
        except Exception as e:
            return f"The news feed could not be reached ({e})"

    @staticmethod
    def _joke() -> str:
        try:
            req = urllib.request.Request(
                "https://v2.jokeapi.dev/joke/Any?blacklistFlags=nsfw,religious,political,racist,sexist,explicit&type=single",
                headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as r:
                return "Tell this joke in your own words: " + json.loads(r.read().decode())["joke"]
        except Exception:
            return "The joke service is offline; improvise a short gentle joke yourself"

    @staticmethod
    def _lively_exe() -> str | None:
        """Find Lively Wallpaper wherever it is installed (the Store path changes with every update)."""
        found = shutil.which("Lively") or shutil.which("Livelycu")
        if found:
            return found
        local = os.environ.get("LOCALAPPDATA", "")
        for cand in (os.path.join(local, "Programs", "Lively Wallpaper", "Lively.exe"),
                     os.path.join(local, "Lively Wallpaper", "Lively.exe")):
            if os.path.exists(cand):
                return cand
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-AppxPackage *LivelyWallpaper*).InstallLocation"],
                                 capture_output=True, text=True, timeout=8,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()
            for loc in out:
                for cand in (os.path.join(loc.strip(), "Build", "Lively.exe"), os.path.join(loc.strip(), "Lively.exe")):
                    if os.path.exists(cand):
                        return cand
        except Exception:
            pass
        return None

    @staticmethod
    def _lively_library() -> list:
        """Every wallpaper folder in Lively's library (Store and classic installs)."""
        local = os.environ.get("LOCALAPPDATA", "")
        roots = glob.glob(os.path.join(local, "Packages", "*LivelyWallpaper*", "LocalCache", "Local", "Lively Wallpaper", "Library"))
        roots.append(os.path.join(local, "Lively Wallpaper", "Library"))
        folders = []
        for root in roots:
            for sub in ("wallpapers", os.path.join("SaveData", "wptmp")):
                folders += [d for d in sorted(glob.glob(os.path.join(root, sub, "*")))
                            if os.path.isfile(os.path.join(d, "LivelyInfo.json"))]
        return folders

    def _wallpaper(self) -> str:
        """Switch to the NEXT wallpaper in his Lively library."""
        exe = self._lively_exe()
        if not exe:
            return "You could not change the wallpaper: Lively Wallpaper is not installed on this PC"
        library = self._lively_library()
        if not library:
            return "You could not change the wallpaper: his Lively library is empty"
        self._wallpaper_i = (getattr(self, "_wallpaper_i", -1) + 1) % len(library)
        chosen = library[self._wallpaper_i]
        try:
            with open(os.path.join(chosen, "LivelyInfo.json"), encoding="utf-8") as f:
                title = json.load(f).get("Title") or "a new wallpaper"
        except Exception:
            title = "a new wallpaper"
        try:
            subprocess.Popen([exe, "setwp", "--file", chosen, "--monitor", "-1"],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return f"You changed the wallpaper to '{title}'"
        except Exception as e:
            return f"You could not change the wallpaper (Lively not running?): {e}"
