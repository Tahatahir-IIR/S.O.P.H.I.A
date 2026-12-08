"""
Perception: cheap sensors that tell Sophia what is happening around her.

  Eyes      – background thread on the webcam (every ~2 s): who is present (FaceID), the user's
              mood (core/emotion.py), whether hands are visible. CPU only, ~40 ms per look.
  Screen    – foreground window: process, title, fullscreen, category (game/work/browsing/media/idle).
  Body      – idle time since last keyboard/mouse input, CPU load, battery.

Everything degrades gracefully: no webcam → eyes off, nothing else changes.
"""
import ctypes
import threading
import time

import config

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None
try:
    import win32gui
    import win32process
    import win32api
    import win32con
except ImportError:  # pragma: no cover
    win32gui = win32process = win32api = win32con = None

GAME_HINTS = ("game", "steam", "epicgames", "riot", "valorant", "league", "eldenring", "fortnite", "minecraft",
              "cs2", "csgo", "dota", "overwatch", "apex", "gta", "fifa", "fc24", "fc25", "rocketleague", "genshin",
              "warframe", "r5apex", "unity", "unrealengine")
WORK_HINTS = ("code", "antigravity", "pycharm", "idea", "devenv", "vscode", "cursor", "notepad++", "sublime",
              "word", "winword", "excel", "powerpnt", "obsidian", "notion", "blender", "photoshop", "figma",
              "windowsterminal", "powershell", "cmd", "python")
BROWSER_HINTS = ("chrome", "msedge", "firefox", "brave", "opera", "vivaldi")
OWN_WINDOW_TITLES = ("VRM Assistant", "Sophia", "Sophia highlight")     # the avatar's own windows
SHELL_APPS = ("lockapp", "logonui", "searchhost", "startmenuexperiencehost", "shellexperiencehost", "textinputhost")
MEDIA_HINTS = ("spotify", "vlc", "mpc", "netflix", "youtube", "twitch", "music", "video", "wmplayer", "groove")


# ── Screen / body sensors ─────────────────────────────────────────────────────
def idle_seconds() -> float:
    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
    li = LASTINPUTINFO()
    li.cbSize = ctypes.sizeof(li)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(li)):
        return 0.0
    return _tick_gap(ctypes.windll.kernel32.GetTickCount(), li.dwTime) / 1000.0


def _tick_gap(now: int, then: int) -> int:
    """Milliseconds from `then` to `now` on Windows' 32-bit tick counter.

    The counter wraps to zero every 49.7 days, and ctypes hands it over as a SIGNED number, which goes
    negative after 24.9 days of uptime: a plain subtraction then gave a negative gap, so from that day on
    he always looked "just active". Taken modulo 2^32 the gap is right at any uptime."""
    return (int(now) - int(then)) & 0xFFFFFFFF


def foreground() -> dict:
    out = {"app": "", "title": "", "fullscreen": False, "category": "idle"}
    if not win32gui:
        return out
    try:
        h = win32gui.GetForegroundWindow()
        if not h:
            return out
        title = win32gui.GetWindowText(h) or ""
        _, pid = win32process.GetWindowThreadProcessId(h)
        app = ""
        if psutil and pid:
            try:
                app = psutil.Process(pid).name().lower().replace(".exe", "")
            except Exception:
                app = ""
        l, t, r, b = win32gui.GetWindowRect(h)
        sw = win32api.GetSystemMetrics(win32con.SM_CXSCREEN)
        sh = win32api.GetSystemMetrics(win32con.SM_CYSCREEN)
        style = win32gui.GetWindowLong(h, win32con.GWL_STYLE)
        has_caption = bool(style & win32con.WS_CAPTION)
        # a maximised window still has a title bar (WS_CAPTION); a real fullscreen game/video does not
        fullscreen = (r - l) >= sw - 2 and (b - t) >= sh - 2 and not has_caption and app not in ("explorer", "")
        key = (app + " " + title).lower()
        if app in SHELL_APPS:
            # lock screen, sign-in, Start menu, search: fullscreen and borderless, but not something he is "playing"
            out.update(app=app, title=title[:80], fullscreen=False, category="idle")
            return out
        if any(g in key for g in GAME_HINTS) or (fullscreen and not any(x in key for x in BROWSER_HINTS + WORK_HINTS + MEDIA_HINTS)):
            cat = "game"
        elif any(w in key for w in WORK_HINTS):
            cat = "work"
        elif any(m in key for m in MEDIA_HINTS):
            cat = "media"
        elif any(bw in key for bw in BROWSER_HINTS):
            cat = "browsing"
        else:
            cat = "other" if app else "idle"
        out.update(app=app, title=title[:80], fullscreen=bool(fullscreen), category=cat)
    except Exception:
        pass
    return out


def screen_size() -> tuple[int, int]:
    """Primary screen in the same pixel units as window rectangles."""
    if not win32api:
        return 0, 0
    return win32api.GetSystemMetrics(win32con.SM_CXSCREEN), win32api.GetSystemMetrics(win32con.SM_CYSCREEN)


def window_rect(hwnd) -> dict | None:
    """{'l','t','r','b'} of a normal, visible window on the primary screen; None if it is gone, minimised,
    maximised, fullscreen or mostly off-screen (nothing she could sit on)."""
    if not win32gui or not hwnd:
        return None
    try:
        if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return None
        if win32gui.GetWindowPlacement(hwnd)[1] == win32con.SW_SHOWMAXIMIZED:
            return None
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        sw, sh = screen_size()
        if (r - l) >= sw - 2 and (b - t) >= sh - 2:
            return None                                   # fullscreen
        if t < 0 or t > sh - 80 or r < 120 or l > sw - 120:
            return None                                   # its top edge is not on this screen
        return {"l": int(l), "t": int(t), "r": int(r), "b": int(b)}
    except Exception:
        return None


def perchable_foreground() -> tuple[int, dict] | tuple[None, None]:
    """(hwnd, rect) of the window he is using if she could sit on its top edge, else (None, None)."""
    if not win32gui:
        return None, None
    try:
        h = win32gui.GetForegroundWindow()
        if not h or win32gui.GetClassName(h) in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
            return None, None
        _, pid = win32process.GetWindowThreadProcessId(h)
        app = psutil.Process(pid).name().lower().replace(".exe", "") if psutil and pid else ""
        title = win32gui.GetWindowText(h) or ""
        if app in SHELL_APPS or not title:
            return None, None
        if app == "electron" and title in OWN_WINDOW_TITLES:
            return None, None                             # her own window
        rect = window_rect(h)
        return (h, rect) if rect else (None, None)
    except Exception:
        return None, None


def system() -> dict:
    out = {"cpu": 0.0, "battery": None, "plugged": None}
    if psutil:
        try:
            out["cpu"] = psutil.cpu_percent(interval=None)
            b = psutil.sensors_battery()
            if b:
                out["battery"] = int(b.percent)
                out["plugged"] = bool(b.power_plugged)
        except Exception:
            pass
    return out


# ── Eyes (webcam thread) ──────────────────────────────────────────────────────
class Eyes:
    """Looks through the webcam every `interval` seconds. Read `.snapshot()` from any thread."""

    def __init__(self, interval: float = 2.0, camera: int = 0):
        self.interval = interval
        self.camera = camera
        self._lock = threading.Lock()
        self._state = {"ok": False, "present": [], "user_mood": None, "hands": 0, "faces": 0, "ts": 0.0,
                       "user_face": None, "hand_shapes": []}
        self._stop = threading.Event()
        self._wake = threading.Event()        # set by look_now(): take the next look immediately
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def stop(self):
        self._stop.set()
        self._wake.set()

    def look_now(self, timeout: float = 3.0) -> dict:
        """Take a fresh look right now (instead of waiting up to `interval`) and return that snapshot."""
        asked = time.time()
        self._wake.set()
        deadline = asked + timeout
        while time.time() < deadline:
            snap = self.snapshot()
            if snap.get("ts", 0) > asked:
                return snap
            time.sleep(0.03)
        return self.snapshot()

    def _run(self):
        try:
            import cv2
            from core.face_id import FaceID
            from core.face_mesh import FaceMesh, Hands, _bbox
            from core import emotion as emo
            from core.games import hand_shape
            fid = FaceID()
            mesh = FaceMesh(max_faces=3)
            hands = Hands()
            try:
                reader = emo.EmotionReader()
            except Exception as e:
                print(f"[Eyes] emotion model unavailable ({e}); using blendshape rules", flush=True)
                reader = None
            cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                print("[Eyes] no webcam; eyes stay closed", flush=True)
                return
            print("[Eyes] open", flush=True)
        except Exception as e:
            print(f"[Eyes] unavailable: {e}", flush=True)
            return

        while not self._stop.is_set():
            t0 = time.time()
            try:
                # flush the driver buffer so we look at "now", not a stale frame
                for _ in range(3):
                    cap.grab()
                ok, frame = cap.read()
                if ok:
                    frame = cv2.flip(frame, 1)
                    ids = fid.identify(frame) if fid.known_people() else []
                    faces = mesh.analyze(frame)
                    hand_list = hands.detect(frame)
                    present = [{"name": f["name"], "score": round(f["score"], 2)} for f in ids if f["name"]]
                    unknown = sum(1 for f in ids if not f["name"]) if ids else len(faces)
                    user_mood = None
                    # the user's mood = mood of the face recognised as him (or the biggest face if nobody is enrolled)
                    target_box = None
                    user_face = None
                    for f in ids:
                        if f["name"] == config.USER_NAME:
                            target_box = f["box"]
                    if target_box is None and not fid.known_people() and faces:
                        target_box = _bbox(max(faces, key=lambda f: _bbox(f["pts"])[2])["pts"])
                    if target_box is not None and faces:
                        # face whose bbox centre is closest to the recognised box
                        tx, ty = target_box[0] + target_box[2] / 2, target_box[1] + target_box[3] / 2
                        f = min(faces, key=lambda f: (f["pts"].mean(axis=0)[0] - tx) ** 2 + (f["pts"].mean(axis=0)[1] - ty) ** 2)
                        pose = FaceMesh.head_pose(f["pts"])
                        cx, cy = f["pts"].mean(axis=0)
                        user_face = (round(float(cx) / frame.shape[1], 3), round(float(cy) / frame.shape[0], 3))
                        if reader is not None:
                            user_mood = reader.read(frame, _bbox(f["pts"]), f["blend"], pose, hand_list, 0)
                        else:
                            user_mood = FaceMesh.mood(f["blend"])
                    with self._lock:
                        self._state = {"ok": True, "present": present, "unknown": unknown, "faces": len(faces),
                                       "hands": len(hand_list), "user_mood": user_mood, "ts": time.time(),
                                       "user_face": user_face,
                                       "hand_shapes": [hand_shape(h["pts"]) for h in hand_list]}
            except Exception as e:
                with self._lock:
                    self._state["ok"] = False
                print(f"[Eyes] error: {e}", flush=True)
            self._wake.wait(max(0.2, self.interval - (time.time() - t0)))
            self._wake.clear()
        cap.release()
