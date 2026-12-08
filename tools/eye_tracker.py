"""
Eye tracker: webcam gaze estimation with MediaPipe FaceLandmarker (iris landmarks 468-477,
52 blendshapes and the 4x4 head-pose matrix), all on CPU, plus the tricks that make a rough
webcam gaze usable: snapping to the control you look at, silent recalibration from your clicks,
and blink detection that is not fooled by looking down.

    py -3.10 -m tools.eye_tracker                 # pointer where you look (calibrates the first time)
    py -3.10 -m tools.eye_tracker --calibrate     # redo the calibration
    py -3.10 -m tools.eye_tracker --points 4      # 4x4 = 16 dots (more accurate, slower)
    py -3.10 -m tools.eye_tracker --no-snap       # free pointer only, no snapping to buttons
    py -3.10 -m tools.eye_tracker --no-point      # camera view only
    py -3.10 -m tools.eye_tracker --camera 1

How it works
    Gaze model (tools/gaze_geo.py): real 3D geometry. Your eye features give the direction you look
    in RELATIVE TO YOUR HEAD; the head's rotation (MediaPipe) turns that into a direction in space, and
    the ray from your eyes is intersected with the screen plane. Where the screen is relative to the
    camera is fitted during the calibration, so the camera can be above, below or beside the screen,
    turned or tilted, and the pointer holds when you turn, tilt or move your head. (The older model, one
    regression straight to pixels, is still fitted too: whichever is better on the check dots is kept.)
    Calibration: 13 dots (follow them with your eyes), then ~26 s keeping your eyes on a dot while
    you move your head as the screen asks (the dot visits five places), so the geometry is seen from
    many head poses, then 9 check dots it was not fitted on, four of them with your head turned: their
    honest error is shown for both models and any leftover offset is removed.
    Each start-up begins with one centre dot to re-anchor to how you sit today (--no-check skips it).
    Snapping: across the whole screen your iris moves only a few camera pixels, so a webcam knows
    where you look to within ~1-2 cm, not one pixel. The pointer therefore snaps onto the clickable
    control you are most likely looking at (button, link, tab, menu, list item, text box) in the
    window you are using, read from Windows UI Automation. Small eye movements step between
    neighbouring controls; over empty space it stays a free ring. Chromium/Electron apps (Edge,
    Chrome, VS Code...) switch their accessibility tree on at the first request, so their page
    content appears a second later.
    Click learning: when you click with the real mouse you are looking at the cursor, so every
    click is a free calibration sample. The last ~20 clicks continuously correct the pointer, which
    keeps it on target when you lean, move your chair or tilt the screen.
    Blinks: looking at the lower half of the screen lowers your eyelids. The normal lid level for
    each gaze height is learned as you go; only a quick closure well beyond it is a blink, and the
    pointer is never held longer than a blink unless your eyes are really shut.

Keys (camera window focused)                   Global hotkeys (work from any app)
    c   calibrate                                  F7  fix: look at the mouse cursor, press F7
    v   quick 5-dot check (removes an offset)
    o   pointer on/off                             F8  mouse control on/off
    s   snapping on/off                            F9  pointer on/off
    h   heatmap window on/off
    m   mouse control on/off
    r   reset blinks / heatmap / click learning
    q   quit (Esc too)

Mouse control: the cursor follows your gaze (onto the snapped control's centre when snapped); a
deliberate long blink (eyes shut 0.5-1.5 s) clicks. F8 stops it at any time. Clicks made while
mouse control is on are not learned from (the tracker put the cursor there itself).

Use from other code:
    from tools.eye_tracker import EyeTracker
    et = EyeTracker()                 # loads the calibration if there is one
    info = et.process(frame_bgr)      # dict: face, gaze (x,y)|None, on_screen, direction, blink, ...
"""
from __future__ import annotations

import argparse
import ctypes
import functools
import gc
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

from tools.gaze_geo import N_FEATURES, N_LEGACY, GeoGazeModel, eye_position, pose_features

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "face" / "face_landmarker.task"
CALIB_FILE = ROOT / "outputs" / "eye_calib.npz"
WINDOW = "Sophia Eye Tracker"
CAL_WINDOW = "Sophia Eye Calibration"
HEAT_WINDOW = "Sophia Gaze Heatmap"

# Landmark indices (on the mirrored frame "A" is the eye on the right of the image = your left eye).
EYES = {
    "A": {"corners": (33, 133),
          "c_outer": (33, 246, 130, 7), "c_inner": (133, 173, 155, 243),
          "lids": (159, 145),
          "socket_top": (159, 158, 160, 27, 29), "socket_bot": (145, 144, 153, 23, 24),
          "ring": (469, 470, 471, 472), "center": 468,
          "outline": (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)},
    "B": {"corners": (362, 263),
          "c_inner": (362, 398, 382, 463), "c_outer": (263, 466, 359, 249),
          "lids": (386, 374),
          "socket_top": (386, 385, 387, 257, 259), "socket_bot": (374, 373, 380, 253, 254),
          "ring": (474, 475, 476, 477), "center": 473,
          "outline": (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)},
}

# Per-frame features: 13 for the older model (ih iv ah av bhi bvi bh bv fx fy tx ty lid), then the head's
# rotation, the eyes' position and the eye measures in the head's frame for the geometric model
# (tools/gaze_geo.py). A change of N_FEATURES invalidates old calibrations.
LONG_BLINK = (0.5, 1.5)      # seconds with eyes shut that count as a click in mouse mode
TRAVEL_S, SETTLE_S, COLLECT_S = 0.40, 0.80, 0.95  # calibration dot travel, eye settle, and sampling time
CHECK_SETTLE_S, CHECK_COLLECT_S = 1.0, 1.0       # check dots (calibration step 3, start-up check, key v)
SAMPLES_FILE = ROOT / "outputs" / "eye_calib_samples.npz"   # raw calibration data, for diagnosing offsets
# Calibration step 2: eyes on a dot while the head moves. (where the dot is, what to do, seconds.)
# The centre first, in every direction and nearer / farther; then four other places, so the fit sees
# several gaze directions from several head poses (one place alone cannot tell a wrong screen position
# from a wrong eye scale).
HEAD_PLAN = (
    ((0.5, 0.5), "turn your head LEFT", 2.0), ((0.5, 0.5), "turn your head RIGHT", 2.0),
    ((0.5, 0.5), "tilt your head UP", 2.0), ((0.5, 0.5), "tilt your head DOWN", 2.0),
    ((0.5, 0.5), "lean CLOSER to the screen", 2.0), ((0.5, 0.5), "lean BACK", 2.0),
    ((0.2, 0.5), "turn your head LEFT and RIGHT", 3.5), ((0.8, 0.5), "turn your head LEFT and RIGHT", 3.5),
    ((0.5, 0.2), "nod UP and DOWN", 3.5), ((0.5, 0.8), "nod UP and DOWN", 3.5),
)
HEAD_PHASE_S = sum(seg[2] for seg in HEAD_PLAN)
HEAD_TRAVEL_S = 0.7          # after the dot moved: let the eyes arrive before sampling
ON_SCREEN_MARGIN = 0.08      # predicted gaze may fall this far (fraction of screen) outside and still count
SNAP_K = 1.8                 # snap to a control when the gaze is within this many sigmas of its edge
SNAP_KEEP_K = 2.4            # ...and keep it until the gaze is this far out (no flicker)
SNAP_STICKY = 1.8            # the current control's likelihood is multiplied by this
SIGMA_MIN, SIGMA_MAX = 30.0, 150.0   # px, bounds of the gaze uncertainty used for snapping
GREEN, ORANGE = "#00e676", "#ff3d00"

VK_LBUTTON, VK_RBUTTON, VK_F7, VK_F8, VK_F9 = 0x01, 0x02, 0x76, 0x77, 0x78

# Windows UI Automation control types that you can click or type into.
INTERACTIVE = {50000: "button", 50002: "check box", 50003: "combo box", 50004: "text box",
               50005: "link", 50007: "list item", 50011: "menu item", 50013: "radio button",
               50015: "slider", 50019: "tab", 50024: "tree item", 50029: "item", 50031: "button"}


# --------------------------------------------------------------------------- Windows helpers

class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


def _dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def screen_size() -> tuple[int, int]:
    try:
        u = ctypes.windll.user32
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        return 1920, 1080


def screen_ppcm() -> float | None:
    """Real pixels per cm of the primary screen (from the size the monitor reports), or None if Windows
    does not know it or the value is absurd. The geometric gaze model hangs its scale on this."""
    try:
        u, g = ctypes.windll.user32, ctypes.windll.gdi32
        hdc = u.GetDC(0)
        mm_w, mm_h = g.GetDeviceCaps(hdc, 4), g.GetDeviceCaps(hdc, 6)        # HORZSIZE, VERTSIZE
        u.ReleaseDC(0, hdc)
        sw, sh = screen_size()
        if mm_w <= 0 or mm_h <= 0:
            return None
        ppcm = 0.5 * (sw / (mm_w / 10.0) + sh / (mm_h / 10.0))
        return float(ppcm) if 20.0 <= ppcm <= 180.0 else None                # 50..460 px per inch
    except Exception:
        return None


def cursor_pos() -> tuple[int, int]:
    p = _POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def move_cursor(x: float, y: float):
    ctypes.windll.user32.SetCursorPos(int(round(x)), int(round(y)))


def left_click():
    u = ctypes.windll.user32
    u.mouse_event(0x0002, 0, 0, 0, 0)   # LEFTDOWN
    u.mouse_event(0x0004, 0, 0, 0, 0)   # LEFTUP


class InputWatcher(threading.Thread):
    """Polls the mouse buttons and F7/F8/F9 at 200 Hz on its own thread (no system hooks), so short
    clicks and key taps are never missed by the ~20 fps camera loop. Events land in self.events as
    ("click", time, (x, y)) or ("key", time, vk)."""

    def __init__(self):
        super().__init__(daemon=True, name="eye-input")
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self._halt = threading.Event()
        self.start()

    def run(self):
        gaks = ctypes.windll.user32.GetAsyncKeyState
        keys = (VK_LBUTTON, VK_RBUTTON, VK_F7, VK_F8, VK_F9)
        down = {k: bool(gaks(k) & 0x8000) for k in keys}
        while not self._halt.is_set():
            for k in keys:
                now = bool(gaks(k) & 0x8000)
                if now and not down[k]:
                    if k in (VK_LBUTTON, VK_RBUTTON):
                        self.events.put(("click", time.time(), cursor_pos()))
                    else:
                        self.events.put(("key", time.time(), k))
                down[k] = now
            time.sleep(0.005)

    def stop(self):
        self._halt.set()


# --------------------------------------------------------------------------- filters

class OneEuro:
    """One Euro filter: smooth when still, responsive when moving fast."""

    def __init__(self, min_cutoff=0.7, beta=0.004, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x.copy()
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()

    def reset(self):
        self.x = self.dx = self.t = None


class BlinkDetector:
    """Tells real blinks from eyelids that drop because you look down at the screen.

    MediaPipe's eyeBlink score rises when you look down (the upper lid follows the eye), so a fixed
    threshold froze the pointer on the lower half of the screen. Here the expected lid closure is
    learned online as a function of how far down you look (closure ~ a + b * lookDown); only a closure
    well above it on both eyes starts a blink. A closure that lasts longer than a blink without being
    deep is released ("lids low") and tracking continues, so the pointer never stays frozen.
    """

    RISE, FALL = 0.26, 0.14      # closure above the expected level that starts / ends a blink
    JUMP = 0.15                  # a blink is fast: it must also jump this much above the last frames' level
    DEEP = 0.38                  # closure that means the eyes are really shut (long-blink click)
    MAX_BLINK = 0.40             # s; a closure longer than this that is not deep was not a blink
    DECAY = 0.996                # forgetting factor of the online fit (~12 s of memory at 20 fps)
    PRIOR = (0.20, 0.45)         # starting guess for (a, b)
    PRIOR_W = 40.0               # how many frames the starting guess is worth

    def __init__(self):
        self.S = np.zeros((2, 2))
        self.r = np.zeros(2)
        self.a, self.b = self.PRIOR
        self.state = "open"      # open | closed | lidlow
        self.since = 0.0
        self.level: float | None = None   # lid closure of the last few frames while not blinking
        self.base = 0.0          # that level just before the current closure
        self.from_lidlow = False
        self.blinks = 0
        self.blink_times: deque[float] = deque()
        self.closure = self.expected = 0.0

    def _learn(self, down: float, m: float):
        self.S *= self.DECAY
        self.r *= self.DECAY
        x = np.array([1.0, down])
        self.S += np.outer(x, x)
        self.r += m * x
        a0, b0 = self.PRIOR
        p = self.PRIOR_W / 2                         # prior = pseudo-frames at lookDown 0 and 0.6
        x0, x1 = np.array([1.0, 0.0]), np.array([1.0, 0.6])
        S = self.S + p * (np.outer(x0, x0) + np.outer(x1, x1))
        r = self.r + p * (a0 * x0 + (a0 + 0.6 * b0) * x1)
        a, b = np.linalg.solve(S, r)
        self.a, self.b = float(np.clip(a, 0.0, 0.6)), float(np.clip(b, 0.0, 1.2))

    def reset(self):
        self.state = "open"
        self.level = None

    def update(self, blend: dict, now: float) -> tuple[bool, bool]:
        """Feed one frame's blendshapes. Returns (blinked, long_blink) events; self.state says
        whether the eyes are open, closed (pointer held) or open with low lids."""
        bl, br = blend.get("eyeBlinkLeft", 0.0), blend.get("eyeBlinkRight", 0.0)
        down = float(np.clip((blend.get("eyeLookDownLeft", 0.0) + blend.get("eyeLookDownRight", 0.0)) / 2, 0, 1))
        m, mn = (bl + br) / 2, min(bl, br)
        exp = self.a + self.b * down
        self.closure, self.expected = m, exp
        blinked = long_blink = False

        if self.level is None:
            self.level = m
        if self.state != "closed":
            # Open: compare with the lid level expected for this gaze height. Lids low: with the actual level.
            ref = exp if self.state == "open" else self.level
            if m - ref > self.RISE and mn - ref > self.RISE - 0.10 and m - self.level > self.JUMP:
                self.from_lidlow = self.state == "lidlow"
                self.state, self.since, self.base = "closed", now, self.level
            else:
                self._learn(down, m)
                self.level = 0.7 * self.level + 0.3 * m
                if self.state == "lidlow" and m - exp < self.FALL:
                    self.state = "open"
        else:  # closed
            dur = now - self.since
            rel = m - self.base
            if rel < self.FALL:
                self.state = "lidlow" if self.from_lidlow else "open"
                if dur < self.MAX_BLINK:
                    blinked = True
                    self.blinks += 1
                    self.blink_times.append(now)
                elif LONG_BLINK[0] <= dur <= LONG_BLINK[1]:
                    long_blink = True
            elif dur > self.MAX_BLINK and not (rel > self.DEEP and m > 0.55):
                # Not a blink: the lids just followed the eyes down. Track again in "lids low" mode.
                self.state, self.level = "lidlow", m
        return blinked, long_blink

    def rate(self, now: float) -> float:
        while self.blink_times and now - self.blink_times[0] > 60:
            self.blink_times.popleft()
        return float(len(self.blink_times))


# --------------------------------------------------------------------------- gaze model

class GazeModel:
    """The older model: ridge regression from binocular eye + blendshape + eyelid + head features straight
    to screen pixels. Head terms are learned from the head-movement step of the calibration. Good with a
    still head; kept as the fallback for the geometric model (tools/gaze_geo.py), which holds when the
    head turns."""

    kind = "ridge"

    # Floors on feature spread, so a feature that barely varied during calibration can't get a huge weight.
    MIN_SD = np.array([
        0.012, 0.012,          # ih, iv (mean iris h/v)
        0.012, 0.012,          # ah, av (eye A iris)
        0.012, 0.012,          # bhi, bvi (eye B iris)
        0.03, 0.03,            # bh, bv (blendshape gaze)
        0.03, 0.03,            # fx, fy (head direction)
        1.0, 1.0,              # tx, ty (head position, cm)
        0.01,                  # lid (eyelid opening / eye width)
        0.002, 0.002, 0.002,   # quadratic iris terms
        0.01, 0.01,            # quadratic blendshape terms
    ])
    # Per-feature ridge penalty multipliers.
    PENALTY = np.array([
        1.0, 1.0,
        1.5, 1.5,
        1.5, 1.5,
        0.8, 0.8,
        3.0, 3.0,
        5.0, 5.0,
        1.5,
        3.0, 3.0, 3.0,
        2.5, 2.5,
    ])
    LAM = 0.08

    def __init__(self):
        self.mu = self.sd = self.W = None
        self.screen = None
        self.error_px = None
        self.sigma = None        # per-axis spread of the calibration residuals (px)

    @staticmethod
    def expand(f: np.ndarray) -> np.ndarray:
        f = np.atleast_2d(np.asarray(f, dtype=float))[:, :N_LEGACY]    # (the rest is for the geometric model)
        ih, iv, bh, bv = f[:, 0:1], f[:, 1:2], f[:, 6:7], f[:, 7:8]
        return np.hstack([f, ih * ih, iv * iv, ih * iv, bh * bh, bv * bv])

    def fit(self, feats: np.ndarray, targets: np.ndarray, screen) -> float:
        X = self.expand(feats)
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), self.MIN_SD)
        Z = np.hstack([np.clip((X - self.mu) / self.sd, -4.5, 4.5), np.ones((len(X), 1))])
        reg = np.diag(np.append(self.LAM * len(X) * self.PENALTY, 0.0))
        self.W = np.linalg.solve(Z.T @ Z + reg, Z.T @ targets)
        self.screen = (int(screen[0]), int(screen[1]))
        res = self.predict_batch(feats) - targets
        self.error_px = float(np.median(np.linalg.norm(res, axis=1)))
        self.sigma = 1.4826 * np.median(np.abs(res), axis=0)
        return self.error_px

    @property
    def ready(self) -> bool:
        return self.W is not None

    def predict_batch(self, f: np.ndarray) -> np.ndarray:
        X = self.expand(f)
        Z = np.hstack([np.clip((X - self.mu) / self.sd, -4.5, 4.5), np.ones((len(X), 1))])
        return Z @ self.W

    def predict(self, f: np.ndarray) -> np.ndarray:
        return self.predict_batch(f)[0]

    def bake(self, coef):
        """Fold a ClickAdapter correction (pred + [1, (x-cx)/sw, (y-cy)/sh] @ coef) into the weights,
        so it is saved with the calibration. The output is linear in the weights, so this is exact."""
        if coef is None or self.W is None:
            return
        sw, sh = self.screen
        D = np.vstack([coef[1] / sw, coef[2] / sh])          # d(correction)/d(pred), 2x2
        e = coef[0] - 0.5 * coef[1] - 0.5 * coef[2]
        self.W = self.W @ (np.eye(2) + D)
        self.W[-1] += e                                      # last row = intercept (Z's column of ones)

    def save(self, path: Path = CALIB_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, kind="ridge", mu=self.mu, sd=self.sd, W=self.W, screen=np.array(self.screen),
                 error_px=self.error_px, sigma=self.sigma, n_features=N_FEATURES)

    def load(self, path: Path = CALIB_FILE) -> bool:
        if not path.exists():
            return False
        try:
            d = np.load(path)
            if "n_features" not in d.files or int(d["n_features"]) != N_FEATURES:
                print("[Eyes] the saved calibration is from an older version; please recalibrate")
                return False
            self.mu, self.sd, self.W = d["mu"], d["sd"], d["W"]
            self.screen = tuple(int(v) for v in d["screen"])
            self.error_px = float(d["error_px"])
            self.sigma = d["sigma"]
            return True
        except Exception as e:
            print(f"[Eyes] could not load calibration: {e}")
            return False


def load_calibration(path: Path = CALIB_FILE):
    """The saved gaze model, whichever kind it is; an empty GazeModel when there is none (or an old one)."""
    empty = GazeModel()
    if not Path(path).exists():
        return empty
    try:
        d = np.load(path)
        if "n_features" not in d.files or int(d["n_features"]) != N_FEATURES:
            print("[Eyes] the saved calibration is from an older version; please recalibrate")
            return empty
        if "kind" in d.files and str(d["kind"]) == "geo":
            geo = GeoGazeModel()
            geo.load_from(d)
            return geo
        empty.load(path)
        return empty
    except Exception as e:
        print(f"[Eyes] could not load calibration: {e}")
        return GazeModel()


class ClickAdapter:
    """Silent recalibration from your ordinary mouse clicks: when you click you are looking at the
    cursor, so each click is a free calibration sample. Fits a small correction (shift plus mild
    scale/rotation) of the calibrated gaze to the last clicks, newest weighted most, so the pointer
    follows you when you lean, move your chair or tilt the screen."""

    MAX = 20         # clicks remembered
    HALF = 8         # a click's weight halves every 8 newer clicks
    LAM = 0.15       # pull of the scale/rotation terms toward "no change"

    def __init__(self):
        self.samples: deque = deque(maxlen=self.MAX)   # (feats, target xy, weight)
        self.coef = None                               # (3, 2): shift, and slopes vs x and y
        self.err2 = None                               # recent squared error per axis seen at clicks

    def reset(self):
        self.samples.clear()
        self.coef = None
        self.err2 = None

    def __len__(self):
        return len(self.samples)

    def correct(self, pred: np.ndarray, screen) -> np.ndarray:
        if self.coef is None:
            return pred
        sw, sh = screen
        x = np.array([1.0, (pred[0] - sw / 2) / sw, (pred[1] - sh / 2) / sh])
        return pred + x @ self.coef

    def add(self, feats, target, model: GazeModel, strong: bool = False) -> float:
        """Learn from one click; returns how far (px) the pointer was from the click before learning."""
        before = self.correct(model.predict(feats), model.screen)
        e = np.asarray(target, float) - before
        self.err2 = e ** 2 if self.err2 is None else 0.7 * self.err2 + 0.3 * e ** 2
        self.samples.append((np.asarray(feats, float), np.asarray(target, float), 2.0 if strong else 1.0))
        self.fit(model)
        return float(np.linalg.norm(e))

    def fit(self, model: GazeModel):
        if not self.samples or not model.ready:
            self.coef = None
            return
        F = np.array([s[0] for s in self.samples])
        T = np.array([s[1] for s in self.samples])
        w0 = np.array([s[2] for s in self.samples])
        P = model.predict_batch(F)
        sw, sh = model.screen
        X = np.column_stack([np.ones(len(P)), (P[:, 0] - sw / 2) / sw, (P[:, 1] - sh / 2) / sh])
        age = np.arange(len(P))[::-1]                    # 0 = newest click
        w = w0 * 0.5 ** (age / self.HALF)
        R = T - P
        keep = np.ones(len(P), bool)
        coef = np.zeros((3, 2))
        for _ in range(3):                               # robust: drop clicks you made without looking
            wk = w * keep
            A = X.T @ (X * wk[:, None]) + np.diag([1e-3, self.LAM, self.LAM])
            coef = np.linalg.solve(A, X.T @ (R * wk[:, None]))
            if len(P) < 5:
                break
            res = np.linalg.norm(R - X @ coef, axis=1)
            new_keep = res <= max(3.0 * float(np.median(res[keep])), 80.0)
            if (new_keep == keep).all():
                break
            keep = new_keep
        self.coef = coef


# --------------------------------------------------------------------------- tracker

class EyeTracker:
    def __init__(self, calib: Path = CALIB_FILE):
        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_tracking_confidence=0.5,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True,
        )
        self.landmarker = FaceLandmarker.create_from_options(opts)
        self._t0 = time.time()
        self._last_ts = -1
        self.model = load_calibration(calib)
        self.adapter = ClickAdapter()
        self.blinker = BlinkDetector()
        self.filter = OneEuro(min_cutoff=0.7, beta=0.004)          # on screen pixels
        self.feat_filter = OneEuro(min_cutoff=1.6, beta=0.15)      # on eye/head features
        self._feats: np.ndarray | None = None
        self._hist: deque[tuple[float, np.ndarray]] = deque(maxlen=12)
        self._hold: np.ndarray | None = None

    @property
    def blinks(self) -> int:
        return self.blinker.blinks

    # -- per frame ---------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, now: float | None = None) -> dict:
        """frame_bgr should already be mirrored (selfie view) if you want left/right as you see it."""
        now = time.time() if now is None else now
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = max(int((now - self._t0) * 1000), self._last_ts + 1)
        self._last_ts = ts
        res = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        info = {"face": False, "gaze": None, "on_screen": None, "direction": "no face", "blink": False,
                "lidlow": False, "long_blink": False, "blinks": self.blinker.blinks,
                "blink_rate": self.blinker.rate(now)}
        if not res.face_landmarks:
            self.blinker.reset()
            self._hold = None
            return info

        pts = np.array([(lm.x * w, lm.y * h) for lm in res.face_landmarks[0]], dtype=np.float64)
        blend = {b.category_name: b.score for b in res.face_blendshapes[0]} if res.face_blendshapes else {}
        M = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else np.eye(4)
        R, t = M[:3, :3], M[:3, 3]
        fwd = R[:, 2]                                    # face forward vector in camera space
        yaw = math.degrees(math.atan2(fwd[0], fwd[2]))
        pitch = math.degrees(math.asin(float(np.clip(fwd[1], -1, 1))))

        eyes = {k: self._eye(pts, v) for k, v in EYES.items()}
        ah, av = eyes["A"]["h"], eyes["A"]["v"]
        bhi, bvi = eyes["B"]["h"], eyes["B"]["v"]
        ih, iv = 0.5 * (ah + bhi), 0.5 * (av + bvi)
        lid = 0.5 * (eyes["A"]["open"] + eyes["B"]["open"])   # lids follow vertical gaze: a useful cue
        # Blendshape gaze (mirrored frame: "Left" in blendshape names = subject's left).
        bh = ((blend.get("eyeLookOutLeft", 0) - blend.get("eyeLookInLeft", 0))
              + (blend.get("eyeLookInRight", 0) - blend.get("eyeLookOutRight", 0))) / 2
        bv = ((blend.get("eyeLookDownLeft", 0) + blend.get("eyeLookDownRight", 0))
              - (blend.get("eyeLookUpLeft", 0) + blend.get("eyeLookUpRight", 0))) / 2

        _, long_blink = self.blinker.update(blend, now)
        closed = self.blinker.state == "closed"
        # For the geometric model: the head's rotation, where the eyes are in space (the pixel between
        # them, at the head's distance), and the eye measures in the head's own frame.
        depth = float(-t[2]) if res.facial_transformation_matrixes and t[2] < -5.0 else 55.0
        o = eye_position(0.5 * (eyes["A"]["mid"] + eyes["B"]["mid"]), (w, h), depth)
        raw = np.concatenate([
            np.array([ih, iv, ah, av, bhi, bvi, bh, bv, fwd[0], fwd[1], t[0], t[1], lid], dtype=float),
            pose_features(R, o, eyes["A"], eyes["B"])])
        if not closed or self._feats is None:
            self._feats = self.feat_filter(raw, now)
        feats = self._feats

        bl, br = blend.get("eyeBlinkLeft", 0.0), blend.get("eyeBlinkRight", 0.0)
        info.update(face=True, pts=pts, eyes=eyes, blend=blend, yaw=yaw, pitch=pitch, head_t=t,
                    iris_h=ih, iris_v=iv, look_h=bh, look_v=bv, feats=feats.copy(),
                    openness=(1 - bl, 1 - br), blink=closed, lidlow=self.blinker.state == "lidlow",
                    long_blink=long_blink, blinks=self.blinker.blinks, blink_rate=self.blinker.rate(now),
                    closure=self.blinker.closure, expected=self.blinker.expected,
                    direction="eyes closed" if closed else self._direction(bh, bv, ih))

        if self.model.ready:
            sw, sh = self.model.screen
            if not closed:
                pred = self.adapter.correct(self.model.predict(feats), self.model.screen)
                g = self.filter(pred, now)
                self._hist.append((now, g.copy()))
                self._hold = None
            else:
                if self._hold is None and self._hist:
                    # The lids start closing a frame or two before the blink is recognised: go back ~0.1 s.
                    self._hold = next((hg for ht, hg in reversed(self._hist) if now - ht >= 0.10),
                                      self._hist[0][1]).copy()
                    if self.filter.x is not None:
                        self.filter.x = self._hold.copy()
                g = self._hold
                if g is not None and now - self.blinker.since > 2.0:
                    g = None                                 # eyes shut for a while: no pointer
            if g is not None:
                mx, my = ON_SCREEN_MARGIN * sw, ON_SCREEN_MARGIN * sh
                on = (-mx <= g[0] <= sw + mx) and (-my <= g[1] <= sh + my) and abs(yaw) < 40 and abs(pitch) < 35
                info["gaze"] = (float(np.clip(g[0], 0, sw - 1)), float(np.clip(g[1], 0, sh - 1)))
                info["on_screen"] = bool(on)
        else:
            info["on_screen"] = abs(yaw) < 25 and abs(pitch) < 25 and abs(bh) < 0.5
        return info

    @staticmethod
    def _eye(pts: np.ndarray, spec: dict) -> dict:
        # Multi-point corner clusters reduce single-landmark pixel jitter
        c_out = pts[list(spec["c_outer"])].mean(0)
        c_in = pts[list(spec["c_inner"])].mean(0)
        c1, c2 = (c_out, c_in) if c_out[0] < c_in[0] else (c_in, c_out)
        axis = c2 - c1
        width = float(np.linalg.norm(axis)) or 1.0
        u = axis / width
        n = np.array([-u[1], u[0]])                      # points down on the image

        # Multi-point orbital/socket reference so eyelid movement doesn't cancel vertical iris shift
        s_top = pts[list(spec["socket_top"])].mean(0)
        s_bot = pts[list(spec["socket_bot"])].mean(0)
        mid_horiz = 0.5 * (c1 + c2)
        mid_vert = 0.65 * mid_horiz + 0.35 * (0.5 * (s_top + s_bot))

        ring = pts[list(spec["ring"])]
        center = pts[spec["center"]]
        iris = 0.5 * ring.mean(0) + 0.5 * center
        radius = float(np.mean(np.linalg.norm(ring - iris, axis=1)))
        top, bot = pts[spec["lids"][0]], pts[spec["lids"][1]]
        dh = iris - mid_horiz
        dv = iris - mid_vert
        return {"iris": iris, "radius": radius, "mid": mid_horiz, "mid_v": mid_vert, "top": top, "bot": bot,
                "c1": pts[spec["corners"][0]], "c2": pts[spec["corners"][1]],
                "h": float(dh @ u) / width,              # ~ -0.2 (left) .. +0.2 (right)
                "v": float(dv @ n) / width,              # + = down
                "open": float(np.linalg.norm(bot - top)) / width,
                "outline": pts[list(spec["outline"])]}

    @staticmethod
    def _direction(bh: float, bv: float, ih: float) -> str:
        # Mirrored view: iris moving right on the image = you look to your right.
        horiz = "right" if (ih > 0.045 or bh > 0.22) else "left" if (ih < -0.045 or bh < -0.22) else ""
        vert = "down" if bv > 0.25 else "up" if bv < -0.20 else ""
        return (vert + " " + horiz).strip() or "center"

    def blink_rate(self, now: float) -> float:
        return self.blinker.rate(now)

    def reset_blinks(self):
        self.blinker.blinks = 0
        self.blinker.blink_times.clear()

    def learn_click(self, feats, target_xy, strong: bool = False) -> float | None:
        """You looked at target_xy (you clicked there): correct the pointer. Returns the error before."""
        if not self.model.ready:
            return None
        return self.adapter.add(feats, target_xy, self.model, strong)

    def recenter(self, target_xy, feats):
        """F7: you are looking at target_xy right now."""
        return self.learn_click(feats, target_xy, strong=True)

    def sigma(self) -> np.ndarray:
        """Current gaze uncertainty per axis (px), from the calibration and from recent clicks."""
        s = np.array(self.model.sigma if self.model.sigma is not None else (60.0, 60.0), float)
        if self.adapter.err2 is not None:
            s = np.sqrt(0.5 * s ** 2 + 0.5 * self.adapter.err2)
        return np.clip(s, SIGMA_MIN, SIGMA_MAX)


# --------------------------------------------------------------------------- UI targets (snapping)

class UITargets(threading.Thread):
    """Clickable controls of the window you are using (buttons, links, tabs, list items, menus,
    text boxes...) read from Windows UI Automation on a background thread, about once a second and
    right after each click. One cached query takes ~30-100 ms."""

    def __init__(self, sw: int, sh: int):
        super().__init__(daemon=True, name="eye-ui-targets")
        self.sw, self.sh = sw, sh
        self._lock = threading.Lock()
        self._rects = np.zeros((0, 4))
        self._labels: list[str] = []
        self.ok: bool | None = None          # None = starting, False = UI Automation unavailable
        self.query_ms = 0.0
        self._poke = threading.Event()
        self._halt = threading.Event()
        self.start()

    def snapshot(self) -> tuple[np.ndarray, list[str]]:
        with self._lock:
            return self._rects, self._labels

    def poke(self):
        """Something was clicked: the UI probably changed, refresh soon."""
        self._poke.set()

    def stop(self):
        self._halt.set()
        self._poke.set()

    def run(self):
        try:
            import comtypes
            import comtypes.client
            comtypes.CoInitialize()
            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as UIA
            uia = comtypes.client.CreateObject(UIA.CUIAutomation, interface=UIA.IUIAutomation)
            types = functools.reduce(uia.CreateOrCondition,
                                     [uia.CreatePropertyCondition(UIA.UIA_ControlTypePropertyId, c) for c in INTERACTIVE])
            cond = uia.CreateAndCondition(types, uia.CreatePropertyCondition(UIA.UIA_IsOffscreenPropertyId, False))
            cache = uia.CreateCacheRequest()
            for p in (UIA.UIA_BoundingRectanglePropertyId, UIA.UIA_ControlTypePropertyId, UIA.UIA_NamePropertyId):
                cache.AddProperty(p)
        except Exception as e:
            print(f"[Eyes] UI Automation unavailable, snapping off: {e}")
            self.ok = False
            return
        self.ok = True
        me = os.getpid()
        u = ctypes.windll.user32
        while not self._halt.is_set():
            hwnd = u.GetForegroundWindow()
            pid = ctypes.c_ulong()
            u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            interval = 1.0
            if hwnd and pid.value != me:          # our own windows: keep the last app's controls
                t0 = time.time()
                try:
                    rects, labels = self._query(uia, UIA, cond, cache, hwnd)
                except Exception:                 # window closed mid-query, app busy...
                    rects, labels = np.zeros((0, 4)), []
                dt = time.time() - t0
                self.query_ms = 1000 * dt
                with self._lock:
                    self._rects, self._labels = rects, labels
                interval = min(max(0.8, 4 * dt), 3.0)
            # Wait for the next refresh, a click, or a window switch.
            t_end = time.time() + interval
            while time.time() < t_end and not self._halt.is_set():
                if self._poke.wait(0.1):
                    self._poke.clear()
                    time.sleep(0.3)               # let the app redraw after the click
                    break
                if u.GetForegroundWindow() != hwnd:
                    break

    def _query(self, uia, UIA, cond, cache, hwnd) -> tuple[np.ndarray, list[str]]:
        arr = uia.ElementFromHandle(hwnd).FindAllBuildCache(UIA.TreeScope_Descendants, cond, cache)
        if arr is None:
            return np.zeros((0, 4)), []
        wr = _RECT()
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(wr))
        max_area = 0.06 * self.sw * self.sh       # skip huge things (document areas, big panes)
        rects, labels, seen = [], [], set()
        for i in range(min(arr.Length, 3000)):
            el = arr.GetElement(i)
            r = el.CachedBoundingRectangle
            x0, y0, x1, y1 = r.left, r.top, r.right, r.bottom
            w, h = x1 - x0, y1 - y0
            if w < 6 or h < 6 or w * h > max_area or (x0, y0, x1, y1) in seen:
                continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (0 <= cx < self.sw and 0 <= cy < self.sh):
                continue
            if not (wr.left - 8 <= cx <= wr.right + 8 and wr.top - 8 <= cy <= wr.bottom + 8):
                continue                          # scrolled out of the window
            seen.add((x0, y0, x1, y1))
            name = (el.CachedName or "").strip().replace("\n", " ")
            kind = INTERACTIVE.get(el.CachedControlType, "control")
            rects.append((x0, y0, x1, y1))
            labels.append(f"{kind}: {name[:40]}" if name else kind)
        return np.array(rects, float).reshape(-1, 4), labels


def _erf(x: np.ndarray) -> np.ndarray:
    """Vectorised erf (Abramowitz-Stegun 7.1.26, error < 1.5e-7)."""
    s = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-x * x)
    return s * y


def _phi(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(z / math.sqrt(2.0)))


class Magnet:
    """Picks the control you are most likely looking at. Each control's likelihood is the chance
    that a gaze somewhere on it, blurred by the tracker's error, lands where the gaze is, divided by
    its area: small buttons win when the gaze is near them, big items win when it is clearly inside
    them. Only controls within SNAP_K sigmas count, and the current one is sticky."""

    def __init__(self):
        self.rect: np.ndarray | None = None
        self.label = ""

    def clear(self):
        self.rect, self.label = None, ""

    def pick(self, g, rects: np.ndarray, labels: list[str], sigma) -> tuple[np.ndarray, str] | None:
        if g is None or len(rects) == 0:
            self.clear()
            return None
        gx, gy = g
        sx, sy = float(sigma[0]), float(sigma[1])
        x0, y0, x1, y1 = rects[:, 0], rects[:, 1], rects[:, 2], rects[:, 3]
        dx = np.maximum(np.maximum(x0 - gx, gx - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - gy, gy - y1), 0.0)
        nd = np.hypot(dx / sx, dy / sy)
        area = np.maximum((x1 - x0) * (y1 - y0), 1.0)
        lik = ((_phi((x1 - gx) / sx) - _phi((x0 - gx) / sx))
               * (_phi((y1 - gy) / sy) - _phi((y0 - gy) / sy)) / area)
        reach = np.full(len(rects), SNAP_K)
        if self.rect is not None:
            for i in np.flatnonzero(np.all(np.abs(rects - self.rect) < 6, axis=1)):
                if labels[i] == self.label:
                    reach[i] = SNAP_KEEP_K
                    lik[i] *= SNAP_STICKY
                    break
        lik = np.where(nd <= reach, lik, 0.0)
        i = int(np.argmax(lik))
        if lik[i] <= 0.0:
            self.clear()
            return None
        self.rect, self.label = rects[i].copy(), labels[i]
        return self.rect, self.label


# --------------------------------------------------------------------------- calibration

def calib_points(n: int, sw: int, sh: int, margin=0.06) -> list[tuple[int, int]]:
    xs = np.linspace(margin, 1 - margin, n)
    ys = np.linspace(margin, 1 - margin, n)
    pts = [(int(x * sw), int(y * sh)) for y in ys for x in xs]
    pts.sort(key=lambda p: (round(p[1]), p[0]))
    # Snake order so the eyes travel short distances.
    rows = [pts[i:i + n] for i in range(0, len(pts), n)]
    ordered = [p for i, r in enumerate(rows) for p in (r if i % 2 == 0 else r[::-1])]
    # Add 4 inner quadrant targets when n == 3 for much better interior screen accuracy (13 points total)
    if n == 3:
        ordered.extend([(int(0.30 * sw), int(0.30 * sh)), (int(0.70 * sw), int(0.30 * sh)),
                        (int(0.70 * sw), int(0.70 * sh)), (int(0.30 * sw), int(0.70 * sh))])
    return ordered


def _fullscreen(name: str):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def _center_text(img, text, y, scale=1.0, color=(230, 230, 230), thick=2):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(img, text, ((img.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _check_points(sw: int, sh: int) -> list[tuple[int, int]]:
    """Centre plus four points between the calibration dots (places the model was not fitted on)."""
    return [(sw // 2, sh // 2), (int(0.20 * sw), int(0.20 * sh)), (int(0.80 * sw), int(0.20 * sh)),
            (int(0.80 * sw), int(0.80 * sh)), (int(0.20 * sw), int(0.80 * sh))]


def _turned_check_points(sw: int, sh: int) -> list[tuple[tuple[int, int], str]]:
    """Check dots looked at with the head turned: the honest test of "any angle"."""
    return [((int(0.50 * sw), int(0.38 * sh)), "turn your HEAD a little to the LEFT, eyes on the dot"),
            ((int(0.36 * sw), int(0.62 * sh)), "turn your HEAD a little to the RIGHT, eyes on the dot"),
            ((int(0.64 * sw), int(0.62 * sh)), "tilt your HEAD a little UP, eyes on the dot"),
            ((int(0.50 * sw), int(0.50 * sh)), "tilt your HEAD a little DOWN, eyes on the dot")]


def _report_bias(name: str, model, F: np.ndarray, T: np.ndarray):
    """Print the average offset per target, so a systematic drift (e.g. always top-left) is visible."""
    P = model.predict_batch(F)
    for tgt in np.unique(T, axis=0):
        sel = np.all(T == tgt, axis=1)
        d = (P[sel] - tgt).mean(0)
        if np.hypot(*d) > 60:
            print(f"[Eyes]   {name}: at ({tgt[0]:.0f},{tgt[1]:.0f}) pointer lands {d[0]:+.0f},{d[1]:+.0f} px away")


def _look_at_dots(tracker: EyeTracker, cap, points, header: str, keep_window: bool = False, cues=None):
    """Fullscreen dots, one at a time. Returns [(median features, target)] or None if Esc.
    cues: per dot, what to do with the head while looking at it (None = nothing); those dots wait longer."""
    sw, sh = screen_size()
    _fullscreen(CAL_WINDOW)
    bg = np.full((sh, sw, 3), 24, np.uint8)
    out = []
    for i, (px, py) in enumerate(points):
        cue = cues[i] if cues else None
        settle = CHECK_SETTLE_S + (1.4 if cue else 0.0)        # time to turn the head and look back
        t0, fs = time.time(), []
        while True:
            el = time.time() - t0
            if el > settle + CHECK_COLLECT_S and len(fs) >= 6:
                break
            if el > settle + CHECK_COLLECT_S + 3.0:            # face lost: skip this dot
                break
            img = bg.copy()
            _center_text(img, header, 60, 0.9)
            if cue:
                _center_text(img, cue, 115, 1.0, (255, 200, 0), 2)
            settled = el >= settle
            r = int(26 - 16 * min(el / settle, 1.0))
            cv2.circle(img, (px, py), r + 6, (0, 230, 120) if settled else (255, 200, 0), 2, cv2.LINE_AA)
            cv2.circle(img, (px, py), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(img, f"{i + 1}/{len(points)}", (24, sh - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (150, 150, 150), 1, cv2.LINE_AA)
            cv2.imshow(CAL_WINDOW, img)
            if (cv2.waitKey(1) & 0xFF) == 27:
                cv2.destroyWindow(CAL_WINDOW)
                return None
            ok, fr = cap.read()
            if not ok:
                continue
            info = tracker.process(cv2.flip(fr, 1))
            if settled and info["face"] and not info["blink"]:
                fs.append(info["feats"].copy())
        if len(fs) >= 4:
            out.append((np.median(np.array(fs), axis=0), (px, py)))
    if not keep_window:
        cv2.destroyWindow(CAL_WINDOW)
    return out


def quick_check(tracker: EyeTracker, cap, points) -> list[float] | None:
    """Re-anchor the pointer to how you sit right now: look at a few dots, each becomes a strong
    click-learning sample. Returns how far off the pointer was at each dot (before the fix)."""
    if not tracker.model.ready:
        return None
    got = _look_at_dots(tracker, cap, points, "Quick check: look at the dot until it turns green")
    if not got:
        return None
    before = [float(np.linalg.norm(np.asarray(t, float)
                                   - tracker.adapter.correct(tracker.model.predict(f), tracker.model.screen)))
              for f, t in got]
    for f, t in got:
        tracker.learn_click(f, t, strong=True)
    tracker.filter.reset()
    return before


def calibrate(tracker: EyeTracker, cap, grid: int = 3) -> bool:
    """Fullscreen dots, then a head-movement step; returns True if a new calibration was saved."""
    sw, sh = screen_size()
    points = calib_points(grid, sw, sh)
    _fullscreen(CAL_WINDOW)
    bg = np.full((sh, sw, 3), 24, np.uint8)
    old_model = tracker.model

    def frame_info():
        ok, fr = cap.read()
        return tracker.process(cv2.flip(fr, 1)) if ok else None

    def show(img) -> bool:
        """Show a frame; False when Esc was pressed."""
        cv2.imshow(CAL_WINDOW, img)
        if (cv2.waitKey(1) & 0xFF) == 27:
            cv2.destroyWindow(CAL_WINDOW)
            return False
        return True

    # Intro: wait for space, show whether the face is visible.
    while True:
        img = bg.copy()
        info = frame_info()
        face = info is not None and info["face"]
        _center_text(img, "EYE CALIBRATION", sh // 2 - 160, 1.6, (255, 200, 0), 3)
        _center_text(img, "1) Follow the moving dot with your EYES (keep your head comfortable and still).",
                     sh // 2 - 80, 0.95)
        _center_text(img, "2) Then keep your eyes on a dot while you move your HEAD as the screen asks (the dot moves 4 times).",
                     sh // 2 - 35, 0.95)
        _center_text(img, "3) Finally look at 9 check dots, the last 4 with your head turned - the honest test.",
                     sh // 2 + 10, 0.95)
        _center_text(img, "Press SPACE to start, Esc to cancel.", sh // 2 + 65, 1.0)
        _center_text(img, "Face found - ready!" if face else "No face found: check light and camera",
                     sh // 2 + 125, 0.9, (0, 220, 120) if face else (0, 80, 255))
        cv2.imshow(CAL_WINDOW, img)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            cv2.destroyWindow(CAL_WINDOW)
            return False
        if k == 32 and face:
            break

    feats, targets = [], []
    prev_px, prev_py = sw // 2, sh // 2
    for i, (px, py) in enumerate(points):
        t0 = time.time()
        travel = TRAVEL_S if i > 0 else 0.8          # first dot glides out from the centre text
        point_feats = []
        last_feat = None
        while True:
            el = time.time() - t0
            if el > travel + SETTLE_S + COLLECT_S and len(point_feats) >= 10:
                break
            if el > travel + SETTLE_S + COLLECT_S + 3.5:     # timeout: move on
                break
            # Smoothly glide the dot from the previous point so the eyes track it naturally
            if el < travel:
                u = 0.5 - 0.5 * math.cos(math.pi * (el / travel))
                cx, cy = int(prev_px + u * (px - prev_px)), int(prev_py + u * (py - prev_py))
                r, ring_col = 24, (180, 180, 180)
            else:
                cx, cy = px, py
                settle_u = min((el - travel) / SETTLE_S, 1.0)
                r = int(26 - 16 * settle_u)
                ring_col = (0, 230, 120) if settle_u >= 1.0 else (255, 200, 0)
            img = bg.copy()
            cv2.circle(img, (cx, cy), r + 6, ring_col, 2, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), max(r // 3, 4),
                       (0, 0, 255) if el >= travel + SETTLE_S else (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(img, f"Point {i + 1}/{len(points)}", (24, sh - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (150, 150, 150), 1, cv2.LINE_AA)
            if not show(img):
                tracker.model = old_model
                return False
            info = frame_info()
            if el >= travel + SETTLE_S and info is not None and info["face"] and not info["blink"]:
                f = info["feats"].copy()
                # Reject frames where the eye is still mid-saccade
                if last_feat is None or np.linalg.norm(f[:8] - last_feat[:8]) < 0.08:
                    point_feats.append(f)
                last_feat = f
        prev_px, prev_py = px, py
        if len(point_feats) >= 4:
            pf = np.array(point_feats)
            # Keep the tightest 80% of samples around this dot's median eye features
            dist = np.linalg.norm(pf[:, :8] - np.median(pf[:, :8], axis=0), axis=1)
            for f in pf[dist <= np.percentile(dist, 80)]:
                feats.append(f)
                targets.append((px, py))

    # Head-movement step: the eyes stay on a dot while the head moves, and the dot visits five places
    # (HEAD_PLAN). The geometric model needs this: it is where it sees the same gaze target from many
    # head poses, and several gaze directions per head pose.
    cx, cy = sw // 2, sh // 2
    starts = np.cumsum([0.0] + [seg[2] for seg in HEAD_PLAN])
    segs: list[list] = [[] for _ in HEAD_PLAN]
    t0 = time.time()
    while (el := time.time() - t0) < HEAD_PHASE_S:
        img = bg.copy()
        i = min(int(np.searchsorted(starts, el, side="right")) - 1, len(HEAD_PLAN) - 1)
        (fx, fy), cue, _ = HEAD_PLAN[i]
        hx, hy = int(fx * sw), int(fy * sh)
        moved = i > 0 and HEAD_PLAN[i - 1][0] != (fx, fy)
        since = el - starts[i]
        dx, dy = hx, hy
        if moved and since < 0.45:                       # the dot glides to its next place
            u = 0.5 - 0.5 * math.cos(math.pi * since / 0.45)
            qx, qy = HEAD_PLAN[i - 1][0]
            dx, dy = int(qx * sw + u * (hx - qx * sw)), int(qy * sh + u * (hy - qy * sh))
        ty = 110 if fy > 0.3 else sh - 190               # the instructions stay clear of the dot
        _center_text(img, "Keep your EYES on the dot and SLOWLY", ty, 0.95)
        _center_text(img, cue, ty + 55, 1.3, (255, 200, 0), 3)
        cv2.circle(img, (dx, dy), 18 + int(4 * math.sin(el * 2.5)), (0, 230, 120), 2, cv2.LINE_AA)
        cv2.circle(img, (dx, dy), 5, (0, 0, 255), -1, cv2.LINE_AA)
        # Progress bar + seconds left, so you know how long to keep going.
        bw = int(sw * 0.3)
        bx, by = (sw - bw) // 2, ty + 90
        cv2.rectangle(img, (bx, by), (bx + bw, by + 8), (70, 70, 70), -1)
        cv2.rectangle(img, (bx, by), (bx + int(bw * el / HEAD_PHASE_S), by + 8), (0, 230, 120), -1)
        _center_text(img, f"{HEAD_PHASE_S - el:.0f} s", by + 40, 0.7, (150, 150, 150), 1)
        if not show(img):
            tracker.model = old_model
            return False
        info = frame_info()
        wait = HEAD_TRAVEL_S if (moved or i == 0) else 0.0
        if since > wait and info is not None and info["face"] and not info["blink"]:
            segs[i].append(info["feats"].copy())
    head = []
    for seg, ((fx, fy), _, _) in zip(segs, HEAD_PLAN):
        if len(seg) > 30:                    # spread the kept samples over the whole movement
            seg = [seg[j] for j in np.linspace(0, len(seg) - 1, 30).astype(int)]
        head += seg
        feats += seg
        targets += [(int(fx * sw), int(fy * sh))] * len(seg)
    n_dots = len(feats) - len(head)
    head_moved = len(head) > 5 and float(np.std(np.array(head)[:, 8])) > 0.012

    if len(feats) < 4 * len(points):
        img = bg.copy()
        _center_text(img, "Not enough samples (face lost?). Press any key.", sh // 2, 1.0, (0, 80, 255))
        cv2.imshow(CAL_WINDOW, img)
        cv2.waitKey(0)
        cv2.destroyWindow(CAL_WINDOW)
        tracker.model = old_model
        return False

    F, T = np.array(feats), np.array(targets, float)
    img = bg.copy()
    _center_text(img, "Working out where the screen is...", sh // 2, 1.1, (255, 200, 0))
    cv2.imshow(CAL_WINDOW, img)
    cv2.waitKey(1)
    # Both models are fitted on the same samples. The older one: two-stage robust fit (drop the worst 12 %
    # of residuals and refit). The geometric one does its own second pass.
    ridge = GazeModel()
    ridge.fit(F, T, (sw, sh))
    resid = np.linalg.norm(ridge.predict_batch(F) - T, axis=1)
    keep = resid <= np.percentile(resid, 88)
    ridge.fit(F[keep], T[keep], (sw, sh))
    geo = GeoGazeModel()
    try:
        geo.fit(F, T, (sw, sh), ppcm=screen_ppcm())
        print(f"[Eyes] geometric fit: {geo.describe()}")
    except Exception as e:                                   # (never lose a calibration to the new model)
        print(f"[Eyes] the geometric fit failed ({e}); keeping the older model")
        geo = None

    # Step 3: check dots no model has seen, the last four with the head turned. Their error is the honest
    # one: the model that does better on them is kept, and any leftover offset (e.g. the pointer sitting
    # top-left when you look straight) is measured and removed, so the fix is saved with the calibration.
    turned = _turned_check_points(sw, sh)
    check_pts = _check_points(sw, sh) + [pt for pt, _ in turned]
    check = _look_at_dots(tracker, cap, check_pts, "Step 3: look at each dot until it turns green", keep_window=True,
                          cues=[None] * (len(check_pts) - len(turned)) + [cue for _, cue in turned])
    if check is None:
        tracker.model = old_model
        return False
    VF = np.array([f for f, _ in check]).reshape(-1, F.shape[1])
    VT = np.array([t for _, t in check], float).reshape(-1, 2)

    def honest_error(m) -> float:
        return float(np.median(np.linalg.norm(m.predict_batch(VF) - VT, axis=1))) if len(VF) else float("nan")

    e_ridge, e_geo = honest_error(ridge), honest_error(geo) if geo is not None else float("inf")
    # Equal within a few percent: the geometric one, it is the one that holds when the head moves further.
    model = geo if geo is not None and not (e_geo > 1.05 * e_ridge) else ridge
    honest = e_geo if model is geo else e_ridge
    which = "geometric (3D)" if model is geo else "older (flat)"
    print(f"[Eyes] check dots, median error: geometric {e_geo:.0f} px, older model {e_ridge:.0f} px -> using the {which} model")
    _report_bias("calibration dots", model, F, T)
    if len(VF):
        bias = np.mean(model.predict_batch(VF) - VT, axis=0)
        print(f"[Eyes] average offset on the check dots x {bias[0]:+.0f} y {bias[1]:+.0f} px "
              "(negative = pointer too far left / up); correcting")
        fix = ClickAdapter()                                 # shift + mild stretch fitted on the check dots
        for f, t in zip(VF, VT):
            fix.add(f, t, model, strong=True)
        model.bake(fix.coef)
    after = honest_error(model)
    try:
        # everything a later, better model would need to be tried on this very session
        SAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(SAMPLES_FILE, F=F, T=T, VF=VF, VT=VT, screen=np.array([sw, sh]), n_dots=n_dots,
                 ppcm=screen_ppcm() or 0.0, e_geo=e_geo, e_ridge=e_ridge)
    except Exception:
        pass
    old_adapter = tracker.adapter
    tracker.model = model
    tracker.adapter = ClickAdapter()
    tracker.filter.reset()
    err = honest if honest == honest else model.error_px   # nan check

    # Preview: ring follows the eyes. Enter = keep, c = redo, Esc = discard.
    while True:
        img = bg.copy()
        for p in points:
            cv2.circle(img, p, 4, (90, 90, 90), -1)
        info = frame_info()
        if info and info.get("gaze"):
            cv2.circle(img, tuple(int(v) for v in info["gaze"]), 22, (0, 220, 120), 3, cv2.LINE_AA)
        _center_text(img, f"Calibrated ({which} model). On the check dots it was {honest:.0f} px off; after the fix "
                     f"{after:.0f} px. Look around, turn your head - the green ring should follow.", 60, 0.8)
        if not head_moved:
            _center_text(img, "Your head barely moved in step 2: turning it may shift the pointer (your clicks will fix it).",
                         150, 0.75, (0, 160, 255))
        _center_text(img, "ENTER = keep    C = redo    Esc = discard", 105, 0.9, (255, 200, 0))
        cv2.imshow(CAL_WINDOW, img)
        k = cv2.waitKey(1) & 0xFF
        if k in (13, 10):
            model.save(CALIB_FILE)
            cv2.destroyWindow(CAL_WINDOW)
            print(f"[Eyes] calibration saved to {CALIB_FILE} (median error {err:.0f} px)")
            return True
        if k in (ord("c"), ord("C")):
            cv2.destroyWindow(CAL_WINDOW)
            tracker.model, tracker.adapter = old_model, old_adapter
            return calibrate(tracker, cap, grid)
        if k == 27:
            tracker.model, tracker.adapter = old_model, old_adapter
            cv2.destroyWindow(CAL_WINDOW)
            return False


# --------------------------------------------------------------------------- overlay (see-through pointer)

class GazeOverlay(threading.Thread):
    """Topmost, click-through, transparent window that draws the pointer: a ring where you look, or a
    box around the control it snapped to. It runs its own Tk loop on its own thread (Tk and OpenCV
    no longer share one thread) and glides at 60 fps between the ~20 fps camera updates."""

    KEY = "#ff00fe"

    def __init__(self, sw: int, sh: int):
        super().__init__(daemon=True, name="eye-overlay")
        self.sw, self.sh = sw, sh
        self._lock = threading.Lock()
        self._state = {"show": False, "point": None, "color": GREEN, "rect": None, "label": ""}
        self._halt = threading.Event()
        self.start()

    def set(self, **kw):
        with self._lock:
            self._state.update(kw)

    def close(self):
        self._halt.set()
        self.join(timeout=2.0)

    def run(self):
        import tkinter as tk
        root = tk.Tk()
        root.overrideredirect(True)
        root.geometry(f"{self.sw}x{self.sh}+0+0")
        root.attributes("-topmost", True)
        root.attributes("-transparentcolor", self.KEY)
        root.configure(bg=self.KEY)
        c = tk.Canvas(root, width=self.sw, height=self.sh, bg=self.KEY, highlightthickness=0)
        c.pack()
        HID = "hidden"
        ring = c.create_oval(0, 0, 0, 0, outline=GREEN, width=4, state=HID)
        dot = c.create_oval(0, 0, 0, 0, fill=GREEN, outline="", state=HID)
        box = c.create_rectangle(0, 0, 0, 0, outline=GREEN, width=4, state=HID)
        raw = c.create_oval(0, 0, 0, 0, fill="#bdbdbd", outline="", state=HID)
        lbg = c.create_rectangle(0, 0, 0, 0, fill="#1e1e1e", outline="", state=HID)
        ltx = c.create_text(0, 0, text="", fill="#eeeeee", anchor="nw", font=("Segoe UI", 10), state=HID)
        root.update()
        try:   # click-through: WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            u = ctypes.windll.user32
            hwnd = u.GetParent(root.winfo_id())
            u.SetWindowLongW(hwnd, -20, u.GetWindowLongW(hwnd, -20) | 0x80000 | 0x20 | 0x80 | 0x08000000)
        except Exception:
            pass
        cur = {"p": None, "r": None}

        def hide(*items):
            for it in items:
                c.itemconfigure(it, state=HID)

        def tick():
            if self._halt.is_set():
                root.destroy()
                return
            with self._lock:
                st = dict(self._state)
            pt, rect, col = st["point"], st["rect"], st["color"]
            if not st["show"] or (pt is None and rect is None):
                hide(ring, dot, box, raw, lbg, ltx)
                cur["p"] = cur["r"] = None
            else:
                if pt is not None:
                    p = np.asarray(pt, float)
                    cur["p"] = p if cur["p"] is None else cur["p"] + 0.35 * (p - cur["p"])
                if rect is not None:
                    target = np.asarray(rect, float) + np.array([-6.0, -6.0, 6.0, 6.0])
                    if cur["r"] is None:
                        q = cur["p"] if cur["p"] is not None else (target[:2] + target[2:]) / 2
                        cur["r"] = np.array([q[0] - 28, q[1] - 28, q[0] + 28, q[1] + 28])
                    cur["r"] = cur["r"] + 0.35 * (target - cur["r"])
                    x0, y0, x1, y1 = (float(v) for v in cur["r"])
                    c.coords(box, x0, y0, x1, y1)
                    c.itemconfigure(box, outline=col, state="normal")
                    hide(ring, dot)
                    if cur["p"] is not None:      # small grey dot = the raw gaze estimate
                        px, py = cur["p"]
                        c.coords(raw, px - 4, py - 4, px + 4, py + 4)
                        c.itemconfigure(raw, state="normal")
                    else:
                        hide(raw)
                    if st["label"]:
                        c.coords(ltx, x0, y1 + 6 if y1 + 34 < self.sh else y0 - 28)
                        c.itemconfigure(ltx, text=st["label"], state="normal")
                        bb = c.bbox(ltx)
                        if bb:
                            c.coords(lbg, bb[0] - 4, bb[1] - 2, bb[2] + 4, bb[3] + 2)
                            c.itemconfigure(lbg, state="normal")
                    else:
                        hide(lbg, ltx)
                else:
                    cur["r"] = None
                    px, py = cur["p"]
                    c.coords(ring, px - 28, py - 28, px + 28, py + 28)
                    c.coords(dot, px - 4, py - 4, px + 4, py + 4)
                    c.itemconfigure(ring, outline=col, state="normal")
                    c.itemconfigure(dot, fill=col, state="normal")
                    hide(box, raw, lbg, ltx)
            root.after(16, tick)

        root.after(16, tick)
        try:
            root.mainloop()
        finally:
            # Tcl must be freed by the thread that created it, or Python aborts with "Tcl_AsyncDelete".
            hide = tick = None
            c = root = None
            gc.collect()


# --------------------------------------------------------------------------- live window drawing

def _text(img, s, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _text_w(s, scale, thick=1) -> int:
    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]


def _panel(img, x0, y0, x1, y1, alpha=0.55):
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - alpha)).astype(np.uint8)


def _eye_zoom(frame, eye, size=(220, 120)) -> np.ndarray:
    c1, c2 = eye["c1"], eye["c2"]
    width = np.linalg.norm(c2 - c1)
    cx, cy = eye["mid"]
    half_w, half_h = width * 0.85, width * 0.45
    x0, y0 = int(max(cx - half_w, 0)), int(max(cy - half_h, 0))
    x1, y1 = int(min(cx + half_w, frame.shape[1])), int(min(cy + half_h, frame.shape[0]))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros((size[1], size[0], 3), np.uint8)
    crop = frame[y0:y1, x0:x1]
    sx, sy = size[0] / (x1 - x0), size[1] / (y1 - y0)
    z = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)

    def P(p):
        return int((p[0] - x0) * sx), int((p[1] - y0) * sy)
    outline = np.array([P(p) for p in eye["outline"]], np.int32)
    cv2.polylines(z, [outline], True, (255, 255, 255), 1, cv2.LINE_AA)
    ic = P(eye["iris"])
    cv2.circle(z, ic, max(int(eye["radius"] * sx), 2), (255, 200, 0), 1, cv2.LINE_AA)
    cv2.circle(z, ic, 2, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.line(z, P(eye["mid"]), ic, (0, 220, 120), 1, cv2.LINE_AA)
    return z


def _screen_map(info, model, snapped_rect=None, size=(200, 125)) -> np.ndarray:
    m = np.full((size[1], size[0], 3), 25, np.uint8)
    cv2.rectangle(m, (0, 0), (size[0] - 1, size[1] - 1), (120, 120, 120), 1)
    if model.ready and info.get("gaze"):
        sw, sh = model.screen
        if snapped_rect is not None:
            x0, y0, x1, y1 = snapped_rect
            cv2.rectangle(m, (int(x0 / sw * size[0]), int(y0 / sh * size[1])),
                          (int(x1 / sw * size[0]), int(y1 / sh * size[1])), (255, 200, 0), 1)
        gx, gy = info["gaze"]
        cv2.circle(m, (int(gx / sw * size[0]), int(gy / sh * size[1])), 6,
                   (0, 220, 120) if info.get("on_screen") else (0, 80, 255), -1, cv2.LINE_AA)
    elif not model.ready:
        _text(m, "press c to", (45, 55), 0.45, (180, 180, 180))
        _text(m, "calibrate", (52, 75), 0.45, (180, 180, 180))
    return m


def _paste(dst, src, x, y):
    h, w = src.shape[:2]
    if y + h <= dst.shape[0] and x + w <= dst.shape[1]:
        dst[y:y + h, x:x + w] = src


def draw_live(frame, info, tracker, fps, ui: dict | None = None) -> np.ndarray:
    ui = ui or {}
    out = frame.copy()
    H, W = out.shape[:2]
    y = 28
    if info["face"]:
        for e in info["eyes"].values():
            cv2.polylines(out, [e["outline"].astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
            ic = tuple(int(v) for v in e["iris"])
            cv2.circle(out, ic, max(int(e["radius"]), 2), (255, 200, 0), 1, cv2.LINE_AA)
            # Gaze arrow from the iris, pointing where the eyes look (blendshape + iris).
            dx = info["look_h"] * 60 + info["iris_h"] * 250
            dy = info["look_v"] * 60 + info["iris_v"] * 250
            cv2.arrowedLine(out, ic, (int(ic[0] + dx), int(ic[1] + dy)), (0, 220, 120), 2, cv2.LINE_AA,
                            tipLength=0.3)
        white = (255, 255, 255)
        lines = [
            (f"gaze: {info['direction']}", (0, 220, 120)),
            (f"iris  h {info['iris_h']:+.3f}  v {info['iris_v']:+.3f}", white),
            (f"head  yaw {info['yaw']:+.0f}  pitch {info['pitch']:+.0f}", white),
            (f"lids  {info['closure']:.2f}  normal here {info['expected']:.2f}"
             + ("  (low)" if info["lidlow"] else ""), white),
            (f"blinks {info['blinks']}   {info['blink_rate']:.0f}/min", white),
        ]
        if info.get("on_screen") is not None:
            lines.append(("looking at screen" if info["on_screen"] else "looking away",
                          (0, 220, 120) if info["on_screen"] else (0, 80, 255)))
        if info.get("gaze"):
            lines.append((f"screen x {info['gaze'][0]:.0f}  y {info['gaze'][1]:.0f}", (255, 200, 0)))
        if ui.get("snapped"):
            lines.append((f"on {ui['snapped'][:38]}", (255, 200, 0)))
        _panel(out, 0, 0, max(_text_w(s, 0.6) for s, _ in lines) + 24, 14 + 24 * len(lines))
        for s, col in lines:
            _text(out, s, (12, y), 0.6, col)
            y += 24
        # Zoomed eyes stacked under the stats panel, away from the face.
        zy = 24 + 24 * len(lines)
        for e in sorted(info["eyes"].values(), key=lambda e: e["mid"][0]):
            z = _eye_zoom(frame, e)
            _paste(out, z, 0, zy)
            cv2.rectangle(out, (0, zy), (z.shape[1], zy + z.shape[0]), (90, 90, 90), 1)
            zy += z.shape[0] + 6
    else:
        _text(out, "no face", (12, y), 0.8, (0, 80, 255), 2)

    sm = _screen_map(info, tracker.model, ui.get("snapped_rect"))
    _paste(out, sm, W - sm.shape[1] - 12, 12)
    parts = [f"{fps:4.1f} fps"]
    if tracker.model.ready:
        parts.append(f"err {tracker.model.error_px:.0f}px")
    if ui.get("snap"):
        parts.append(f"snap {ui.get('targets', 0)}" if ui.get("uia_ok") is not False else "snap unavailable")
    if len(tracker.adapter):
        n = len(tracker.adapter)
        parts.append(f"{n} click{'s' if n != 1 else ''} learned")
    if ui.get("mouse"):
        parts.append("MOUSE (F8)")
    if ui.get("overlay"):
        parts.append("POINTER (F9)")
    status = "   ".join(parts)
    tw = _text_w(status, 0.5)
    _panel(out, W - tw - 24, sm.shape[0] + 16, W, sm.shape[0] + 42)
    _text(out, status, (W - tw - 12, sm.shape[0] + 34), 0.5, (200, 200, 200))
    if ui.get("msg"):
        tw = _text_w(ui["msg"], 0.55)
        _panel(out, 0, H - 56, tw + 24, H - 30)
        _text(out, ui["msg"], (12, H - 37), 0.55, (255, 200, 0))
    helpline = ("c calibrate  v check  o pointer  s snap  h heatmap  m mouse  r reset  q quit"
                "   F7 fix on cursor  F8 mouse  F9 pointer")
    _panel(out, 0, H - 26, _text_w(helpline, 0.45) + 24, H)
    _text(out, helpline, (12, H - 9), 0.45, (190, 190, 190))
    return out


# --------------------------------------------------------------------------- main loop

def open_camera(index: int):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap


def run(camera: int = 0, calibrate_first: bool = False, grid: int = 3, point: bool = True, snap: bool = True,
        check: bool = True):
    _dpi_aware()
    cap = open_camera(camera)
    if not cap.isOpened():
        print(f"[Eyes] cannot open camera {camera}")
        return 1
    sw, sh = screen_size()
    tracker = EyeTracker()
    if tracker.model.ready and tuple(tracker.model.screen) != (sw, sh):
        print("[Eyes] the saved calibration is for another screen size; recalibrating")
        tracker.model = GazeModel()
    elif tracker.model.ready:
        kind = "geometric" if getattr(tracker.model, "kind", "") == "geo" else "older"
        print(f"[Eyes] loaded calibration ({kind} model, median error {tracker.model.error_px:.0f} px)")

    overlay = GazeOverlay(sw, sh)
    watcher = InputWatcher()
    targets = UITargets(sw, sh) if snap else None
    magnet = Magnet()

    def drain():
        while True:
            try:
                watcher.events.get_nowait()
            except queue.Empty:
                return

    msg, msg_until = "", 0.0
    if calibrate_first or (point and not tracker.model.ready):
        calibrate(tracker, cap, grid)
        drain()
    elif point and check and tracker.model.ready:
        # You never sit exactly as during calibration: one centre dot re-anchors the pointer.
        errs = quick_check(tracker, cap, [(sw // 2, sh // 2)])
        if errs:
            msg, msg_until = f"start-up check: pointer was {errs[0]:.0f} px off, fixed", time.time() + 4
            print(f"[Eyes] {msg}")
        drain()

    overlay_on = point and tracker.model.ready      # pointer on screen where you look
    snap_on = snap
    mouse_on = heat_on = False
    heat = np.zeros((sh // 8, sw // 8), np.float32)
    feat_hist: deque = deque(maxlen=40)             # (time, features or None) for click learning
    pending: list = []                              # clicks waiting for the frames around them
    last_gaze, last_seen = None, 0.0
    synthetic_click_t = 0.0
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, *((480, 270) if overlay_on else (960, 540)))
    t_prev, fps = time.time(), 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Eyes] camera stopped")
                break
            frame = cv2.flip(frame, 1)
            now = time.time()
            info = tracker.process(frame, now)
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            feat_hist.append((now, info["feats"] if info["face"] and not info["blink"] else None))
            gaze = info.get("gaze")
            if gaze:
                last_gaze, last_seen = gaze, now

            # Global input: clicks (learning) and F7/F8/F9.
            while True:
                try:
                    kind, t_ev, val = watcher.events.get_nowait()
                except queue.Empty:
                    break
                if kind == "click":
                    if targets is not None:
                        targets.poke()
                    if tracker.model.ready and not mouse_on and t_ev - synthetic_click_t > 0.4:
                        pending.append((t_ev, val, False))
                elif val == VK_F7 and tracker.model.ready:
                    pending.append((t_ev, cursor_pos(), True))
                elif val == VK_F8:
                    mouse_on = not mouse_on and tracker.model.ready
                elif val == VK_F9:
                    overlay_on = not overlay_on and tracker.model.ready

            # Learn from each click once the frames around it have arrived.
            waiting = []
            for t_ev, (cx, cy), strong in pending:
                if now - t_ev < 0.08:
                    waiting.append((t_ev, (cx, cy), strong))
                    continue
                if not (0 <= cx < sw and 0 <= cy < sh):
                    continue                              # another monitor
                fs = [f for tf, f in feat_hist if f is not None and t_ev - 0.30 <= tf <= t_ev + 0.06]
                if len(fs) >= 2:
                    err = tracker.learn_click(np.median(np.array(fs), axis=0), (cx, cy), strong)
                    if err is not None:
                        msg = f"learned from {'F7' if strong else 'your click'}: the pointer was {err:.0f} px off"
                        msg_until = now + 2.5
            pending = waiting

            # Snap to the control you are most likely looking at.
            snapped = None
            n_targets = 0
            if targets is not None:
                rects, labels = targets.snapshot()
                n_targets = len(rects)
                if snap_on and gaze and info.get("on_screen"):
                    snapped = magnet.pick(gaze, rects, labels, tracker.sigma())
                else:
                    magnet.clear()

            if gaze and info.get("on_screen"):
                gx, gy = int(gaze[0]) // 8, int(gaze[1]) // 8
                if 0 <= gy < heat.shape[0] and 0 <= gx < heat.shape[1]:
                    heat[gy, gx] += 1.0
            if mouse_on and gaze and not info["blink"]:
                if snapped is not None:
                    r = snapped[0]
                    move_cursor((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
                else:
                    move_cursor(*gaze)
            if mouse_on and info.get("long_blink"):
                left_click()
                synthetic_click_t = time.time()

            # Hold the pointer through blinks; hide it when the face has been gone ~0.5 s.
            shown = gaze or (last_gaze if now - last_seen < 0.5 else None)
            overlay.set(show=overlay_on and tracker.model.ready, point=shown,
                        rect=None if snapped is None else tuple(float(v) for v in snapped[0]),
                        label="" if snapped is None else snapped[1],
                        color=GREEN if (info.get("on_screen") or not gaze) else ORANGE)

            ui = {"mouse": mouse_on, "overlay": overlay_on, "snap": snap_on and targets is not None,
                  "targets": n_targets, "uia_ok": None if targets is None else targets.ok,
                  "snapped": "" if snapped is None else snapped[1],
                  "snapped_rect": None if snapped is None else snapped[0],
                  "msg": msg if now < msg_until else ""}
            cv2.imshow(WINDOW, draw_live(frame, info, tracker, fps, ui))
            if heat_on:
                hm = cv2.GaussianBlur(heat, (0, 0), 6)
                hm = (255 * hm / max(float(hm.max()), 1e-6)).astype(np.uint8)
                hm = cv2.applyColorMap(hm, cv2.COLORMAP_INFERNO)
                cv2.imshow(HEAT_WINDOW, cv2.resize(hm, (640, int(640 * sh / sw))))

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("c"):
                overlay.set(show=False)
                mouse_on = False
                if calibrate(tracker, cap, grid):
                    overlay_on = True
                drain()
                pending.clear()
                magnet.clear()
            elif k == ord("v") and tracker.model.ready:
                overlay.set(show=False)
                mouse_on = False
                errs = quick_check(tracker, cap, _check_points(sw, sh))
                if errs:
                    msg = f"check: pointer was {np.median(errs):.0f} px off (median of {len(errs)} dots), fixed"
                    msg_until = time.time() + 4
                    print(f"[Eyes] {msg}")
                drain()
                pending.clear()
                magnet.clear()
            elif k == ord("o"):
                overlay_on = not overlay_on and tracker.model.ready
            elif k == ord("s"):
                if targets is None:
                    targets = UITargets(sw, sh)
                snap_on = not snap_on
                magnet.clear()
            elif k == ord("m"):
                mouse_on = not mouse_on and tracker.model.ready
            elif k == ord("h"):
                heat_on = not heat_on
                if not heat_on:
                    cv2.destroyWindow(HEAT_WINDOW)
            elif k == ord("r"):
                tracker.reset_blinks()
                tracker.adapter.reset()
                heat[:] = 0
                msg, msg_until = "reset blinks, heatmap and click learning", now + 2.5
    finally:
        watcher.stop()
        if targets is not None:
            targets.stop()
        overlay.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


def main():
    ap = argparse.ArgumentParser(description="Webcam eye tracker (MediaPipe iris + head pose)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--calibrate", action="store_true", help="run the calibration before the live view")
    ap.add_argument("--points", type=int, default=3, choices=(3, 4, 5),
                    help="calibration grid size: 3 = 13 dots, 4 = 16 dots, 5 = 25 dots")
    ap.add_argument("--no-point", action="store_true",
                    help="do not auto-calibrate / show the on-screen gaze pointer at start")
    ap.add_argument("--no-snap", action="store_true", help="do not snap the pointer to buttons and links")
    ap.add_argument("--no-check", action="store_true", help="skip the one-dot check at start-up")
    a = ap.parse_args()
    sys.exit(run(a.camera, a.calibrate, a.points, point=not a.no_point, snap=not a.no_snap,
                 check=not a.no_check))


if __name__ == "__main__":
    main()
