"""
Follow-finger pointer: the on-screen pointer follows your index fingertip, seen by the webcam.

A webcam sees where your fingertip is to within a pixel, so the pointer can be steered finely:

    point (index out, the other fingers curled)   the pointer appears (at the mouse cursor) and then
                                                  follows your fingertip
    relax or open your hand                       the pointer stays where it is: move your hand back to a
                                                  comfortable place, point again and carry on from there
                                                  (like lifting a mouse off the desk)
    thumb out, then tap it down on your hand      click (only in mouse mode), like a trigger; the pointer
                                                  is held still while the thumb is down
    hand away for a few seconds                   the pointer goes away until you point again

The fingertip moves the pointer RELATIVELY (as a mouse does), scaled by how big the hand looks, so one
centimetre of finger travel is the same pointer travel whether the hand is near the camera or far, and
it works with the camera anywhere. No calibration.

No MediaPipe or OpenCV here: this file is the decisions (what shape the hand makes, where the pointer
goes), given 21 hand landmarks. finger_tracker.py runs the camera and the hand model and feeds it.
Nothing here knows about eye tracking. Tested offline.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

WRIST, THUMB_TIP = 0, 4
INDEX, MIDDLE, RING, PINKY = (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)   # mcp pip dip tip
# bones that lie flat in the palm or along the pointing finger: their length in the picture gives the scale
_SCALE_BONES = ((0, 5), (0, 9), (0, 17), (5, 17), (5, 9), (9, 13), (5, 6), (6, 7))


def curl(world: np.ndarray, finger) -> float:
    """How bent a finger is, degrees: the angle between its first bone (mcp to pip) and its last (dip to
    tip). About 0 = straight out, 150+ = curled into the palm. world: (21, 3) hand landmarks in 3D."""
    mcp, pip, dip, tip = (np.asarray(world[i], float) for i in finger)
    a, b = pip - mcp, tip - dip
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den < 1e-9:
        return 0.0
    return math.degrees(math.acos(float(np.clip(a @ b / den, -1.0, 1.0))))


def _to_segment(p, a, b) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def thumb_gap(world: np.ndarray) -> float:
    """How far the thumb tip is from the side of the hand (the index finger's first bone and the knuckle
    of the middle finger), as a share of the palm's length. Thumb stuck out: about 0.6-0.9; down on
    the hand: about 0.2-0.35."""
    w = np.asarray(world, float)
    palm = float(np.linalg.norm(w[MIDDLE[0]] - w[WRIST])) or 1.0
    d = min(_to_segment(w[THUMB_TIP], w[INDEX[0]], w[INDEX[1]]), _to_segment(w[THUMB_TIP], w[MIDDLE[0]], w[MIDDLE[1]]))
    return d / palm


def is_pointing(world: np.ndarray) -> bool:
    """Index finger out, middle and ring curled: a pointing hand (the little finger may do as it likes)."""
    return curl(world, INDEX) < 55.0 and curl(world, MIDDLE) > 80.0 and curl(world, RING) > 80.0


def px_per_cm(pts: np.ndarray, world: np.ndarray) -> float:
    """How many picture pixels one centimetre is at the hand. world is in metres (MediaPipe's estimate
    of this hand's real size). A bone turned away from the camera looks shorter, so the bone that looks
    longest for its real length gives the scale."""
    p, w = np.asarray(pts, float), np.asarray(world, float)
    best = 0.0
    for i, j in _SCALE_BONES:
        real = float(np.linalg.norm(w[i] - w[j])) * 100.0
        if real > 0.5:
            best = max(best, float(np.linalg.norm(p[i] - p[j])) / real)
    return best


def observe(pts: np.ndarray, world: np.ndarray) -> dict:
    """What the pointer needs to know about one hand. pts: (21, 2) picture pixels (mirrored picture),
    world: (21, 3) metres."""
    return {"tip": np.asarray(pts[INDEX[3]], float), "scale": px_per_cm(pts, world),
            "pointing": is_pointing(world), "thumb": thumb_gap(world)}


class _Smooth:
    """One Euro filter on the fingertip (picture pixels): still when the finger is still, quick when it moves."""

    def __init__(self, min_cutoff=1.3, beta=0.012, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x.copy()
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()

    def reset(self):
        self.x = self.dx = self.t = None


class FingerPointer:
    """The pointer's position from one hand observation per frame (see observe()), or None for no hand."""

    GAIN = 1.8            # pointer travel on the screen (cm) per cm of fingertip travel
    ENGAGE_S = 0.12       # a pointing hand must last this long before the pointer takes it
    RESUME_S = 0.08       # ...and this long to carry on after a pause
    FORGET_S = 2.5        # hand relaxed or gone this long: the pointer goes away
    THUMB_UP, THUMB_DOWN, THUMB_RELEASE = 0.58, 0.40, 0.50
    CLICK_GAP_S = 0.25    # two clicks cannot be closer than this
    BACK_S = 0.12         # a click lands where the pointer was this long before the thumb came down

    def __init__(self, screen, ppcm: float | None = None, gain: float | None = None):
        self.screen = (int(screen[0]), int(screen[1]))
        self.ppcm = float(ppcm) if ppcm and ppcm > 5 else self.screen[0] / 34.0
        self.gain = float(gain) if gain else self.GAIN
        self.state = "idle"            # idle | following | held
        self.pos: np.ndarray | None = None
        self._filter = _Smooth()
        self._prev = None              # last (smoothed) fingertip, picture px
        self._scale = None             # smoothed px per cm of the hand
        self._since = None             # when the hand started pointing (while idle / held)
        self._left = 0.0               # when it stopped pointing
        self._armed = False            # the thumb has been seen stuck out: a tap now is a click
        self._pressed = False
        self._last_click = -1e9
        self._hist: deque = deque(maxlen=30)       # (time, pos) for BACK_S

    def reset(self):
        self.state, self.pos, self._prev, self._since = "idle", None, None, None
        self._armed = self._pressed = False
        self._filter.reset()
        self._hist.clear()

    def park(self, xy):
        """While the hand is relaxed: the pointer waits HERE instead (the real mouse moved the cursor)."""
        if self.state == "held" and self.pos is not None:
            sw, sh = self.screen
            self.pos = np.clip(np.asarray(xy, float), 0, [sw - 1, sh - 1])

    def _start(self, now):
        self._filter.reset()
        self._prev = None
        self._since = None
        self.state = "following"

    def update(self, obs: dict | None, now: float, anchor=None) -> dict:
        """obs: observe() of the hand in this frame, or None. anchor: where a NEW pointing starts (screen
        px; the mouse cursor, say), None = the middle of the screen. It is not used while the pointer is
        following or waiting. Returns {"point": (x, y) | None, "state", "click"}."""
        sw, sh = self.screen
        pointing = bool(obs and obs["pointing"] and obs["scale"] > 0.5)
        click = False

        if self.state == "idle":
            if pointing:
                self._since = now if self._since is None else self._since
                if now - self._since >= self.ENGAGE_S:
                    a = None if anchor is None else np.asarray(anchor, float)
                    self.pos = np.array([sw / 2.0, sh / 2.0]) if a is None else np.clip(a, 0, [sw - 1, sh - 1])
                    self._hist.clear()
                    self._start(now)
            else:
                self._since = None
        elif self.state == "held":
            if pointing:
                self._since = now if self._since is None else self._since
                if now - self._since >= self.RESUME_S:
                    self._start(now)                         # carries on from where the pointer stayed
            else:
                self._since = None
                if now - self._left > self.FORGET_S:
                    self.reset()

        if self.state == "following":
            if not pointing:
                self.state, self._left, self._prev, self._since = "held", now, None, None
                self._pressed = False
            else:
                tip = self._filter(obs["tip"], now)
                self._scale = obs["scale"] if self._scale is None else 0.85 * self._scale + 0.15 * obs["scale"]
                # the thumb: stuck out arms it, a tap down clicks, and the pointer does not move meanwhile
                th = obs.get("thumb")
                if th is not None:
                    if self._pressed:
                        if th > self.THUMB_RELEASE:
                            self._pressed, self._prev = False, None
                    elif th > self.THUMB_UP:
                        self._armed = True
                    elif th < self.THUMB_DOWN and self._armed and now - self._last_click > self.CLICK_GAP_S:
                        self._pressed, self._armed, self._last_click, click = True, False, now, True
                        # the hand shook as the thumb came down: the click belongs a moment earlier
                        back = next((p for t, p in reversed(self._hist) if now - t >= self.BACK_S), None)
                        if back is not None:
                            self.pos = back.copy()
                if not self._pressed:
                    if self._prev is not None:
                        step = (tip - self._prev) / self._scale * self.ppcm * self.gain
                        self.pos = np.clip(self.pos + step, 0, [sw - 1, sh - 1])
                    self._prev = tip
                self._hist.append((now, self.pos.copy()))

        point = None if self.pos is None else (float(self.pos[0]), float(self.pos[1]))
        return {"point": point, "state": self.state, "click": click}
