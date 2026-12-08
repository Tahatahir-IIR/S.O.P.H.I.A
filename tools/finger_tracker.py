"""
Finger tracker: an on-screen pointer that follows your index fingertip, seen by the webcam.
Its own program: no eye tracking, no calibration.

    py -3.10 -m tools.finger_tracker               # pointer follows your finger
    py -3.10 -m tools.finger_tracker --mouse       # ...and so does the real mouse cursor (thumb tap = click)
    py -3.10 -m tools.finger_tracker --gain 2.5    # faster pointer (cm on screen per cm of finger travel)
    py -3.10 -m tools.finger_tracker --no-snap     # do not snap onto buttons and links
    py -3.10 -m tools.finger_tracker --camera 1

How to use it
    Point (index finger out, the other fingers curled): the pointer appears at the mouse cursor and
    follows your fingertip. Relax or open your hand: it stays where it is, so you can bring your hand
    back to a comfortable place, point again and carry on (like lifting a mouse off the desk). With mouse
    control on, the real cursor goes with the pointer, and a tap of your thumb clicks: stick it out, then
    bring it down on the side of your hand, like a trigger. The pointer holds still while the thumb is down.
    The pointer moves RELATIVELY, scaled by how big your hand looks, so it behaves the same near the
    camera or far from it and with the camera anywhere. What the hand is doing and where the pointer goes
    is decided in tools/finger_point.py (no camera needed there: it is tested offline).

Keys (camera window focused)                   Global hotkeys (work from any app)
    o   pointer on/off                             F8  mouse control on/off
    s   snapping on/off                            F9  pointer on/off
    m   mouse control on/off
    + - pointer faster / slower
    q   quit (Esc too)

Only one program can use the webcam at a time: close the eye tracker (and Sophia's eyes) first.
The windows, the pointer overlay, the hotkeys and the snapping are the eye tracker's own (imported from
tools/eye_tracker.py); nothing of its gaze estimation runs here.
"""
from __future__ import annotations

import argparse
import queue
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from tools import eye_tracker as et
from tools.finger_point import INDEX, FingerPointer, observe

HAND_MODEL = et.ROOT / "models" / "face" / "hand_landmarker.task"
WINDOW = "Sophia Finger Tracker"
FOLLOWING, PARKED = "#00b0ff", "#ffab00"          # pointer colour: following your finger / waiting for it
SIGMA = 14.0                                      # px: how exact the pointer is taken to be when snapping


class FingerTracker:
    """The hand the pointer follows: MediaPipe HandLandmarker, one hand, CPU (~10-15 ms a frame)."""

    def __init__(self):
        opts = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
                                     running_mode=RunningMode.VIDEO, num_hands=1,
                                     min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.landmarker = HandLandmarker.create_from_options(opts)
        self._t0 = time.time()
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, now: float | None = None) -> dict | None:
        """One (mirrored) frame -> finger_point.observe() of the hand in it plus 'pts' (21, 2) picture
        pixels for drawing; None when no hand is seen."""
        now = time.time() if now is None else now
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = max(int((now - self._t0) * 1000), self._last_ts + 1)
        self._last_ts = ts
        res = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.hand_landmarks or not res.hand_world_landmarks:
            return None
        pts = np.array([(lm.x * w, lm.y * h) for lm in res.hand_landmarks[0]], dtype=np.float64)
        world = np.array([(lm.x, lm.y, lm.z) for lm in res.hand_world_landmarks[0]], dtype=np.float64)
        obs = observe(pts, world)
        obs["pts"] = pts
        return obs


def _draw_finger(frame, obs: dict | None, state: str):
    """The hand on the camera view: the index finger, its tip, the thumb, and what the pointer makes of it."""
    if obs is None:
        return
    pts = obs["pts"].astype(np.int32)
    col = (255, 176, 0) if state == "following" else (0, 171, 255) if state == "held" else (170, 170, 170)
    cv2.polylines(frame, [pts[list(INDEX)]], False, col, 2, cv2.LINE_AA)
    tip = tuple(int(v) for v in pts[INDEX[3]])
    cv2.circle(frame, tip, 9, col, 2, cv2.LINE_AA)
    cv2.circle(frame, tuple(int(v) for v in pts[4]), 5, col, -1, cv2.LINE_AA)
    label = {"following": "pointing", "held": "hand relaxed: pointer waits"}.get(state, "point to take the pointer")
    cv2.putText(frame, f"{label}   thumb {obs['thumb']:.2f}", (tip[0] + 14, tip[1] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, col, 1, cv2.LINE_AA)


def draw_live(frame, obs, res, fps, ui: dict) -> np.ndarray:
    out = frame.copy()
    H, W = out.shape[:2]
    _draw_finger(out, obs, res["state"])
    if obs is None:
        et._text(out, "no hand: hold it up to the camera and point", (12, 30), 0.7, (0, 171, 255), 2)
    parts = [f"{fps:4.1f} fps", f"speed x{ui['gain']:.1f}"]
    if ui.get("snap"):
        parts.append(f"snap {ui.get('targets', 0)}" if ui.get("uia_ok") is not False else "snap unavailable")
    if ui.get("snapped"):
        parts.append(f"on {ui['snapped'][:30]}")
    if ui.get("mouse"):
        parts.append("MOUSE (F8)")
    if ui.get("overlay"):
        parts.append("POINTER (F9)")
    status = "   ".join(parts)
    tw = et._text_w(status, 0.5)
    et._panel(out, W - tw - 24, 0, W, 26)
    et._text(out, status, (W - tw - 12, 18), 0.5, (200, 200, 200))
    if ui.get("msg"):
        et._panel(out, 0, H - 56, et._text_w(ui["msg"], 0.55) + 24, H - 30)
        et._text(out, ui["msg"], (12, H - 37), 0.55, (255, 200, 0))
    helpline = "o pointer  s snap  m mouse  + - speed  q quit   F8 mouse  F9 pointer"
    et._panel(out, 0, H - 26, et._text_w(helpline, 0.45) + 24, H)
    et._text(out, helpline, (12, H - 9), 0.45, (190, 190, 190))
    return out


def run(camera: int = 0, snap: bool = True, mouse: bool = False, gain: float | None = None) -> int:
    et._dpi_aware()
    cap = et.open_camera(camera)
    if not cap.isOpened():
        print(f"[Finger] cannot open camera {camera} (is the eye tracker or Sophia using it?)")
        return 1
    sw, sh = et.screen_size()
    try:
        hands = FingerTracker()
    except Exception as e:
        print(f"[Finger] the hand model could not be loaded ({HAND_MODEL}): {e}")
        cap.release()
        return 1
    pointer = FingerPointer((sw, sh), et.screen_ppcm(), gain)
    overlay = et.GazeOverlay(sw, sh)
    watcher = et.InputWatcher()
    targets = et.UITargets(sw, sh) if snap else None
    magnet = et.Magnet()
    overlay_on, snap_on, mouse_on = True, snap, mouse
    msg, msg_until = "point with your index finger to take the pointer", time.time() + 5
    print(f"[Finger] {msg}")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 480, 270)
    t_prev, fps = time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Finger] camera stopped")
                break
            frame = cv2.flip(frame, 1)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            obs = hands.process(frame, now)
            # While your hand is relaxed in mouse mode the real mouse is yours: the pointer waits at the cursor.
            if mouse_on and pointer.state == "held":
                pointer.park(et.cursor_pos())
            res = pointer.update(obs, now, anchor=et.cursor_pos())      # a new pointing starts at the mouse cursor
            point, following = res["point"], res["state"] == "following"

            while True:                                                 # global input
                try:
                    kind, _, val = watcher.events.get_nowait()
                except queue.Empty:
                    break
                if kind == "click":
                    if targets is not None:
                        targets.poke()
                elif val == et.VK_F8:
                    mouse_on = not mouse_on
                elif val == et.VK_F9:
                    overlay_on = not overlay_on

            snapped, n_targets = None, 0
            if targets is not None:
                rects, labels = targets.snapshot()
                n_targets = len(rects)
                if snap_on and point and following:
                    snapped = magnet.pick(point, rects, labels, np.array([SIGMA, SIGMA]))
                else:
                    magnet.clear()

            if mouse_on and point and following:
                if snapped is not None:
                    r = snapped[0]
                    et.move_cursor((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
                else:
                    et.move_cursor(*point)
            if mouse_on and res["click"]:
                et.left_click()

            overlay.set(show=overlay_on and point is not None, point=point,
                        rect=None if snapped is None else tuple(float(v) for v in snapped[0]),
                        label="" if snapped is None else snapped[1],
                        color=FOLLOWING if following else PARKED)
            ui = {"mouse": mouse_on, "overlay": overlay_on, "snap": snap_on and targets is not None,
                  "targets": n_targets, "uia_ok": None if targets is None else targets.ok,
                  "snapped": "" if snapped is None else snapped[1], "gain": pointer.gain,
                  "msg": msg if now < msg_until else ""}
            cv2.imshow(WINDOW, draw_live(frame, obs, res, fps, ui))

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("o"):
                overlay_on = not overlay_on
            elif k == ord("s"):
                if targets is None:
                    targets = et.UITargets(sw, sh)
                snap_on = not snap_on
                magnet.clear()
            elif k == ord("m"):
                mouse_on = not mouse_on
            elif k in (ord("+"), ord("="), ord("-")):
                pointer.gain = float(np.clip(pointer.gain * (1.15 if k != ord("-") else 1 / 1.15), 0.5, 6.0))
                msg, msg_until = f"pointer speed x{pointer.gain:.1f}", now + 2
    finally:
        watcher.stop()
        if targets is not None:
            targets.stop()
        overlay.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


def main():
    ap = argparse.ArgumentParser(description="Webcam finger tracker: the pointer follows your index fingertip")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mouse", action="store_true", help="start with mouse control on (thumb tap = click)")
    ap.add_argument("--gain", type=float, default=None,
                    help="pointer travel (cm on screen) per cm of fingertip travel; default 1.8")
    ap.add_argument("--no-snap", action="store_true", help="do not snap the pointer to buttons and links")
    a = ap.parse_args()
    sys.exit(run(a.camera, snap=not a.no_snap, mouse=a.mouse, gain=a.gain))


if __name__ == "__main__":
    main()
