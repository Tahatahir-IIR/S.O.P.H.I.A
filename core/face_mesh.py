"""
Face mesh overlay — the "wireframe on your face" effect — using MediaPipe FaceLandmarker
(478 landmarks + 52 expression blendshapes, CPU), with names from core/face_id.py and a
live mood estimate drawn on each face.

    py -3.10 -m core.face_mesh            # live window
    py -3.10 -m core.face_mesh --style contours

Controls in the window
    [ SCAN HEAD ] button (top right) or key e
        → type the name, Enter → guided full-head scan (14 poses): straight, left, right, far left,
          far right, up, down, up-left, up-right, down-left, down-right, tilt left, tilt right, straight.
          Each pose records only when your head is really there, so she learns your whole head.
          Re-scanning a known name adds to it.
    click a face   select it (yellow) for  d = forget that person
    m   cycle mesh style        n   names on/off        h   hands on/off       o   objects on/off
    q   quit                    Esc  cancel a scan

Recognised faces are drawn with a simple thin outline + name so you see the real face;
unknown faces keep the full mesh. Hands: 21-point skeleton per hand (MediaPipe HandLandmarker).
Objects: small everyday things (phone, cup, bottle, book, mouse, keyboard, remote...) with
EfficientDet-Lite0; an object overlapping a hand is labelled "holding".

Mood: a real expression network (HSEmotion, AffectNet) gives angry / contempt / disgust / fear /
happy / neutral / sad / surprised; rules on blendshapes + head pose + hands add confused, thinking,
overwhelmed (hands on face), smirking (one-sided smile or eye-roll), yawning, dozing, talking.
See core/emotion.py. Only objects held in a hand are shown.

Names are stored as face signatures in outputs/faces.json (no photos).
"""
import argparse
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (FaceLandmarker, FaceLandmarkerOptions, HandLandmarker,
                                           HandLandmarkerOptions, HandLandmarksConnections, ObjectDetector,
                                           ObjectDetectorOptions, RunningMode)
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as C

from core.face_id import FaceID
from core import emotion as emo

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "face" / "face_landmarker.task"
HAND_MODEL = ROOT / "models" / "face" / "hand_landmarker.task"
OBJECT_MODEL = ROOT / "models" / "face" / "efficientdet_lite0.tflite"
OBJECT_EVERY_N = 3            # object detection is the heaviest step; run it on every 3rd frame
SMALL_OBJECTS = ["cell phone", "cup", "bottle", "book", "mouse", "keyboard", "remote", "laptop", "scissors",
                 "knife", "fork", "spoon", "bowl", "wine glass", "toothbrush", "clock", "backpack", "handbag",
                 "tie", "umbrella", "banana", "apple", "orange", "sandwich", "donut", "cake", "vase", "teddy bear"]
FINGERTIPS = (4, 8, 12, 16, 20)
STYLES = ("tesselation", "contours", "dots")
WINDOW = "Sophia FaceMesh"
VOTE_FRAMES = 12
SAMPLES_PER_POSE = 8
POSE_TIMEOUT = 8.0            # seconds before a pose step is skipped

# (label, instruction, test on (yaw, pitch, roll) relative to the straight-ahead baseline)
# yaw: + = your nose moved to the RIGHT of the mirrored image; pitch: + = down; roll: degrees, + = clockwise on screen
POSES = [
    ("straight",   "Look straight at the camera and hold still",  lambda y, p, r: True),
    ("left",       "Turn your head to the LEFT",                  lambda y, p, r: -0.30 < y < -0.10),
    ("right",      "Turn your head to the RIGHT",                 lambda y, p, r: 0.10 < y < 0.30),
    ("far left",   "Turn FAR LEFT, show your profile",            lambda y, p, r: y < -0.26),
    ("far right",  "Turn FAR RIGHT, show your profile",           lambda y, p, r: y > 0.26),
    ("up",         "Tilt your head UP",                           lambda y, p, r: p < -0.07),
    ("down",       "Tilt your head DOWN",                         lambda y, p, r: p > 0.07),
    ("up left",    "Look UP and to the LEFT",                     lambda y, p, r: y < -0.10 and p < -0.05),
    ("up right",   "Look UP and to the RIGHT",                    lambda y, p, r: y > 0.10 and p < -0.05),
    ("down left",  "Look DOWN and to the LEFT",                   lambda y, p, r: y < -0.10 and p > 0.05),
    ("down right", "Look DOWN and to the RIGHT",                  lambda y, p, r: y > 0.10 and p > 0.05),
    ("tilt left",  "TILT your head sideways to the LEFT (ear to shoulder)",  lambda y, p, r: r < -12),
    ("tilt right", "TILT your head sideways to the RIGHT (ear to shoulder)", lambda y, p, r: r > 12),
    ("straight 2", "Back to straight, relax, slight smile",       lambda y, p, r: abs(y) < 0.08 and abs(p) < 0.08),
]

_LAYERS = {
    "tesselation": [(C.FACE_LANDMARKS_TESSELATION, (90, 90, 90), 1),
                    (C.FACE_LANDMARKS_CONTOURS, (255, 255, 255), 1),
                    (C.FACE_LANDMARKS_LEFT_IRIS, (255, 200, 0), 1),
                    (C.FACE_LANDMARKS_RIGHT_IRIS, (255, 200, 0), 1)],
    "contours": [(C.FACE_LANDMARKS_FACE_OVAL, (0, 255, 200), 1),
                 (C.FACE_LANDMARKS_LEFT_EYE, (255, 255, 255), 1),
                 (C.FACE_LANDMARKS_RIGHT_EYE, (255, 255, 255), 1),
                 (C.FACE_LANDMARKS_LEFT_EYEBROW, (255, 255, 255), 1),
                 (C.FACE_LANDMARKS_RIGHT_EYEBROW, (255, 255, 255), 1),
                 (C.FACE_LANDMARKS_LIPS, (0, 160, 255), 1),
                 (C.FACE_LANDMARKS_NOSE, (255, 255, 255), 1),
                 (C.FACE_LANDMARKS_LEFT_IRIS, (255, 200, 0), 1),
                 (C.FACE_LANDMARKS_RIGHT_IRIS, (255, 200, 0), 1)],
    "dots": [],
}

MOOD_COLORS = {"happy": (0, 230, 120), "sad": (200, 140, 60), "angry": (0, 60, 255), "surprised": (255, 200, 0),
               "tired": (160, 160, 160), "focused": (255, 255, 255), "neutral": (200, 200, 200)}


class FaceMesh:
    def __init__(self, max_faces: int = 4):
        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=RunningMode.VIDEO, num_faces=max_faces,
            min_face_detection_confidence=0.4, min_tracking_confidence=0.4,
            output_face_blendshapes=True,
        )
        self.landmarker = FaceLandmarker.create_from_options(opts)
        self._t0 = time.time()

    def analyze(self, frame_bgr: np.ndarray) -> list[dict]:
        """Per face: {'pts': (478,2) int array, 'blend': {name: 0..1}}."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(img, int((time.time() - self._t0) * 1000))
        h, w = frame_bgr.shape[:2]
        out = []
        for i, face in enumerate(res.face_landmarks):
            pts = np.array([(lm.x * w, lm.y * h) for lm in face], dtype=np.int32)
            blend = {}
            if res.face_blendshapes and i < len(res.face_blendshapes):
                blend = {b.category_name: b.score for b in res.face_blendshapes[i]}
            out.append({"pts": pts, "blend": blend})
        return out

    def landmarks(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        return [f["pts"] for f in self.analyze(frame_bgr)]

    @staticmethod
    def draw(frame: np.ndarray, pts: np.ndarray, style: str = "tesselation", tint=None):
        for connections, color, thick in _LAYERS.get(style, []):
            segs = np.array([[pts[c.start], pts[c.end]] for c in connections], dtype=np.int32)
            cv2.polylines(frame, segs, False, tint or color, thick, cv2.LINE_AA)
        if style == "dots":
            for x, y in pts:
                cv2.circle(frame, (int(x), int(y)), 1, tint or (255, 255, 255), -1, cv2.LINE_AA)

    @staticmethod
    def draw_simple(frame: np.ndarray, pts: np.ndarray, color=(0, 255, 120)):
        """Recognised face: just a thin oval so the real face stays visible."""
        segs = np.array([[pts[c.start], pts[c.end]] for c in C.FACE_LANDMARKS_FACE_OVAL], dtype=np.int32)
        cv2.polylines(frame, segs, False, color, 1, cv2.LINE_AA)

    @staticmethod
    def head_pose(pts: np.ndarray) -> tuple[float, float, float]:
        """(yaw, pitch, roll). yaw/pitch in about [-0.5, 0.5] from where the nose sits in the face oval,
        roll in degrees from the line between the outer eye corners."""
        nose = pts[1].astype(float)
        left, right = pts[234].astype(float), pts[454].astype(float)
        top, chin = pts[10].astype(float), pts[152].astype(float)
        yaw = (nose[0] - left[0]) / max(right[0] - left[0], 1.0) - 0.5
        pitch = (nose[1] - top[1]) / max(chin[1] - top[1], 1.0) - 0.5
        le, re_ = pts[33].astype(float), pts[263].astype(float)
        roll = math.degrees(math.atan2(re_[1] - le[1], re_[0] - le[0]))
        return float(yaw), float(pitch), float(roll)

    @staticmethod
    def mood(blend: dict) -> tuple[str, float]:
        """Map blendshapes to one of happy/sad/angry/surprised/tired/focused/neutral with a 0..1 strength."""
        g = blend.get
        smile = (g("mouthSmileLeft", 0) + g("mouthSmileRight", 0)) / 2
        frown = (g("mouthFrownLeft", 0) + g("mouthFrownRight", 0)) / 2
        brow_down = (g("browDownLeft", 0) + g("browDownRight", 0)) / 2
        brow_up = g("browInnerUp", 0)
        squint = (g("eyeSquintLeft", 0) + g("eyeSquintRight", 0)) / 2
        blink = (g("eyeBlinkLeft", 0) + g("eyeBlinkRight", 0)) / 2
        wide = (g("eyeWideLeft", 0) + g("eyeWideRight", 0)) / 2
        jaw = g("jawOpen", 0)
        press = (g("mouthPressLeft", 0) + g("mouthPressRight", 0)) / 2
        scores = {
            "happy": smile * 1.2 + squint * 0.3,
            "sad": frown * 1.1 + brow_up * 0.6 - smile,
            "angry": brow_down * 1.0 + press * 0.5 + squint * 0.3 - smile,
            "surprised": wide * 0.9 + jaw * 0.8 + brow_up * 0.5,
            # eyes look half-closed to a low webcam when he reads the screen; only sustained heavy lids count
            "tired": max(0.0, blink - 0.35) * 1.6 + brow_up * 0.2 - jaw * 0.3,
            "focused": brow_down * 0.6 + press * 0.3 + (1 - blink) * 0.1 - smile * 0.5,
        }
        best = max(scores, key=scores.get)
        strength = scores[best]
        if strength < 0.28:
            return "neutral", float(max(0.0, strength))
        return best, float(min(1.0, strength))


class Hands:
    """21 landmarks per hand, up to two hands, CPU (~15 ms)."""

    def __init__(self, max_hands: int = 2):
        opts = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
                                     running_mode=RunningMode.VIDEO, num_hands=max_hands,
                                     min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.landmarker = HandLandmarker.create_from_options(opts)
        self._t0 = time.time()

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """[{'pts': (21,2) int, 'side': 'Left'|'Right', 'box': (x,y,w,h)}] — side as seen in the mirror."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(img, int((time.time() - self._t0) * 1000))
        h, w = frame_bgr.shape[:2]
        out = []
        for i, hand in enumerate(res.hand_landmarks):
            pts = np.array([(lm.x * w, lm.y * h) for lm in hand], dtype=np.int32)
            side = res.handedness[i][0].category_name if res.handedness else "?"
            side = {"Left": "Right", "Right": "Left"}.get(side, side)   # frame is mirrored
            out.append({"pts": pts, "side": side, "box": _bbox(pts)})
        return out

    @staticmethod
    def draw(frame, hand, color=(255, 220, 0)):
        pts = hand["pts"]
        segs = np.array([[pts[c.start], pts[c.end]] for c in HandLandmarksConnections.HAND_CONNECTIONS], dtype=np.int32)
        cv2.polylines(frame, segs, False, color, 2, cv2.LINE_AA)
        for i in FINGERTIPS:
            cv2.circle(frame, tuple(int(v) for v in pts[i]), 5, (255, 255, 255), -1, cv2.LINE_AA)
        x, y, w, h = hand["box"]
        _text(frame, f"{hand['side']} hand", (x, y - 8), 0.55, color, 1)


class Objects:
    """Small everyday objects with EfficientDet-Lite0 (COCO classes), CPU (~40 ms)."""

    def __init__(self, allow=SMALL_OBJECTS, threshold: float = 0.35):
        opts = ObjectDetectorOptions(base_options=BaseOptions(model_asset_path=str(OBJECT_MODEL)),
                                     running_mode=RunningMode.VIDEO, score_threshold=threshold, max_results=8,
                                     category_allowlist=list(allow))
        self.detector = ObjectDetector.create_from_options(opts)
        self._t0 = time.time()

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """[{'name': str, 'score': float, 'box': (x,y,w,h)}]"""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect_for_video(img, int((time.time() - self._t0) * 1000))
        out = []
        for d in res.detections:
            b = d.bounding_box
            c = d.categories[0]
            out.append({"name": c.category_name, "score": float(c.score),
                        "box": (int(b.origin_x), int(b.origin_y), int(b.width), int(b.height))})
        return out

    @staticmethod
    def draw(frame, obj, held_by=None):
        x, y, w, h = obj["box"]
        color = (0, 200, 255) if held_by else (255, 120, 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{obj['name']} {obj['score']:.2f}" + (f"  (holding, {held_by.lower()} hand)" if held_by else "")
        _text(frame, label, (x, max(y - 8, 14)), 0.55, color, 1)


# ── geometry helpers ─────────────────────────────────────────────────────────
def _bbox(pts):
    x, y = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return int(x), int(y), int(x2 - x), int(y2 - y)


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-6)


def _assign_by_iou(a_boxes, b_boxes, min_iou=0.2):
    pairs = sorted(((_iou(a, b), i, j) for i, a in enumerate(a_boxes) for j, b in enumerate(b_boxes)), reverse=True)
    out, ua, ub = {}, set(), set()
    for v, i, j in pairs:
        if v < min_iou:
            break
        if i in ua or j in ub:
            continue
        out[i] = j
        ua.add(i)
        ub.add(j)
    return out


class Track:
    _ids = 0

    def __init__(self, box):
        Track._ids += 1
        self.id = Track._ids
        self.box = box
        self.votes: deque = deque(maxlen=VOTE_FRAMES)
        self.moods: deque = deque(maxlen=20)      # ~1 s of mood votes
        self.missed = 0

    def update(self, box):
        self.box = box
        self.missed = 0

    def label(self):
        if not self.votes:
            return None, 0.0
        names = [n for n, _ in self.votes]
        top, count = Counter(names).most_common(1)[0]
        if top is None or count < max(3, len(self.votes) // 2):
            return None, float(np.mean([s for _, s in self.votes]))
        return top, float(np.mean([s for n, s in self.votes if n == top]))

    def mood(self):
        if not self.moods:
            return "neutral", 0.0
        top, _ = Counter(m for m, _ in self.moods).most_common(1)[0]
        return top, float(np.mean([s for m, s in self.moods if m == top]))


# ── drawing helpers ──────────────────────────────────────────────────────────
def _text(frame, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _label(frame, text, pts, color, dy=14):
    x, y = pts[10]
    _text(frame, text, (int(x) - 8 * len(text) // 2, int(y) - dy), 0.7, color, 2)


def _button(frame, rect, text, active=False):
    x, y, w, h = rect
    cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 40, 40), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255) if active else (200, 200, 200), 2)
    _text(frame, text, (x + 12, y + h - 12), 0.6, (0, 255, 255) if active else (255, 255, 255), 2)


def _inside(pt, rect):
    x, y, w, h = rect
    return x <= pt[0] <= x + w and y <= pt[1] <= y + h


def _scan_overlay(frame, scan, pose_ok, yaw, pitch, roll):
    h, w = frame.shape[:2]
    step = scan["step"]
    _, instruction, _ = POSES[step]
    _text(frame, f"Scanning {scan['name']}  pose {step + 1}/{len(POSES)}", (20, h // 2 - 60), 0.75, (0, 255, 255), 2)
    _text(frame, instruction, (20, h // 2 - 25), 0.8, (0, 255, 0) if pose_ok else (255, 255, 255), 2)
    got = len(scan["feats"][step])
    bar_w = w - 40
    cv2.rectangle(frame, (20, h // 2), (20 + bar_w, h // 2 + 14), (60, 60, 60), -1)
    cv2.rectangle(frame, (20, h // 2), (20 + int(bar_w * got / SAMPLES_PER_POSE), h // 2 + 14), (0, 255, 0), -1)
    total = sum(len(s) for s in scan["feats"])
    _text(frame, f"{total} views collected so far", (20, h // 2 + 36), 0.55)
    # head indicator: dot = nose direction, short line = tilt
    cx, cy, r = w - 60, h - 70, 40
    cv2.circle(frame, (cx, cy), r, (200, 200, 200), 1, cv2.LINE_AA)
    dx, dy = int(cx + yaw * 2 * r), int(cy + pitch * 2 * r)
    cv2.circle(frame, (dx, dy), 6, (0, 255, 0) if pose_ok else (0, 140, 255), -1, cv2.LINE_AA)
    a = math.radians(roll)
    cv2.line(frame, (int(cx - 30 * math.cos(a)), int(cy - 30 * math.sin(a))),
             (int(cx + 30 * math.cos(a)), int(cy + 30 * math.sin(a))), (120, 120, 120), 1, cv2.LINE_AA)
    _text(frame, "head", (cx - 18, cy + r + 18), 0.5)


# ── main loop ─────────────────────────────────────────────────────────────────
def run(style: str, show_names: bool, camera: int = 0):
    mesh = FaceMesh()
    fid = FaceID()
    hands = objects = None
    try:
        hands = Hands()
    except Exception as e:
        print(f"[FaceMesh] hands unavailable: {e}")
    try:
        objects = Objects()
    except Exception as e:
        print(f"[FaceMesh] objects unavailable: {e}")
    show_hands, show_objects = hands is not None, objects is not None
    reader = None
    try:
        reader = emo.EmotionReader()
    except Exception as e:
        print(f"[FaceMesh] emotion model unavailable, using blendshape rules only: {e}")
    last_objects: list[dict] = []
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    style_i = STYLES.index(style)
    tracks: list[Track] = []
    selected_id = None
    typing, name_buf = False, ""
    scan = None
    status, status_until = "", 0.0
    click = {"pt": None}
    n, fps = 0, 0.0
    BTN = (0, 0, 0, 0)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click["pt"] = (x, y)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("[FaceMesh] SCAN HEAD/e = learn | click face + d = forget | m style | n names | h hands | o objects | q quit")

    def track_of(tid):
        return next((t for t in tracks if t.id == tid), None)

    def biggest_track():
        return max(tracks, key=lambda tr: tr.box[2] * tr.box[3]) if tracks else None

    def start_typing_for(track):
        nonlocal selected_id, typing, name_buf
        selected_id = track.id
        known, _ = track.label()
        name_buf = known or ""
        typing = True

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            BTN = (w - 160, 10, 150, 38)
            t = time.time()
            faces = mesh.analyze(frame)
            boxes = [_bbox(f["pts"]) for f in faces]
            n += 1

            # tracks
            m = _assign_by_iou([tr.box for tr in tracks], boxes)
            matched_b = set(m.values())
            for i, tr in enumerate(tracks):
                if i in m:
                    tr.update(boxes[m[i]])
                else:
                    tr.missed += 1
            for tr in tracks:
                if tr.missed >= 15 and reader is not None:
                    reader.forget(tr.id)
            tracks = [tr for tr in tracks if tr.missed < 15]
            for j, b in enumerate(boxes):
                if j not in matched_b:
                    tracks.append(Track(b))
            face_track = {j: tracks[k] for j, k in _assign_by_iou(boxes, [tr.box for tr in tracks], min_iou=0.01).items()}

            hand_list = hands.detect(frame) if (show_hands and hands) else []
            # mood (network every 2nd frame + rules every frame) and recognition votes (every 2nd frame)
            for j, f in faces_with_tracks(faces, face_track):
                tr = face_track[j]
                if reader is not None:
                    if n % 2 == 0:
                        tr.moods.append(reader.read(frame, tr.box, f["blend"], FaceMesh.head_pose(f["pts"]), hand_list, tr.id))
                else:
                    tr.moods.append(FaceMesh.mood(f["blend"]))
            if show_names and fid.known_people() and n % 2 == 0 and not scan:
                ids = fid.identify(frame)
                for i, k in _assign_by_iou([f["box"] for f in ids], [tr.box for tr in tracks]).items():
                    tracks[k].votes.append((ids[i]["name"], ids[i]["score"]))
            if show_objects and objects and n % OBJECT_EVERY_N == 0:
                last_objects = objects.detect(frame)
            fps = 0.9 * fps + 0.1 * (1 / max(time.time() - t, 1e-3))

            # mouse
            if click["pt"]:
                pt, click["pt"] = click["pt"], None
                if _inside(pt, BTN) and not scan:
                    tr = biggest_track()
                    if tr:
                        start_typing_for(tr)
                    else:
                        status, status_until = "No face in view", time.time() + 2
                else:
                    hit = [tr for tr in tracks if _inside(pt, tr.box)]
                    selected_id = hit[0].id if hit else None

            # guided scan
            pose_ok, yaw, pitch, roll = False, 0.0, 0.0, 0.0
            if scan:
                tr = track_of(scan["track_id"])
                j = next((jj for jj, tt in face_track.items() if tt is tr), None)
                if tr is None or j is None:
                    if time.time() - scan["step_started"] > POSE_TIMEOUT:
                        status, status_until, scan = "Lost the face, scan cancelled", time.time() + 3, None
                else:
                    yaw, pitch, roll = FaceMesh.head_pose(faces[j]["pts"])
                    if scan["step"] == 0:
                        # "straight" = the head has been still for ~0.5 s; that pose becomes the baseline
                        scan["recent"].append((yaw, pitch, roll))
                        r = np.array(scan["recent"][-10:])
                        pose_ok = len(r) >= 10 and r[:, :2].std(axis=0).max() < 0.02
                    else:
                        by, bp, br = scan["baseline"]
                        pose_ok = POSES[scan["step"]][2](yaw - by, pitch - bp, roll - br)
                    if pose_ok:
                        det = fid.detect(frame)
                        dm = _assign_by_iou([tuple(r_[:4].astype(int)) for r_ in det], [tr.box], min_iou=0.3)
                        if dm:
                            emb = fid.embed(frame, det[next(iter(dm))])
                            if fid.looks_like_someone_else(emb, scan["name"]):
                                scan["rejected"] += 1
                            else:
                                scan["feats"][scan["step"]].append(emb)
                                if scan["step"] == 0:
                                    scan["base_samples"].append((yaw, pitch, roll))
                    done = len(scan["feats"][scan["step"]]) >= SAMPLES_PER_POSE
                    if done or time.time() - scan["step_started"] > POSE_TIMEOUT:
                        if scan["step"] == 0:
                            base = np.median(np.array(scan["base_samples"] or scan["recent"] or [(0, 0, 0)]), axis=0)
                            scan["baseline"] = (float(base[0]), float(base[1]), float(base[2]))
                        scan["step"] += 1
                        scan["step_started"] = time.time()
                        if scan["step"] >= len(POSES):
                            feats = [f for step in scan["feats"] for f in step]
                            covered = sum(1 for step in scan["feats"] if step)
                            if len(feats) >= 16:
                                kept = fid.add_samples(scan["name"], feats, keep=48)
                                status = f"Saved {scan['name']}: {len(feats)} views, {covered}/{len(POSES)} poses ({kept} kept)"
                                for other in tracks:
                                    other.votes.clear()
                            else:
                                status = f"Scan too short for {scan['name']} ({scan['rejected']} frames looked like someone else)"
                            status_until = time.time() + 4
                            print(f"[FaceMesh] {status}")
                            scan, selected_id = None, None

            # draw
            for j, f in enumerate(faces):
                pts = f["pts"]
                tr = face_track.get(j)
                is_sel = tr is not None and tr.id == selected_id
                tint = (0, 255, 255) if is_sel or (scan and tr and tr.id == scan["track_id"]) else None
                known_name = tr.label()[0] if (tr is not None and show_names and not scan) else None
                if known_name and not is_sel:
                    FaceMesh.draw_simple(frame, pts)          # recognised: keep the real face visible
                else:
                    FaceMesh.draw(frame, pts, STYLES[style_i], tint)
                if tr is None or scan:
                    continue
                mood, strength = tr.mood()
                if is_sel and typing:
                    _label(frame, f"name: {name_buf}_", pts, (0, 255, 255))
                elif show_names:
                    name, score = tr.label()
                    if name:
                        _label(frame, f"{name}  {score:.2f}", pts, (0, 255, 120), 34)
                    elif fid.known_people():
                        _label(frame, f"unknown  {score:.2f}", pts, (0, 140, 255), 34)
                    _label(frame, f"{mood} {strength:.2f}", pts, emo.COLORS.get(mood, MOOD_COLORS.get(mood, (200, 200, 200))))

            # hands and objects
            for hd in hand_list:
                Hands.draw(frame, hd)
            if show_objects:
                for obj in last_objects:
                    held = next((hd["side"] for hd in hand_list if _iou(obj["box"], hd["box"]) > 0.05
                                 or _inside((hd["pts"][9][0], hd["pts"][9][1]), obj["box"])), None)
                    if held:                                   # only what he is actually holding
                        Objects.draw(frame, obj, held)

            if scan:
                _scan_overlay(frame, scan, pose_ok, yaw, pitch, roll)
            else:
                _button(frame, BTN, "SCAN HEAD", typing)
            hud = [f"{STYLES[style_i]} | {fps:.0f} fps | faces {len(faces)} | known: {', '.join(fid.known_people()) or 'nobody yet'}",
                   f"SCAN HEAD/e learn   click+d forget   m style   n names   h hands[{'on' if show_hands else 'off'}]   o objects[{'on' if show_objects else 'off'}]   q quit"]
            if typing:
                hud.append(f"Type the name, Enter to start the scan (Esc cancels): {name_buf}_")
            if time.time() < status_until:
                hud.append(status)
            for i, line in enumerate(hud):
                _text(frame, line, (10, 22 + 22 * i), 0.55)
            cv2.imshow(WINDOW, frame)

            # keys
            k = cv2.waitKey(1) & 0xFF
            if k == 255:
                continue
            if typing:
                if k in (13, 10):
                    name = name_buf.strip().title()
                    tr = track_of(selected_id)
                    if name and tr:
                        scan = {"name": name, "track_id": tr.id, "step": 0, "feats": [[] for _ in POSES],
                                "step_started": time.time(), "baseline": None, "rejected": 0,
                                "recent": [], "base_samples": []}
                        print(f"[FaceMesh] Scanning {name}: follow the instructions on screen")
                    typing, name_buf = False, ""
                elif k == 27:
                    typing, name_buf, selected_id = False, "", None
                elif k == 8:
                    name_buf = name_buf[:-1]
                elif 32 <= k < 127 and len(name_buf) < 24:
                    name_buf += chr(k)
                continue
            if k == ord("q"):
                break
            if k == 27 and scan:
                scan, status, status_until = None, "Scan cancelled", time.time() + 2
            elif k == ord("m"):
                style_i = (style_i + 1) % len(STYLES)
            elif k == ord("n"):
                show_names = not show_names
            elif k == ord("h") and hands:
                show_hands = not show_hands
            elif k == ord("o") and objects:
                show_objects = not show_objects
                last_objects = []
            elif k == ord("e") and tracks and not scan:
                start_typing_for(biggest_track())
            elif k == ord("d") and tracks:
                tr = track_of(selected_id) or biggest_track()
                name, _ = tr.label()
                if name:
                    fid.forget(name)
                    for other in tracks:
                        other.votes.clear()
                    status, status_until = f"Forgot {name}", time.time() + 3
                    print(f"[FaceMesh] {status}")
                selected_id = None
    finally:
        cap.release()
        cv2.destroyAllWindows()


def faces_with_tracks(faces, face_track):
    for j, f in enumerate(faces):
        if j in face_track:
            yield j, f


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=STYLES, default="tesselation")
    ap.add_argument("--no-names", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    run(a.style, not a.no_names, a.camera)
