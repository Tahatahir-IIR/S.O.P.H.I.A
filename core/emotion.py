"""
Emotion reading for one tracked face, CPU only.

Two layers:
  1. A real facial-expression network (HSEmotion EfficientNet-B0, trained on AffectNet) gives the
     8 basic emotions: angry, contempt, disgust, fear, happy, neutral, sad, surprised. ~9 ms.
  2. Rules on MediaPipe blendshapes + head pose + hand positions add states a classifier does not
     have: confused, thinking, overwhelmed, smirking (mocking), yawning, dozing, talking.

Everything is smoothed over ~1.5 s so the label does not flicker. `EmotionReader.read()` returns
(label, strength) and is what Sophia will read as "how is he doing".
"""
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

BASIC = {"Anger": "angry", "Contempt": "contempt", "Disgust": "disgust", "Fear": "fear",
         "Happiness": "happy", "Neutral": "neutral", "Sadness": "sad", "Surprise": "surprised"}
MODEL_NAME = "enet_b0_8_best_afew"
MIN_CONF = 0.40          # basic emotion must reach this after smoothing, else "neutral"
MIN_MARGIN = 0.12        # ...and beat neutral by this much

COLORS = {"happy": (0, 230, 120), "sad": (200, 140, 60), "angry": (0, 60, 255), "surprised": (255, 200, 0),
          "fear": (180, 0, 200), "disgust": (60, 160, 60), "contempt": (120, 80, 200), "neutral": (200, 200, 200),
          "confused": (0, 200, 255), "thinking": (255, 255, 255), "overwhelmed": (0, 100, 255),
          "smirking": (200, 0, 200), "yawning": (160, 160, 160), "dozing": (120, 120, 120), "talking": (220, 220, 220)}


def _load_recognizer():
    """HSEmotion's own downloader is broken on some Python builds; fetch the ONNX file ourselves."""
    from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
    cache = Path(os.path.expanduser("~")) / ".hsemotion"
    cache.mkdir(exist_ok=True)
    fp = cache / f"{MODEL_NAME}.onnx"
    if not fp.is_file():
        import requests
        url = ("https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/models/"
               f"affectnet_emotions/onnx/{MODEL_NAME}.onnx?raw=true")
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        fp.write_bytes(r.content)
    return HSEmotionRecognizer(model_name=MODEL_NAME)


class FaceState:
    """Per-face smoothing memory."""

    def __init__(self):
        self.probs = None                  # EMA over the 8 basic emotions
        self.labels: deque = deque(maxlen=30)
        self.jaw_hist: deque = deque(maxlen=30)
        self.blink_since = None
        self.yawn_since = None


class EmotionReader:
    def __init__(self):
        self.fer = _load_recognizer()
        self.classes = [BASIC[self.fer.idx_to_class[i]] for i in range(len(self.fer.idx_to_class))]
        self.states: dict[int, FaceState] = {}

    # ── layer 1: network ──────────────────────────────────────────────────────
    def basic(self, frame_bgr, box, track_id: int) -> tuple[str, float]:
        x, y, w, h = box
        pad = int(0.15 * w)
        H, W = frame_bgr.shape[:2]
        crop = frame_bgr[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]
        if crop.size == 0:
            return "neutral", 0.0
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        _, scores = self.fer.predict_emotions(rgb, logits=False)
        p = np.asarray(scores, dtype=np.float32)
        st = self.states.setdefault(track_id, FaceState())
        st.probs = p if st.probs is None else 0.7 * st.probs + 0.3 * p
        i = int(np.argmax(st.probs))
        label, conf = self.classes[i], float(st.probs[i])
        neutral = float(st.probs[self.classes.index("neutral")])
        if label != "neutral" and (conf < MIN_CONF or conf - neutral < MIN_MARGIN):
            return "neutral", neutral
        return label, conf

    # ── layer 2: rules ────────────────────────────────────────────────────────
    def extended(self, blend: dict, pose, face_box, hands: list, track_id: int) -> tuple[str, float] | None:
        g = blend.get
        st = self.states.setdefault(track_id, FaceState())
        yaw, pitch, roll = pose
        now = time.time()

        smile_l, smile_r = g("mouthSmileLeft", 0), g("mouthSmileRight", 0)
        brow_dl, brow_dr = g("browDownLeft", 0), g("browDownRight", 0)
        brow_up = g("browInnerUp", 0)
        blink = (g("eyeBlinkLeft", 0) + g("eyeBlinkRight", 0)) / 2
        look_up = (g("eyeLookUpLeft", 0) + g("eyeLookUpRight", 0)) / 2
        jaw = g("jawOpen", 0)
        pucker = g("mouthPucker", 0)
        press = (g("mouthPressLeft", 0) + g("mouthPressRight", 0)) / 2
        st.jaw_hist.append(jaw)

        # hands relative to the face
        fx, fy, fw, fh = face_box
        cover, chin = 0.0, False
        for hd in hands:
            hx, hy, hw, hh = hd["box"]
            ix = max(0, min(fx + fw, hx + hw) - max(fx, hx))
            iy = max(0, min(fy + fh, hy + hh) - max(fy, hy))
            cover = max(cover, ix * iy / float(fw * fh + 1e-6))
            cx, cy = hx + hw / 2, hy + hh / 2
            if fx - fw * 0.3 < cx < fx + fw * 1.3 and fy + fh * 0.6 < cy < fy + fh * 1.4:
                chin = True

        # sustained eyes closed → dozing
        if blink > 0.6:
            st.blink_since = st.blink_since or now
            if now - st.blink_since > 1.5:
                return "dozing", min(1.0, blink)
        else:
            st.blink_since = None

        # sustained wide-open jaw → yawning
        if jaw > 0.55:
            st.yawn_since = st.yawn_since or now
            if now - st.yawn_since > 0.8:
                return "yawning", min(1.0, jaw)
        else:
            st.yawn_since = None

        if cover > 0.35:
            return "overwhelmed", min(1.0, 0.5 + cover)

        asym = abs(smile_l - smile_r)
        if asym > 0.22 and max(smile_l, smile_r) > 0.3:
            return "smirking", min(1.0, asym + 0.4)

        if look_up > 0.45 and blink > 0.3 and press < 0.3:
            return "smirking", min(1.0, look_up)          # eye-roll

        if chin or (look_up > 0.5 and jaw < 0.1):
            return "thinking", 0.6 + (0.2 if chin else 0.0)

        brow_asym = abs(brow_dl - brow_dr)
        furrow = (brow_dl + brow_dr) / 2
        if (brow_asym > 0.2 or (furrow > 0.25 and brow_up > 0.2)) and (abs(roll) > 8 or pucker > 0.2 or press > 0.2):
            return "confused", min(1.0, 0.4 + furrow + brow_asym)

        # talking: jaw opening and closing quickly
        if len(st.jaw_hist) >= 10 and np.std(list(st.jaw_hist)[-10:]) > 0.08:
            return "talking", 0.5
        return None

    # ── combined ─────────────────────────────────────────────────────────────
    def read(self, frame_bgr, box, blend, pose, hands, track_id: int) -> tuple[str, float]:
        ext = self.extended(blend, pose, box, hands, track_id)
        basic, conf = self.basic(frame_bgr, box, track_id)
        st = self.states[track_id]
        label, strength = (ext if ext else (basic, conf))
        st.labels.append((label, strength))
        # majority over ~1.5 s, but sustained states (dozing, yawning) win immediately
        if ext and ext[0] in ("dozing", "yawning", "overwhelmed"):
            return ext
        from collections import Counter
        top, _ = Counter(l for l, _ in st.labels).most_common(1)[0]
        return top, float(np.mean([s for l, s in st.labels if l == top]))

    def forget(self, track_id: int):
        self.states.pop(track_id, None)
