"""
Face detection + recognition on CPU with OpenCV's YuNet (detector) and SFace (recognizer).

Standalone use:
    py -3.10 -m core.face_id enroll Taha      # look at the webcam for ~10 s, saves your face signature
    py -3.10 -m core.face_id watch            # live window: boxes + names + confidence   (q to quit)
    py -3.10 -m core.face_id who              # one shot: prints who is in front of the camera
    py -3.10 -m core.face_id list / forget Taha

As a module (for Sophia later):
    fid = FaceID();  name, score = fid.who_is_there()

Faces are stored as 128-float embeddings in outputs/faces.json. No photos are kept.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:  # hide OpenCV 5's harmless "targets not supported" backend warnings
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "face"
DB_PATH = ROOT / "outputs" / "faces.json"

DETECT_SIZE = (640, 480)      # detector input; full frame so small/far faces are found (~10 ms on CPU)
MATCH_THRESHOLD = 0.363       # SFace cosine threshold recommended by OpenCV
MARGIN = 0.06                 # best person must beat the runner-up by this much (siblings look alike)
ENROLL_SAMPLES = 25
CAMERA_INDEX = 0


class FaceID:
    def __init__(self, camera: int = CAMERA_INDEX):
        self.camera = camera
        self.detector = cv2.FaceDetectorYN.create(
            str(MODEL_DIR / "yunet.onnx"), "", DETECT_SIZE, score_threshold=0.5, nms_threshold=0.3, top_k=8)
        self.recognizer = cv2.FaceRecognizerSF.create(str(MODEL_DIR / "sface.onnx"), "")
        self.db: dict[str, list[list[float]]] = self._load()

    # ── Storage ───────────────────────────────────────────────────────────────
    def _load(self) -> dict:
        try:
            return json.loads(DB_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save(self):
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        DB_PATH.write_text(json.dumps(self.db), encoding="utf-8")

    def known_people(self) -> list[str]:
        return sorted(self.db)

    def forget(self, name: str) -> bool:
        if name in self.db:
            del self.db[name]
            self._save()
            return True
        return False

    def add_samples(self, name: str, feats: list, keep: int = 32) -> int:
        """Merge new embeddings into a person (new or existing), keeping the most diverse ones."""
        arr = np.asarray(list(self.db.get(name, [])) + [list(map(float, f)) for f in feats], dtype=np.float32)
        if len(arr) == 0:
            return 0
        chosen = [0]
        while len(chosen) < min(keep, len(arr)):
            d = np.min(1 - arr @ arr[chosen].T, axis=1)
            chosen.append(int(np.argmax(d)))
        self.db[name] = arr[chosen].tolist()
        self._save()
        return len(chosen)

    def check(self) -> list[str]:
        """Report people whose signatures look like each other (a recording that caught the wrong face)."""
        problems = []
        names = list(self.db)
        for i, a in enumerate(names):
            A = np.asarray(self.db[a])
            for b in names[i + 1:]:
                cross = A @ np.asarray(self.db[b]).T
                if cross.max() > 0.5:
                    problems.append(f"{a} and {b} overlap (max similarity {cross.max():.2f}): "
                                    f"re-record the one that was enrolled second")
        return problems

    def rename(self, old: str, new: str) -> bool:
        if old in self.db and new and new != old:
            self.db[new] = self.db.pop(old) + self.db.get(new, [])
            self._save()
            return True
        return False

    # ── Core ──────────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray):
        """Return the raw YuNet detections (N x 15) scaled to the frame, or an empty array."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, DETECT_SIZE)
        _, faces = self.detector.detect(small)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        sx, sy = w / DETECT_SIZE[0], h / DETECT_SIZE[1]
        faces = faces.copy()
        faces[:, 0:14:2] *= sx
        faces[:, 1:14:2] *= sy
        return faces

    def embed(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face_row)
        feat = self.recognizer.feature(aligned)
        return feat.flatten() / (np.linalg.norm(feat) + 1e-9)

    def scores(self, emb: np.ndarray) -> dict[str, float]:
        """Cosine score of this embedding against every known person (best of their samples)."""
        return {name: max(float(np.dot(emb, np.asarray(s))) for s in samples)
                for name, samples in self.db.items() if samples}

    def match(self, emb: np.ndarray) -> tuple[str | None, float]:
        """Best (name, score). None if below threshold or too close to a second person (siblings)."""
        sc = self.scores(emb)
        if not sc:
            return None, 0.0
        ranked = sorted(sc.items(), key=lambda kv: kv[1], reverse=True)
        name, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if best < MATCH_THRESHOLD or best - second < MARGIN:
            return None, best
        return name, best

    def looks_like_someone_else(self, emb: np.ndarray, name: str) -> bool:
        """True if this embedding matches an already-known DIFFERENT person clearly better."""
        sc = self.scores(emb)
        mine = sc.get(name, -1.0)
        others = [v for k, v in sc.items() if k != name]
        return bool(others) and max(others) >= MATCH_THRESHOLD and max(others) > mine + MARGIN

    def identify(self, frame: np.ndarray) -> list[dict]:
        """
        All faces in a frame: [{'box': (x,y,w,h), 'name': str|None, 'score': float}].
        Names are assigned jointly: one person can only be one face in the frame, highest score first.
        """
        rows = self.detect(frame)
        faces = []
        for row in rows:
            x, y, w, h = row[:4].astype(int)
            emb = self.embed(frame, row) if self.db else None
            faces.append({"box": (x, y, w, h), "name": None, "score": 0.0, "confidence": float(row[14]),
                          "scores": self.scores(emb) if emb is not None else {}})
        # greedy unique assignment
        pairs = sorted(((s, i, n) for i, f in enumerate(faces) for n, s in f["scores"].items()), reverse=True)
        used_faces, used_names = set(), set()
        for s, i, n in pairs:
            if i in used_faces or n in used_names or s < MATCH_THRESHOLD:
                continue
            sc = faces[i]["scores"]
            second = max([v for k, v in sc.items() if k != n and k not in used_names], default=-1.0)
            if s - second < MARGIN:
                continue
            faces[i]["name"], faces[i]["score"] = n, s
            used_faces.add(i)
            used_names.add(n)
        for f in faces:
            if f["name"] is None and f["scores"]:
                f["score"] = max(f["scores"].values())
            del f["scores"]
        return faces

    # ── Camera helpers ────────────────────────────────────────────────────────
    def _open(self):
        cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError("Webcam not available")
        return cap

    def who_is_there(self, seconds: float = 2.0) -> tuple[str | None, float]:
        """Grab a few frames and return the most consistent identity (for Sophia's speaker check)."""
        cap = self._open()
        votes: dict[str, list[float]] = {}
        t0 = time.time()
        try:
            while time.time() - t0 < seconds:
                ok, frame = cap.read()
                if not ok:
                    continue
                for f in self.identify(frame):
                    key = f["name"] or "unknown"
                    votes.setdefault(key, []).append(f["score"])
        finally:
            cap.release()
        if not votes:
            return None, 0.0
        name = max(votes, key=lambda k: len(votes[k]))
        return (None if name == "unknown" else name), float(np.mean(votes[name]))

    def enroll(self, name: str, samples: int = ENROLL_SAMPLES, show: bool = True):
        cap = self._open()
        feats = []
        print(f"[FaceID] Enrolling {name}: look at the camera, turn your head slightly left/right, "
              f"with and without glasses if you wear them.", flush=True)
        try:
            while len(feats) < samples:
                ok, frame = cap.read()
                if not ok:
                    continue
                faces = self.detect(frame)
                if len(faces) == 1:
                    feats.append(self.embed(frame, faces[0]).tolist())
                    x, y, w, h = faces[0][:4].astype(int)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    time.sleep(0.15)  # spread samples over time for pose variety
                elif len(faces) > 1:
                    cv2.putText(frame, "Only one face please", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(frame, f"{name}: {len(feats)}/{samples}", (10, frame.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                if show:
                    cv2.imshow("Enroll", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()
        if len(feats) < 5:
            print("[FaceID] Not enough samples, nothing saved.", flush=True)
            return
        # keep the 12 most diverse samples (greedy farthest-point) so one bad frame cannot dominate
        arr = np.asarray(feats)
        keep = [0]
        while len(keep) < min(12, len(arr)):
            d = np.min(1 - arr @ arr[keep].T, axis=1)
            keep.append(int(np.argmax(d)))
        self.db[name] = arr[keep].tolist()
        self._save()
        print(f"[FaceID] Saved {name} ({len(keep)} signatures) → {DB_PATH}", flush=True)

    def watch(self, every_n: int = 2):
        """Live window. Recognition runs on every Nth frame to stay light on the CPU."""
        cap = self._open()
        last, n, fps_t, fps = [], 0, time.time(), 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                n += 1
                if n % every_n == 0:
                    t = time.time()
                    last = self.identify(frame)
                    fps = 0.9 * fps + 0.1 * (1 / max(time.time() - t, 1e-3))
                for f in last:
                    x, y, w, h = f["box"]
                    known = f["name"] is not None
                    color = (0, 200, 0) if known else (0, 120, 255)
                    label = f"{f['name']} {f['score']:.2f}" if known else f"unknown {f['score']:.2f}"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, label, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(frame, f"recognition {fps:.0f} fps | q = quit", (10, frame.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.imshow("Sophia FaceID", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Sophia face ID")
    sub = ap.add_subparsers(dest="cmd")
    e = sub.add_parser("enroll"); e.add_argument("name")
    sub.add_parser("watch")
    sub.add_parser("who")
    sub.add_parser("list")
    sub.add_parser("check")
    f = sub.add_parser("forget"); f.add_argument("name")
    args = ap.parse_args()

    fid = FaceID()
    if args.cmd == "enroll":
        fid.enroll(args.name)
    elif args.cmd == "check":
        problems = fid.check()
        print("\n".join(problems) if problems else "All enrolled people are clearly distinct.")
    elif args.cmd == "who":
        name, score = fid.who_is_there()
        print(f"{name or 'nobody I know'} ({score:.2f})")
    elif args.cmd == "list":
        print("Known:", ", ".join(fid.known_people()) or "(nobody yet)")
    elif args.cmd == "forget":
        print("Forgotten" if fid.forget(args.name) else "Unknown name")
    else:
        if not fid.known_people():
            print("Nobody enrolled yet. Run:  py -3.10 -m core.face_id enroll Taha")
        fid.watch()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
