"""
Rock paper scissors check: see what Sophia sees when you show your hand to the webcam.

    py -3.10 -m tools.rps_check          (a window opens; show rock, paper, scissors; press Q or Esc to quit)

The big label is the move she would read at that instant. "?" = a hand is visible but the shape is unclear
(hold it flatter to the camera); nothing = no hand found.
"""
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core.face_mesh import Hands  # noqa: E402
from core.games import hand_shape  # noqa: E402


def main():
    cap = cv2.VideoCapture(config.EYES_CAMERA, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit("No webcam found (close Sophia first if she is running: only one program can use the camera).")
    hands = Hands()
    counts = {"rock": 0, "paper": 0, "scissors": 0, "?": 0}
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        label = ""
        for hand in hands.detect(frame):
            shape = hand_shape(hand["pts"]) or "?"
            counts[shape] += 1
            label = shape
            Hands.draw(frame, hand)
        cv2.putText(frame, label.upper(), (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 8)
        cv2.putText(frame, label.upper(), (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (80, 255, 120), 3)
        cv2.imshow("What Sophia sees - Q to quit", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"{time.time() - t0:.0f} s. Frames read as:", ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
