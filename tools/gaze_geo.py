"""
Geometric gaze model: where you look on the screen, from any head angle and with the camera anywhere.

The older model (GazeModel in eye_tracker.py) is one regression from eye AND head features straight to
screen pixels: it has to learn the 3D geometry as straight lines, which holds for a still head and breaks
as soon as the head turns (measured on a real session: an 8 degree change in head pitch between the
calibration and the check dots moved the pointer 300-600 px).

Here the geometry is exact and only the eye is learned:

    eye features  --learned-->  gaze direction relative to the HEAD   (tan of the two angles)
    head rotation R (MediaPipe) turns it into a direction in camera space
    the ray from the eyes' position hits the SCREEN PLANE, wherever that is relative to the camera

    screen point = intersect(o, R @ (tx, ty, 1), plane)

What is fitted from a calibration (fit()):
    * the screen plane in camera space: 3 rotations, the place of its centre, pixels per cm. So the
      camera can sit above, below or beside the screen, turned or tilted: nothing assumes "on top".
    * a ridge regression from eye features to the head-relative gaze direction. For every calibration
      sample the true direction is known exactly from the geometry (the target, the eye position, the
      head rotation), so this part is linear and is solved inside each step of the geometry search.

The eye features are measured in the head's own frame (see head_plane / unforeshorten), so they keep
their meaning when the head turns: an iris offset of 3 mm is 3 mm whether the face is seen straight on
or at 30 degrees. What MediaPipe still gets wrong with the pose (its "look down" score drifts with the
head pitch, for one) is learned as small head-angle corrections, pulled toward zero.

No MediaPipe, OpenCV or Windows in this file: only numpy and scipy, so it is tested offline with a
simulated head, eyes, camera and screen (tests/test_core.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# ── the feature vector the tracker produces for every frame ──────────────────────────────────────
# 0..12   the older model's features (ih iv ah av bhi bvi bh bv fx fy tx ty lid): GazeModel uses these
# 13..21  head rotation R (camera space, row-major): columns = the head's x, y and forward axes
# 22..24  o: where the eyes are (midpoint between them), cm, camera space (x right, y up, z from you toward the camera)
# 25..30  eye measures in the head's frame: iris offset of eye A (x, y), of eye B (x, y), lid opening A, B
N_LEGACY = 13
IDX_R = slice(13, 22)
IDX_O = slice(22, 25)
IDX_EYE = slice(25, 31)
N_FEATURES = 31

# Screen axes when the plane's rotation is zero, for a MIRRORED camera picture (what the tracker feeds
# MediaPipe): screen x = camera x (your right), screen y (down) = -camera y, and the screen faces you.
_BASE = np.diag([1.0, -1.0, -1.0])
VFOV_DEG = 63.0          # the camera MediaPipe assumes when it works out the head position


def focal_px(height: float) -> float:
    """Focal length (pixels) of the camera model MediaPipe's head pose is expressed in."""
    return (height / 2.0) / np.tan(np.radians(VFOV_DEG / 2.0))


def head_plane(R: np.ndarray) -> np.ndarray:
    """2x2: how the head's own x and y axes appear in the picture (x right, y down)."""
    return np.array([[R[0, 0], R[0, 1]], [-R[1, 0], -R[1, 1]]])


def unforeshorten(R: np.ndarray, d_img) -> np.ndarray:
    """A small vector seen in the picture (pixels) -> the same vector in the head's frontal plane
    (still pixels, as if the face were seen straight on and upright). Undoes head roll and the
    squeezing of a turned face. Falls back to the picture vector when the face is seen edge-on."""
    A = head_plane(np.asarray(R, float))
    if abs(np.linalg.det(A)) < 0.15:
        return np.asarray(d_img, float).copy()
    return np.linalg.solve(A, np.asarray(d_img, float))


def eye_position(mid_px, frame_wh, depth_cm: float) -> np.ndarray:
    """Camera-space position (cm) of a point seen at pixel mid_px, at that distance from the camera."""
    w, h = frame_wh
    f = focal_px(h)
    return np.array([(mid_px[0] - w / 2.0) / f * depth_cm, -(mid_px[1] - h / 2.0) / f * depth_cm, -depth_cm])


def pose_features(R, o, eye_a: dict, eye_b: dict) -> np.ndarray:
    """The 18 numbers appended to the older features. eye_a / eye_b: {'iris', 'mid', 'mid_v', 'top',
    'bot'} as picture points (pixels) of each eye: iris centre, midpoint of the corners, the vertical
    reference (corners + socket), upper and lower lid."""
    R = np.asarray(R, float)
    span = unforeshorten(R, np.asarray(eye_b["mid"], float) - np.asarray(eye_a["mid"], float))
    scale = float(np.linalg.norm(span)) or 1.0           # the distance between the eyes: the same at any angle
    out = []
    for e in (eye_a, eye_b):
        x = unforeshorten(R, np.asarray(e["iris"], float) - np.asarray(e["mid"], float))[0]
        y = unforeshorten(R, np.asarray(e["iris"], float) - np.asarray(e["mid_v"], float))[1]
        out += [x / scale, y / scale]
    for e in (eye_a, eye_b):
        out.append(float(np.linalg.norm(unforeshorten(R, np.asarray(e["bot"], float) - np.asarray(e["top"], float)))) / scale)
    return np.concatenate([R.ravel(), np.asarray(o, float), out])


# ── the model ────────────────────────────────────────────────────────────────────────────────────

def _split(F: np.ndarray):
    F = np.atleast_2d(np.asarray(F, float))
    R = F[:, IDX_R].reshape(-1, 3, 3)
    U, _, Vt = np.linalg.svd(R)                           # the filter on the features leaves R slightly non-rigid
    return U @ Vt, F[:, IDX_O]


def _design(F: np.ndarray) -> np.ndarray:
    """Eye features (and small head-angle corrections) the gaze direction is regressed from."""
    F = np.atleast_2d(np.asarray(F, float))
    ax, ay, bx, by, la, lb = (F[:, IDX_EYE][:, i] for i in range(6))
    bh, bv = F[:, 6], F[:, 7]
    mh, mv, dh, dv, lid = 0.5 * (ax + bx), 0.5 * (ay + by), ax - bx, ay - by, 0.5 * (la + lb)
    R, _ = _split(F)
    fz = np.where(np.abs(R[:, 2, 2]) < 0.2, 0.2, R[:, 2, 2])
    hx, hy = R[:, 0, 2] / fz, R[:, 1, 2] / fz             # tan of the head's yaw and pitch toward the camera
    return np.column_stack([
        mh, mv, bh, bv, lid, dh, dv,                      # 0..6   the eye itself
        mh * mh, mv * mv, mh * mv, bh * bh, bv * bv, bh * bv, mh ** 3, bh ** 3, bv ** 3, lid * lid,   # 7..16 its curve
        hx, hy, hx * hx, hy * hy,                         # 17..20 what the head angle does to the measures
        mh * hx, bh * hx, mv * hy, bv * hy, lid * hy,     # 21..25
    ])


_PENALTY = np.array([1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0,
                     3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0,
                     2.5, 2.5, 5.0, 5.0,
                     5.0, 5.0, 5.0, 5.0, 5.0])
_MIN_SD = np.array([0.004, 0.004, 0.03, 0.03, 0.004, 0.003, 0.003,
                    3e-4, 3e-4, 3e-4, 0.01, 0.01, 0.01, 3e-5, 0.004, 0.004, 0.002,
                    0.03, 0.03, 0.004, 0.004,
                    0.001, 0.008, 0.001, 0.008, 0.002])


class GeoGazeModel:
    """Same interface as GazeModel (fit / predict / predict_batch / bake / save / load / ready / screen /
    error_px / sigma), so the click learning, the snapping and the pointer work with either."""

    kind = "geo"
    LAM = 0.02               # ridge strength of the eye regression
    N_GEO = 7                # screen rotation (3), screen centre (3, cm), pixels per cm

    def __init__(self):
        self.g = None        # the screen plane in camera space
        self.mu = self.sd = self.W = None
        self.screen = None
        self.error_px = None
        self.sigma = None
        self.post = None     # (3, 2) correction of the output, from bake()

    # -- geometry -----------------------------------------------------------
    @staticmethod
    def _axes(g):
        Rs = Rotation.from_rotvec(g[:3]).as_matrix() @ _BASE
        return Rs[:, 0], Rs[:, 1], Rs[:, 2]

    def _directions(self, g, F, T):
        """Where each target is as seen from the eyes, in the head's frame: (tan x, tan y)."""
        sw, sh = self.screen
        ex, ey, _ = self._axes(g)
        R, o = _split(F)
        P = g[3:6] + ((T[:, 0:1] - sw / 2) / g[6]) * ex + ((T[:, 1:2] - sh / 2) / g[6]) * ey
        v = np.einsum("nji,nj->ni", R, P - o)             # R^T (P - o)
        z = np.where(v[:, 2] < 1.0, 1.0, v[:, 2])          # (a target behind the head: not a real sample)
        return v[:, :2] / z[:, None]

    def _hit(self, g, F, A):
        """Gaze directions in the head's frame -> screen pixels."""
        sw, sh = self.screen
        ex, ey, n = self._axes(g)
        R, o = _split(F)
        d = np.einsum("nij,nj->ni", R, np.column_stack([A, np.ones(len(A))]))
        num, den = (g[3:6] - o) @ n, d @ n
        den = np.where(np.abs(den) < 1e-3, np.where(den < 0, -1e-3, 1e-3), den)
        s = np.clip(num / den, 0.0, 1000.0)                # (looking away from the screen: far off it)
        p = o + s[:, None] * d - g[3:6]
        return np.column_stack([sw / 2 + g[6] * (p @ ex), sh / 2 + g[6] * (p @ ey)])

    def _standard(self, F, mu=None, sd=None):
        E = _design(F)
        if mu is None:
            mu, sd = E.mean(0), np.maximum(E.std(0), _MIN_SD)
        return np.column_stack([np.clip((E - mu) / sd, -6.0, 6.0), np.ones(len(E))]), mu, sd

    def _eye_fit(self, g, F, T, w):
        Z, mu, sd = self._standard(F)
        Y = self._directions(g, F, T)
        reg = np.diag(np.append(self.LAM * w.sum() * _PENALTY, 0.0))
        Zw = Z * w[:, None]
        return mu, sd, np.linalg.solve(Z.T @ Zw + reg, Zw.T @ Y)

    def _raw(self, F):
        Z, _, _ = self._standard(F, self.mu, self.sd)
        return self._hit(self.g, F, Z @ self.W)

    # -- fitting ------------------------------------------------------------
    def fit(self, feats, targets, screen, ppcm: float | None = None, weights=None) -> float:
        """feats (n, N_FEATURES), targets (n, 2) screen px. ppcm: the screen's real pixels per cm when it is
        known (Windows reports the panel's size): the scale of the whole geometry hangs on it."""
        F, T = np.atleast_2d(np.asarray(feats, float)), np.atleast_2d(np.asarray(targets, float))
        self.screen = (int(screen[0]), int(screen[1]))
        sw, sh = self.screen
        w = np.ones(len(F)) if weights is None else np.asarray(weights, float)
        known = ppcm is not None and ppcm > 5
        ppcm0 = float(ppcm) if known else sw / 34.0        # unknown: a 16-inch laptop panel
        diag = float(np.hypot(sw, sh))
        # Where the search starts and how far it may stray: the camera is usually on the screen's edge and
        # roughly facing the same way, but nothing forces it to (a webcam beside the screen, turned 40
        # degrees, is found too: the rotation is only weakly held).
        g0 = np.array([0.0, 0.0, 0.0, 0.0, -0.5 * sh / ppcm0, 0.0, ppcm0])
        prior = np.array([0.6, 0.6, 0.6, 1 / 40.0, 1 / 40.0, 1 / 12.0, (1 / (0.04 if known else 0.25)) / ppcm0])
        scale = np.array([0.1, 0.1, 0.1, 5.0, 5.0, 5.0, 0.02 * ppcm0])

        def residual(g, ww):
            mu, sd, W = self._eye_fit(g, F, T, ww)
            Z, _, _ = self._standard(F, mu, sd)
            e = (self._hit(g, F, Z @ W) - T) * np.sqrt(ww)[:, None] / (0.02 * diag)
            return np.concatenate([e.ravel(), prior * (g - g0) * np.sqrt(len(F) / 200.0)])

        def search(ww, starts):
            # a few steps from every start, then the most promising one to the end
            best = None
            for s in starts:
                r = least_squares(residual, s, args=(ww,), loss="soft_l1", x_scale=scale, max_nfev=10 if len(starts) > 1 else 60)
                if best is None or r.cost < best.cost:
                    best = r
            if len(starts) > 1:
                best = least_squares(residual, best.x, args=(ww,), loss="soft_l1", x_scale=scale, max_nfev=60)
            return best.x

        starts = [g0]
        for rv in ((0.45, 0, 0), (-0.45, 0, 0), (0, 0.5, 0), (0, -0.5, 0)):      # camera well above / below / beside
            s = g0.copy(); s[:3] = rv
            starts.append(s)
        g = search(w, starts)
        # second pass without the worst samples (a glance away, a blink that slipped through)
        self.g = g
        self.mu, self.sd, self.W = self._eye_fit(g, F, T, w)
        res = np.linalg.norm(self._raw(F) - T, axis=1)
        keep = res <= np.percentile(res, 90)
        w2 = w * keep
        self.g = search(w2, [g])
        self.mu, self.sd, self.W = self._eye_fit(self.g, F, T, w2)
        self.post = None
        e = (self._raw(F) - T)[keep]
        self.error_px = float(np.median(np.linalg.norm(e, axis=1)))
        self.sigma = 1.4826 * np.median(np.abs(e), axis=0)
        return self.error_px

    # -- use ----------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self.W is not None

    def predict_batch(self, f) -> np.ndarray:
        p = self._raw(np.atleast_2d(np.asarray(f, float)))
        if self.post is not None:
            sw, sh = self.screen
            X = np.column_stack([np.ones(len(p)), (p[:, 0] - sw / 2) / sw, (p[:, 1] - sh / 2) / sh])
            p = p + X @ self.post
        return p

    def predict(self, f) -> np.ndarray:
        return self.predict_batch(f)[0]

    def bake(self, coef):
        """Keep a ClickAdapter correction (pred + [1, (x-cx)/sw, (y-cy)/sh] @ coef) with the calibration."""
        if coef is None or not self.ready:
            return
        coef = np.asarray(coef, float)
        if self.post is None:
            self.post = coef.copy()
            return
        # one correction after another is again of the same form: compose them exactly
        sw, sh = self.screen
        D1 = np.vstack([self.post[1] / sw, self.post[2] / sh])            # d(first correction)/d(pred)
        e1 = self.post[0] - 0.5 * self.post[1] - 0.5 * self.post[2]
        D2 = np.vstack([coef[1] / sw, coef[2] / sh])
        e2 = coef[0] - 0.5 * coef[1] - 0.5 * coef[2]
        D = D1 + D2 + D1 @ D2                                             # p'' = p + p D + e
        e = e1 + e2 + e1 @ D2
        self.post = np.vstack([e + 0.5 * (D[0] * sw + D[1] * sh), D[0] * sw, D[1] * sh])

    def describe(self) -> str:
        """Where the fit thinks the screen is, in words (shown after a calibration: a sanity check)."""
        if not self.ready:
            return "not calibrated"
        ex, ey, n = self._axes(self.g)
        c = self.g[3:6]
        tilt = np.degrees(np.arcsin(np.clip(n[1], -1, 1)))
        turn = np.degrees(np.arctan2(n[0], -n[2]))
        return (f"screen centre {abs(c[0]):.0f} cm to the {'right' if c[0] > 0 else 'left'} of the camera and "
                f"{abs(c[1]):.0f} cm {'above' if c[1] > 0 else 'below'} it, turned {turn:+.0f} deg, tilted {tilt:+.0f} deg, "
                f"{self.g[6] * 2.54:.0f} px per inch")

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, kind="geo", g=self.g, mu=self.mu, sd=self.sd, W=self.W, screen=np.array(self.screen),
                 error_px=self.error_px, sigma=self.sigma, n_features=N_FEATURES,
                 post=self.post if self.post is not None else np.zeros((0, 2)))

    def load_from(self, d) -> bool:
        self.g, self.mu, self.sd, self.W = d["g"], d["mu"], d["sd"], d["W"]
        self.screen = tuple(int(v) for v in d["screen"])
        self.error_px = float(d["error_px"])
        self.sigma = d["sigma"]
        self.post = d["post"] if "post" in d.files and len(d["post"]) == 3 else None
        return True
