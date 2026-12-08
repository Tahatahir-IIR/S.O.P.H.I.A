"""
A simulated person, camera and screen for testing the gaze models without a webcam.

    py -3.10 -m tools.gaze_sim            # compares the two models for several camera placements

It produces what the tracker measures (the feature vectors of tools/gaze_geo.py) for a head at a given
place and angle looking at a given screen point, with measurement noise and with the flaws seen in real
sessions built in: the iris offset follows the SINE of the eye's angle, a turned face squeezes the picture
measures, the vertical iris signal is weak (the lids follow the eye), and MediaPipe's "look up/down" score
drifts with the head's pitch.

It checks the mathematics (does the fit recover a camera beside the screen? does the pointer hold when
the head turns?), not how good MediaPipe is on a real face: only a real calibration measures that.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from tools.gaze_geo import N_FEATURES, _BASE


class Scene:
    def __init__(self, rotvec=(0, 0, 0), centre=(0.0, -11.5, 0.0), screen=(2560, 1600), ppcm=74.0, seed=0,
                 noise=1.0, kappa=(0.03, -0.02)):
        self.g = np.array([*rotvec, *centre, ppcm], float)
        self.screen = screen
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.kappa = kappa               # the line of sight is not the eye's axis: a few degrees, per person
        # The person sits in front of the SCREEN and faces it, wherever the camera is: 55 cm from the
        # screen, eyes level with its upper third. (A camera beside the screen sees them from the side.)
        Rs = Rotation.from_rotvec(self.g[:3]).as_matrix()
        self.base = Rs                                           # head axes when facing the screen squarely
        self.home = self.g[3:6] + Rs @ np.array([0.0, 5.0, -55.0])

    def target_cam(self, T):
        Rs = Rotation.from_rotvec(self.g[:3]).as_matrix() @ _BASE
        sw, sh = self.screen
        T = np.atleast_2d(np.asarray(T, float))
        return self.g[3:6] + ((T[:, 0:1] - sw / 2) / self.g[6]) * Rs[:, 0] + ((T[:, 1:2] - sh / 2) / self.g[6]) * Rs[:, 1]

    def observe(self, T, yaw=0.0, pitch=0.0, roll=0.0, pos=(0.0, 0.0, -55.0)):
        """One frame: the feature vector for a head turned yaw / pitch / roll (radians) away from facing
        the screen and moved `pos` minus (0, 0, -55) cm from its usual place, eyes on screen point T (px)."""
        n = self.noise
        r = self.rng
        R = self.base @ (Rotation.from_euler("yxz", [yaw, pitch, roll])).as_matrix()
        o = self.home + self.base @ (np.asarray(pos, float) - np.array([0.0, 0.0, -55.0]))
        v = R.T @ (self.target_cam(T)[0] - o)
        thx, thy = np.arctan2(v[0], v[2]) + self.kappa[0], np.arctan2(v[1], v[2]) + self.kappa[1]
        # the head as the camera sees it (it sits off the camera's axis, so the viewing ray matters)
        fwd = R[:, 2]
        hx, hy = fwd[0] / fwd[2], fwd[1] / fwd[2]
        # eye measures in the head's frame, in units of the distance between the eyes
        mh = 0.19 * np.sin(thx) + hx * 0.19 * (np.cos(thx) - 0.92)        # (the squeeze of a turned face)
        mv = 0.07 * np.sin(thy) + 0.02 * thy * thy + hy * 0.05 * (np.cos(thy) - 0.95)
        ax, bx = mh + 0.004 + r.normal(0, 0.0022 * n), mh - 0.004 + r.normal(0, 0.0022 * n)
        ay, by = mv + r.normal(0, 0.0022 * n), mv + r.normal(0, 0.0022 * n)
        bh = 0.9 * np.tanh(1.8 * thx) + 0.05 * hx + r.normal(0, 0.02 * n)
        bv = 0.8 * np.tanh(2.0 * thy) + 0.15 * hy + r.normal(0, 0.03 * n)   # drifts with the head's pitch
        lid = 0.045 - 0.03 * thy + 0.006 * hy + r.normal(0, 0.0015 * n)
        # what MediaPipe reports of the head: a little off
        Rm = (Rotation.from_rotvec(r.normal(0, np.radians(0.35) * n, 3)) * Rotation.from_matrix(R)).as_matrix()
        om = o + r.normal(0, 1.0, 3) * np.array([0.12, 0.12, 0.5]) * n
        f = np.zeros(N_FEATURES)
        # the older model's features: measured in the picture, so a turned head squeezes them
        cy_ = max(1.0 / np.sqrt(1.0 + hx * hx), 0.4)             # cos of the head's yaw as the camera sees it
        ih, iv = 2.1 * mh / cy_ * np.cos(roll), 2.1 * mv
        f[:13] = [ih + r.normal(0, 0.004 * n), iv + r.normal(0, 0.004 * n), 2.1 * ax, 2.1 * ay, 2.1 * bx, 2.1 * by,
                  bh, bv, Rm[0, 2], Rm[1, 2], om[0], om[1], 6.0 * lid]
        f[13:22] = Rm.ravel()
        f[22:25] = om
        f[25:31] = [ax, ay, bx, by, lid, lid]
        return f

    # -- a calibration session and a test, as the tracker would record them --------------------------
    def dots(self, grid=3, frames=18):
        sw, sh = self.screen
        xs = np.linspace(0.06, 0.94, grid)
        pts = [(x * sw, y * sh) for y in xs for x in xs] + [(0.3 * sw, 0.3 * sh), (0.7 * sw, 0.3 * sh), (0.7 * sw, 0.7 * sh), (0.3 * sw, 0.7 * sh)]
        F, T = [], []
        for p in pts:
            for _ in range(frames):
                j = self.rng.normal(0, 1, 5) * np.array([0.01, 0.01, 0.005, 0.2, 0.2])
                F.append(self.observe(p, j[0], j[1], j[2], (j[3], j[4], -55.0)))
                T.append(p)
        return np.array(F), np.array(T, float)

    def head_phase(self, targets=None, frames=40, yaw=0.5, pitch=0.35, centre_only=False):
        """Eyes on a dot while the head turns, nods, tilts, slides and leans."""
        sw, sh = self.screen
        if targets is None:
            targets = [(0.5, 0.5)] if centre_only else [(0.5, 0.5), (0.2, 0.5), (0.8, 0.5), (0.5, 0.2), (0.5, 0.8)]
        F, T = [], []
        for tx, ty in targets:
            p = (tx * sw, ty * sh)
            for k in range(frames):
                u = k / frames * 2 * np.pi
                y, pi_ = yaw * np.sin(u), pitch * np.sin(2 * u + 0.6)
                pos = (5.0 * np.sin(u + 1.0), 3.0 * np.sin(2 * u), -55.0 + 7.0 * np.sin(3 * u))
                F.append(self.observe(p, y, pi_, 0.12 * np.sin(u + 2.0), pos))
                T.append(p)
        return np.array(F), np.array(T, float)

    def test(self, n=300, yaw=0.4, pitch=0.25, roll=0.15, shift=7.0):
        """Random screen points seen from random head poses (uniform within the given ranges)."""
        sw, sh = self.screen
        r = self.rng
        F, T = [], []
        for _ in range(n):
            p = (r.uniform(0.05, 0.95) * sw, r.uniform(0.05, 0.95) * sh)
            pos = (r.uniform(-shift, shift), r.uniform(-shift / 2, shift / 2), -55.0 + r.uniform(-shift, shift))
            F.append(self.observe(p, r.uniform(-yaw, yaw), r.uniform(-pitch, pitch), r.uniform(-roll, roll), pos))
            T.append(p)
        return np.array(F), np.array(T, float)


PLACEMENTS = {
    "camera on top of the screen": dict(rotvec=(0, 0, 0), centre=(0.0, -11.5, 0.0)),
    "camera below the screen, tilted up": dict(rotvec=(-0.30, 0, 0), centre=(0.0, 12.5, 1.0)),
    "camera 35 cm to the left, turned 35 deg": dict(rotvec=(0, 0.61, 0), centre=(30.0, -4.0, -16.0)),
    "camera on top, rolled 12 deg": dict(rotvec=(0, 0, 0.21), centre=(1.0, -11.0, 0.0)),
}


def compare(placement: dict, seed=0, verbose=True, **test_kw):
    """Fit both models on one simulated calibration; return their median errors (px) on a head-moving test."""
    from tools.eye_tracker import GazeModel
    from tools.gaze_geo import GeoGazeModel
    sc = Scene(seed=seed, **placement)
    Fd, Td = sc.dots()
    Fh, Th = sc.head_phase()
    F, T = np.vstack([Fd, Fh]), np.vstack([Td, Th])
    Ft, Tt = sc.test(**test_kw)
    ridge = GazeModel(); ridge.fit(F, T, sc.screen)
    geo = GeoGazeModel(); geo.fit(F, T, sc.screen, ppcm=sc.g[6])
    er = np.linalg.norm(ridge.predict_batch(Ft) - Tt, axis=1)
    eg = np.linalg.norm(geo.predict_batch(Ft) - Tt, axis=1)
    return float(np.median(er)), float(np.median(eg)), geo, sc


def main():
    print("Simulated calibration (13 dots with a still head, then 5 dots while the head moves), tested on 300 random")
    print("screen points seen from random head poses (yaw up to 23 deg, pitch 14, roll 9, moved up to 7 cm).")
    print(f"{'':44s}{'older model':>14s}{'geometric':>12s}")
    for name, pl in PLACEMENTS.items():
        er, eg, geo, sc = compare(pl)
        cm = lambda px: px / sc.g[6]
        print(f"{name:44s}{er:8.0f} px ({cm(er):3.1f} cm){eg:6.0f} px ({cm(eg):3.1f} cm)   -> {geo.describe()}")
    print("\nHead held still (the older model's best case):")
    for name, pl in list(PLACEMENTS.items())[:1]:
        er, eg, _, sc = compare(pl, yaw=0.02, pitch=0.02, roll=0.01, shift=0.5)
        print(f"{name:44s}{er:8.0f} px{eg:14.0f} px")


if __name__ == "__main__":
    main()
