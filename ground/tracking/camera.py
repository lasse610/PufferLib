"""Calibrated camera model and the calibration file format.

A camera maps a world point X (m) to camera coordinates x_c = R X + t (OpenCV convention:
camera x right, y down, z forward), then through the pinhole + distortion model (K, dist)
to pixels. Tracking works in undistorted normalized coordinates (x_c / z), so the
geometry code only needs R, t and the focal length to convert errors to pixels.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Camera:
    name: str
    K: np.ndarray            # 3x3
    dist: np.ndarray         # OpenCV distortion coefficients (k1 k2 p1 p2 k3)
    size: tuple              # (width, height)
    R: np.ndarray = None     # 3x3 world -> camera
    t: np.ndarray = None     # 3

    @property
    def f(self):
        return float(0.5 * (self.K[0, 0] + self.K[1, 1]))

    @property
    def P(self):
        """3x4 normalized projection matrix [R | t]."""
        return np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def center(self):
        return -self.R.T @ self.t

    def undistort(self, px):
        """Pixel detections (N,2) -> undistorted normalized coordinates (N,2)."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        if px.shape[0] == 0:
            return np.zeros((0, 2))
        return cv2.undistortPoints(px, self.K, self.dist).reshape(-1, 2)

    def project(self, X):
        """World points (N,3) -> pixels (N,2) and depth (N,), with distortion."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        depth = (X @ self.R.T + self.t)[:, 2]
        rvec, _ = cv2.Rodrigues(self.R)
        px, _ = cv2.projectPoints(X, rvec, self.t.astype(np.float64), self.K, self.dist)
        return px.reshape(-1, 2), depth

    def to_dict(self):
        d = {"name": self.name, "K": self.K.tolist(), "dist": np.ravel(self.dist).tolist(),
             "size": list(self.size)}
        if self.R is not None:
            d["R"] = self.R.tolist()
            d["t"] = self.t.tolist()
        return d

    @classmethod
    def from_dict(cls, d):
        R = np.array(d["R"]) if "R" in d else None
        t = np.array(d["t"]) if "t" in d else None
        return cls(d["name"], np.array(d["K"]), np.array(d["dist"]), tuple(d["size"]), R, t)


def save_cameras(path, cameras, meta=None):
    with open(path, "w") as f:
        json.dump({"cameras": [c.to_dict() for c in cameras], "meta": meta or {}}, f, indent=2)


def load_cameras(path):
    with open(path) as f:
        d = json.load(f)
    return [Camera.from_dict(c) for c in d["cameras"]]
