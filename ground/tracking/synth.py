"""Synthetic multi-camera scene for hardware-free tests.

Room: x in [0, 3], y in [0, 3.5], z in [0, 2.5] m, z up, origin at a floor corner.
Cameras: PS3 Eye-like (320x240, ~75 deg horizontal FOV, mild barrel distortion), mounted
high near the walls and aimed at the middle of the room with random jitter.
"""

import numpy as np

from quat import quat_exp, quat_to_matrix
from tracking.camera import Camera

ROOM = np.array([3.0, 3.5, 2.5])

# Default LED layout used in tests (body FLU, m) for a 65 mm whoop. Chosen so the six
# pair distances (31, 42, 54, 64, 74, 87 mm) differ by >= 9 mm; see pose.layout_separation.
DEFAULT_LAYOUT = np.array([
    [0.003, 0.032, 0.007],    # left duct, front half
    [-0.032, -0.034, 0.005],  # rear right duct
    [0.029, -0.016, 0.005],   # front right duct
    [0.031, 0.025, 0.017],    # front left, raised 17 mm (camera mount)
])


def look_at(center, target, up=(0.0, 0.0, 1.0)):
    """World->camera rotation for a camera at center looking at target (OpenCV axes)."""
    z = np.asarray(target, float) - np.asarray(center, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def ps3eye_intrinsics(rng=None, size=(320, 240), hfov_deg=75.0):
    f = 0.5 * size[0] / np.tan(np.radians(hfov_deg) / 2)
    jitter = rng.normal(0, 0.02 * f) if rng is not None else 0.0
    K = np.array([[f + jitter, 0, size[0] / 2 + 1.5], [0, f + jitter, size[1] / 2 - 2.0], [0, 0, 1]])
    dist = np.array([-0.12, 0.03, 0.0, 0.0, 0.0])
    return K, dist


def room_cameras(n=3, seed=0, size=(320, 240)):
    rng = np.random.default_rng(seed)
    centers = [
        [0.15, 0.15, 2.3], [2.85, 0.20, 2.2], [1.5, 3.35, 2.35], [2.85, 3.3, 2.25],
    ]
    cams = []
    for i in range(n):
        c = np.array(centers[i]) + rng.normal(0, 0.05, 3)
        target = np.array([1.5, 1.75, 0.9]) + rng.normal(0, 0.15, 3)
        K, dist = ps3eye_intrinsics(rng, size)
        R = look_at(c, target)
        cams.append(Camera(f"cam{i}", K, dist, tuple(size), R, -R @ c))
    return cams


def observe(cams, X, noise_px=0.2, dropout=0.0, merge_px=0.0, rng=None):
    """Project world points X (N,3) into every camera.

    Returns per-camera (M,2) pixel arrays (shuffled, unlabeled) and the true labels
    (index into X, or -1 for merged blobs). Points behind the camera or outside the
    image are dropped, as is each detection with probability `dropout`. Blobs closer
    than merge_px are merged into one centroid, like real LEDs that blur together.
    """
    rng = rng or np.random.default_rng()
    out, labels = [], []
    for cam in cams:
        px, depth = cam.project(X)
        w, h = cam.size
        keep = (depth > 0.05) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        keep &= rng.random(len(X)) >= dropout
        idx = np.nonzero(keep)[0]
        pts = px[idx] + rng.normal(0, noise_px, (len(idx), 2))
        lab = list(idx)
        if merge_px > 0 and len(pts) > 1:
            pts, lab = _merge(pts, lab, merge_px)
        order = rng.permutation(len(pts))
        out.append(np.asarray(pts).reshape(-1, 2)[order])
        labels.append(np.asarray(lab, int)[order])
    return out, labels


def _merge(pts, lab, merge_px):
    pts, lab = [p for p in pts], list(lab)
    merged = True
    while merged:
        merged = False
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if np.linalg.norm(pts[i] - pts[j]) < merge_px:
                    pts[i] = 0.5 * (pts[i] + pts[j])
                    lab[i] = -1
                    del pts[j], lab[j]
                    merged = True
                    break
            if merged:
                break
    return np.array(pts), lab


def wand_path(n, rng, margin=0.4):
    """Random smooth path through the room volume (single-LED wand wave)."""
    lo = np.array([margin, margin, 0.2])
    hi = ROOM - np.array([margin, margin, 0.6])
    knots = rng.uniform(lo, hi, (max(4, n // 40), 3))
    s = np.linspace(0, len(knots) - 1, n)
    return np.stack([np.interp(s, np.arange(len(knots)), knots[:, k]) for k in range(3)], axis=1)


def drone_trajectory(t):
    """Smooth flight around the room center. Returns pos, vel (world), quat, omega (body)."""
    c = np.array([1.5, 1.75, 1.0])
    pos = c + np.array([0.6 * np.sin(0.7 * t), 0.5 * np.sin(1.1 * t + 0.3), 0.25 * np.sin(0.5 * t)])
    vel = np.array([0.42 * np.cos(0.7 * t), 0.55 * np.cos(1.1 * t + 0.3), 0.125 * np.cos(0.5 * t)])
    # Attitude: a wobble plus a steady yaw spin as a rotation vector; the body rate comes
    # from a central difference, which is exact enough for filter tests.
    def rotvec(tt):
        return np.array([0.4 * np.sin(1.3 * tt), 0.3 * np.sin(0.9 * tt + 1.0), 0.8 * tt])

    def q_of(tt):
        return quat_exp(rotvec(tt))

    q = q_of(t)
    eps = 1e-4
    R0, R1 = quat_to_matrix(q_of(t - eps)), quat_to_matrix(q_of(t + eps))
    dR = R0.T @ R1  # body-frame increment
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (4 * eps)
    return pos, vel, q, w


def led_world(layout, pos, quat):
    return np.asarray(layout) @ quat_to_matrix(quat).T + pos
