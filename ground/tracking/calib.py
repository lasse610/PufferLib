"""Camera calibration.

Intrinsics: OpenCV checkerboard calibration per camera.

Extrinsics from a single waved LED ("wand dance"):
  1. samples: for each time step, the LED's undistorted normalized position in every
     camera that saw it (cameras are not synced, so samples are grouped by timestamp
     and the LED must move slowly, see group_by_time).
  2. init: essential matrix of the camera pair with the most shared samples (unit
     baseline), triangulate, then add the other cameras by PnP on those points.
  3. bundle adjustment of all camera poses and points (scipy least_squares, robust
     loss, sparse Jacobian), with the first camera of the initial pair held fixed.
  4. metric scale from a stick with two LEDs a known distance apart.
  5. world frame from three LED placements on the floor: origin, a point on +x, and a
     point on the +y side. z is up, matching the sim.
"""

from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from tracking.triangulate import match_and_triangulate, triangulate_views


# ---------------------------------------------------------------- intrinsics

def find_checkerboard(gray, pattern=(9, 6)):
    ok, corners = cv2.findChessboardCorners(gray, pattern, None)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)


def calibrate_intrinsics(corner_sets, image_size, pattern=(9, 6), square=0.025):
    """corner_sets: list of detected corner arrays. Returns K, dist, rms reprojection px."""
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    rms, K, dist, _, _ = cv2.calibrateCamera(
        [obj] * len(corner_sets), corner_sets, image_size, None, None)
    return K, dist.ravel(), rms


# ---------------------------------------------------------------- sample grouping

def group_by_time(streams, tol):
    """streams[c] = list of (timestamp, points) per camera, sorted by time.

    Uses camera 0's frames as the clock; for each, takes the other cameras' frames
    closest in time if within tol seconds. Returns a list of per-camera point lists.
    """
    ts = [np.array([f[0] for f in s]) for s in streams]
    groups = []
    for t0, pts0 in streams[0]:
        group = [pts0]
        for c in range(1, len(streams)):
            if len(ts[c]) == 0:
                group.append(np.zeros((0, 2)))
                continue
            k = int(np.argmin(np.abs(ts[c] - t0)))
            group.append(streams[c][k][1] if abs(ts[c][k] - t0) <= tol else np.zeros((0, 2)))
        groups.append(group)
    return groups


# ---------------------------------------------------------------- extrinsics

def _rotate(points, rvecs):
    """Rotate points (N,3) by rotation vectors (N,3), vectorized Rodrigues."""
    theta = np.linalg.norm(rvecs, axis=1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.nan_to_num(rvecs / theta)
    dot = (points * v).sum(axis=1)[:, None]
    c, s = np.cos(theta), np.sin(theta)
    return c * points + s * np.cross(v, points) + dot * (1 - c) * v


def _single_led_views(samples):
    """samples[s][c] = (k,2) normalized points; keep cameras with exactly one blob."""
    views = []
    for group in samples:
        v = [(c, np.asarray(p).reshape(-1, 2)[0]) for c, p in enumerate(group)
             if p is not None and len(np.asarray(p).reshape(-1, 2)) == 1]
        if len(v) >= 2:
            views.append(v)
    return views


def _init_poses(cams, views, ref_px=2.0):
    n = len(cams)
    counts = {}
    for v in views:
        cs = [c for c, _ in v]
        for a, b in combinations(cs, 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    if not counts:
        raise RuntimeError("no camera pair saw the LED at the same time")
    a, b = max(counts, key=counts.get)
    pa = np.array([dict(v)[a] for v in views if a in dict(v) and b in dict(v)])
    pb = np.array([dict(v)[b] for v in views if a in dict(v) and b in dict(v)])
    thr = ref_px / cams[a].f
    E, mask = cv2.findEssentialMat(pa, pb, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=thr)
    _, R, t, _ = cv2.recoverPose(E[:3], pa, pb, np.eye(3), mask=mask)
    registered = {a: (np.eye(3), np.zeros(3)), b: (R, t.ravel())}
    for c in (a, b):
        cams[c].R, cams[c].t = registered[c]

    while len(registered) < n:
        pts3, pts2 = {}, {}
        for i, v in enumerate(views):
            reg = [(c, x) for c, x in v if c in registered]
            if len(reg) >= 2:
                X, err = triangulate_views(cams, reg)
                if err.max() < 5 * ref_px:
                    for c, x in v:
                        if c not in registered:
                            pts3.setdefault(c, []).append(X)
                            pts2.setdefault(c, []).append(x)
        if not pts3:
            raise RuntimeError(f"cameras {set(range(n)) - set(registered)} share no samples")
        c = max(pts3, key=lambda k: len(pts3[k]))
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            np.array(pts3[c]), np.array(pts2[c]), np.eye(3), None,
            reprojectionError=ref_px / cams[c].f, iterationsCount=500)
        if not ok:
            raise RuntimeError(f"PnP failed for camera {c}")
        cams[c].R, cams[c].t = cv2.Rodrigues(rvec)[0], tvec.ravel()
        registered[c] = (cams[c].R, cams[c].t)
    return a


def _bundle_adjust(cams, views, fixed, max_err_px, outlier_px=3.0):
    n = len(cams)
    pts3 = []
    obs_cam, obs_pt, obs_x = [], [], []
    for v in views:
        X, err = triangulate_views(cams, v)
        if err.max() > max_err_px:
            continue
        k = len(pts3)
        pts3.append(X)
        for c, x in v:
            obs_cam.append(c)
            obs_pt.append(k)
            obs_x.append(x)
    obs_cam, obs_pt, obs_x = np.array(obs_cam), np.array(obs_pt), np.array(obs_x)
    free = [c for c in range(n) if c != fixed]
    slot = {c: i for i, c in enumerate(free)}
    fs = np.array([cams[c].f for c in range(n)])

    def unpack(x):
        rv = np.zeros((n, 3))
        tv = np.zeros((n, 3))
        rv[fixed] = cv2.Rodrigues(cams[fixed].R)[0].ravel()
        tv[fixed] = cams[fixed].t
        p = x[:6 * len(free)].reshape(-1, 6)
        for c, i in slot.items():
            rv[c], tv[c] = p[i, :3], p[i, 3:]
        return rv, tv, x[6 * len(free):].reshape(-1, 3)

    def residuals(x):
        rv, tv, P = unpack(x)
        pc = _rotate(P[obs_pt], rv[obs_cam]) + tv[obs_cam]
        return ((pc[:, :2] / pc[:, 2:3] - obs_x) * fs[obs_cam, None]).ravel()

    m = len(obs_cam)
    J = lil_matrix((2 * m, 6 * len(free) + 3 * len(pts3)), dtype=int)
    rows = np.arange(m)
    for c, i in slot.items():
        sel = rows[obs_cam == c]
        for k in range(6):
            J[2 * sel, 6 * i + k] = 1
            J[2 * sel + 1, 6 * i + k] = 1
    for k in range(3):
        J[2 * rows, 6 * len(free) + 3 * obs_pt + k] = 1
        J[2 * rows + 1, 6 * len(free) + 3 * obs_pt + k] = 1

    x0 = np.concatenate([np.concatenate([cv2.Rodrigues(cams[c].R)[0].ravel(), cams[c].t])
                         for c in free] + [np.array(pts3).ravel()])
    res = least_squares(residuals, x0, jac_sparsity=J, x_scale="jac", loss="soft_l1",
                        f_scale=1.0, method="trf", max_nfev=200)
    rv, tv, _ = unpack(res.x)
    for c in range(n):
        cams[c].R, cams[c].t = cv2.Rodrigues(rv[c])[0], tv[c]
    r = res.fun.reshape(-1, 2)
    err = np.linalg.norm(r, axis=1)
    return float(np.sqrt((err[err < outlier_px] ** 2).mean())), float((err >= outlier_px).mean())


def calibrate_extrinsics(cams, samples):
    """Estimate R, t of every camera (in place) from single-LED samples.

    samples[s][c]: (k,2) undistorted normalized points of camera c at sample s.
    Returns a dict with the reprojection RMS (px) and outlier fraction.
    The result has arbitrary scale and frame; apply set_scale and align_world next.
    """
    views = _single_led_views(samples)
    fixed = _init_poses(cams, views)
    _bundle_adjust(cams, views, fixed, max_err_px=15.0)
    # Second pass: re-triangulate with the refined poses and drop samples with any
    # view above 3 px (reflections, wrong grouping of unsynced frames).
    rms, outliers = _bundle_adjust(cams, views, fixed, max_err_px=3.0)
    return {"rms_px": rms, "outlier_frac": outliers, "num_samples": len(views)}


def measure_distances(cams, samples, reproj_px=3.0):
    """Triangulate frames that show exactly two LEDs; return their 3D distances."""
    d = []
    for group in samples:
        pts = match_and_triangulate(cams, [np.asarray(p).reshape(-1, 2) for p in group],
                                    epi_thresh_px=reproj_px, reproj_thresh_px=reproj_px)
        if len(pts) == 2:
            d.append(np.linalg.norm(pts[0][0] - pts[1][0]))
    return np.array(d)


def set_scale(cams, samples, length_m):
    """Rescale so the median two-LED stick length equals length_m. Returns stats."""
    d = measure_distances(cams, samples)
    if len(d) < 10:
        raise RuntimeError(f"only {len(d)} usable stick frames")
    s = length_m / np.median(d)
    for c in cams:
        c.t = c.t * s
    return {"scale": float(s), "num_frames": len(d),
            "length_std_mm": float(1000 * np.std(d * s))}


def align_world(cams, origin, x_point, y_side_point, origin_world=(0.0, 0.0, 0.0)):
    """Make the world frame from three LED positions measured on the floor.

    origin, x_point, y_side_point are triangulated LED positions in the current frame:
    +x points from origin to x_point, z is the normal of the plane through the three
    points (up, with y_side_point on the +y side). origin_world gives the coordinates
    of the origin LED in the new frame, e.g. (0.5, 0.5, 0.01) for an LED 1 cm above the
    floor, 0.5 m from both walls of the room corner.
    """
    o, px, py = (np.asarray(p, float) for p in (origin, x_point, y_side_point))
    x = (px - o) / np.linalg.norm(px - o)
    z = np.cross(x, py - o)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    A = np.vstack([x, y, z])  # old -> new rotation: X_new = A (X_old - o) + origin_world
    h = np.asarray(origin_world, float)
    for c in cams:
        R_new = c.R @ A.T
        c.t = c.t + c.R @ o - R_new @ h
        c.R = R_new
    return A
