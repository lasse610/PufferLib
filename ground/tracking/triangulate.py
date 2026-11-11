"""Multi-camera triangulation with epipolar correspondence search.

All 2D inputs are undistorted normalized coordinates; errors are converted to pixels
with each camera's focal length so thresholds are in pixels.
"""

from itertools import combinations

import numpy as np


def triangulate_dlt(Ps, xs):
    """Linear triangulation. Ps: list of 3x4 [R|t], xs: list of normalized (x, y)."""
    A = []
    for P, (x, y) in zip(Ps, xs):
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.array(A))
    X = vt[-1]
    return X[:3] / X[3]


def reprojection_errors_px(X, Ps, xs, fs):
    errs = []
    for P, x, f in zip(Ps, xs, fs):
        c = P[:, :3] @ X + P[:, 3]
        errs.append(f * np.linalg.norm(c[:2] / c[2] - x))
    return np.array(errs)


def refine_point(X, Ps, xs, fs, iters=3):
    """Gauss-Newton on pixel reprojection error, starting from the DLT solution."""
    for _ in range(iters):
        J, r = [], []
        for P, x, f in zip(Ps, xs, fs):
            R, t = P[:, :3], P[:, 3]
            c = R @ X + t
            u = c[:2] / c[2]
            # d(u)/dX = (1/z) [I2 | -u] R
            Ju = (np.hstack([np.eye(2), -u.reshape(2, 1)]) @ R) / c[2]
            J.append(f * Ju)
            r.append(f * (u - x))
        J, r = np.vstack(J), np.concatenate(r)
        dX = np.linalg.lstsq(J, -r, rcond=None)[0]
        X = X + dX
        if np.linalg.norm(dX) < 1e-7:
            break
    return X


def triangulate_views(cams, views):
    """views: list of (camera index, normalized point). Returns refined X and errors (px)."""
    Ps = [cams[c].P for c, _ in views]
    xs = [x for _, x in views]
    fs = [cams[c].f for c, _ in views]
    X = refine_point(triangulate_dlt(Ps, xs), Ps, xs, fs)
    return X, reprojection_errors_px(X, Ps, xs, fs)


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fundamental_normalized(cam_a, cam_b):
    """Essential matrix E with x_b^T E x_a = 0 for normalized homogeneous points."""
    R = cam_b.R @ cam_a.R.T
    t = cam_b.t - R @ cam_a.t
    return _skew(t) @ R


def epipolar_distance_px(E, xa, xb, fa, fb):
    """Symmetric point-to-epipolar-line distance in pixels for all pairs: (Na, Nb)."""
    ha = np.hstack([xa, np.ones((len(xa), 1))])
    hb = np.hstack([xb, np.ones((len(xb), 1))])
    lb = ha @ E.T          # lines in image b, one per point in a
    la = hb @ E            # lines in image a, one per point in b
    num = np.abs(hb @ lb.T).T  # (Na, Nb): x_b^T E x_a
    db = num / np.linalg.norm(lb[:, :2], axis=1)[:, None] * fb
    da = num / np.linalg.norm(la[:, :2], axis=1)[None, :] * fa
    return 0.5 * (da + db)


def match_and_triangulate(cams, points, epi_thresh_px=3.0, reproj_thresh_px=3.0, min_views=2):
    """Find 3D points from unlabeled blobs in several cameras.

    points[c] is an (N_c, 2) array of normalized blob coordinates for camera c.
    Every camera pair proposes candidates from blob pairs that satisfy the epipolar
    constraint; each candidate collects supporting blobs from the other cameras by
    reprojection; candidates are then accepted greedily (most views, lowest error),
    each blob used at most once, and refined. Returns a list of (X, views, mean error px).
    """
    Ps = [c.P for c in cams]
    fs = [c.f for c in cams]

    def solve(views, refine=False):
        P = [Ps[c] for c, _ in views]
        x = [points[c][k] for c, k in views]
        f = [fs[c] for c, _ in views]
        X = triangulate_dlt(P, x)
        if refine:
            X = refine_point(X, P, x, f)
        return X, reprojection_errors_px(X, P, x, f)

    candidates, seen = [], set()
    for a, b in combinations(range(len(cams)), 2):
        if len(points[a]) == 0 or len(points[b]) == 0:
            continue
        E = fundamental_normalized(cams[a], cams[b])
        d = epipolar_distance_px(E, points[a], points[b], fs[a], fs[b])
        for i, j in zip(*np.nonzero(d < epi_thresh_px)):
            views = [(a, i), (b, j)]
            X, _ = solve(views)
            if (Ps[a][:, :3] @ X + Ps[a][:, 3])[2] <= 0 or (Ps[b][:, :3] @ X + Ps[b][:, 3])[2] <= 0:
                continue
            for c in range(len(cams)):
                if c in (a, b) or len(points[c]) == 0:
                    continue
                pc = Ps[c][:, :3] @ X + Ps[c][:, 3]
                if pc[2] <= 0:
                    continue
                e = fs[c] * np.linalg.norm(points[c] - pc[:2] / pc[2], axis=1)
                k = int(np.argmin(e))
                if e[k] < reproj_thresh_px:
                    views.append((c, k))
            key = tuple(sorted(views))
            if key in seen:  # the same point found from another camera pair
                continue
            seen.add(key)
            X, errs = solve(key)
            if errs.max() < reproj_thresh_px:
                candidates.append((key, float(errs.mean())))

    candidates.sort(key=lambda c: (-len(c[0]), c[1]))
    used, out = set(), []
    for views, _ in candidates:
        if len(views) < min_views or any(v in used for v in views):
            continue
        used.update(views)
        X, errs = solve(views, refine=True)
        out.append((X, list(views), float(errs.mean())))
    return out
