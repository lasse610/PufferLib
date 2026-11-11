"""Rigid-body pose from triangulated LEDs with unknown labels.

The LED layout is known in the body frame (FLU, m). Every injective assignment of
triangulated points to LEDs is scored with Kabsch; the best RMS wins. With an asymmetric
layout (all pairwise distances distinct) the right assignment is unique.
"""

from itertools import combinations, permutations

import numpy as np


def kabsch_batch(A, B):
    """Best R, t with B ~ R A + t for batches A, B: (K, n, 3). Returns R (K,3,3), t (K,3), rms (K,)."""
    ca, cb = A.mean(axis=1, keepdims=True), B.mean(axis=1, keepdims=True)
    H = np.einsum("kni,knj->kij", A - ca, B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("kji,klj->kil", Vt, U)))  # det(V U^T)
    D = np.zeros_like(H)
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = d
    R = np.einsum("kji,kjl,kml->kim", Vt, D, U)  # V D U^T
    t = cb[:, 0] - np.einsum("kij,kj->ki", R, ca[:, 0])
    resid = B - (np.einsum("kij,knj->kni", R, A) + t[:, None])
    rms = np.sqrt((resid ** 2).sum(axis=2).mean(axis=1))
    return R, t, rms


def estimate_pose(points, layout, max_rms=0.01, min_points=3, prior_R=None, prior_weight=0.02):
    """points: (m,3) world points, layout: (n,3) body LED positions.

    Without a prior, all n LEDs must be visible and the lowest-RMS labeling wins. With
    prior_R (the predicted attitude), 3 points suffice and the cost is
    rms + prior_weight * angle(R, prior_R) [m + m/rad * rad]: on a 65 mm whoop with
    mm-level triangulation noise, several labelings fit almost equally well and the
    temporal prior picks the one consistent with the previous pose.

    Returns (R body->world, t = body origin in world, rms, assignment) or None.
    assignment[i] = index into points for LED i, or -1 if not used.
    """
    points, layout = np.asarray(points, float), np.asarray(layout, float)
    m, n = len(points), len(layout)
    k = min(m, n)
    if k < (min_points if prior_R is not None else n):
        return None
    leds, pts = [], []
    for led_subset in combinations(range(n), k):
        for perm in permutations(range(m), k):
            leds.append(led_subset)
            pts.append(perm)
    leds, pts = np.array(leds), np.array(pts)
    R, t, rms = kabsch_batch(layout[leds], points[pts])
    cost = rms.copy()
    if prior_R is not None:
        c = (np.einsum("kij,ij->k", R, prior_R) - 1.0) / 2.0  # trace(R^T prior) = sum R*prior
        cost += prior_weight * np.arccos(np.clip(c, -1.0, 1.0))
    cost[rms > max_rms] = np.inf
    best = int(np.argmin(cost))
    if not np.isfinite(cost[best]):
        return None
    assignment = -np.ones(n, dtype=int)
    assignment[leds[best]] = pts[best]
    return R[best], t[best], float(rms[best]), assignment


def layout_separation(layout):
    """Smallest difference between two LED pair distances (m). Labeling is only robust if
    this is several times the triangulation noise; aim for >= 8 mm."""
    layout = np.asarray(layout, float)
    d = np.sort([np.linalg.norm(layout[a] - layout[b])
                 for a, b in combinations(range(len(layout)), 2)])
    return float(np.min(np.diff(d)))
