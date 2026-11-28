"""Fast (~3 ms CPU, zero PyTorch dependency!) 6-channel ONNX Gate-Corner CNN via cv2.dnn.

Includes strict convex-quad geometry validation + automatic 3-corner fallback (kills bow-tie
and concave false quads before they ever reach the 16-state ES-EKF!).
"""

import cv2
import numpy as np

W, H = 640, 480
HM_H, HM_W = 60, 80


def _extract_peaks(hm_1ch, thresh=0.25, max_k=5):
    """3x3 NMS (1.5-cell spacing so oblique/distant gates stay resolved) + soft-argmax."""
    pad = np.pad(hm_1ch, 1, mode="constant", constant_values=-1.0)
    m = hm_1ch
    is_max = (
        (m >= thresh) &
        (m >= pad[:-2, :-2]) & (m >= pad[:-2, 1:-1]) & (m >= pad[:-2, 2:]) &
        (m >= pad[1:-1, :-2]) & (m >= pad[1:-1, 2:]) &
        (m >= pad[2:, :-2]) & (m >= pad[2:, 1:-1]) & (m >= pad[2:, 2:])
    )
    ys, xs = np.nonzero(is_max)
    if len(xs) == 0:
        return []
    vals = m[ys, xs]
    order = np.argsort(-vals)
    peaks = []
    for idx in order:
        cy, cx, cf = int(ys[idx]), int(xs[idx]), float(vals[idx])
        if any((cx - p[3]) ** 2 + (cy - p[4]) ** 2 < 2.25 for p in peaks):
            continue
        y0, y1 = max(0, cy - 1), min(HM_H, cy + 2)
        x0, x1 = max(0, cx - 1), min(HM_W, cx + 2)
        patch = m[y0:y1, x0:x1]
        s = float(patch.sum()) + 1e-6
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sx = (float((patch * (xx + 0.5)).sum()) / s) * (W / HM_W)
        sy = (float((patch * (yy + 0.5)).sum()) / s) * (H / HM_H)
        peaks.append((sx, sy, cf, cx, cy))
        if len(peaks) >= max_k:
            break
    return [(p[0], p[1], p[2]) for p in peaks]


def _order_and_validate_quad(pts4):
    """Sort 4 points CCW around centroid and verify strict convexity + non-degenerate shape."""
    c = pts4.mean(axis=0)
    ang = np.arctan2(pts4[:, 1] - c[1], pts4[:, 0] - c[0])
    ord_ = np.argsort(ang)
    q = pts4[ord_]
    # Cross products of consecutive edges must all share the same sign (strictly convex!)
    cross = []
    sides = []
    for k in range(4):
        e1 = q[(k + 1) & 3] - q[k]
        e2 = q[(k + 2) & 3] - q[(k + 1) & 3]
        cross.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
        sides.append(float(np.hypot(e1[0], e1[1])))
    if not (all(v > 0.0 for v in cross) or all(v < 0.0 for v in cross)):
        return None, None
    area = 0.5 * abs(sum(float(q[k, 0] * q[(k + 1) & 3, 1] - q[(k + 1) & 3, 0] * q[k, 1]) for k in range(4)))
    s_min, s_max = min(sides), max(sides)
    if area < 140.0 or s_min < 10.0 or (s_min / max(s_max, 1e-3)) < 0.14:
        return None, None
    return q, ord_


def _complete_3_corners(pts3):
    """Parallelogram completion from 3 visible gate corners -> valid convex 4-corner quad."""
    d01 = float(np.sum((pts3[0] - pts3[1]) ** 2))
    d12 = float(np.sum((pts3[1] - pts3[2]) ** 2))
    d20 = float(np.sum((pts3[2] - pts3[0]) ** 2))
    if d01 >= d12 and d01 >= d20:
        p_miss = pts3[0] + pts3[1] - pts3[2]
    elif d12 >= d01 and d12 >= d20:
        p_miss = pts3[1] + pts3[2] - pts3[0]
    else:
        p_miss = pts3[2] + pts3[0] - pts3[1]
    all4 = np.vstack([pts3, p_miss[None, :]]).astype(np.float32)
    q, ord_ = _order_and_validate_quad(all4)
    if q is None:
        return None, None
    val4 = [1, 1, 1, 0]
    return q, [val4[int(k)] for k in ord_]


class CnnGateDetector:
    def __init__(self, onnx_path, conf_thresh=0.26):
        self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
        self.conf_thresh = conf_thresh

    def detect(self, bgr_img):
        even = bgr_img[0::2, ::2]
        small = cv2.resize(even, (160, 120), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(small, scalefactor=1.0 / 255.0, swapRB=False)
        self.net.setInput(blob)
        hm = self.net.forward()[0]  # (6, 60, 80)

        detections = []
        for g in range(6):
            peaks = _extract_peaks(hm[g], thresh=self.conf_thresh, max_k=5)
            n = len(peaks)
            if n < 3:
                continue
            pts = np.array([[p[0], p[1]] for p in peaks], dtype=np.float32)
            confs = [p[2] for p in peaks]

            pts_q, val_q, score = None, None, 0.0
            if n >= 4:
                # Try top-4 corners first; if non-convex (e.g. 1 false peak on floor), try 4-subsets or top-3!
                q, _ = _order_and_validate_quad(pts[:4])
                if q is not None:
                    pts_q, val_q, score = q, [1, 1, 1, 1], float(np.mean(confs[:4])) * 4.0
                elif n == 5:
                    for drop in range(4):
                        sub = np.delete(pts[:5], drop, axis=0)
                        q, _ = _order_and_validate_quad(sub)
                        if q is not None:
                            sc_sub = [confs[k] for k in range(5) if k != drop]
                            pts_q, val_q, score = q, [1, 1, 1, 1], float(np.mean(sc_sub)) * 4.0
                            break
            if pts_q is None:
                # Fallback to top-3 corners + parallelogram completion
                q, vq = _complete_3_corners(pts[:3])
                if q is not None:
                    pts_q, val_q, score = q, vq, float(np.mean(confs[:3])) * 3.0

            if pts_q is None:
                continue

            uv_dummy = np.column_stack([pts_q[:, 0] / (0.5 * W) - 1.0, pts_q[:, 1] / (0.5 * H) - 1.0]).reshape(-1).astype(np.float32)
            detections.append((score, uv_dummy, val_q, g, pts_q))

        detections.sort(key=lambda d: -d[0])
        return [(d[1], d[2], d[3], d[4]) for d in detections]
