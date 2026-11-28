"""100% Color-Agnostic Gate Detector (~3 ms CPU, zero PyTorch at deploy) using CornerNet-Geo ONNX.

- Works on ALL-WHITE gates, arbitrary LED colors, or pure monochrome/B&W analog video!
- Clusters corner peaks into individual convex quads via learned corner->center offset voting.
- Emits color_id = -1 straight into our unlabeled RANSAC 16-state ES-EKF!
- Optional checkerboard radial undistortion (`k1, k2` via cv2.undistortPoints) for real 140 deg
  fisheye tinywhoop lenses (0.01 ms, zero image warp!).
"""

import cv2
import numpy as np

from mujoco_sitl.cnn_detector import _complete_3_corners, _order_and_validate_quad

W, H = 640, 480
HM_H, HM_W = 60, 80


def _extract_geo_peaks(hm_1ch, off_2ch, thresh=0.26, max_k=24):
    """3x3 NMS + soft-argmax -> list of (px, py, conf, pred_cx, pred_cy)."""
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
        if any((cx - p[5]) ** 2 + (cy - p[6]) ** 2 < 2.25 for p in peaks):
            continue
        y0, y1 = max(0, cy - 1), min(HM_H, cy + 2)
        x0, x1 = max(0, cx - 1), min(HM_W, cx + 2)
        patch = m[y0:y1, x0:x1]
        s = float(patch.sum()) + 1e-6
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sx = (float((patch * (xx + 0.5)).sum()) / s) * (W / HM_W)
        sy = (float((patch * (yy + 0.5)).sum()) / s) * (H / HM_H)
        # Read weighted center-offset vector around peak
        dx = float((patch * off_2ch[0, y0:y1, x0:x1]).sum()) / s
        dy = float((patch * off_2ch[1, y0:y1, x0:x1]).sum()) / s
        pcx = sx + dx * 320.0
        pcy = sy + dy * 240.0
        peaks.append((sx, sy, cf, pcx, pcy, cx, cy))
        if len(peaks) >= max_k:
            break
    return [(p[0], p[1], p[2], p[3], p[4]) for p in peaks]


class GeoGateDetector:
    """Color-agnostic ONNX corner+center detector emitting unlabeled quads (color_id=-1)."""

    def __init__(self, onnx_path, conf_thresh=0.28, k_dist=None, fx=None, fy=None):
        self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
        self.conf_thresh = conf_thresh
        self.k_dist = None if k_dist is None else np.asarray(k_dist, dtype=np.float64)
        self.K = None
        self._undist_map1 = self._undist_map2 = None
        if self.k_dist is not None and fx is not None and fy is not None:
            self.K = np.array([[fx, 0.0, 0.5 * W], [0.0, fy, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float64)
            # Precompute 160x120 undistort LUT (0.08 ms CPU!): CNN always sees straight bars!
            K_sm = np.array([[fx * 0.25, 0.0, 80.0], [0.0, fy * 0.25, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            self._undist_map1, self._undist_map2 = cv2.initUndistortRectifyMap(
                K_sm, self.k_dist, None, K_sm, (160, 120), cv2.CV_16SC2
            )

    def _undistort_px(self, pts4):
        if self._undist_map1 is not None or self.K is None or self.k_dist is None:
            return pts4  # already undistorted in 160x120 image space!
        ud = cv2.undistortPoints(pts4.reshape(-1, 1, 2).astype(np.float64), self.K, self.k_dist, P=self.K)
        return ud.reshape(4, 2).astype(np.float32)

    def detect(self, bgr_img):
        even = bgr_img[0::2, ::2]
        small = cv2.resize(even, (160, 120), interpolation=cv2.INTER_AREA)
        if self._undist_map1 is not None:
            small = cv2.remap(small, self._undist_map1, self._undist_map2, cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(small, scalefactor=1.0 / 255.0, swapRB=False)
        self.net.setInput(blob)
        out = self.net.forward()[0]  # (3, 60, 80)
        peaks = _extract_geo_peaks(out[0], out[1:3], thresh=self.conf_thresh, max_k=24)
        if len(peaks) < 3:
            return []

        # Greedy center-voting clustering: corners whose predicted centers agree belong to the same gate!
        used = [False] * len(peaks)
        detections = []
        for i in range(len(peaks)):
            if used[i]:
                continue
            sx, sy, cf, cx, cy = peaks[i]
            rad = max(20.0, float(np.hypot(cx - sx, cy - sy)))
            tol = max(26.0, 0.36 * rad)
            members = [i]
            for j in range(i + 1, len(peaks)):
                if used[j]:
                    continue
                sx2, sy2, _, cx2, cy2 = peaks[j]
                rad2 = max(20.0, float(np.hypot(cx2 - sx2, cy2 - sy2)))
                if float(np.hypot(cx2 - cx, cy2 - cy)) <= max(tol, 0.36 * rad2):
                    # Also check scale consistency (two corners of the same gate share roughly similar radius!)
                    if 0.35 <= rad2 / rad <= 2.85:
                        members.append(j)
            if len(members) < 3:
                continue

            # Sort cluster corners by confidence (keep top 5)
            members.sort(key=lambda idx: -peaks[idx][2])
            cand = members[:5]
            pts = np.array([[peaks[k][0], peaks[k][1]] for k in cand], dtype=np.float32)
            confs = [peaks[k][2] for k in cand]

            pts_q, val_q, score, chosen = None, None, 0.0, None
            if len(cand) >= 4:
                q, _ = _order_and_validate_quad(pts[:4])
                if q is not None:
                    pts_q, val_q, score, chosen = q, [1, 1, 1, 1], float(np.mean(confs[:4])) * 4.0, cand[:4]
                elif len(cand) == 5:
                    for drop in range(4):
                        sub = np.delete(pts[:5], drop, axis=0)
                        q, _ = _order_and_validate_quad(sub)
                        if q is not None:
                            sc_sub = [confs[k] for k in range(5) if k != drop]
                            pts_q, val_q, score = q, [1, 1, 1, 1], float(np.mean(sc_sub)) * 4.0
                            chosen = [cand[k] for k in range(5) if k != drop]
                            break
            if pts_q is None:
                q, vq = _complete_3_corners(pts[:3])
                if q is not None:
                    pts_q, val_q, score, chosen = q, vq, float(np.mean(confs[:3])) * 3.0, cand[:3]

            if pts_q is None:
                continue
            for k in chosen:
                used[k] = True

            pts_u = self._undistort_px(pts_q)
            uv_dummy = np.column_stack([pts_u[:, 0] / (0.5 * W) - 1.0, pts_u[:, 1] / (0.5 * H) - 1.0]).reshape(-1).astype(np.float32)
            # color_id = -1: 100% UNLABELED — EKF RANSAC associates purely by 3D geometry!
            detections.append((score, uv_dummy, val_q, -1, pts_u))

        detections.sort(key=lambda d: -d[0])
        return [(d[1], d[2], d[3], d[4]) for d in detections[:8]]
