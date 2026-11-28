"""Fast (~2 ms CPU, zero PyTorch dependency!) 6-channel ONNX Gate-Corner CNN via cv2.dnn.

Takes any 640x480 interlaced analog frame -> bob-deinterlaces to 160x120 -> runs
corner_net.onnx -> 3x3 NMS + soft-argmax per gate channel (6 channels, up to 4 corner
peaks each) -> outputs exact [(uv[8], valid[4], color_id, px_corners[4,2]), ...] for EKF!
"""

import cv2
import numpy as np

W, H = 640, 480
HM_H, HM_W = 60, 80


def _extract_peaks(hm_1ch, thresh=0.35, max_k=4):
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
        if any((cx - p[3]) ** 2 + (cy - p[4]) ** 2 < 6.25 for p in peaks):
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


class CnnGateDetector:
    def __init__(self, onnx_path, conf_thresh=0.38):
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
            peaks = _extract_peaks(hm[g], thresh=self.conf_thresh, max_k=4)
            n = len(peaks)
            if n < 2:
                continue
            pts = np.array([[p[0], p[1]] for p in peaks], dtype=np.float32)
            confs = [p[2] for p in peaks]
            if n == 4:
                c = pts.mean(axis=0)
                ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
                ord_ = np.argsort(ang)
                pts_q = pts[ord_]
                val_q = [1, 1, 1, 1]
            elif n == 3:
                # Identify the diagonal pair (longest side of the 3-corner triangle) to complete
                # the missing 4th corner via parallelogram -> exact cyclic CCW order!
                d01 = float(np.sum((pts[0] - pts[1]) ** 2))
                d12 = float(np.sum((pts[1] - pts[2]) ** 2))
                d20 = float(np.sum((pts[2] - pts[0]) ** 2))
                if d01 >= d12 and d01 >= d20:
                    p_miss = pts[0] + pts[1] - pts[2]
                elif d12 >= d01 and d12 >= d20:
                    p_miss = pts[1] + pts[2] - pts[0]
                else:
                    p_miss = pts[2] + pts[0] - pts[1]
                all4 = np.vstack([pts, p_miss[None, :]])
                val4 = [1, 1, 1, 0]
                c = all4.mean(axis=0)
                ang = np.arctan2(all4[:, 1] - c[1], all4[:, 0] - c[0])
                ord_ = np.argsort(ang)
                pts_q = all4[ord_]
                val_q = [val4[k] for k in ord_]
            else:
                # 2 visible corners (edge of a clipped gate): pack with 2 invalid slots
                mid = pts.mean(axis=0)
                all4 = np.vstack([pts[0], pts[1], mid, mid]).astype(np.float32)
                pts_q = all4
                val_q = [1, 1, 0, 0]

            area = float(np.mean(confs)) * n
            uv_dummy = np.column_stack([pts_q[:, 0] / (0.5 * W) - 1.0, pts_q[:, 1] / (0.5 * H) - 1.0]).reshape(-1).astype(np.float32)
            detections.append((area, uv_dummy, val_q, g, pts_q))

        detections.sort(key=lambda d: -d[0])
        return [(d[1], d[2], d[3], d[4]) for d in detections]
