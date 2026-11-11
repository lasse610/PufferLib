"""Bright blob detection: threshold, connected components, intensity-weighted centroid."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectConfig:
    threshold: int = 200     # 8-bit gray level; IR LEDs through a visible-cut filter saturate
    min_area: int = 1        # pixels
    max_area: int = 400
    max_blobs: int = 16      # more than this = reflections/sunlight; frame rejected


def detect_blobs(gray, cfg=DetectConfig()):
    """Return (N,2) subpixel blob centers in pixels (x, y) and (N,) areas.

    Each component's window is grown by 1 px, the background (median of the window
    border) is subtracted, and the centroid is weighted by the remaining intensity.
    Including the dim 1 px rim avoids the bias of a hard threshold (synthetic test:
    ~0.02 px mean error vs ~0.1 px for a thresholded centroid).
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, cfg.threshold, 255, cv2.THRESH_BINARY)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = gray.shape
    centers, areas = [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < cfg.min_area or area > cfg.max_area:
            continue
        x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(W, x + w + 1), min(H, y + h + 1)
        win = gray[y0:y1, x0:x1].astype(np.float64)
        lab = labels[y0:y1, x0:x1]
        bg = np.median(np.concatenate([win[0], win[-1], win[:, 0], win[:, -1]]))
        weight = np.where((lab == i) | (lab == 0), np.maximum(win - bg, 0.0), 0.0)
        total = weight.sum()
        if total <= 0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        centers.append(((weight * xs).sum() / total, (weight * ys).sum() / total))
        areas.append(area)
    if len(centers) > cfg.max_blobs:
        return np.zeros((0, 2)), np.zeros(0)
    return np.array(centers, dtype=np.float64).reshape(-1, 2), np.array(areas)
