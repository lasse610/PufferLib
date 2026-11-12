"""Image-level camera model for SITL: LEDs are rendered as blurred spots into the part of
the image around them and found by the ground station's own detector (tracking/detect.py).

This replaces "projected point + Gaussian noise", which treated every LED as a separate,
unbiased point however close two of them came in the image. Real IR LED blobs at 320x240
are ~2-4 px across: two LEDs that line up in a view merge into one blob or pull each
other's centroids, and an LED seen from the side is dimmer (smaller blob) or invisible.

Per point (LED or floor reflection):
    brightness (multiple of full scale before clipping)
        = gain * (d0 / distance)^2 * cos(theta)^m,
    theta = angle between the LED's axis and the direction to the camera, m chosen so the
    brightness halves at `half_angle_deg` (an LED's datasheet "viewing angle" is twice that);
    nothing behind the LED (theta >= 90 deg: the frame and board are in the way).
    Spot: Gaussian PSF with `sigma_px`, added to a dark noisy background, clipped at 255.
A blob is the part above the detector threshold (200 of 255), so the blob diameter is
2 * sigma * sqrt(2 ln(255 * brightness / 200)). `gain` is the brightness at D0 = 3 m on the
LED's axis, i.e. roughly the farthest camera: the operator raises the exposure until every
camera sees every LED, so the far view has some headroom (gain 1.5-4) and close views
saturate into bigger blobs (at 1.5 m and gain 3: ~3.6 px with sigma 0.8).
"""

import numpy as np

from tracking.detect import detect_blobs

D0 = 3.0          # m, reference distance for `gain`
BLACK = 8.0       # dark level, grey values


def brightness(X, axes, cam_center, gain, half_angle_deg):
    """X (N,3) world positions, axes (N,3) unit LED axes. Returns (N,) brightness."""
    v = np.asarray(cam_center)[None, :] - X
    d = np.linalg.norm(v, axis=1)
    c = np.einsum("ij,ij->i", axes, v) / d
    m = np.log(0.5) / np.log(np.cos(np.radians(half_angle_deg)))
    g = np.where(c > 0, np.clip(c, 1e-9, 1.0) ** m, 0.0)
    return gain * g * (D0 / d) ** 2


def render_detect(px, level, size, sigma_px, noise_grey, rng, det_cfg):
    """px (N,2) spot centres (pixels), level (N,) brightness. Returns (M,2) detected blobs."""
    w, h = size
    vis = level * 255.0 > 0.5 * det_cfg.threshold
    r = int(np.ceil(4.0 * sigma_px)) + 2
    vis &= (px[:, 0] > -r) & (px[:, 0] < w + r) & (px[:, 1] > -r) & (px[:, 1] < h + r)
    if not np.any(vis):
        return np.zeros((0, 2))
    p, lv = px[vis], level[vis]
    x0 = int(max(0, np.floor(p[:, 0].min()) - r))
    x1 = int(min(w, np.ceil(p[:, 0].max()) + r + 1))
    y0 = int(max(0, np.floor(p[:, 1].min()) - r))
    y1 = int(min(h, np.ceil(p[:, 1].max()) + r + 1))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 2))
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    img = BLACK + noise_grey * rng.standard_normal(xs.shape)
    k = -0.5 / sigma_px ** 2
    for (cx, cy), b in zip(p, lv):
        img += 255.0 * b * np.exp(k * ((xs - cx) ** 2 + (ys - cy) ** 2))
    img = np.clip(img, 0, 255).astype(np.uint8)
    blobs, _ = detect_blobs(img, det_cfg)
    if len(blobs) == 0:
        return np.zeros((0, 2))
    return blobs + [x0, y0]
