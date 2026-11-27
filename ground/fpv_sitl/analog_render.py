"""Realistic 640x480 analog 5.8 GHz NTSC FPV renderer for autonomous gate racing SITL.

Renders an apartment room with:
- 6 RGB-color-coded glowing LED gates (distinct saturated color on top + side bars,
  neutral white bottom bar so upside-down floor reflections flip vertically!)
- Glossy hardwood floor mirror reflections of the glowing gates
- Static bright clutter: walls, windows, TV screens, ceiling lamps, and a white fake gate
- Camera imperfections: mount yaw/pitch/roll offset, radial fisheye distortion
- Analog NTSC 5.8 GHz degradations: LED bloom, angular/linear motion blur, 480i interlacing,
  horizontal chroma bleed, RF Gaussian noise, and horizontal static tear lines.
"""

import cv2
import numpy as np

W, H = 640, 480
TAN_HFOV2 = 1.7320508  # 120 deg HFOV
TAN_VFOV2 = 1.0913085  # 95 deg VFOV (4:3 analog)

# 6 maximally separated HSV hues (0, 30, 60, 90, 120, 150 in OpenCV 0..179 hue scale)
# BGR colors for bright saturated LED strips:
GATE_BGR = [
    (25, 25, 255),    # 0: Red    (H ~ 0)
    (20, 240, 255),   # 1: Yellow (H ~ 28)
    (30, 255, 30),    # 2: Green  (H ~ 60)
    (255, 240, 20),   # 3: Cyan   (H ~ 92)
    (255, 45, 25),    # 4: Blue   (H ~ 118)
    (245, 25, 245),   # 5: Magenta(H ~ 150)
]
BOTTOM_BAR_BGR = (235, 240, 245)  # Neutral bright white bottom bar (flips on reflection!)


def gate_axes(normal, roll=0.0):
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-6)
    r = np.array([n[1], -n[0], 0.0])
    rn = np.linalg.norm(r)
    r = r / rn if rn > 1e-5 else np.array([0.0, -1.0, 0.0])
    u = np.cross(r, n)
    un = np.linalg.norm(u)
    u = u / un if un > 1e-5 else np.array([0.0, 0.0, 1.0])
    if abs(roll) > 1e-6:
        c, s = np.cos(roll), np.sin(roll)
        r, u = c * r + s * u, c * u - s * r
    return r, u


def gate_corners(pos, normal, radius, roll=0.0):
    r, u = gate_axes(normal, roll)
    p = np.asarray(pos, dtype=np.float64)
    return np.array([
        p - r * radius + u * radius,  # 0: TL
        p + r * radius + u * radius,  # 1: TR
        p + r * radius - u * radius,  # 2: BR
        p - r * radius - u * radius,  # 3: BL
    ], dtype=np.float64)


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def project_points_world(pts_w, pos, R_wb, cam_pitch_rad, mount_yaw=0.0, mount_roll=0.0, k_dist=0.0):
    """Project (N, 3) world points into (N, 2) pixel coords + (N,) depth cz."""
    dp = pts_w - pos[None, :]
    b = dp @ R_wb  # world -> body: R_wb^T @ dp
    if abs(mount_yaw) > 1e-7:
        c, s = np.cos(mount_yaw), np.sin(mount_yaw)
        bx = c * b[:, 0] - s * b[:, 1]
        by = s * b[:, 0] + c * b[:, 1]
        b = np.column_stack([bx, by, b[:, 2]])
    cp, sp = np.cos(cam_pitch_rad), np.sin(cam_pitch_rad)
    cz = b[:, 0] * cp + b[:, 2] * sp
    cx = -b[:, 1]
    cy = b[:, 0] * sp - b[:, 2] * cp
    if abs(mount_roll) > 1e-7:
        c, s = np.cos(mount_roll), np.sin(mount_roll)
        cx, cy = c * cx - s * cy, s * cx + c * cy
    safe_z = np.where(cz > 0.06, cz, 0.06)
    u = (cx / safe_z) / TAN_HFOV2
    v = (cy / safe_z) / TAN_VFOV2
    if abs(k_dist) > 1e-7:
        # Clamp r^2 so polynomial radial distortion stays monotonic (real lenses never fold back!)
        r2 = np.minimum(u * u + v * v, 2.2)
        f = 1.0 + k_dist * r2
        u = u * f
        v = v * f
    px = (u + 1.0) * (0.5 * W)
    py = (v + 1.0) * (0.5 * H)
    return np.column_stack([px, py]), cz


def _draw_segment_3d(img, p0, p1, pos, R_wb, cam_pitch, m_yaw, m_roll, k_dist, color, thickness):
    """Clip 3D segment against near plane z_cam = 0.15 m, subdivide for lens distortion, and draw."""
    pts = np.vstack([p0, p1])
    dp = pts - pos[None, :]
    b = dp @ R_wb
    if abs(m_yaw) > 1e-7:
        c, s = np.cos(m_yaw), np.sin(m_yaw)
        b = np.column_stack([c * b[:, 0] - s * b[:, 1], s * b[:, 0] + c * b[:, 1], b[:, 2]])
    cp, sp = np.cos(cam_pitch), np.sin(cam_pitch)
    cz = b[:, 0] * cp + b[:, 2] * sp
    znear = 0.15
    if cz[0] < znear and cz[1] < znear:
        return
    a, e = p0.copy(), p1.copy()
    if cz[0] < znear:
        t = (znear - cz[0]) / max(cz[1] - cz[0], 1e-6)
        a = a + t * (e - a)
    elif cz[1] < znear:
        t = (znear - cz[1]) / max(cz[0] - cz[1], 1e-6)
        e = e + t * (a - e)
    # Subdivide into 8 points and draw only sub-segments inside the lens cone (never fold back!)
    ts = np.linspace(0.0, 1.0, 9)[:, None]
    seg = a[None, :] * (1.0 - ts) + e[None, :] * ts
    px, czz = project_points_world(seg, pos, R_wb, cam_pitch, m_yaw, m_roll, k_dist)
    for k in range(len(seg) - 1):
        if czz[k] < 0.12 or czz[k + 1] < 0.12:
            continue
        p_a = (int(round(px[k, 0])), int(round(px[k, 1])))
        p_b = (int(round(px[k + 1, 0])), int(round(px[k + 1, 1])))
        # Skip wildly off-screen points (outside 150 deg cone)
        if max(abs(p_a[0] - W // 2), abs(p_b[0] - W // 2)) > 2 * W:
            continue
        if max(abs(p_a[1] - H // 2), abs(p_b[1] - H // 2)) > 2 * H:
            continue
        ok, c_a, c_b = cv2.clipLine((0, 0, W, H), p_a, p_b)
        if not ok:
            continue
        d_mid = 0.5 * (czz[k] + czz[k + 1])
        th = max(2, int(round(thickness / max(d_mid, 0.55))))
        cv2.line(img, c_a, c_b, color, th, cv2.LINE_AA)


class AnalogFpvRenderer:
    def __init__(self, room_size=(7.0, 6.0, 2.5), cam_pitch_deg=20.0, mount_yaw_deg=0.0,
                 mount_roll_deg=0.0, k_dist_true=-0.12, reflect_strength=0.45,
                 noise_sigma=12.0, blur_scale=1.0, glitch_prob=0.05, seed=0):
        self.room_x, self.room_y, self.room_z = room_size
        self.cam_pitch = np.radians(cam_pitch_deg)
        self.mount_yaw = np.radians(mount_yaw_deg)
        self.mount_roll = np.radians(mount_roll_deg)
        self.k_dist = k_dist_true
        self.reflect_strength = reflect_strength
        self.noise_sigma = noise_sigma
        self.blur_scale = blur_scale
        self.glitch_prob = glitch_prob
        self.rng = np.random.default_rng(seed)
        self._prev_frame = None

        # Static apartment clutter: bright windows on walls + ceiling lamps + white fake gate
        hx, hy, hz = 0.5 * self.room_x, 0.5 * self.room_y, self.room_z
        self.clutter = [
            # Bright daylight window on +x wall
            (np.array([hx - 0.02, 0.8, 1.4]), np.array([-1.0, 0.0, 0.0]), 0.55, (215, 225, 235), True),
            # Bright TV / monitor on -y wall
            (np.array([-0.7, -hy + 0.02, 1.1]), np.array([0.0, 1.0, 0.0]), 0.40, (195, 200, 210), True),
            # Window on -x wall
            (np.array([-hx + 0.02, -0.9, 1.5]), np.array([1.0, 0.0, 0.0]), 0.50, (220, 225, 230), True),
            # Ceiling lamp
            (np.array([0.2, 0.3, hz - 0.05]), np.array([0.0, 0.0, -1.0]), 0.25, (240, 245, 255), True),
            # Adversarial white square "fake gate" inside room
            (np.array([0.0, 0.0, 1.1]), np.array([0.7, 0.7, 0.0]), 0.35, (210, 215, 220), False),
        ]

    def render(self, pos, quat, omega, gates_true):
        """Render one 640x480 uint8 BGR analog FPV frame from the true drone state."""
        R_wb = quat_to_R(quat)
        pos = np.asarray(pos, dtype=np.float64)

        # 1. Dim indoor room background (hardwood floor + gray walls + horizon gradient)
        img = np.empty((H, W, 3), dtype=np.uint8)
        # Approximate horizon line from camera optical axis pitch in world frame
        cp, sp = np.cos(self.cam_pitch), np.sin(self.cam_pitch)
        cam_fwd_w = R_wb @ np.array([cp, 0.0, sp])
        hor_y = int(np.clip(H * (0.5 + 0.45 * cam_fwd_w[2]), 0, H))
        img[:hor_y, :] = (42, 44, 48)    # dim ceiling/upper walls
        img[hor_y:, :] = (32, 38, 46)    # warm-dark hardwood floor

        # Draw subtle room wireframe edges for visual depth cues
        hx, hy, hz = 0.5 * self.room_x, 0.5 * self.room_y, self.room_z
        room_pts = [
            (np.array([-hx, -hy, 0.0]), np.array([hx, -hy, 0.0])),
            (np.array([hx, -hy, 0.0]), np.array([hx, hy, 0.0])),
            (np.array([hx, hy, 0.0]), np.array([-hx, hy, 0.0])),
            (np.array([-hx, hy, 0.0]), np.array([-hx, -hy, 0.0])),
            (np.array([-hx, -hy, hz]), np.array([hx, -hy, hz])),
            (np.array([hx, -hy, hz]), np.array([hx, hy, hz])),
            (np.array([hx, hy, hz]), np.array([-hx, hy, hz])),
            (np.array([-hx, hy, hz]), np.array([-hx, -hy, hz])),
        ]
        for a, b in room_pts:
            _draw_segment_3d(img, a, b, pos, R_wb, self.cam_pitch, self.mount_yaw,
                             self.mount_roll, self.k_dist, (65, 68, 74), 2.5)

        # 2. Bright indoor clutter (windows, TV, lamps, white fake gate)
        for cpos, cnorm, crad, ccol, filled in self.clutter:
            cc = gate_corners(cpos, cnorm, crad, 0.0)
            if filled:
                px, cz = project_points_world(cc, pos, R_wb, self.cam_pitch,
                                              self.mount_yaw, self.mount_roll, self.k_dist)
                if np.all(cz > 0.15):
                    cv2.fillConvexPoly(img, np.round(px).astype(np.int32), ccol, cv2.LINE_AA)
            else:
                for k in range(4):
                    _draw_segment_3d(img, cc[k], cc[(k + 1) % 4], pos, R_wb, self.cam_pitch,
                                     self.mount_yaw, self.mount_roll, self.k_dist, ccol, 7.0)

        # 3. Render LED gates + glossy-floor mirror reflections onto glow layer (far-to-near)
        led_layer = np.zeros((H, W, 3), dtype=np.uint8)
        order = sorted(range(len(gates_true)),
                       key=lambda i: -np.linalg.norm(gates_true[i]["pos"] - pos))

        for gid in order:
            g = gates_true[gid]
            cc = gate_corners(g["pos"], g["normal"], g["radius"], g.get("roll", 0.0))
            col = GATE_BGR[gid % len(GATE_BGR)]

            # Floor reflection (mirrored across z = 0, dimmed + softer)
            if self.reflect_strength > 0.0:
                rc = cc.copy()
                rc[:, 2] = -rc[:, 2]
                rcol = tuple(int(c * self.reflect_strength) for c in col)
                rbcol = tuple(int(c * self.reflect_strength) for c in BOTTOM_BAR_BGR)
                # Top & side bars (in reflection, original top bar is at the BOTTOM!)
                for a, b in [(0, 1), (1, 2), (3, 0)]:
                    _draw_segment_3d(led_layer, rc[a], rc[b], pos, R_wb, self.cam_pitch,
                                     self.mount_yaw, self.mount_roll, self.k_dist, rcol, 11.0)
                _draw_segment_3d(led_layer, rc[2], rc[3], pos, R_wb, self.cam_pitch,
                                 self.mount_yaw, self.mount_roll, self.k_dist, rbcol, 11.0)

            # Real gate: saturated RGB color on TOP + LEFT + RIGHT bars, bright white BOTTOM bar
            for a, b in [(0, 1), (1, 2), (3, 0)]:
                _draw_segment_3d(led_layer, cc[a], cc[b], pos, R_wb, self.cam_pitch,
                                 self.mount_yaw, self.mount_roll, self.k_dist, col, 10.5)
            _draw_segment_3d(led_layer, cc[2], cc[3], pos, R_wb, self.cam_pitch,
                             self.mount_yaw, self.mount_roll, self.k_dist, BOTTOM_BAR_BGR, 10.5)

        # Optical bloom around glowing LEDs + additive composite onto room
        bloom = cv2.GaussianBlur(led_layer, (0, 0), 4.5)
        img = cv2.add(img, led_layer)
        img = cv2.addWeighted(img, 1.0, bloom, 0.55, 0)

        # 4. Analog NTSC 5.8 GHz degradations
        # (a) Angular-rate motion blur (real ~8 ms analog exposure at fast yaw/roll!)
        if self.blur_scale > 0.0:
            w_mag = float(np.linalg.norm(omega))
            klen = int(min(15, round(self.blur_scale * w_mag * 1.4)))
            if klen >= 3:
                klen |= 1
                kernel = np.zeros((klen, klen), dtype=np.float32)
                kernel[klen // 2, :] = 1.0 / klen
                img = cv2.filter2D(img, -1, kernel)

        # (b) NTSC horizontal chroma bleed (YCrCb chroma low-pass, classic analog look)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 1] = cv2.GaussianBlur(ycrcb[:, :, 1], (9, 1), 0)
        ycrcb[:, :, 2] = cv2.GaussianBlur(ycrcb[:, :, 2], (9, 1), 0)
        img = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

        # (c) 480i interlacing comb (mix odd scanlines from the previous fresh field)
        fresh_field = img.copy()
        if self._prev_frame is not None:
            img[1::2] = self._prev_frame[1::2]
        self._prev_frame = fresh_field

        # (d) 5.8 GHz RF noise + occasional horizontal static tear bands
        if self.noise_sigma > 0.0:
            noise = self.rng.normal(0.0, self.noise_sigma, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Horizontal RF static tear lines (realistic multipath flicker)
        if self.rng.random() < 0.25:
            y0 = int(self.rng.integers(0, H - 12))
            bh = int(self.rng.integers(2, 10))
            img[y0:y0 + bh] = self.rng.integers(40, 235, (bh, W, 3), dtype=np.uint8)

        # Full-frame RF static dropout (multipath loss)
        if self.rng.random() < self.glitch_prob:
            img = self.rng.integers(20, 240, (H, W, 3), dtype=np.uint8)

        return img
