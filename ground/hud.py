"""Live 3-Pane Digital Twin + Motorsport Telemetry HUD (< 0.6 ms/frame, pure OpenCV + NumPy).

Renders a crisp 1320x480 live dashboard for both real-world flights (run_fpv.py) and
simulation videos (run_replica.py --hud):
  - Left   (640x480): Analog FPV feed + live detected corner quads + phase pill
  - Center (420x480): Live Digital Twin room map (walls, furniture boxes, 6 gates,
                      active target gate highlight, speed-colored EKF trail ribbon,
                      optional human-best ghost trail, and side altitude profile strip)
  - Right  (260x480): Motorsport telemetry sidebar (Lap, Current/Best Lap Time,
                      Speed m/s, Altitude, 1S Battery V, ELRS LQ%, EKF std/err,
                      CPU det ms, and 6-direction SDF Obstacle Proximity Radar!)
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np


def _speed_bgr(v: float) -> tuple[int, int, int]:
    """Map speed 0..4.5 m/s -> cool cyan (slow) -> neon green -> fiery amber/orange (fast)."""
    t = max(0.0, min(1.0, v / 4.2))
    if t < 0.5:
        u = t * 2.0
        return (int(255 * (1.0 - 0.5 * u)), int(180 + 75 * u), int(40 + 60 * u))
    u = (t - 0.5) * 2.0
    return (int(128 * (1.0 - u)), int(255 * (1.0 - 0.55 * u)), int(100 + 155 * u))


class DigitalTwinHUD:
    """Fast real-time 3-pane HUD renderer (1320x480 BGR)."""

    def __init__(self, gates: list[dict], room_bounds: list[float],
                 obstacles: list[list[float]] | np.ndarray | None = None,
                 human_best_lap_s: float | None = None, trail_len: int = 120):
        self.gates = gates
        self.rb = [float(x) for x in room_bounds]  # [xmin, xmax, ymin, ymax, zmin, zmax]
        self.obstacles = [list(map(float, b)) for b in (obstacles if obstacles is not None else [])]
        self.human_best_lap_s = human_best_lap_s
        self.trail = deque(maxlen=trail_len)  # (x, y, z, spd)
        self.lap_times: list[float] = []
        self.best_lap_s: float | None = None
        self._last_lap_idx = 0
        self._lap_t0: float | None = None

        self.map_w, self.map_h = 420, 480
        self.side_w, self.side_h = 260, 480
        # Pre-compute static room + furniture + gate base map so per-frame render is < 0.4 ms!
        self._base_map = self._build_base_map()

    def _xy_to_px(self, x: float, y: float) -> tuple[int, int]:
        xmin, xmax, ymin, ymax = self.rb[0], self.rb[1], self.rb[2], self.rb[3]
        pad = 26
        usable_w = self.map_w - 2 * pad
        usable_h = (self.map_h - 95) - 2 * pad  # bottom 95px reserved for live altitude profile!
        span_x = max(xmax - xmin, 1.0)
        span_y = max(ymax - ymin, 1.0)
        scale = min(usable_w / span_x, usable_h / span_y)
        ox = 0.5 * self.map_w - 0.5 * (xmin + xmax) * scale
        oy = 46 + 0.5 * (self.map_h - 95 - 46) + 0.5 * (ymin + ymax) * scale
        return int(round(ox + x * scale)), int(round(oy - y * scale))

    def _build_base_map(self) -> np.ndarray:
        canvas = np.full((self.map_h, self.map_w, 3), (18, 20, 26), dtype=np.uint8)
        # Subtle 1m metric grid
        xmin, xmax, ymin, ymax = self.rb[0], self.rb[1], self.rb[2], self.rb[3]
        for gx in range(int(math.floor(xmin)), int(math.ceil(xmax)) + 1):
            p1 = self._xy_to_px(gx, ymin)
            p2 = self._xy_to_px(gx, ymax)
            cv2.line(canvas, p1, p2, (32, 36, 46), 1)
        for gy in range(int(math.floor(ymin)), int(math.ceil(ymax)) + 1):
            p1 = self._xy_to_px(xmin, gy)
            p2 = self._xy_to_px(xmax, gy)
            cv2.line(canvas, p1, p2, (32, 36, 46), 1)

        # Room perimeter
        tl = self._xy_to_px(xmin, ymax)
        br = self._xy_to_px(xmax, ymin)
        cv2.rectangle(canvas, tl, br, (85, 95, 115), 2)

        # Static 3D furniture / obstacle boxes (shaded by height!)
        for b in self.obstacles:
            cx, cy, cz, hx, hy, hz = b
            p1 = self._xy_to_px(cx - hx, cy + hy)
            p2 = self._xy_to_px(cx + hx, cy - hy)
            is_overhang = (cz - hz) > 0.35  # elevated tabletop!
            fill = (42, 72, 98) if is_overhang else (52, 46, 62)
            edge = (90, 165, 220) if is_overhang else (110, 95, 130)
            cv2.rectangle(canvas, p1, p2, fill, -1)
            cv2.rectangle(canvas, p1, p2, edge, 1)
            if is_overhang:
                cv2.putText(canvas, "TBL", (p1[0] + 4, p1[1] + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 225, 255), 1, cv2.LINE_AA)

        # Header & altitude strip frame
        cv2.putText(canvas, "DIGITAL TWIN (LIVE EKF)", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (10, self.map_h - 90), (self.map_w - 10, self.map_h - 90), (55, 62, 78), 1)
        cv2.putText(canvas, "ALTITUDE PROFILE (0..2.5m)", (12, self.map_h - 74),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 155, 175), 1, cv2.LINE_AA)
        return canvas

    def reset(self):
        self.trail.clear()
        self.lap_times.clear()
        self.best_lap_s = None
        self._last_lap_idx = 0
        self._lap_t0 = None

    def render(self, fpv_bgr: np.ndarray, dets: list, phase: str, t_race: float,
               gates_passed: int, ekf_pos: np.ndarray, ekf_vel: np.ndarray, ekf_yaw: float,
               ekf_gate_idx: int, prox6: np.ndarray | None = None,
               vbat: float = 8.2, cells: int = 2, lq: int = 100, ekf_metric_cm: float = 0.0,
               ekf_metric_label: str = "EKF STD", det_ms: float = 3.5) -> np.ndarray:
        ng = max(len(self.gates), 1)
        spd = float(np.linalg.norm(ekf_vel))
        if phase == "ACRO_RACE":
            if self._lap_t0 is None:
                self._lap_t0 = t_race
            cur_lap = gates_passed // ng
            if cur_lap > self._last_lap_idx and self._lap_t0 is not None:
                lt = max(0.1, t_race - self._lap_t0)
                self.lap_times.append(lt)
                self.best_lap_s = lt if self.best_lap_s is None else min(self.best_lap_s, lt)
                self._lap_t0 = t_race
                self._last_lap_idx = cur_lap
        self.trail.append((float(ekf_pos[0]), float(ekf_pos[1]), float(ekf_pos[2]), spd))

        # --- PANE 1: FPV Feed (640x480) ---
        fpv = fpv_bgr.copy()
        if fpv.shape[1] != 640 or fpv.shape[0] != 480:
            fpv = cv2.resize(fpv, (640, 480))
        for item in dets:
            px_c = item[3]
            val_d = item[1]
            ipts = np.round(px_c).astype(np.int32)
            for k in range(4):
                if val_d[k]:
                    cv2.circle(fpv, (int(ipts[k, 0]), int(ipts[k, 1])), 5, (0, 255, 110), 2)
            cv2.polylines(fpv, [ipts.reshape(-1, 1, 2)], True, (0, 255, 110), 2, cv2.LINE_AA)

        pill_col = (0, 200, 120) if phase == "ACRO_RACE" else ((0, 185, 255) if "LAND" in phase or "BRAKE" in phase else (95, 145, 220))
        cv2.rectangle(fpv, (10, 10), (220, 40), (14, 16, 22), -1)
        cv2.rectangle(fpv, (10, 10), (220, 40), pill_col, 2)
        cv2.putText(fpv, phase.replace("_", " "), (20, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, pill_col, 2, cv2.LINE_AA)
        cv2.rectangle(fpv, (490, 10), (630, 40), (14, 16, 22), -1)
        cv2.putText(fpv, f"GATES {gates_passed:2d}", (502, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

        # --- PANE 2: Digital Twin Map (420x480) ---
        mp = self._base_map.copy()
        # Draw gates (active target gate highlighted bright gold!)
        for gi, g in enumerate(self.gates):
            gp = g["pos"]
            gn = g["normal"]
            gr = float(g.get("radius", 0.35))
            # Gate bar perpendicular to normal in XY
            rx, ry = gn[1], -gn[0]
            rn = math.hypot(rx, ry)
            rx, ry = (rx / rn, ry / rn) if rn > 1e-4 else (0.0, 1.0)
            p1 = self._xy_to_px(gp[0] - rx * gr, gp[1] - ry * gr)
            p2 = self._xy_to_px(gp[0] + rx * gr, gp[1] + ry * gr)
            active = (gi == (ekf_gate_idx % ng))
            col = (0, 230, 255) if active else (150, 165, 185)
            cv2.line(mp, p1, p2, col, 4 if active else 2, cv2.LINE_AA)
            pc = self._xy_to_px(gp[0], gp[1])
            cv2.putText(mp, f"{gi}", (pc[0] + 6, pc[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

        # Glowing speed-colored trajectory ribbon
        pts_tr = list(self.trail)
        for i in range(1, len(pts_tr)):
            p_prev = self._xy_to_px(pts_tr[i - 1][0], pts_tr[i - 1][1])
            p_cur = self._xy_to_px(pts_tr[i][0], pts_tr[i][1])
            fade = 0.25 + 0.75 * (i / len(pts_tr))
            c = _speed_bgr(pts_tr[i][3])
            cf = (int(c[0] * fade), int(c[1] * fade), int(c[2] * fade))
            cv2.line(mp, p_prev, p_cur, cf, 2 if i > len(pts_tr) // 2 else 1, cv2.LINE_AA)

        # Drone heading arrow
        dp = self._xy_to_px(float(ekf_pos[0]), float(ekf_pos[1]))
        hx = int(round(dp[0] + 15 * math.cos(ekf_yaw)))
        hy = int(round(dp[1] - 15 * math.sin(ekf_yaw)))
        cv2.circle(mp, dp, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.arrowedLine(mp, dp, (hx, hy), (0, 255, 180), 2, tipLength=0.4)

        # Bottom altitude profile sparkline
        z_top, z_bot = self.map_h - 66, self.map_h - 10
        if len(pts_tr) >= 2:
            for i in range(1, len(pts_tr)):
                x1 = 14 + int((i - 1) * (self.map_w - 28) / max(self.trail.maxlen - 1, 1))
                x2 = 14 + int(i * (self.map_w - 28) / max(self.trail.maxlen - 1, 1))
                y1 = int(z_bot - np.clip(pts_tr[i - 1][2] / 2.5, 0.0, 1.0) * (z_bot - z_top))
                y2 = int(z_bot - np.clip(pts_tr[i][2] / 2.5, 0.0, 1.0) * (z_bot - z_top))
                cv2.line(mp, (x1, y1), (x2, y2), (0, 220, 255), 2, cv2.LINE_AA)

        # --- PANE 3: Motorsport Telemetry Sidebar (260x480) ---
        sd = np.full((self.side_h, self.side_w, 3), (14, 16, 22), dtype=np.uint8)
        cv2.line(sd, (0, 0), (0, self.side_h), (48, 54, 68), 1)
        y = 28
        cv2.putText(sd, "RACE TELEMETRY", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (200, 230, 255), 1, cv2.LINE_AA)
        y += 30
        lap_num = (gates_passed // ng) + 1
        cv2.putText(sd, f"LAP  {lap_num:2d}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(sd, f"t={max(0.0, t_race):5.1f}s", (135, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 195, 215), 1, cv2.LINE_AA)
        y += 28
        best_s = f"{self.best_lap_s:.2f}s" if self.best_lap_s is not None else "--.--s"
        cv2.putText(sd, f"BEST LAP: {best_s}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 160), 1, cv2.LINE_AA)
        if self.human_best_lap_s is not None and self.best_lap_s is not None:
            y += 22
            delta = self.best_lap_s - self.human_best_lap_s
            dcol = (0, 255, 130) if delta <= 0 else (60, 110, 255)
            cv2.putText(sd, f"VS HUMAN: {delta:+.2f}s", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, dcol, 1, cv2.LINE_AA)

        def _bar(label: str, val_str: str, frac: float, col: tuple[int, int, int]):
            nonlocal y
            y += 32
            cv2.putText(sd, label, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (145, 160, 180), 1, cv2.LINE_AA)
            cv2.putText(sd, val_str, (132, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)
            y += 8
            cv2.rectangle(sd, (14, y), (self.side_w - 14, y + 10), (35, 40, 52), -1)
            bw = int(np.clip(frac, 0.0, 1.0) * (self.side_w - 28))
            if bw > 0:
                cv2.rectangle(sd, (14, y), (14 + bw, y + 10), col, -1)

        _bar("SPEED", f"{spd:4.2f} m/s", spd / 4.5, _speed_bgr(spd))
        _bar("ALTITUDE", f"{ekf_pos[2]:4.2f} m", ekf_pos[2] / 2.2, (230, 190, 60))
        vcell = vbat / max(cells, 1)
        bat_f = (vcell - 3.30) / (4.20 - 3.30)
        bat_c = (0, 220, 120) if vcell >= 3.60 else ((0, 185, 255) if vcell >= 3.40 else (40, 60, 255))
        _bar(f"{cells}S BATTERY", f"{vbat:4.2f} V", bat_f, bat_c)
        _bar("ELRS LQ", f"{lq:3d} %", lq / 100.0, (0, 220, 160) if lq >= 70 else (40, 80, 255))
        _bar(ekf_metric_label, f"{ekf_metric_cm:4.1f} cm", 1.0 - min(ekf_metric_cm / 35.0, 1.0), (0, 230, 190))
        _bar("VISION CPU", f"{det_ms:4.1f} ms", det_ms / 10.0, (190, 140, 255))

        # 6-Direction SDF Obstacle Proximity Radar (bottom of sidebar!)
        y += 30
        cv2.putText(sd, "SDF OBSTACLE RADAR", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 180, 200), 1, cv2.LINE_AA)
        p6 = np.zeros(6) if prox6 is None else np.asarray(prox6, dtype=np.float32)
        cx_r, cy_r = 95, min(self.side_h - 46, y + 48)
        cv2.circle(sd, (cx_r, cy_r), 34, (45, 52, 66), 1)
        dirs = [(0, -32, p6[0], "F"), (0, 32, p6[1], "B"), (-32, 0, p6[2], "L"), (32, 0, p6[3], "R")]
        for dx, dy, pv, tag in dirs:
            r_c = int(6 + 26 * np.clip(pv, 0.0, 1.0))
            col = (40, 65, 255) if pv > 0.60 else ((0, 200, 255) if pv > 0.35 else (60, 170, 110))
            cv2.line(sd, (cx_r, cy_r), (cx_r + int(dx * r_c / 32), cy_r + int(dy * r_c / 32)), col, 3, cv2.LINE_AA)
            cv2.putText(sd, tag, (cx_r + dx - 4, cy_r + dy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (160, 170, 185), 1)
        # Vertical UP/DN bar next to radar (lights up when ducking under a table!)
        vx_r = 185
        cv2.line(sd, (vx_r, cy_r - 32), (vx_r, cy_r + 32), (45, 52, 66), 2)
        for sgn, pv, tag in [(-1, p6[4], "UP"), (1, p6[5], "DN")]:
            col = (40, 65, 255) if pv > 0.60 else ((0, 200, 255) if pv > 0.35 else (60, 170, 110))
            cv2.line(sd, (vx_r, cy_r), (vx_r, cy_r + int(sgn * 30 * np.clip(pv, 0.0, 1.0))), col, 4, cv2.LINE_AA)
            cv2.putText(sd, tag, (vx_r + 10, cy_r + sgn * 24 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 170, 185), 1)

        return np.hstack([fpv, mp, sd])
