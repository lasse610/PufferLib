"""Independent PyBullet (Bullet C++ rigid-body + TinyRenderer) blind FPV racing simulator.

Completely independent from both PufferLib (`physics.h`) and MuJoCo (`mujoco_sitl/world.py`):
- Bullet C++ 500 Hz rigid-body dynamics & contact solver (solid 3D gate bars, walls, furniture).
- UTIAS / gym-pybullet-drones-style 4-rotor aerodynamics:
  individual motor RPMs with asymmetric lag, quadratic blade drag, fuselage drag,
  ground effect, cross-wind turbulence, battery voltage sag, and Betaflight PID rate controller.
- Bullet's own TinyRenderer software rasterizer (different shading, shadows, FOV projection,
  and room palette from MuJoCo OpenGL PBR) + analog NTSC FPV artifacts.
"""

from __future__ import annotations

import math
import cv2
import numpy as np
import pybullet as p

from fpv_sitl.analog_render import GATE_BGR, TAN_HFOV2, TAN_VFOV2

W, H = 640, 480
RENDER_W, RENDER_H = 320, 240  # rendered by Bullet TinyRenderer then upscaled to 640x480 analog NTSC
VFOV_DEG = float(np.degrees(2.0 * np.arctan(TAN_VFOV2)))  # ~95 deg VFOV (matches 4:3 analog)
ASPECT = W / H
FX_NOM = 0.5 * H / TAN_VFOV2  # square-pixel PyBullet pinhole (111 deg HFOV x 95 deg VFOV — different from PufferLib!)
FY_NOM = 0.5 * H / TAN_VFOV2


def _gate_axes(normal: np.ndarray, roll: float = 0.0):
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-8)
    r = np.array([n[1], -n[0], 0.0], dtype=np.float64)
    rn = np.linalg.norm(r)
    r = r / rn if rn > 1e-5 else np.array([0.0, -1.0, 0.0])
    u = np.cross(r, n)
    u = u / max(np.linalg.norm(u), 1e-8)
    if roll != 0.0:
        c, s = math.cos(roll), math.sin(roll)
        r, u = c * r + s * u, c * u - s * r
    return r, u, n


def _mat_to_quat_xyzw(R: np.ndarray) -> list[float]:
    """3x3 rotation matrix -> PyBullet [x, y, z, w] quaternion."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return [float(x), float(y), float(z), float(w)]


def _quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class PyBulletWhoopWorld:
    """Independent Bullet C++ 500 Hz tinywhoop simulator in a furnished 3D room."""

    def __init__(self, gates_true, seed: int = 0, room=(7.0, 6.0, 2.5),
                 analog_fx: bool = True, hard_lighting: bool = False):
        self.rng = np.random.default_rng(seed)
        self.room = tuple(float(v) for v in room)
        self.gates_true = gates_true
        self.analog_fx = analog_fx
        self.hard_lighting = hard_lighting

        # Hidden randomized real-hardware 65mm tinywhoop properties (NEVER given to EKF/policy!)
        self.mass = float(self.rng.uniform(0.032, 0.040))
        self.arm = 0.034
        self.ixx = float(self.rng.uniform(1.3e-5, 1.9e-5))
        self.iyy = float(self.rng.uniform(1.3e-5, 1.9e-5))
        self.izz = float(self.rng.uniform(2.5e-5, 3.6e-5))
        # Rotor & aero parameters (UTIAS / gym-pybullet-drones style)
        self.tau_up = float(self.rng.uniform(0.020, 0.034))
        self.tau_dn = float(self.rng.uniform(0.034, 0.052))
        self.drag_lin = np.array([
            self.rng.uniform(0.008, 0.016),
            self.rng.uniform(0.008, 0.016),
            self.rng.uniform(0.014, 0.024),
        ])
        self.drag_quad = np.array([
            self.rng.uniform(0.0032, 0.0062),
            self.rng.uniform(0.0032, 0.0062),
            self.rng.uniform(0.0065, 0.0110),
        ])
        self.thr_gamma = float(self.rng.uniform(0.90, 1.15))
        self.thr_scale_true = float(self.rng.uniform(0.92, 1.08))
        self.sag_start = float(self.rng.uniform(1.01, 1.05))
        self.sag_end = float(self.rng.uniform(0.91, 0.96))
        self.act_delay_ms = float(self.rng.uniform(10.0, 20.0))
        self.rc_tau = float(self.rng.uniform(0.005, 0.016))
        self.cam_pitch_true = float(20.0 + self.rng.uniform(-2.0, 2.0))
        self.cam_yaw_true = float(self.rng.uniform(-1.5, 1.5))
        self.cam_roll_true = float(self.rng.uniform(-1.5, 1.5))
        self.gust = np.zeros(3)
        self.gust_std = float(self.rng.uniform(0.02, 0.055)) * self.mass * 9.81
        self.bf_kp = np.array([self.rng.uniform(45.0, 72.0), self.rng.uniform(45.0, 72.0), self.rng.uniform(30.0, 52.0)])
        self.bf_ki = np.array([14.0, 14.0, 10.0])
        self.bf_kd = np.array([0.8, 0.8, 0.3])
        self.w_int = np.zeros(3)
        self.prev_w = np.zeros(3)
        self.m_thr = np.full(4, 0.25 * self.mass * 9.81)

        self.cid = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(0.002, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(numSubSteps=1, numSolverIterations=20, physicsClientId=self.cid)

        self._build_scene()
        self.proj_mat = p.computeProjectionMatrixFOV(
            fov=VFOV_DEG, aspect=ASPECT, nearVal=0.05, farVal=20.0
        )
        # Randomize room light direction for visual diversity
        self.light_dir = [
            float(self.rng.uniform(-1.0, 1.0)),
            float(self.rng.uniform(-1.0, 1.0)),
            float(self.rng.uniform(1.5, 3.0)),
        ]

    def close(self):
        if self.cid >= 0:
            p.disconnect(self.cid)
            self.cid = -1

    def _add_box(self, pos, half_ext, rgba, quat_xyzw=(0, 0, 0, 1), collide=True):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_ext, physicsClientId=self.cid) if collide else -1
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_ext, rgbaColor=rgba, physicsClientId=self.cid)
        return p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
            basePosition=pos, baseOrientation=quat_xyzw, physicsClientId=self.cid,
        )

    def _build_scene(self):
        rx, ry, rz = self.room
        # Floor, ceiling, and 4 walls (completely different palette from MuJoCo!)
        floor_c = [0.68, 0.58, 0.46, 1.0] if self.hard_lighting else [0.34, 0.28, 0.22, 1.0]
        wall_c = [0.88, 0.86, 0.80, 1.0] if self.hard_lighting else [0.46, 0.48, 0.52, 1.0]
        ceil_c = [0.92, 0.92, 0.90, 1.0] if self.hard_lighting else [0.62, 0.62, 0.64, 1.0]

        self._add_box([0, 0, -0.05], [rx * 0.55, ry * 0.55, 0.05], floor_c)
        self._add_box([0, 0, rz + 0.05], [rx * 0.55, ry * 0.55, 0.05], ceil_c)
        self._add_box([rx * 0.5 + 0.05, 0, rz * 0.5], [0.05, ry * 0.55, rz * 0.55], wall_c)
        self._add_box([-rx * 0.5 - 0.05, 0, rz * 0.5], [0.05, ry * 0.55, rz * 0.55], wall_c)
        self._add_box([0, ry * 0.5 + 0.05, rz * 0.5], [rx * 0.55, 0.05, rz * 0.55], wall_c)
        self._add_box([0, -ry * 0.5 - 0.05, rz * 0.5], [rx * 0.55, 0.05, rz * 0.55], wall_c)

        # Perimeter furniture + bright colored posters/rugs (visual distractors!)
        self._add_box([rx * 0.5 - 0.35, -1.2, 0.36], [0.30, 0.85, 0.36], [0.22, 0.26, 0.34, 1.0])
        self._add_box([-rx * 0.5 + 0.32, 1.1, 0.55], [0.26, 0.65, 0.55], [0.42, 0.28, 0.18, 1.0])
        self._add_box([0.0, ry * 0.5 - 0.28, 0.42], [0.70, 0.24, 0.42], [0.55, 0.36, 0.22, 1.0])
        if self.hard_lighting:
            # Bright sunlit windows + colored posters on walls
            self._add_box([rx * 0.5 - 0.02, 0.8, 1.45], [0.02, 0.65, 0.50], [0.98, 0.98, 0.95, 1.0], collide=False)
            self._add_box([-rx * 0.5 + 0.02, -0.8, 1.40], [0.02, 0.42, 0.36], [0.90, 0.24, 0.20, 1.0], collide=False)
            self._add_box([0.8, -ry * 0.5 + 0.02, 1.35], [0.42, 0.02, 0.35], [0.20, 0.62, 0.92, 1.0], collide=False)
            self._add_box([0.0, 0.0, 0.005], [1.1, 0.75, 0.005], [0.82, 0.32, 0.24, 1.0], collide=False)

        # Solid 3D racing gates (4 real physical collision bars each!)
        tube = 0.022
        for g_idx, g in enumerate(self.gates_true):
            pos = np.asarray(g["pos"], dtype=np.float64)
            gr = float(g["radius"])
            r_ax, u_ax, n_ax = _gate_axes(g["normal"], float(g.get("roll", 0.0)))
            R_gate = np.column_stack([r_ax, u_ax, np.cross(r_ax, u_ax)])  # det=+1 proper SO(3)!
            q_gate = _mat_to_quat_xyzw(R_gate)
            bgr = GATE_BGR[g_idx % len(GATE_BGR)]
            rgb = np.array([bgr[2], bgr[1], bgr[0]], dtype=np.float64) / 255.0
            if self.hard_lighting:
                # Auto-exposure blows out bright LED core toward white!
                rgb = 0.32 * rgb + 0.68 * np.ones(3)
            rgba = [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0]

            # Top, bottom, left, right solid bars
            bars = [
                (pos + u_ax * (gr + tube), [gr + 2 * tube, tube, tube]),
                (pos - u_ax * (gr + tube), [gr + 2 * tube, tube, tube]),
                (pos - r_ax * (gr + tube), [tube, gr + 2 * tube, tube]),
                (pos + r_ax * (gr + tube), [tube, gr + 2 * tube, tube]),
            ]
            for bpos, bext in bars:
                self._add_box(bpos.tolist(), bext, rgba, quat_xyzw=q_gate, collide=True)
            # Dark tripod support legs below bottom bar
            bot_z = pos[2] - gr - tube
            if bot_z > 0.06:
                for side in (-1.0, 1.0):
                    lp = pos + r_ax * (side * gr * 0.85)
                    self._add_box([lp[0], lp[1], 0.5 * bot_z], [0.012, 0.012, 0.5 * bot_z],
                                  [0.18, 0.18, 0.20, 1.0], collide=False)

        # Tinywhoop rigid body (sphere/box collision matching 48 mm duct radius x 22 mm height)
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.048, height=0.024, physicsClientId=self.cid)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.048, length=0.024,
                                  rgbaColor=[0.12, 0.12, 0.14, 1.0], physicsClientId=self.cid)
        self.drone_id = p.createMultiBody(
            baseMass=self.mass,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[0, 0, 0.12],
            baseOrientation=[0, 0, 0, 1],
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            self.drone_id, -1,
            localInertiaDiagonal=[self.ixx, self.iyy, self.izz],
            linearDamping=0.0, angularDamping=0.0,
            physicsClientId=self.cid,
        )

    def set_state(self, pos, vel, quat_wxyz, omega):
        q_xyzw = [float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]), float(quat_wxyz[0])]
        p.resetBasePositionAndOrientation(self.drone_id, list(map(float, pos)), q_xyzw, physicsClientId=self.cid)
        p.resetBaseVelocity(self.drone_id, list(map(float, vel)), list(map(float, omega)), physicsClientId=self.cid)
        self.w_int[:] = 0.0
        self.prev_w = np.asarray(omega, dtype=np.float64).copy()
        self.m_thr[:] = 0.25 * self.mass * 9.81

    def get_state(self):
        pos, q_xyzw = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=self.cid)
        vel, w_world = p.getBaseVelocity(self.drone_id, physicsClientId=self.cid)
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        R = _quat_wxyz_to_R(q_wxyz)
        w_body = R.T @ np.asarray(w_world, dtype=np.float64)
        return np.asarray(pos, dtype=np.float64), np.asarray(vel, dtype=np.float64), q_wxyz, w_body

    def step_2ms(self, act: np.ndarray, twr_cap: float = 2.6, sag: float = 1.0) -> int:
        dt = 0.002
        pos, vel, q_wxyz, w_body = self.get_state()
        R = _quat_wxyz_to_R(q_wxyz)

        # Betaflight-style ACRO rate PID -> individual 4-rotor thrust commands
        w_des = np.clip(act[1:4], -1.0, 1.0) * 10.0
        err = w_des - w_body
        self.w_int = np.clip(self.w_int + err * dt, -0.35, 0.35)
        dw = (w_body - self.prev_w) / dt
        self.prev_w = w_body.copy()
        alpha_des = self.bf_kp * err + self.bf_ki * self.w_int - self.bf_kd * dw
        tau_des = np.array([self.ixx * alpha_des[0], self.iyy * alpha_des[1], self.izz * alpha_des[2]])

        t_hover = self.mass * 9.81
        t_hover_nom = t_hover * self.thr_scale_true * sag
        t_max = twr_cap * t_hover_nom
        u0 = float(np.clip(act[0], -1.0, 1.0))
        if u0 >= 0.0:
            t_tot = t_hover_nom + (u0 ** self.thr_gamma) * max(t_max - t_hover_nom, 0.01)
        else:
            t_tot = t_hover_nom * (1.0 + u0)
        t_tot = max(0.02 * t_hover, t_tot)

        # X-quad motor mixing (exact motor saturation)
        af = self.arm * 0.70710678
        dtx = tau_des[0] / (4.0 * af)
        dty = tau_des[1] / (4.0 * af)
        dtz = tau_des[2] / (4.0 * 0.006)
        t_cmd = np.array([
            0.25 * t_tot - dtx - dty - dtz,
            0.25 * t_tot - dtx + dty + dtz,
            0.25 * t_tot + dtx + dty - dtz,
            0.25 * t_tot + dtx - dty + dtz,
        ])
        t_cmd = np.clip(t_cmd, 0.005 * t_hover, 0.25 * t_max * 1.15)
        for m in range(4):
            tau_m = self.tau_up if t_cmd[m] >= self.m_thr[m] else self.tau_dn
            self.m_thr[m] += (t_cmd[m] - self.m_thr[m]) * min(1.0, dt / tau_m)

        f_thr = float(np.sum(self.m_thr))
        # Ground effect (Cheeseman-Bennett)
        z_eff = max(pos[2], 0.03)
        ge = min(1.22, 1.0 / max(0.82, 1.0 - (0.031 / (4.0 * z_eff)) ** 2))
        f_thr *= ge

        tx = af * ((self.m_thr[2] + self.m_thr[3]) - (self.m_thr[0] + self.m_thr[1]))
        ty = af * ((self.m_thr[1] + self.m_thr[2]) - (self.m_thr[0] + self.m_thr[3]))
        tz = 0.006 * (-self.m_thr[0] + self.m_thr[1] - self.m_thr[2] + self.m_thr[3])

        # Body-frame linear + quadratic aerodynamic drag + OU turbulence gusts
        v_body = R.T @ vel
        f_drag_b = -(self.drag_lin * v_body + self.drag_quad * v_body * np.abs(v_body))
        self.gust += (-self.gust / 0.6) * dt + math.sqrt(2.0 * dt / 0.6) * self.gust_std * self.rng.normal(size=3)

        f_world = R @ np.array([f_drag_b[0], f_drag_b[1], f_thr + f_drag_b[2]]) + self.gust
        tau_world = R @ np.array([tx, ty, tz])

        p.applyExternalForce(self.drone_id, -1, f_world.tolist(), pos.tolist(), p.WORLD_FRAME, physicsClientId=self.cid)
        p.applyExternalTorque(self.drone_id, -1, tau_world.tolist(), p.WORLD_FRAME, physicsClientId=self.cid)
        p.stepSimulation(physicsClientId=self.cid)
        return len(p.getContactPoints(bodyA=self.drone_id, physicsClientId=self.cid))

    def render_fpv(self, w_body: np.ndarray) -> np.ndarray:
        pos, _, q_wxyz, _ = self.get_state()
        R = _quat_wxyz_to_R(q_wxyz)

        # Apply true randomized camera mount (yaw, pitch, roll) matching body-FLU -> camera
        my, mp, mr = np.radians(self.cam_yaw_true), np.radians(self.cam_pitch_true), np.radians(self.cam_roll_true)
        cz, sz = math.cos(my), math.sin(my)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        # Body forward (+x) pitched UP by mp, body up (+z) pitched back by mp
        fwd_b = Rz.T @ np.array([math.cos(mp), 0.0, math.sin(mp)])
        up0_b = Rz.T @ np.array([-math.sin(mp), 0.0, math.cos(mp)])
        right0_b = np.cross(fwd_b, up0_b)
        up_b = math.cos(mr) * up0_b + math.sin(mr) * right0_b

        eye = pos + R @ np.array([0.025, 0.0, 0.015])
        target = eye + R @ fwd_b
        up_w = R @ up_b
        view = p.computeViewMatrix(eye.tolist(), target.tolist(), up_w.tolist())

        _, _, rgba, _, _ = p.getCameraImage(
            RENDER_W, RENDER_H, viewMatrix=view, projectionMatrix=self.proj_mat,
            lightDirection=self.light_dir,
            lightAmbientCoeff=0.88 if self.hard_lighting else 0.78,
            lightDiffuseCoeff=0.45 if self.hard_lighting else 0.35,
            lightSpecularCoeff=0.25,
            shadow=0,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.cid,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(RENDER_H, RENDER_W, 4)[:, :, :3]
        bgr = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_LINEAR)

        if self.analog_fx:
            # Analog 5.8 GHz NTSC noise, horizontal motion blur, scanlines, occasional RF snow
            blur = int(min(9, abs(w_body[2]) * 1.4))
            if blur >= 3:
                k = np.zeros((1, blur | 1), dtype=np.float32)
                k[0, :] = 1.0 / (blur | 1)
                bgr = cv2.filter2D(bgr, -1, k)
            if self.rng.random() < 0.035:
                noise = self.rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
                bgr = cv2.addWeighted(bgr, 0.35, noise, 0.65, 0)
            else:
                n_std = 9.0 if self.hard_lighting else 6.0
                bgr = np.clip(bgr.astype(np.float32) + self.rng.normal(0, n_std, bgr.shape), 0, 255).astype(np.uint8)
            bgr[::2] = (bgr[::2].astype(np.float32) * 0.92).astype(np.uint8)
        return bgr

    def render_spectator(self) -> np.ndarray:
        view = p.computeViewMatrix([-3.4, -2.9, 2.35], [0.2, 0.1, 1.0], [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(fov=60.0, aspect=ASPECT, nearVal=0.1, farVal=20.0)
        _, _, rgba, _, _ = p.getCameraImage(
            RENDER_W, RENDER_H, viewMatrix=view, projectionMatrix=proj,
            lightDirection=self.light_dir, shadow=0,
            renderer=p.ER_TINY_RENDERER, physicsClientId=self.cid,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(RENDER_H, RENDER_W, 4)[:, :, :3]
        return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_LINEAR)
