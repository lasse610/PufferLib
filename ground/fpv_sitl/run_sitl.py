"""End-to-end Rendered Analog 640x480 FPV SITL for autonomous indoor gate racing.

Chains EVERY real-world component with ZERO shortcuts:
  C Plant (2 ms RK4 + Betaflight I-term + iterm_relax + battery sag + RC smoothing + ELRS 250 Hz)
    -> 640x480 60 Hz Analog NTSC Renderer (40 ms delayed, fisheye, crooked mount, floor reflections,
       windows/lamps/fake-gate clutter, bloom, motion blur, interlacing, chroma bleed, RF static)
    -> Real <2 ms OpenCV RGB Gate-Corner Detector (pure pixels, zero ground truth!)
    -> Real C 35-state EKF-SLAM + RANSAC consensus + EKF-triggered gate switch (libfpv_ekf.so)
    -> Real MinGRU Policy (ground/policy.py loading F_s3 checkpoint)
    -> back to Virtual Betaflight + C Plant!

Usage (from ground/):
    uv run python fpv_sitl/run_sitl.py --episodes 12 --save-frames /tmp/fpv_sitl_frames.png
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

GROUND = Path(__file__).resolve().parents[1]
REPO = GROUND.parent
sys.path.insert(0, str(GROUND))

from fpv_sitl.analog_render import (  # noqa: E402
    AnalogFpvRenderer,
    GATE_BGR,
    gate_axes,
    gate_corners,
    project_points_world,
    quat_to_R,
)
from fpv_sitl.detector import GateCornerDetector  # noqa: E402
from policy import Policy  # noqa: E402
from sitl.sim import Plant  # noqa: E402


def _load_ekf_lib():
    src = Path(__file__).resolve().parent / "ekf_wrap.c"
    deps = [src, REPO / "ocean/drone/fpv_ekf.h", REPO / "ocean/drone/physics.h",
            REPO / "ocean/drone/dronelib.h"]
    lib = Path(__file__).resolve().parent / "build" / "libfpv_ekf.so"
    if not lib.exists() or lib.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        lib.parent.mkdir(exist_ok=True)
        tmp = lib.with_name(f"libfpv_ekf.{os.getpid()}.so")
        subprocess.run(
            ["cc", "-O2", "-shared", "-fPIC", "-w", f"-I{REPO / 'ocean/drone'}",
             str(src), "-lm", "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, lib)
    so = ctypes.CDLL(str(lib))
    f, i, p = ctypes.c_float, ctypes.c_int, ctypes.c_void_p
    fp, ip = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    so.ekf_api_new.argtypes = [i, i, f, f, f, i, i, i, f, i]
    so.ekf_api_new.restype = p
    so.ekf_api_free.argtypes = [p]
    so.ekf_api_set_map.argtypes = [p, i, fp, fp, fp]
    so.ekf_api_set_obstacles.argtypes = [p, i, fp]
    so.ekf_api_set_room.argtypes = [p, f, f, f, f, f, f]
    so.ekf_api_set_on_ground.argtypes = [p, i, f]
    so.ekf_api_set_mount.argtypes = [p, f, f, f]
    so.ekf_api_get_mount.argtypes = [p, fp]
    so.ekf_api_set_action_mode.argtypes = [p, i]
    so.ekf_api_get_prox6.argtypes = [p, fp]
    so.ekf_api_get_slot_narrow.argtypes = [p]
    so.ekf_api_get_slot_narrow.restype = f
    so.ekf_api_set_dyn_gate.argtypes = [p, i]
    so.ekf_api_set_obs_lag.argtypes = [p, i]
    so.ekf_api_get_dyn_pos.argtypes = [p, fp]
    so.ekf_api_get_dyn_vel_body.argtypes = [p, fp]
    so.ekf_api_reset.argtypes = [p, fp, fp, fp, i]
    so.ekf_api_push_crsf.argtypes = [p, f, f, f]
    so.ekf_api_pos_std.argtypes = [p]
    so.ekf_api_pos_std.restype = f
    so.ekf_api_blind_steps.argtypes = [p]
    so.ekf_api_blind_steps.restype = i
    so.ekf_api_get_obs.argtypes = [p, fp]
    so.ekf_api_step.argtypes = [p, fp, i, i, fp, ip, ip, fp, fp, ip]
    return so


def build_policy_obs(ekf_lib, ekf, obs23: np.ndarray, obs_size: int) -> np.ndarray:
    """Assemble exact 23 / 29 / 30 / 33-D policy observation from libfpv_ekf.so."""
    if obs_size <= 23:
        return obs23
    prox6 = np.zeros(6, dtype=np.float32)
    ekf_lib.ekf_api_get_prox6(ekf, prox6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    if obs_size == 29:
        return np.concatenate([obs23, prox6])
    sn = np.array([float(ekf_lib.ekf_api_get_slot_narrow(ekf))], dtype=np.float32)
    if obs_size == 30:
        return np.concatenate([obs23, prox6, sn])
    gvb = np.zeros(3, dtype=np.float32)
    ekf_lib.ekf_api_get_dyn_vel_body(ekf, gvb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return np.concatenate([obs23, prox6, sn, gvb])


def _quat_to_rpy(q):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    pitch = float(-np.arcsin(np.clip(r20, -1.0, 1.0)))
    roll = float(np.arctan2(r21, r22))
    yaw = float(np.arctan2(r10, r00))
    return roll, pitch, yaw


def _rpy_to_quat(r, p, y):
    cr, sr = np.cos(0.5 * r), np.sin(0.5 * r)
    cp, sp = np.cos(0.5 * p), np.sin(0.5 * p)
    cy, sy = np.cos(0.5 * y), np.sin(0.5 * y)
    return np.array([
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    ], dtype=np.float64)


def _gen_track(rng, room=(7.0, 6.0, 2.5), num_gates=6, radius=0.35,
               map_pos_err=0.03, map_ang_err_deg=2.0, gate_roll_err_deg=1.5):
    rx_max = 0.5 * room[0] - 0.65 - radius
    ry_max = 0.5 * room[1] - 0.65 - radius
    rx = rng.uniform(0.68 * rx_max, 0.94 * rx_max)
    ry = rng.uniform(0.68 * ry_max, 0.94 * ry_max)
    dir_sign = 1.0 if rng.random() < 0.5 else -1.0
    theta0 = rng.uniform(0.0, 2.0 * np.pi)
    z_lo, z_hi = radius + 0.30, room[2] - radius - 0.35

    gates_true = []
    for k in range(num_gates):
        ang = theta0 + dir_sign * (2.0 * np.pi * k / num_gates + rng.uniform(-0.16, 0.16))
        rs = rng.uniform(0.82, 1.04)
        gx = float(np.clip(rx * rs * np.cos(ang), -rx_max, rx_max))
        gy = float(np.clip(ry * rs * np.sin(ang), -ry_max, ry_max))
        gz = float(rng.uniform(z_lo, z_hi))
        gates_true.append({
            "pos": np.array([gx, gy, gz], dtype=np.float64),
            "radius": radius,
            "roll": float(np.radians(gate_roll_err_deg) * rng.normal()),
        })

    for k in range(num_gates):
        prev_p = gates_true[(k - 1) % num_gates]["pos"]
        next_p = gates_true[(k + 1) % num_gates]["pos"]
        t = next_p - prev_p
        t = t / max(np.linalg.norm(t), 1e-5)
        t[2] = np.clip(t[2], -0.20, 0.20)
        gates_true[k]["normal"] = t / np.linalg.norm(t)

    gates_map = []
    for g in gates_true:
        mp = g["pos"] + rng.normal(0.0, map_pos_err, 3)
        a = np.radians(map_ang_err_deg)
        dy, dt = a * rng.normal(), a * rng.normal()
        cy, sy = np.cos(dy), np.sin(dy)
        n = g["normal"]
        mn = np.array([cy * n[0] - sy * n[1], sy * n[0] + cy * n[1], n[2] + dt])
        mn /= np.linalg.norm(mn)
        gates_map.append({"pos": mp, "normal": mn, "radius": radius, "roll": 0.0})
    return gates_true, gates_map


def _check_gate_cross(pos, prev_pos, gate):
    n = gate["normal"]
    pd = float(np.dot(prev_pos - gate["pos"], n))
    nd = float(np.dot(pos - gate["pos"], n))
    valid = pd < 0.0 and nd >= 0.0
    wrong = pd > 0.0 and nd <= 0.0
    if not (valid or wrong):
        return 0
    d = pos - prev_pos
    denom = float(np.dot(n, d))
    if abs(denom) < 1e-9:
        return 0
    hit = prev_pos + (-pd / denom) * d
    rel = hit - gate["pos"]
    r_ax, u_ax = gate_axes(n, gate.get("roll", 0.0))
    lx, ly = abs(float(np.dot(rel, r_ax))), abs(float(np.dot(rel, u_ax)))
    clear = gate["radius"] - 0.05
    outer = gate["radius"] + 0.14
    if valid and lx < clear and ly < clear:
        return 1
    if lx < outer and ly < outer:
        return -1
    return 0


def run_episode(seed, policy, ekf_lib, duration_s=15.0, crsf_hz=25.0,
                crsf_delay_ticks=2, cam_delay_ticks=4, takeoff_s=0.0, save_snap=False):
    rng = np.random.default_rng(seed)
    room = (7.0, 6.0, 2.5)
    gates_true, gates_map = _gen_track(rng, room=room)

    # Randomized real hardware (Virtual Betaflight + battery sag + RC smoothing + crooked camera)
    dr = float(rng.uniform(0.0, 0.10))
    kp = 60.0 * float(rng.uniform(0.85, 1.15))
    kd = 1.0 * float(rng.uniform(0.85, 1.15))
    ki = kp * float(rng.uniform(6.0, 12.0))  # real Betaflight I-term!
    plant = Plant(profile=1, dr=dr, seed=int(seed + 1000), max_rate=10.0,
                  kp=kp, kd=kd, ki=ki, i_limit=0.3, relax_hz=15.0)
    sag_start = float(rng.uniform(0.90, 1.05))
    sag_end = sag_start - float(rng.uniform(0.0, 0.05))
    rc_tau = float(rng.uniform(0.004, 0.014))
    act_delay_ms = float(rng.uniform(10.0, 20.0))

    # Realistic camera imperfections (true != nominal!)
    cam_pitch_true = 20.0 + float(rng.uniform(-2.5, 2.5))
    mount_yaw_true = float(rng.normal(0.0, 1.5))
    mount_roll_true = float(rng.normal(0.0, 1.5))
    k_nom = -0.12
    k_true = k_nom + float(rng.normal(0.0, 0.015))
    renderer = AnalogFpvRenderer(
        room_size=room, cam_pitch_deg=cam_pitch_true, mount_yaw_deg=mount_yaw_true,
        mount_roll_deg=mount_roll_true, k_dist_true=k_true, reflect_strength=0.45,
        noise_sigma=12.0, blur_scale=1.0, glitch_prob=0.05, seed=int(seed + 2000),
    )
    detector = GateCornerDetector(k_nom=k_nom)

    # Spawn safely in front of gate 0
    g0 = 0
    for _ in range(12):
        g0 = int(rng.integers(0, len(gates_true)))
        gt = gates_true[g0]
        p0 = gt["pos"] - gt["normal"] * float(rng.uniform(1.3, 1.8)) + rng.uniform(-0.12, 0.12, 3)
        if abs(p0[0]) < 0.5 * room[0] - 0.5 and abs(p0[1]) < 0.5 * room[1] - 0.5 and 0.5 < p0[2] < room[2] - 0.5:
            break
    hover_target = np.array([p0[0], p0[1], gates_map[g0]["pos"][2]], dtype=np.float64)
    if takeoff_s > 0.0:
        # Realistic apartment floor start: stationary on the floor facing Gate 0!
        p0 = np.array([p0[0], p0[1], 0.10], dtype=np.float64)
    to_g = gates_true[g0]["pos"] - p0
    yaw0 = float(np.arctan2(to_g[1], to_g[0]) + rng.uniform(-0.15 if takeoff_s > 0 else -0.22,
                                                            0.15 if takeoff_s > 0 else 0.22))
    q0 = _rpy_to_quat(0.0 if takeoff_s > 0 else float(rng.uniform(-0.10, 0.10)),
                      0.0 if takeoff_s > 0 else float(rng.uniform(-0.10, 0.10)), yaw0)
    st0 = plant.state()
    st0[0:3] = p0
    st0[3:6] = np.zeros(3) if takeoff_s > 0 else rng.normal(0.0, 0.15, 3)
    st0[6:10] = q0
    st0[10:13] = np.zeros(3) if takeoff_s > 0 else rng.normal(0.0, 0.2, 3)
    plant.set_state(st0)

    # Create real C 35-state EKF-SLAM (given ONLY corrupted gates_map and nominal cam params!)
    ekf = ekf_lib.ekf_api_new(1, 1, 2.8, 10.0, 20.0, cam_delay_ticks, 1, 2, 0.015, crsf_delay_ticks)
    ng = len(gates_map)
    m_pos = np.ascontiguousarray(np.array([g["pos"] for g in gates_map], dtype=np.float32).ravel())
    m_nrm = np.ascontiguousarray(np.array([g["normal"] for g in gates_map], dtype=np.float32).ravel())
    m_rad = np.ascontiguousarray(np.array([g["radius"] for g in gates_map], dtype=np.float32))
    ekf_lib.ekf_api_set_map(
        ekf, ng,
        m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_rad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    r0, pit0, y0 = _quat_to_rpy(q0)
    init_p = np.ascontiguousarray(p0 + rng.normal(0.0, 0.05, 3), dtype=np.float32)
    init_v = np.ascontiguousarray(st0[3:6] + rng.normal(0.0, 0.10, 3), dtype=np.float32)
    init_rpy = np.ascontiguousarray([r0, pit0, y0 + rng.normal(0.0, 0.07)], dtype=np.float32)
    ekf_lib.ekf_api_reset(
        ekf,
        init_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        init_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        init_rpy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        g0,
    )

    policy.reset()
    obs = np.zeros(23, dtype=np.float32)
    ekf_state = np.zeros(11, dtype=np.float32)
    ekf_gidx = ctypes.c_int(g0)
    ekf_lib.ekf_api_get_obs(ekf, obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    # Delayed queues: 60 Hz camera frames (cam_delay_ticks * 10 ms), CRSF packets, ELRS commands
    cam_queue = deque()
    crsf_queue = deque()
    elrs_queue = deque()
    yaw_drift_rate = float(rng.uniform(-0.045, 0.045))
    yaw_drift_acc = 0.0

    # Plant thrust cap mapping: policy action a[0] in [-1, 1] maps to 0..2.8 g (while plant is uncapped ~3.8 g)
    twr_phys = plant.twr
    cmd_sent = np.zeros(4, dtype=np.float32)
    cmd_fc = np.zeros(4, dtype=np.float32)
    cmd_smooth = np.zeros(4, dtype=np.float32)

    true_gate_idx = g0
    gates_passed = 0
    crash_reason = "timeout"
    ekf_errs, speeds, det_ms_list, corner_px_errs = [], [], [], []
    snaps = []

    takeoff_ticks = int(round(takeoff_s * 100.0))
    n_ticks = takeoff_ticks + int(round(duration_s * 100.0))
    cam_phase = float(rng.uniform(0.0, 1.0))
    last_cam_fidx = -1
    crsf_div = max(1, int(round(100.0 / crsf_hz)))
    crsf_phase = int(rng.integers(0, crsf_div))
    prev_true_pos = p0.copy()
    yaw_hover_ref = float(np.arctan2(gates_map[g0]["pos"][1] - hover_target[1],
                                     gates_map[g0]["pos"][0] - hover_target[0]))

    # Vertical integral for scripted takeoff (handles low-battery sag smoothly without sinking!)
    z_int = 0.0

    for tick in range(n_ticks):
        t_s = tick * 0.01
        if tick == takeoff_ticks and takeoff_ticks > 0:
            policy.reset()
        # 1. Scripted EKF-only ANGLE-mode takeoff hover -> seamless handover to F_s3 ACRO!
        if tick < takeoff_ticks:
            frac = min(1.0, (tick + 1) / max(0.75 * takeoff_ticks, 1.0))
            z_ref = 0.12 + frac * (hover_target[2] - 0.12)
            pe = ekf_state[0:3] if tick > 0 else init_p
            ve = ekf_state[3:6] if tick > 0 else init_v
            re_, pit_e, yaw_e = (ekf_state[8], ekf_state[9], ekf_state[10]) if tick > 0 else (r0, pit0, y0)
            thr_scale = float(np.clip(ekf_state[7] if tick > 0 else 1.0, 0.70, 1.35))
            z_err = z_ref - pe[2]
            z_int = float(np.clip(z_int + z_err * 0.01, -0.35, 0.45))
            # Vertical PID -> thrust ratio (compensated by online EKF thrust_scale)
            az_des = 5.5 * z_err + 3.0 * z_int - 2.8 * ve[2] + (1.5 if tick < 15 else 0.0)
            t_ratio = np.clip((1.0 + az_des / 9.81) / thr_scale, 0.60, 1.85)
            a0 = (t_ratio - 1.0) / 1.8 if t_ratio >= 1.0 else (t_ratio - 1.0)
            # Horizontal PD in yaw-aligned frame -> gentle tilt <= 12 deg -> body rates
            ex_w = hover_target[0] - pe[0]
            ey_w = hover_target[1] - pe[1]
            cy, sy = np.cos(yaw_e), np.sin(yaw_e)
            ex_b = cy * ex_w + sy * ey_w
            ey_b = -sy * ex_w + cy * ey_w
            vx_b = cy * ve[0] + sy * ve[1]
            vy_b = -sy * ve[0] + cy * ve[1]
            max_tilt = np.radians(12.0)
            pitch_des = float(np.clip((1.6 * ex_b - 1.4 * vx_b) / 9.81, -max_tilt, max_tilt))
            roll_des = float(np.clip(-(1.6 * ey_b - 1.4 * vy_b) / 9.81, -max_tilt, max_tilt))
            dyaw = float(((yaw_hover_ref - yaw_e) + np.pi) % (2 * np.pi) - np.pi)
            act = np.clip([
                a0,
                6.0 * (roll_des - re_) / 10.0,
                6.0 * (pitch_des - pit_e) / 10.0,
                3.0 * dyaw / 10.0,
            ], -1.0, 1.0).astype(np.float32)
        else:
            act_raw, _ = policy.step(build_policy_obs(ekf_lib, ekf, obs, policy.obs_size))
            act = np.clip(act_raw, -1.0, 1.0).astype(np.float32)
        cmd_sent = act.copy()
        elrs_queue.append((t_s + act_delay_ms * 1e-3, act.copy()))

        # 2. Step C plant 5 x 2 ms = 10 ms with battery sag + ELRS arrival + RC smoothing
        sag = sag_start + (sag_end - sag_start) * (tick / max(n_ticks, 1))
        plant.set_thrust_scale(sag)
        crashed = False
        for sub in range(5):
            tsub = t_s + sub * 0.002
            while elrs_queue and elrs_queue[0][0] <= tsub + 1e-6:
                cmd_fc = elrs_queue.popleft()[1]
            alpha_rc = 1.0 - np.exp(-0.002 / max(rc_tau, 1e-4))
            cmd_smooth += alpha_rc * (cmd_fc - cmd_smooth)
            # Map policy collective (capped 2.8 g) to uncapped plant collective [-1, 1]
            a_plant = cmd_smooth.copy()
            if a_plant[0] >= 0.0:
                t_req = 1.0 + a_plant[0] * (2.8 - 1.0)
                a_plant[0] = (t_req - 1.0) / max(twr_phys - 1.0, 0.1)
            plant.step(a_plant, 1)

            st = plant.state()
            p_now = st[0:3]
            if p_now[2] < 0.05:
                if tick < 25 and takeoff_ticks > 0:
                    # Resting on the floor during initial motor spool-up (clamp z >= 0.05, vz >= 0)
                    st[2] = 0.05
                    if st[5] < 0.0:
                        st[5] = 0.0
                    plant.set_state(st)
                    p_now = st[0:3]
                else:
                    crash_reason, crashed = "floor", True
                    break
            if p_now[2] > room[2] - 0.05:
                crash_reason, crashed = "ceiling", True
                break
            if abs(p_now[0]) > 0.5 * room[0] - 0.05 or abs(p_now[1]) > 0.5 * room[1] - 0.05:
                crash_reason, crashed = "wall", True
                break
            res = _check_gate_cross(p_now, prev_true_pos, gates_true[true_gate_idx])
            prev_true_pos = p_now.copy()
            if res == 1:
                gates_passed += 1
                true_gate_idx = (true_gate_idx + 1) % ng
            elif res == -1:
                crash_reason, crashed = "gate_frame", True
                break
        if crashed:
            break

        st = plant.state()
        p_true, v_true, q_true, w_true = st[0:3], st[3:6], st[6:10], st[10:13]
        if tick >= takeoff_ticks:
            speeds.append(float(np.linalg.norm(v_true)))

        # 3. Sample 60 Hz real rendered analog 640x480 frame -> push into delayed video buffer
        fidx = int(np.floor((tick + 1 + cam_phase) * 0.6))
        if fidx != last_cam_fidx:
            last_cam_fidx = fidx
            frame = renderer.render(p_true, q_true, w_true, gates_true)
            cam_queue.append((tick + cam_delay_ticks, frame, p_true.copy(), q_true.copy()))

        # 4. Sample CRSF ATTITUDE telemetry -> push into delayed telemetry buffer
        yaw_drift_acc += yaw_drift_rate * 0.01
        if ((tick + 1 + crsf_phase) % crsf_div) == 0:
            rt, pt, yt = _quat_to_rpy(q_true)
            crsf_queue.append((
                tick + crsf_delay_ticks,
                rt + float(0.026 * rng.normal()),
                pt + float(0.026 * rng.normal()),
                float(((yt + yaw_drift_acc + 0.015 * rng.normal()) + np.pi) % (2 * np.pi) - np.pi),
            ))

        # 5. Deliver any CRSF packet that arrived on this tick
        while crsf_queue and crsf_queue[0][0] <= tick:
            _, cr, cp_, cy = crsf_queue.popleft()
            ekf_lib.ekf_api_push_crsf(ekf, cr, cp_, cy)

        # 6. Deliver any delayed analog video frame -> run REAL OpenCV corner detector!
        has_cam = 0
        dets = []
        arrived_frame = None
        if cam_queue and cam_queue[0][0] <= tick:
            _, arrived_frame, fp_cap, fq_cap = cam_queue.popleft()
            has_cam = 1
            t0 = time.perf_counter()
            dets = detector.detect(arrived_frame)
            det_ms_list.append((time.perf_counter() - t0) * 1e3)
            # Measure real corner pixel accuracy against true undistorted corners (diag only!)
            R_cap = quat_to_R(fq_cap)
            for uv_d, val_d, cid_d, _ in dets:
                if 0 <= cid_d < ng:
                    cc = gate_corners(gates_true[cid_d]["pos"], gates_true[cid_d]["normal"],
                                      gates_true[cid_d]["radius"], gates_true[cid_d]["roll"])
                    px_t, cz_t = project_points_world(cc, fp_cap, R_cap, np.radians(cam_pitch_true),
                                                      np.radians(mount_yaw_true), np.radians(mount_roll_true), 0.0)
                    if np.all(cz_t > 0.15):
                        uv_t = np.column_stack([px_t[:, 0] / 320.0 - 1.0, px_t[:, 1] / 240.0 - 1.0])
                        # Match each valid detected corner to closest true corner of that gate
                        pts_d = uv_d.reshape(4, 2)
                        for k in range(4):
                            if val_d[k]:
                                dpx = np.min(np.hypot((uv_t[:, 0] - pts_d[k, 0]) * 320.0,
                                                      (uv_t[:, 1] - pts_d[k, 1]) * 240.0))
                                if dpx < 40.0:
                                    corner_px_errs.append(float(dpx))

        nq = len(dets)
        if nq > 0:
            q_uv = np.ascontiguousarray(np.concatenate([d[0] for d in dets]), dtype=np.float32)
            q_val = np.ascontiguousarray(np.concatenate([np.array(d[1], dtype=np.int32) for d in dets]))
            q_col = np.ascontiguousarray([d[2] for d in dets], dtype=np.int32)
            uv_ptr = q_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            val_ptr = q_val.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            col_ptr = q_col.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        else:
            uv_ptr = ctypes.POINTER(ctypes.c_float)()
            val_ptr = ctypes.POINTER(ctypes.c_int)()
            col_ptr = ctypes.POINTER(ctypes.c_int)()

        # 7. Step REAL C 35-state EKF-SLAM!
        ekf_lib.ekf_api_step(
            ekf,
            cmd_sent.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            has_cam, nq, uv_ptr, val_ptr, col_ptr,
            obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ekf_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(ekf_gidx),
        )
        perr = float(np.linalg.norm(ekf_state[0:3] - p_true))
        if tick >= takeoff_ticks:
            ekf_errs.append(perr)

        # Save a few visual snapshots mid-flight
        rtick = tick - takeoff_ticks
        if save_snap and arrived_frame is not None and rtick in (80, 180, 320, 480, 680, 900):
            vis = arrived_frame.copy()
            for _, val_d, cid_d, px_c in dets:
                col_b = GATE_BGR[cid_d % len(GATE_BGR)]
                ipts = np.round(px_c).astype(np.int32)
                for k in range(4):
                    if val_d[k]:
                        cv2.circle(vis, (int(ipts[k, 0]), int(ipts[k, 1])), 6, (0, 255, 0), 2)
                cv2.polylines(vis, [ipts.reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
                cxy = ipts.mean(axis=0).astype(int)
                cv2.putText(vis, f"G{cid_d}", (int(cxy[0]) - 12, int(cxy[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col_b, 2, cv2.LINE_AA)
            hud = f"t={t_s:.1f}s gates={gates_passed} v={speeds[-1]:.1f}m/s ekf={perr*100:.1f}cm det={det_ms_list[-1]:.2f}ms"
            cv2.rectangle(vis, (6, 6), (620, 34), (0, 0, 0), -1)
            cv2.putText(vis, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
            snaps.append(vis)

    ekf_lib.ekf_api_free(ekf)
    plant.close()
    return {
        "seed": seed,
        "gates": gates_passed,
        "lap": gates_passed >= ng,
        "crash_reason": crash_reason,
        "speed": float(np.mean(speeds)) if speeds else 0.0,
        "ekf_err_cm": float(np.mean(ekf_errs) * 100.0) if ekf_errs else 0.0,
        "ekf_max_cm": float(np.max(ekf_errs) * 100.0) if ekf_errs else 0.0,
        "det_ms": float(np.mean(det_ms_list)) if det_ms_list else 0.0,
        "corner_px_med": float(np.median(corner_px_errs)) if corner_px_errs else float("nan"),
        "snaps": snaps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(REPO / "checkpoints/drone/1795809781318/0000001499987968.bin"))
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--crsf-hz", type=float, default=25.0)
    ap.add_argument("--takeoff-s", type=float, default=0.0, help="scripted floor takeoff hover (s) before ACRO handover")
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--save-frames", default="/tmp/fpv_sitl_frames.png")
    args = ap.parse_args()

    ekf_lib = _load_ekf_lib()
    policy = Policy.load(args.checkpoint)

    results = []
    saved_snaps = []
    for k in range(args.episodes):
        r = run_episode(args.seed0 + k, policy, ekf_lib, duration_s=args.duration,
                        crsf_hz=args.crsf_hz, takeoff_s=args.takeoff_s, save_snap=(len(saved_snaps) < 6))
        if len(r["snaps"]) >= 4 and len(saved_snaps) < 6:
            saved_snaps = r["snaps"][:6]
        results.append(r)
        print(f"ep {k:2d} (seed {r['seed']}): gates={r['gates']:2d}  end={r['crash_reason']:10s}  "
              f"v={r['speed']:.2f}m/s  ekf={r['ekf_err_cm']:4.1f}cm (max {r['ekf_max_cm']:4.0f}cm)  "
              f"det={r['det_ms']:.2f}ms  px_err={r['corner_px_med']:.1f}px", flush=True)

    gates = [r["gates"] for r in results]
    laps = [r["lap"] for r in results]
    surv = [r["crash_reason"] == "timeout" for r in results]
    print(f"\n=== RENDERED ANALOG 640x480 FPV SITL SUMMARY ({len(results)} unseen tracks, CRSF {args.crsf_hz:.0f} Hz) ===")
    print(f"  Mean gates/ep:   {np.mean(gates):.2f}   (median {np.median(gates):.1f}, max {max(gates)})")
    print(f"  Full lap (>=6):  {100*np.mean(laps):.1f}%   Survived full {args.duration:.0f}s: {100*np.mean(surv):.1f}%")
    print(f"  Mean speed:      {np.mean([r['speed'] for r in results]):.2f} m/s")
    print(f"  Mean EKF error:  {np.mean([r['ekf_err_cm'] for r in results]):.1f} cm")
    print(f"  Detector speed:  {np.mean([r['det_ms'] for r in results]):.2f} ms/frame (CPU!)")
    print(f"  Corner px error: {np.nanmedian([r['corner_px_med'] for r in results]):.2f} px median")

    if saved_snaps and args.save_frames:
        while len(saved_snaps) < 6:
            saved_snaps.append(np.zeros_like(saved_snaps[0]))
        row1 = np.hstack(saved_snaps[:3])
        row2 = np.hstack(saved_snaps[3:6])
        grid = np.vstack([row1, row2])
        cv2.imwrite(args.save_frames, grid)
        print(f"  Saved visual montage -> {args.save_frames}")


if __name__ == "__main__":
    main()
