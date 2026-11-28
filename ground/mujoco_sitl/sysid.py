"""100% Blind System Identification from MuJoCo (or real tinywhoop!) EKF flight logs.

Reads ONLY deployable ground-station signals (EKF pos/vel/rpy + sent CTBR commands —
ZERO ground truth from MuJoCo!) and fits:
  1. Effective hover thrust ratio (s_thr)
  2. Effective linear drag (b_drag) and quadratic duct drag (b_drag2)
  3. Prints the exact fitted values to feed into ocean/drone retraining (and compares
     against MuJoCo's hidden true params ONLY at the very end as an audit check!).
"""

import ctypes
import sys
from collections import deque
from pathlib import Path

import numpy as np

GROUND = Path(__file__).resolve().parents[1]
REPO = GROUND.parent
sys.path.insert(0, str(GROUND))

from fpv_sitl.detector import GateCornerDetector  # noqa: E402
from fpv_sitl.run_sitl import (  # noqa: E402
    _gen_track,
    _load_ekf_lib,
    _quat_to_rpy,
    _rpy_to_quat,
)
from mujoco_sitl.run_mujoco import _px_to_ekf_norm  # noqa: E402
from mujoco_sitl.world import MuJoCoWhoopWorld  # noqa: E402
from policy import Policy  # noqa: E402


def _rpy_to_z_axis(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        cy * sp * cr + sy * sr,
        sy * sp * cr - cy * sr,
        cp * cr,
    ])


def run_blind_sysid(seeds=(7006, 7009, 7000)):
    ekf_lib = _load_ekf_lib()
    policy = Policy.load(str(REPO / "checkpoints/drone/1795809781318/0000001499987968.bin"))

    A_rows, b_rows = [], []
    true_cd2s, true_b1s = [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        room = (7.0, 6.0, 2.5)
        gates_true, gates_map = _gen_track(rng, room=room, map_pos_err=0.03, map_ang_err_deg=2.0, gate_roll_err_deg=1.5)
        world = MuJoCoWhoopWorld(gates_true, seed=int(seed + 3000), room=room, analog_fx=True)
        true_cd2s.append(world.cd2_xy)
        true_b1s.append(world.b_drag_lin)
        detector = GateCornerDetector(k_nom=0.0, min_area_half=90, sat_min=110, val_min=120)

        g0 = 0
        for _ in range(12):
            g0 = int(rng.integers(0, len(gates_true)))
            gt = gates_true[g0]
            p0 = gt["pos"] - gt["normal"] * float(rng.uniform(1.3, 1.8)) + rng.uniform(-0.10, 0.10, 3)
            if abs(p0[0]) < 2.9 and abs(p0[1]) < 2.3 and 0.5 < p0[2] < 2.0:
                break
        hover_t = np.array([p0[0], p0[1], gates_map[g0]["pos"][2]], dtype=np.float64)
        p0 = np.array([p0[0], p0[1], 0.12], dtype=np.float64)
        to_g = gates_true[g0]["pos"] - p0
        yaw0 = float(np.arctan2(to_g[1], to_g[0]) + rng.uniform(-0.12, 0.12))
        q0 = _rpy_to_quat(0.0, 0.0, yaw0)
        world.set_state(p0, np.zeros(3), q0, np.zeros(3))

        ekf = ekf_lib.ekf_api_new(1, 1, 2.8, 10.0, 20.0, 4, 1, 2, 0.015, 2)
        m_pos = np.ascontiguousarray(np.array([g["pos"] for g in gates_map], np.float32).ravel())
        m_nrm = np.ascontiguousarray(np.array([g["normal"] for g in gates_map], np.float32).ravel())
        m_rad = np.ascontiguousarray(np.array([g["radius"] for g in gates_map], np.float32))
        ekf_lib.ekf_api_set_map(ekf, 6, m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                m_nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                m_rad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        r0, pit0, y0 = _quat_to_rpy(q0)
        ip = np.ascontiguousarray(p0 + rng.normal(0, 0.04, 3), np.float32)
        iv = np.zeros(3, np.float32)
        irpy = np.ascontiguousarray([r0, pit0, y0 + rng.normal(0, 0.06)], np.float32)
        ekf_lib.ekf_api_reset(ekf, ip.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              iv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              irpy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), g0)
        policy.reset()
        obs = np.zeros(23, np.float32)
        es = np.zeros(11, np.float32)
        eg = ctypes.c_int(g0)
        ekf_lib.ekf_api_get_obs(ekf, obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

        cam_q, crsf_q, elrs_q = deque(), deque(), deque()
        yd = float(rng.uniform(-0.04, 0.04))
        yda = 0.0
        cmd_fc = np.zeros(4, np.float32)
        cmd_sm = np.zeros(4, np.float32)
        cph = float(rng.uniform(0, 1))
        lf = -1
        crph = int(rng.integers(0, 4))
        z_int = 0.0
        to_ticks = 150
        yaw_ref = float(np.arctan2(gates_map[g0]["pos"][1] - hover_t[1], gates_map[g0]["pos"][0] - hover_t[0]))

        # Log ONLY blind ground-station signals: EKF vel, EKF rpy, sent throttle
        log_v, log_rpy, log_a0 = [], [], []
        for tick in range(to_ticks + 600):
            t_s = tick * 0.01
            if tick == to_ticks:
                policy.reset()
            if tick < to_ticks:
                frac = min(1.0, (tick + 1) / (0.75 * to_ticks))
                zr = 0.12 + frac * (hover_t[2] - 0.12)
                pe = es[0:3] if tick > 0 else ip
                ve = es[3:6] if tick > 0 else iv
                re_, pite, yawe = (es[8], es[9], es[10]) if tick > 0 else (r0, pit0, y0)
                ts = float(np.clip(es[7] if tick > 0 else 1.0, 0.70, 1.35))
                ze = zr - pe[2]
                z_int = float(np.clip(z_int + ze * 0.01, -0.35, 0.45))
                tr = np.clip((1.0 + (5.5 * ze + 3.0 * z_int - 2.8 * ve[2] + (1.5 if tick < 15 else 0.0)) / 9.81) / ts, 0.60, 1.85)
                a0 = (tr - 1.0) / 1.8 if tr >= 1.0 else (tr - 1.0)
                exw, eyw = hover_t[0] - pe[0], hover_t[1] - pe[1]
                cy, sy = np.cos(yawe), np.sin(yawe)
                exb, eyb = cy * exw + sy * eyw, -sy * exw + cy * eyw
                vxb, vyb = cy * ve[0] + sy * ve[1], -sy * ve[0] + cy * ve[1]
                mt = np.radians(12.0)
                pd = float(np.clip((1.6 * exb - 1.4 * vxb) / 9.81, -mt, mt))
                rd = float(np.clip(-(1.6 * eyb - 1.4 * vyb) / 9.81, -mt, mt))
                dy = float(((yaw_ref - yawe) + np.pi) % (2 * np.pi) - np.pi)
                act = np.clip([a0, 6 * (rd - re_) / 10, 6 * (pd - pite) / 10, 3 * dy / 10], -1, 1).astype(np.float32)
            else:
                act = np.clip(policy.step(obs)[0], -1, 1).astype(np.float32)
            elrs_q.append((t_s + world.act_delay_ms * 1e-3, act.copy()))
            sag = world.sag_start + (world.sag_end - world.sag_start) * (tick / 750.0)
            crashed = False
            for sub in range(5):
                tsub = t_s + sub * 0.002
                while elrs_q and elrs_q[0][0] <= tsub + 1e-6:
                    cmd_fc = elrs_q.popleft()[1]
                cmd_sm += (1 - np.exp(-0.002 / max(world.rc_tau, 1e-4))) * (cmd_fc - cmd_sm)
                ncon = world.step_2ms(cmd_sm, twr_cap=2.8, sag=sag)
                if ncon > 0 and tick >= 25:
                    crashed = True
                    break
            if crashed:
                break
            pt, vt, qt, wt = world.get_state()
            fidx = int(np.floor((tick + 1 + cph) * 0.6))
            if fidx != lf:
                lf = fidx
                cam_q.append((tick + 4, world.render_fpv(wt)))
            yda += yd * 0.01
            if ((tick + 1 + crph) % 4) == 0:
                rt, ptt, yt = _quat_to_rpy(qt)
                crsf_q.append((tick + 2, rt + 0.026 * rng.normal(), ptt + 0.026 * rng.normal(),
                               ((yt + yda + 0.015 * rng.normal() + np.pi) % (2 * np.pi)) - np.pi))
            while crsf_q and crsf_q[0][0] <= tick:
                _, cr, cp_, cy = crsf_q.popleft()
                ekf_lib.ekf_api_push_crsf(ekf, cr, cp_, cy)
            hc = 0
            dets = []
            if cam_q and cam_q[0][0] <= tick:
                hc = 1
                for _, vd, cd, pxc in detector.detect(cam_q.popleft()[1]):
                    dets.append((_px_to_ekf_norm(pxc), vd, cd))
            nq = len(dets)
            if nq:
                quv = np.ascontiguousarray(np.concatenate([d[0] for d in dets]), np.float32)
                qvl = np.ascontiguousarray(np.concatenate([np.array(d[1], np.int32) for d in dets]))
                qcl = np.ascontiguousarray([d[2] for d in dets], np.int32)
                ekf_lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, nq,
                                     quv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                     qvl.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                     qcl.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                     obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                     es.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(eg))
            else:
                ekf_lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, 0,
                                     ctypes.POINTER(ctypes.c_float)(), ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)(),
                                     obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                     es.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(eg))
            if tick >= to_ticks + 20:
                log_v.append(es[3:6].copy())
                log_rpy.append(es[8:11].copy())
                log_a0.append(float(act[0]))

        ekf_lib.ekf_api_free(ekf)
        world.close()

        # Fit blind dynamics model on smoothed EKF velocity finite-differences:
        # a_est + g = s_thr * (z_b * f_nom) - (b1/m_nom) * v - (b2/m_nom) * |v| * v
        if len(log_v) > 40:
            V = np.array(log_v)
            RPY = np.array(log_rpy)
            A0 = np.array(log_a0)
            # 5-tick central difference for clean acceleration (50 ms window)
            for t in range(5, len(V) - 5):
                a_est = (V[t + 2] - V[t - 2]) / 0.04
                v_t = V[t]
                vm = float(np.linalg.norm(v_t))
                if vm < 0.8:
                    continue
                # Account for ~30 ms command + motor lag
                a0_lag = 0.5 * (A0[t - 3] + A0[t - 2])
                f_nom = 9.81 * (1.0 + a0_lag * 1.8 if a0_lag >= 0 else 1.0 + a0_lag)
                zb = _rpy_to_z_axis(*RPY[t])
                y_vec = a_est + np.array([0.0, 0.0, 9.81])
                for axis in range(3):
                    A_rows.append([zb[axis] * f_nom, -v_t[axis] / 0.030, -(vm * v_t[axis]) / 0.030])
                    b_rows.append(y_vec[axis])

    A = np.array(A_rows)
    b = np.array(b_rows)
    theta, *_ = np.linalg.lstsq(A, b, rcond=None)
    s_thr, b1_est, b2_est = theta
    print(f"=== BLIND SYS-ID FROM EKF LOGS ONLY ({len(A_rows)//3} flight samples) ===")
    print(f"  Fitted thrust scale:   {s_thr:.3f}")
    print(f"  Fitted linear drag b1: {b1_est:.4f} N/(m/s)   (audit true mean: {np.mean(true_b1s):.4f})")
    print(f"  Fitted quad drag b2:   {b2_est:.5f} N/(m/s)^2 (audit true mean: {np.mean(true_cd2s):.5f})")


if __name__ == "__main__":
    run_blind_sysid()
