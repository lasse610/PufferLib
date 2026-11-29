"""Zero-shot BLIND Sim-to-MuJoCo transfer test in a furnished 3D OpenGL PBR apartment!

The ground station (detector + 30-state C EKF-SLAM + F_s3 MinGRU policy) knows NOTHING
about MuJoCo's hidden physics (asymmetric motor spin-up/down, anisotropic quadratic duct
drag, blade-flapping pitch-up moment, ground effect, gusts, throttle curve, Betaflight I-term,
solid 3D collisions) or PBR furniture/lighting — only the noisy tape-measured gate map and
nominal calibrated pinhole focal length (FX_NOM, FY_NOM).

Usage (from ground/):
    uv run python mujoco_sitl/run_mujoco.py --episodes 10 --save-frames /tmp/mujoco_fpv.png
"""

import argparse
import ctypes
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

GROUND = Path(__file__).resolve().parents[1]
REPO = GROUND.parent
sys.path.insert(0, str(GROUND))

from fpv_sitl.analog_render import GATE_BGR, TAN_HFOV2, TAN_VFOV2  # noqa: E402
from fpv_sitl.detector import GateCornerDetector  # noqa: E402
from mujoco_sitl.cnn_detector import CnnGateDetector  # noqa: E402
from mujoco_sitl.geo_detector import GeoGateDetector  # noqa: E402
from fpv_sitl.run_sitl import (  # noqa: E402
    _check_gate_cross,
    _gen_track,
    _load_ekf_lib,
    _quat_to_rpy,
    _rpy_to_quat,
)
from mujoco_sitl.world import FX_NOM, FY_NOM, H, W, MuJoCoWhoopWorld  # noqa: E402
from policy import Policy  # noqa: E402


def _px_to_ekf_norm(px_corners):
    """Convert MuJoCo 640x480 pinhole pixels -> normalized coords matching fpv_ekf.h."""
    xn = (px_corners[:, 0] - 0.5 * W) / FX_NOM
    yn = (px_corners[:, 1] - 0.5 * H) / FY_NOM
    u = xn / TAN_HFOV2
    v = yn / TAN_VFOV2
    return np.column_stack([u, v]).reshape(-1).astype(np.float32)


def run_mujoco_episode(seed, policy, ekf_lib, twr_cap=2.8, duration_s=12.0,
                       takeoff_s=1.5, crsf_hz=25.0, hard_lighting=False,
                       all_white_gates=False, monochrome=False, brutal_analog=False,
                       partition_wall=False, detector_kind="hsv", onnx_path=None,
                       cnn_thresh=0.26, save_snap=False):
    rng = np.random.default_rng(seed)
    room = (7.0, 6.0, 2.5)
    gates_true, gates_map = _gen_track(rng, room=room, map_pos_err=0.03, map_ang_err_deg=2.0, gate_roll_err_deg=1.5)

    world = MuJoCoWhoopWorld(
        gates_true, seed=int(seed + 3000), room=room,
        analog_fx=True, hard_lighting=hard_lighting,
        all_white_gates=all_white_gates, monochrome=monochrome,
        brutal_analog=brutal_analog, partition_wall=partition_wall,
    )
    if detector_kind == "geo":
        # Add realistic +-0.015 checkerboard lens-calibration residual when brutal_analog is on!
        d_est = (world.fisheye_D + np.array([rng.normal(0, 0.002), rng.normal(0, 0.001), 0.0, 0.0])) if (brutal_analog and getattr(world, "fisheye_D", None) is not None) else None
        detector = GeoGateDetector(onnx_path, conf_thresh=cnn_thresh, fisheye_D=d_est, fx=FX_NOM, fy=FY_NOM)
    elif detector_kind == "cnn":
        detector = CnnGateDetector(onnx_path, conf_thresh=cnn_thresh)
    else:
        detector = GateCornerDetector(k_nom=0.0, min_area_half=90, sat_min=110, val_min=120)

    # Spawn stationary on the apartment floor facing Gate 0
    g0 = 0
    for _ in range(12):
        g0 = int(rng.integers(0, len(gates_true)))
        gt = gates_true[g0]
        p0 = gt["pos"] - gt["normal"] * float(rng.uniform(1.3, 1.8)) + rng.uniform(-0.10, 0.10, 3)
        if abs(p0[0]) < 2.9 and abs(p0[1]) < 2.3 and 0.5 < p0[2] < 2.0:
            break
    hover_target = np.array([p0[0], p0[1], gates_map[g0]["pos"][2]], dtype=np.float64)
    p0 = np.array([p0[0], p0[1], 0.12], dtype=np.float64)
    to_g = gates_true[g0]["pos"] - p0
    yaw0 = float(np.arctan2(to_g[1], to_g[0]) + rng.uniform(-0.12, 0.12))
    q0 = _rpy_to_quat(0.0, 0.0, yaw0)
    world.set_state(p0, np.zeros(3), q0, np.zeros(3))

    # Ground station: 30-state C EKF-SLAM (given ONLY corrupted gates_map + nominal constants!)
    cam_delay_ticks = 4  # 40 ms
    crsf_delay_ticks = 2
    ekf = ekf_lib.ekf_api_new(1, 1, twr_cap, 10.0, 20.0, cam_delay_ticks, 1, 2, 0.015, crsf_delay_ticks)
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
    init_p = np.ascontiguousarray(p0 + rng.normal(0.0, 0.04, 3), dtype=np.float32)
    init_v = np.zeros(3, dtype=np.float32)
    init_rpy = np.ascontiguousarray([r0, pit0, y0 + rng.normal(0.0, 0.06)], dtype=np.float32)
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

    cam_queue, crsf_queue, elrs_queue = deque(), deque(), deque()
    yaw_drift_rate = float(rng.uniform(-0.04, 0.04))
    yaw_drift_acc = 0.0
    cmd_fc = np.zeros(4, dtype=np.float32)
    cmd_smooth = np.zeros(4, dtype=np.float32)

    min_takeoff_ticks = int(round(takeoff_s * 100.0))
    max_takeoff_ticks = int(round((takeoff_s + 1.0) * 100.0)) if takeoff_s > 0 else 0
    race_ticks = int(round(duration_s * 100.0))
    n_ticks = max_takeoff_ticks + race_ticks
    cam_phase = float(rng.uniform(0.0, 1.0))
    last_cam_fidx = -1
    crsf_div = max(1, int(round(100.0 / crsf_hz)))
    crsf_phase = int(rng.integers(0, crsf_div))
    prev_true_pos = p0.copy()
    yaw_hover_ref = float(np.arctan2(gates_map[g0]["pos"][1] - hover_target[1],
                                     gates_map[g0]["pos"][0] - hover_target[0]))
    z_int = 0.0
    cap_span = twr_cap - 1.0

    true_gate_idx = g0
    gates_passed = 0
    crash_reason = "timeout"
    ekf_errs, speeds, det_ms_list = [], [], []
    snaps_fpv, snaps_spec = [], []
    snap_targets = [60, 180, 300]
    in_race = (takeoff_s <= 0)
    race_start_tick = 0
    lock_streak = 0

    for tick in range(n_ticks):
        t_s = tick * 0.01
        if not in_race:
            # Real-world EKF-lock takeoff interlock: wait for hover height + converged EKF cov + fresh vision
            p_std = float(ekf_lib.ekf_api_pos_std(ekf))
            blind_st = int(ekf_lib.ekf_api_blind_steps(ekf))
            if tick >= min_takeoff_ticks and p_std < 0.16 and blind_st <= 4:
                lock_streak += 1
            else:
                lock_streak = 0
            if lock_streak >= 8 or tick >= max_takeoff_ticks:
                in_race = True
                race_start_tick = tick
                policy.reset()
        if in_race and (tick - race_start_tick) >= race_ticks:
            break
        if not in_race:
            frac = min(1.0, (tick + 1) / max(0.75 * min_takeoff_ticks, 1.0))
            z_ref = 0.12 + frac * (hover_target[2] - 0.12)
            pe = ekf_state[0:3] if tick > 0 else init_p
            ve = ekf_state[3:6] if tick > 0 else init_v
            re_, pit_e, yaw_e = (ekf_state[8], ekf_state[9], ekf_state[10]) if tick > 0 else (r0, pit0, y0)
            thr_scale = float(np.clip(ekf_state[7] if tick > 0 else 1.0, 0.70, 1.35))
            ze = z_ref - pe[2]
            z_int = float(np.clip(z_int + ze * 0.01, -0.35, 0.45))
            az_des = 5.5 * ze + 3.0 * z_int - 2.8 * ve[2] + (1.5 if tick < 15 else 0.0)
            t_ratio = np.clip((1.0 + az_des / 9.81) / thr_scale, 0.60, 1.85)
            a0 = (t_ratio - 1.0) / cap_span if t_ratio >= 1.0 else (t_ratio - 1.0)
            ex_w, ey_w = hover_target[0] - pe[0], hover_target[1] - pe[1]
            cy, sy = np.cos(yaw_e), np.sin(yaw_e)
            ex_b, ey_b = cy * ex_w + sy * ey_w, -sy * ex_w + cy * ey_w
            vx_b, vy_b = cy * ve[0] + sy * ve[1], -sy * ve[0] + cy * ve[1]
            mt = np.radians(12.0)
            p_des = float(np.clip((1.6 * ex_b - 1.4 * vx_b) / 9.81, -mt, mt))
            r_des = float(np.clip(-(1.6 * ey_b - 1.4 * vy_b) / 9.81, -mt, mt))
            dyaw = float(((yaw_hover_ref - yaw_e) + np.pi) % (2 * np.pi) - np.pi)
            act = np.clip([a0, 6.0 * (r_des - re_) / 10.0, 6.0 * (p_des - pit_e) / 10.0, 3.0 * dyaw / 10.0],
                          -1.0, 1.0).astype(np.float32)
        else:
            from fpv_sitl.run_sitl import build_policy_obs
            act = np.clip(policy.step(build_policy_obs(ekf_lib, ekf, obs, policy.obs_size))[0], -1.0, 1.0).astype(np.float32)

        elrs_queue.append((t_s + world.act_delay_ms * 1e-3, act.copy()))
        sag = world.sag_start + (world.sag_end - world.sag_start) * (tick / max(n_ticks, 1))

        crashed = False
        for sub in range(5):
            tsub = t_s + sub * 0.002
            while elrs_queue and elrs_queue[0][0] <= tsub + 1e-6:
                cmd_fc = elrs_queue.popleft()[1]
            cmd_smooth += (1.0 - np.exp(-0.002 / max(world.rc_tau, 1e-4))) * (cmd_fc - cmd_smooth)
            ncon = world.step_2ms(cmd_smooth, twr_cap=twr_cap, sag=sag)
            p_now, _, _, _ = world.get_state()
            if ncon > 0 and tick >= 25:
                # Real physical MuJoCo rigid-body collision with floor, wall, furniture, or gate bar!
                crash_reason = "contact"
                if p_now[2] < 0.08:
                    crash_reason = "floor"
                elif p_now[2] > room[2] - 0.10:
                    crash_reason = "ceiling"
                elif abs(p_now[0]) > 0.5 * room[0] - 0.12 or abs(p_now[1]) > 0.5 * room[1] - 0.12:
                    crash_reason = "wall/furn"
                else:
                    crash_reason = "gate_bar"
                crashed = True
                break
            res = _check_gate_cross(p_now, prev_true_pos, gates_true[true_gate_idx])
            prev_true_pos = p_now.copy()
            if res == 1:
                gates_passed += 1
                true_gate_idx = (true_gate_idx + 1) % ng
        if crashed:
            break

        p_true, v_true, q_true, w_true = world.get_state()
        if in_race:
            speeds.append(float(np.linalg.norm(v_true)))

        # 60 Hz OpenGL PBR + analog FPV frame capture -> delayed queue
        fidx = int(np.floor((tick + 1 + cam_phase) * 0.6))
        if fidx != last_cam_fidx:
            last_cam_fidx = fidx
            frame = world.render_fpv(w_true)
            cam_queue.append((tick + cam_delay_ticks, frame))

        # 25 Hz CRSF ATTITUDE telemetry -> delayed queue
        yaw_drift_acc += yaw_drift_rate * 0.01
        if ((tick + 1 + crsf_phase) % crsf_div) == 0:
            rt, pt, yt = _quat_to_rpy(q_true)
            crsf_queue.append((
                tick + crsf_delay_ticks,
                rt + float(0.026 * rng.normal()),
                pt + float(0.026 * rng.normal()),
                float(((yt + yaw_drift_acc + 0.015 * rng.normal()) + np.pi) % (2 * np.pi) - np.pi),
            ))
        while crsf_queue and crsf_queue[0][0] <= tick:
            _, cr, cp_, cy = crsf_queue.popleft()
            ekf_lib.ekf_api_push_crsf(ekf, cr, cp_, cy)

        # Deliver delayed analog frame -> real OpenCV detector -> re-normalize with MuJoCo FX/FY!
        has_cam = 0
        dets = []
        arrived_frame = None
        if cam_queue and cam_queue[0][0] <= tick:
            _, arrived_frame = cam_queue.popleft()
            has_cam = 1
            t0 = time.perf_counter()
            raw_dets = detector.detect(arrived_frame)
            det_ms_list.append((time.perf_counter() - t0) * 1e3)
            for _, val_d, cid_d, px_c in raw_dets:
                dets.append((_px_to_ekf_norm(px_c), val_d, cid_d, px_c))

        nq = len(dets)
        if nq > 0:
            q_uv = np.ascontiguousarray(np.concatenate([d[0] for d in dets]), dtype=np.float32)
            q_val = np.ascontiguousarray(np.concatenate([np.array(d[1], dtype=np.int32) for d in dets]))
            q_col = np.ascontiguousarray([d[2] for d in dets], dtype=np.int32)
            ekf_lib.ekf_api_step(
                ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), has_cam, nq,
                q_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                q_val.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                q_col.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ekf_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(ekf_gidx),
            )
        else:
            ekf_lib.ekf_api_step(
                ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), has_cam, 0,
                ctypes.POINTER(ctypes.c_float)(), ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)(),
                obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ekf_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(ekf_gidx),
            )

        perr = float(np.linalg.norm(ekf_state[0:3] - p_true))
        if in_race:
            ekf_errs.append(perr)

        rtick = (tick - race_start_tick) if in_race else -1
        if save_snap and arrived_frame is not None and snap_targets and rtick >= snap_targets[0]:
            snap_targets.pop(0)
            vis = arrived_frame.copy()
            for _, val_d, cid_d, px_c in dets:
                ipts = np.round(px_c).astype(np.int32)
                for k in range(4):
                    if val_d[k]:
                        cv2.circle(vis, (int(ipts[k, 0]), int(ipts[k, 1])), 6, (0, 255, 0), 2)
                cv2.polylines(vis, [ipts.reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
                cxy = ipts.mean(axis=0).astype(int)
                cv2.putText(vis, f"G{cid_d}", (int(cxy[0]) - 12, int(cxy[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, GATE_BGR[cid_d % len(GATE_BGR)], 2, cv2.LINE_AA)
            hud = f"MuJoCo FPV t={rtick*0.01:.1f}s gates={gates_passed} v={speeds[-1]:.1f}m/s ekf={perr*100:.1f}cm"
            cv2.rectangle(vis, (6, 6), (620, 34), (0, 0, 0), -1)
            cv2.putText(vis, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
            snaps_fpv.append(vis)
            spec = world.render_spectator()
            cv2.rectangle(spec, (6, 6), (420, 34), (0, 0, 0), -1)
            cv2.putText(spec, f"3rd-Person Apartment View (t={rtick*0.01:.1f}s, gates={gates_passed})",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
            snaps_spec.append(spec)

    ekf_lib.ekf_api_free(ekf)
    world.close()
    return {
        "seed": seed,
        "gates": gates_passed,
        "lap": gates_passed >= ng,
        "crash_reason": crash_reason,
        "speed": float(np.mean(speeds)) if speeds else 0.0,
        "ekf_err_cm": float(np.mean(ekf_errs) * 100.0) if ekf_errs else 0.0,
        "det_ms": float(np.mean(det_ms_list)) if det_ms_list else 0.0,
        "snaps_fpv": snaps_fpv,
        "snaps_spec": snaps_spec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(REPO / "checkpoints/drone/1795809781318/0000001499987968.bin"))
    ap.add_argument("--twr-cap", type=float, default=2.8)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--hard-lighting", action="store_true", help="bright sunlit apartment + blown-out white LED cores + colored posters/rugs")
    ap.add_argument("--all-white", action="store_true", help="ALL 6 gates identical pure white LEDs (zero color info!)")
    ap.add_argument("--monochrome", action="store_true", help="5.8 GHz colorburst dropout (pure B&W analog video!)")
    ap.add_argument("--brutal-analog", action="store_true", help="140-deg fisheye barrel distortion + 300 ms AGC auto-exposure lag")
    ap.add_argument("--partition-wall", action="store_true", help="solid interior room-divider wall creating real doorway occlusions")
    ap.add_argument("--detector", choices=["hsv", "cnn", "geo"], default="hsv")
    ap.add_argument("--onnx", default=str(Path(__file__).resolve().parent / "corner_net.onnx"))
    ap.add_argument("--cnn-thresh", type=float, default=0.26)
    ap.add_argument("--save-frames", default="/private/var/folders/c5/53f9jh794xb4gmr2mb02brsc0000gn/T/opencode/mujoco_fpv_frames.png")
    args = ap.parse_args()

    ekf_lib = _load_ekf_lib()
    policy = Policy.load(args.checkpoint)

    results = []
    best_snaps = None
    for k in range(args.episodes):
        r = run_mujoco_episode(args.seed0 + k, policy, ekf_lib, twr_cap=args.twr_cap,
                               duration_s=args.duration, hard_lighting=args.hard_lighting,
                               all_white_gates=args.all_white, monochrome=args.monochrome,
                               brutal_analog=args.brutal_analog, partition_wall=args.partition_wall,
                               detector_kind=args.detector, onnx_path=args.onnx,
                               cnn_thresh=args.cnn_thresh, save_snap=(best_snaps is None))
        if len(r["snaps_fpv"]) >= 3 and best_snaps is None:
            best_snaps = (r["snaps_fpv"][:3], r["snaps_spec"][:3])
        results.append(r)
        print(f"MuJoCo ep {k:2d} (seed {r['seed']}): gates={r['gates']:2d}  end={r['crash_reason']:10s}  "
              f"v={r['speed']:.2f}m/s  ekf={r['ekf_err_cm']:4.1f}cm  det={r['det_ms']:.2f}ms", flush=True)

    gates = [r["gates"] for r in results]
    laps = [r["lap"] for r in results]
    surv = [r["crash_reason"] == "timeout" for r in results]
    print(f"\n=== ZERO-SHOT BLIND SIM-TO-MUJOCO FURNISHED APARTMENT ({len(results)} rooms) ===")
    print(f"  Mean gates/ep:   {np.mean(gates):.2f}   (median {np.median(gates):.1f}, max {max(gates)})")
    print(f"  Full lap (>=6):  {100*np.mean(laps):.1f}%   Survived full {args.duration:.0f}s: {100*np.mean(surv):.1f}%")
    print(f"  Mean speed:      {np.mean([r['speed'] for r in results]):.2f} m/s")
    print(f"  Mean EKF error:  {np.mean([r['ekf_err_cm'] for r in results]):.1f} cm")
    print(f"  Detector speed:  {np.mean([r['det_ms'] for r in results]):.2f} ms/frame (CPU)")

    if best_snaps and args.save_frames:
        row1 = np.hstack(best_snaps[0])
        row2 = np.hstack(best_snaps[1])
        cv2.imwrite(args.save_frames, np.vstack([row1, row2]))
        print(f"  Saved 3D MuJoCo FPV + Spectator montage -> {args.save_frames}")


if __name__ == "__main__":
    main()
