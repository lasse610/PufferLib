"""Regression tests for every critical blocker caught by the adversarial sim-to-real audit."""

import ctypes
import math
import sys
from pathlib import Path

import numpy as np

GROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GROUND))

from betaflight_sitl.run_bf_mujoco import act_to_bf_aetr_us  # noqa: E402
from calibrate_map import _gate_corners_np, _project_uv, _rpy_to_R, calibrate_gate_map  # noqa: E402
from fpv_sitl.run_sitl import _load_ekf_lib  # noqa: E402
from run_fpv import SafetyController, load_track_config  # noqa: E402


def test_ekf_on_ground_no_underground_freefall_and_zero_gates_safe():
    lib = _load_ekf_lib()
    # Profile 2 = PROFILE_WHOOP65, obs_lag=12 (120 ms! Tests DRONE_MAX_LATENCY=16)
    ekf = lib.ekf_api_new(2, 2, 2.6, 10.0, 20.0, 12, 1, 2, 0.015, 5)
    # Zero gates must NEVER divide-by-zero / SIGFPE
    obs = np.zeros(23, dtype=np.float32)
    st = np.zeros(11, dtype=np.float32)
    gi = ctypes.c_int(0)
    act = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    lib.ekf_api_set_on_ground(ekf, 1, 0.02)
    lib.ekf_api_set_mount(ekf, 0.02, -0.01, 0.01)
    p0 = np.array([0.0, 0.0, 0.02], dtype=np.float32)
    v0 = np.zeros(3, dtype=np.float32)
    r0 = np.zeros(3, dtype=np.float32)
    lib.ekf_api_reset(ekf, p0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      v0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      r0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0)
    for _ in range(100):  # 1.0 s sitting disarmed on floor
        lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 0,
                         ctypes.POINTER(ctypes.c_float)(), ctypes.POINTER(ctypes.c_int)(),
                         ctypes.POINTER(ctypes.c_int)(),
                         obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(gi))
    assert abs(st[2] - 0.02) < 1e-4, f"EKF fell underground while disarmed: z={st[2]}"
    assert np.linalg.norm(st[3:6]) < 1e-4, f"EKF velocity drifted while on ground: v={st[3:6]}"
    assert abs(st[7] - 1.0) < 1e-4, f"EKF thrust_scale corrupted on ground: {st[7]}"
    lib.ekf_api_free(ekf)


def test_bf_throttle_mapping_65mm_whoop_no_ceiling_slam():
    # Real 65mm Air65 whoop hovering at 30% throttle (hover_throttle=0.30, gamma=2.0)
    ch_hover = act_to_bf_aetr_us(np.array([0.0, 0.0, 0.0, 0.0]), twr_cap=2.6,
                                 hover_throttle=0.30, gamma=2.0, min_idle=0.04, arm=True, angle_mode=True)
    # Expected u_stick = (0.30 - 0.04) / 0.96 = 0.2708 -> 1271 us (NOT 1600 us!)
    assert 1250.0 <= ch_hover[2] <= 1290.0, f"Hover throttle wrong for 65mm whoop: {ch_hover[2]}"
    assert ch_hover[4] == 1800.0  # ARMED
    assert ch_hover[5] == 1800.0  # ANGLE mode

    ch_acro = act_to_bf_aetr_us(np.array([0.0, 0.2, -0.2, 0.5]), twr_cap=2.6,
                                hover_throttle=0.30, gamma=2.0, arm=True, angle_mode=False)
    assert ch_acro[5] == 1000.0  # ACRO mode
    assert ch_acro[0] > 1500.0   # +roll right
    assert ch_acro[1] < 1500.0   # -pitch nose up
    assert ch_acro[3] < 1500.0   # +yaw FLU CCW -> stick left (< 1500)

    ch_disarm = act_to_bf_aetr_us(np.array([0.5, 0.0, 0.0, 0.0]), arm=False)
    assert ch_disarm[2] == 1000.0 and ch_disarm[4] == 1000.0


def test_calibrate_gate_map_accepts_unlabeled_geo_detections():
    rng = np.random.default_rng(7)
    gates_true = [
        {"pos": np.array([2.2, -0.7, 1.0]), "normal": np.array([1.0, 0.0, 0.0]), "radius": 0.35},
        {"pos": np.array([2.2,  0.7, 1.0]), "normal": np.array([1.0, 0.0, 0.0]), "radius": 0.35},
        {"pos": np.array([1.0,  1.6, 1.0]), "normal": np.array([0.0, 1.0, 0.0]), "radius": 0.35},
    ]
    # Corrupt initial tape-measured gate map by +-7 cm (zero-mean shift)
    gates_init = [
        {"pos": g["pos"] + rng.normal(0.0, 0.07, 3), "normal": g["normal"].copy(), "radius": 0.35}
        for g in gates_true
    ]
    mount_true = np.radians([2.0, -1.5, 1.0])
    walk_frames = []
    for k in range(32):
        # Walk along x in [-1.2, 0.4], y in [-0.6, 0.4] facing +X/+Y so 2-3 gates are visible together!
        pos = np.array([-1.0 + 1.2 * (k / 31.0), -0.5 + 0.9 * math.sin(k * 0.4), 0.75 + 0.15 * math.cos(k * 0.3)])
        yaw = 0.25 + 0.35 * math.sin(k * 0.3)
        R = _rpy_to_R(0.0, 0.0, yaw)
        dets = []
        for g in gates_true:
            cc = _gate_corners_np(g["pos"], g["normal"], g["radius"], 0.0)
            uvs = []
            for pt in cc:
                pr = _project_uv(pt, pos, R, math.radians(20.0), mount_true)
                if pr is None or abs(pr[0]) > 1.0 or abs(pr[1]) > 1.0:
                    uvs = []
                    break
                uvs.append(pr + rng.normal(0.0, 0.004, 2))
            if len(uvs) == 4:
                # CRITICAL: color_id = -1 (unlabeled GeoGateDetector output!)
                dets.append((np.asarray(uvs).reshape(-1), [1, 1, 1, 1], -1))
        if len(dets) >= 2:
            walk_frames.append({"crsf_rpy": (0.0, 0.0, yaw), "dets": dets, "pos_init": pos + rng.normal(0, 0.05, 3)})

    assert len(walk_frames) >= 12
    refined, est_mount = calibrate_gate_map(gates_init, walk_frames, n_iters=10, prior_pos_std=0.12)
    # Check relative pairwise gate-distance error (gauge-invariant!)
    def _rel_err(glist):
        errs = []
        for i in range(3):
            for j in range(i + 1, 3):
                errs.append(np.linalg.norm((glist[i]["pos"] - glist[j]["pos"]) - (gates_true[i]["pos"] - gates_true[j]["pos"])))
        return float(np.mean(errs))
    err_before = _rel_err(gates_init)
    err_after = _rel_err(refined)
    assert err_after < err_before * 0.50, f"Unlabeled BA failed to improve relative map: {err_before*100:.1f} -> {err_after*100:.1f} cm"
    assert abs(est_mount[1] - mount_true[1]) < math.radians(1.2)


def test_run_fpv_config_and_safety_controller_loads():
    cfg = load_track_config(GROUND / "fpv_track.example.json")
    assert len(cfg["gates"]) == 6 and len(cfg["obstacles"]) == 4
    lib = _load_ekf_lib()

    class _DummyPolicy:
        obs_size = 29
        def reset(self): pass
        def step(self, obs): return np.zeros(4, np.float32), 0.0

    ctrl = SafetyController(cfg, _DummyPolicy(), None, lib, None, dry_run=True)
    ctrl.close()
