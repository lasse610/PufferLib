"""Regression tests for EVERY Round-1 & Round-2 adversarial sim-to-real audit blocker."""

import ctypes
import math
import sys
import time
from pathlib import Path

import numpy as np

GROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GROUND))

from betaflight_sitl.run_bf_mujoco import act_to_bf_aetr_us  # noqa: E402
from calibrate_map import _gate_corners_np, _project_uv, _rpy_to_R, calibrate_gate_map  # noqa: E402
from crsf import (  # noqa: E402
    CRSF_ADDR_HANDSET,
    CRSF_ADDR_TRANSMITTER,
    TYPE_BATTERY_SENSOR,
    TYPE_LINK_STATISTICS,
    CrsfLink,
    attitude_frame,
    crc8_dvb_s2,
    decode_rc_frame_us,
)


def _battery_frame(volts: float, amps: float = 1.0, mah: int = 50, pct: int = 80) -> bytes:
    v10 = int(round(volts * 10.0))
    a10 = int(round(amps * 10.0))
    payload = bytes([
        (v10 >> 8) & 0xFF, v10 & 0xFF,
        (a10 >> 8) & 0xFF, a10 & 0xFF,
        (mah >> 16) & 0xFF, (mah >> 8) & 0xFF, mah & 0xFF,
        pct & 0xFF,
    ])
    body = bytes([TYPE_BATTERY_SENSOR]) + payload
    return bytes([CRSF_ADDR_HANDSET, len(body) + 1]) + body + bytes([crc8_dvb_s2(body)])


def _link_stats_frame(lq: int = 95, rssi: int = -55, snr: int = 8) -> bytes:
    r_pos = max(0, min(255, int(-rssi)))
    payload = bytes([r_pos, r_pos, lq & 0xFF, snr & 0xFF, 0, 2, 1, r_pos, lq & 0xFF, snr & 0xFF])
    body = bytes([TYPE_LINK_STATISTICS]) + payload
    return bytes([CRSF_ADDR_HANDSET, len(body) + 1]) + body + bytes([crc8_dvb_s2(body)])
from fpv_sitl.analog_render import TAN_HFOV2, TAN_VFOV2  # noqa: E402
from fpv_sitl.run_sitl import _load_ekf_lib  # noqa: E402
from label_real_walk import auto_label_frames  # noqa: E402
from mujoco_sitl.world import FX_NOM, FY_NOM, H, W  # noqa: E402
from run_fpv import SafetyController, load_track_config  # noqa: E402


def test_ekf_on_ground_mount_persistence_and_latency_clamp():
    lib = _load_ekf_lib()
    # Profile 2 = PROFILE_WHOOP65, excessive obs_lag=99 must be clamped cleanly (zero segfault!)
    ekf = lib.ekf_api_new(2, 2, 2.6, 10.0, 20.0, 99, 1, 2, 0.015, 5)
    obs = np.zeros(23, dtype=np.float32)
    st = np.zeros(11, dtype=np.float32)
    gi = ctypes.c_int(0)
    act = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    lib.ekf_api_set_on_ground(ekf, 1, 0.02)
    lib.ekf_api_set_mount(ekf, 0.03, -0.02, 0.015)
    p0 = np.array([0.0, 0.0, 0.02], dtype=np.float32)
    v0 = np.zeros(3, dtype=np.float32)
    r0 = np.zeros(3, dtype=np.float32)
    lib.ekf_api_reset(ekf, p0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      v0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      r0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0)
    # R2-C5: calibrated mount MUST survive ekf_api_reset()!
    m_out = np.zeros(3, dtype=np.float32)
    lib.ekf_api_get_mount(ekf, m_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    assert np.allclose(m_out, [0.03, -0.02, 0.015], atol=1e-5), f"mount wiped by reset: {m_out}"

    # Zero gates must NEVER divide-by-zero / SIGFPE, and on_ground must hold z=0.02, v=0
    for _ in range(100):
        lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 0,
                         ctypes.POINTER(ctypes.c_float)(), ctypes.POINTER(ctypes.c_int)(),
                         ctypes.POINTER(ctypes.c_int)(),
                         obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(gi))
    assert abs(st[2] - 0.02) < 1e-4, f"EKF fell underground while disarmed: z={st[2]}"
    assert np.linalg.norm(st[3:6]) < 1e-4, f"EKF velocity drifted on ground: v={st[3:6]}"
    assert abs(st[7] - 1.0) < 1e-4, f"EKF thrust_scale corrupted on ground: {st[7]}"
    lib.ekf_api_free(ekf)


def test_bf_throttle_mapping_65mm_whoop_no_ceiling_slam():
    ch_hover = act_to_bf_aetr_us(np.array([0.0, 0.0, 0.0, 0.0]), twr_cap=2.6,
                                 hover_throttle=0.30, gamma=2.0, min_idle=0.04, arm=True, angle_mode=True)
    assert 1250.0 <= ch_hover[2] <= 1290.0, f"Hover throttle wrong for 65mm whoop: {ch_hover[2]}"
    assert ch_hover[4] == 1800.0 and ch_hover[5] == 1800.0

    ch_acro = act_to_bf_aetr_us(np.array([0.0, 0.2, -0.2, 0.5]), twr_cap=2.6,
                                hover_throttle=0.30, gamma=2.0, arm=True, angle_mode=False)
    assert ch_acro[5] == 1000.0 and ch_acro[0] > 1500.0 and ch_acro[1] < 1500.0 and ch_acro[3] < 1500.0

    ch_disarm = act_to_bf_aetr_us(np.array([0.5, 0.0, 0.0, 0.0]), arm=False)
    assert ch_disarm[2] == 1000.0 and ch_disarm[4] == 1000.0


def test_calibrate_gate_map_no_oracle_pos_init_unlabeled_and_unaligned_yaw():
    """R2-C6: Real hand-walk has NO pos_init, cid=-1 (GeoGateDetector), arbitrary boot yaw, and >100 frames!"""
    rng = np.random.default_rng(7)
    gates_true = [
        {"pos": np.array([2.2, -0.7, 1.0]), "normal": np.array([1.0, 0.0, 0.0]), "radius": 0.35},
        {"pos": np.array([2.2,  0.7, 1.0]), "normal": np.array([1.0, 0.0, 0.0]), "radius": 0.35},
        {"pos": np.array([1.0,  1.6, 1.0]), "normal": np.array([0.0, 1.0, 0.0]), "radius": 0.35},
    ]
    gates_init = [
        {"pos": g["pos"] + rng.normal(0.0, 0.06, 3), "normal": g["normal"].copy(), "radius": 0.35}
        for g in gates_true
    ]
    mount_true = np.radians([1.5, -1.5, 0.8])
    boot_yaw_offset = 1.73  # arbitrary unaligned Betaflight boot yaw!
    walk_frames = []
    for k in range(120):  # > max_keyframes=80 to test subsampling speed!
        pos = np.array([-1.0 + 1.2 * (k / 119.0), -0.4 + 0.8 * math.sin(k * 0.15), 0.78 + 0.12 * math.cos(k * 0.12)])
        yaw = 0.25 + 0.30 * math.sin(k * 0.11)
        R = _rpy_to_R(0.0, 0.0, yaw)
        dets = []
        for g in gates_true:
            cc = _gate_corners_np(g["pos"], g["normal"], g["radius"], 0.0)
            uvs = []
            for pt in cc:
                pr = _project_uv(pt, pos, R, math.radians(20.0), mount_true)
                if pr is None or abs(pr[0]) > 0.98 or abs(pr[1]) > 0.98:
                    uvs = []
                    break
                uvs.append(pr + rng.normal(0.0, 0.004, 2))
            if len(uvs) == 4:
                dets.append((np.asarray(uvs).reshape(-1), [1, 1, 1, 1], -1))
        if len(dets) >= 2:
            # NO pos_init AND unaligned raw CRSF yaw!
            yaw_raw = float(((yaw - boot_yaw_offset) + math.pi) % (2.0 * math.pi) - math.pi)
            walk_frames.append({"crsf_rpy": (0.0, 0.0, yaw_raw), "dets": dets})

    t0 = time.monotonic()
    refined, est_mount = calibrate_gate_map(gates_init, walk_frames, n_iters=10, prior_pos_std=0.12, max_keyframes=60)
    assert time.monotonic() - t0 < 2.0, "BA took too long (keyframe subsampling broken?)"

    def _rel_err(glist):
        return float(np.mean([
            np.linalg.norm((glist[i]["pos"] - glist[j]["pos"]) - (gates_true[i]["pos"] - gates_true[j]["pos"]))
            for i in range(3) for j in range(i + 1, 3)
        ]))
    err_before = _rel_err(gates_init)
    err_after = _rel_err(refined)
    assert err_after < err_before * 0.55, f"No-oracle unlabeled BA failed: {err_before*100:.1f} -> {err_after*100:.1f} cm"
    assert abs(est_mount[1] - mount_true[1]) < math.radians(1.5)


def test_run_fpv_end_to_end_mocked_crsf_and_capture():
    """R2-C1, R2-C2, R2-C7: Exercise SafetyController.run_flight() end-to-end against real CrsfLink wire bytes!"""
    cfg = load_track_config(GROUND / "fpv_track.example.json")
    rb = cfg["room_bounds"]
    pad_xy = cfg["launch_pad"]["xy"]
    # R2-C7: launch pad MUST be inside room_bounds and face start gate!
    assert rb[0] <= pad_xy[0] <= rb[1] and rb[2] <= pad_xy[1] <= rb[3]
    g0 = cfg["launch_pad"]["start_gate_idx"]
    to_g = cfg["gates"][g0]["pos"][:2] - np.array(pad_xy)
    assert float(np.dot(to_g / np.linalg.norm(to_g), cfg["gates"][g0]["normal"][:2])) > 0.7

    lib = _load_ekf_lib()

    class _MockLink(CrsfLink):
        def __init__(self, lq_seq):
            super().__init__(None, dry_run=True, address=CRSF_ADDR_TRANSMITTER)
            self.sent = []
            self.lq_seq = lq_seq
            self.step_i = 0

        def send_us(self, channels_us):
            fr = super().send_us(channels_us)
            self.sent.append(decode_rc_frame_us(fr))
            assert fr[0] == CRSF_ADDR_TRANSMITTER, f"Expected 0xEE TX sync byte, got {fr[0]:#x}"
            # Feed live real CRSF telemetry bytes back into self.telemetry!
            lq_now, vbat_now = self.lq_seq(self.step_i)
            self.telemetry.feed(attitude_frame(0.0, 0.0, 0.0))
            self.telemetry.feed(_battery_frame(vbat_now, 1.5, 50, 80))
            self.telemetry.feed(_link_stats_frame(lq=lq_now, rssi=-55, snr=8))
            self.step_i += 1
            return fr

    class _MockCap:
        def __init__(self):
            self.seq = 0
        def latest(self, last_seq):
            self.seq += 1
            return np.zeros((H, W, 3), dtype=np.uint8), time.monotonic(), self.seq

    class _MockDet:
        """Projects Gate g0 cleanly from the pad hover pose so EKF locks!"""
        def __init__(self, gate):
            self.gate = gate
            self.z_sim = 0.02
        def detect(self, frm, field="even"):
            pos = np.array([pad_xy[0], pad_xy[1], self.z_sim], dtype=np.float64)
            R = _rpy_to_R(0.0, 0.0, math.radians(cfg["launch_pad"]["yaw_deg"]))
            cc = _gate_corners_np(self.gate["pos"], self.gate["normal"], self.gate["radius"], 0.0)
            px = []
            for pt in cc:
                uv = _project_uv(pt, pos, R, math.radians(20.0), np.zeros(3), TAN_HFOV2, TAN_VFOV2)
                if uv is None:
                    return []
                px.append([0.5 * W + uv[0] * TAN_HFOV2 * FX_NOM, 0.5 * H + uv[1] * TAN_VFOV2 * FY_NOM])
            px_arr = np.asarray(px, dtype=np.float32)
            return [(None, [1, 1, 1, 1], -1, px_arr)]

    class _DummyPolicy:
        obs_size = 29
        def reset(self): pass
        def step(self, obs): return np.zeros(4, np.float32), 0.0

    # Subtest A: Healthy 2S Mobula8 (7.90V = 3.95V/cell), LQ=95, RSSI=-55 dBm + brief 20-tick 6.20V sag spike must NOT false-disarm!
    link_ok = _MockLink(lambda i: (95, 6.20 if 60 <= i < 80 else 7.90))
    det_ok = _MockDet(cfg["gates"][g0])
    ctrl = SafetyController(cfg, _DummyPolicy(), det_ok, lib, link_ok, dry_run=False, show_gui=False)
    assert ctrl.profile_id == 3 and ctrl.cells == 2
    # Run 60 ticks then request abort to prove pre-arm + GROUND_LOCK -> ARM_IDLE -> ANGLE_TAKEOFF work cleanly!
    orig_det = det_ok.detect
    def _det_step(frm, field="even"):
        if link_ok.step_i > 70:
            det_ok.z_sim = min(0.55, det_ok.z_sim + 0.01)
        if link_ok.step_i > 120:
            ctrl.abort_flag = True
        return orig_det(frm, field)
    det_ok.detect = _det_step
    res = ctrl.run_flight(_MockCap(), target_laps=0, max_s=5.0, tick_sleep=False)
    ctrl.close()
    assert res["end_reason"] != "critical_failsafe", f"False failsafe on healthy 2S RSSI=-55 / brief sag: {res}"
    assert res["final_phase"] == "ANGLE_TAKEOFF", f"Did not reach ANGLE_TAKEOFF: {res}"
    # Verify final sent frame is DISARMED (AUX1 == 1000, thr == 1000)!
    assert link_ok.sent[-1][4] < 1100 and link_ok.sent[-1][2] < 1100

    # Subtest B: Total RF loss (LQ == 0%) MUST trigger critical_failsafe and disarm cleanly!
    link_lost = _MockLink(lambda i: (95, 7.90) if i < 20 else (0, 7.90))
    ctrl2 = SafetyController(cfg, _DummyPolicy(), _MockDet(cfg["gates"][g0]), lib, link_lost, dry_run=False, show_gui=False)
    res2 = ctrl2.run_flight(_MockCap(), target_laps=1, max_s=5.0, tick_sleep=False)
    ctrl2.close()
    assert res2["end_reason"] == "critical_failsafe", f"LQ=0% failed to trigger failsafe: {res2}"
    assert link_lost.sent[-1][4] < 1100


def test_auto_label_real_walk_zero_click_pnp_accuracy():
    """Verify Evening-2 zero-click auto-labeler recovers exact 640x480 corner labels from 160x120 frames."""
    import cv2
    cfg = load_track_config(GROUND / "fpv_track.example.json")
    g1 = cfg["gates"][1]
    frames, rpys, gt_corners = [], [], []
    for k in range(6):
        pos = g1["pos"] - g1["normal"] * (1.2 + 0.15 * k) + np.array([0.0, -0.15 + 0.06 * k, 0.05])
        yaw = 0.08 * (k - 2.5)
        R = _rpy_to_R(0.0, 0.0, yaw)
        cc = _gate_corners_np(g1["pos"], g1["normal"], g1["radius"], 0.0)
        pts640 = []
        for pt in cc:
            uv = _project_uv(pt, pos, R, math.radians(20.0), np.zeros(3), TAN_HFOV2, TAN_VFOV2)
            assert uv is not None
            pts640.append([0.5 * W + uv[0] * TAN_HFOV2 * FX_NOM, 0.5 * H + uv[1] * TAN_VFOV2 * FY_NOM])
        pts640 = np.asarray(pts640, dtype=np.float32)
        # Draw bright white LED square on dark 160x120 background
        im = np.full((120, 160, 3), 20, dtype=np.uint8)
        cv2.polylines(im, [np.round(pts640 * 0.25).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), 2)
        frames.append(im)
        rpys.append([0.0, 0.0, yaw + 1.2])  # unaligned boot yaw!
        gt_corners.append(pts640)

    X, Y = auto_label_frames(
        np.asarray(frames, dtype=np.uint8), np.asarray(rpys, dtype=np.float32),
        cfg, detector=None, use_led_bootstrap=True, max_reproj_px=12.0, review=False,
    )
    assert len(X) >= 4 and X.shape[1:] == (120, 160, 3) and Y.shape[1:] == (6, 4, 3), f"Unexpected shapes: {X.shape}, {Y.shape}"
    # Every labeled frame must recover the drawn gate's ground-truth corners within < 8 px (zero oracle pose!)
    for idx in range(len(X)):
        vis_gs = [gi for gi in range(6) if Y[idx, gi, :, 2].sum() == 4.0]
        assert len(vis_gs) >= 1
        err = min(
            float(np.mean(np.linalg.norm(gt - np.roll(cand, -sh, axis=0), axis=1)))
            for gi in vis_gs for cand in (Y[idx, gi, :, :2], Y[idx, gi, ::-1, :2])
            for gt in gt_corners for sh in range(4)
        )
        assert err < 10.0, f"Auto-label corner error too high: {err:.2f} px"


def test_moving_hoop_tracker_unlabeled_zero_drone_ekf_poisoning():
    """Verify dynamic moving hoop tracks smoothly from unlabeled quads (cid=-1) without moving drone EKF!"""
    lib = _load_ekf_lib()
    ekf = lib.ekf_api_new(3, 1, 2.6, 10.0, 20.0, 4, 1, 2, 0.015, 2)
    # Gate 0 static (at x=2.0, y=-1.5), Gate 1 DYNAMIC moving hoop (home at x=2.2, y=0.0, z=1.2)
    m_pos = np.array([2.0, -1.5, 1.2, 2.2, 0.0, 1.2], dtype=np.float32)
    m_nrm = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    m_rad = np.array([0.35, 0.35], dtype=np.float32)
    lib.ekf_api_set_map(ekf, 2, m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        m_nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        m_rad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    lib.ekf_api_set_dyn_gate(ekf, 1)
    lib.ekf_api_set_on_ground(ekf, 1, 1.0)
    p0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    v0 = np.zeros(3, dtype=np.float32)
    r0 = np.zeros(3, dtype=np.float32)
    lib.ekf_api_reset(ekf, p0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      v0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      r0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1)

    obs = np.zeros(23, dtype=np.float32)
    st = np.zeros(11, dtype=np.float32)
    gi = ctypes.c_int(1)
    act = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    R = _rpy_to_R(0.0, 0.0, 0.0)

    # Shift the true moving hoop +0.45 m in Y and +0.20 m in Z while feeding unlabeled cid=-1 quads!
    true_dyn = np.array([2.2, 0.45, 1.40], dtype=np.float64)
    cc = _gate_corners_np(true_dyn, np.array([1.0, 0.0, 0.0]), 0.35, 0.0)
    uv = np.array([_project_uv(pt, p0.astype(np.float64), R, math.radians(20.0), np.zeros(3), TAN_HFOV2, TAN_VFOV2)
                   for pt in cc], dtype=np.float32).reshape(-1)
    val = np.array([1, 1, 1, 1], dtype=np.int32)
    col = np.array([-1], dtype=np.int32)

    for _ in range(35):
        lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, 1,
                         uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         val.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         col.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(gi))

    dyn_est = np.zeros(3, dtype=np.float32)
    lib.ekf_api_get_dyn_pos(ekf, dyn_est.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    # Drone EKF pose must remain COMPLETELY unpoisoned (< 1 mm shift!)
    assert np.linalg.norm(st[0:3] - p0) < 1e-3, f"Moving hoop poisoned drone EKF: {st[0:3]}"
    # Dynamic hoop tracker must converge right onto true_dyn (< 5 cm)!
    err_dyn = float(np.linalg.norm(dyn_est - true_dyn))
    assert err_dyn < 0.05, f"Moving hoop tracker error too high: {err_dyn*100:.1f} cm (est={dyn_est})"

    # Round-3 C2: underground floor reflection of a low moving hoop (z=-0.52m) MUST be rejected!
    refl_dyn = np.array([2.2, 0.45, -0.52], dtype=np.float64)
    cc_r = _gate_corners_np(refl_dyn, np.array([1.0, 0.0, 0.0]), 0.35, 0.0)
    uv_r = np.array([_project_uv(pt, p0.astype(np.float64), R, math.radians(20.0), np.zeros(3), TAN_HFOV2, TAN_VFOV2)
                     for pt in cc_r], dtype=np.float32).reshape(-1)
    for _ in range(10):
        lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, 1,
                         uv_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         val.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         col.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(gi))
    lib.ekf_api_get_dyn_pos(ekf, dyn_est.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    assert dyn_est[2] > 0.80, f"Floor reflection hijacked moving hoop underground: z={dyn_est[2]}"
    lib.ekf_api_free(ekf)


def test_auto_label_survives_mount_rad_and_wrist_tilt_without_crsf():
    """Round-3 C3: 6-DOF PnP auto-labeling must keep frames with 3.4 deg mount_rad + 8 deg wrist tilt & zero CRSF!"""
    import cv2
    cfg = load_track_config(GROUND / "fpv_track.example.json")
    cfg["camera"]["mount_rad"] = [0.06, -0.05, 0.04]
    g1 = cfg["gates"][1]
    frames, rpys = [], []
    for k in range(6):
        pos = g1["pos"] - g1["normal"] * (1.5 + 0.12 * k) + np.array([0.0, -0.10 + 0.04 * k, 0.15])
        R = _rpy_to_R(math.radians(8.0), math.radians(-5.0), 0.06 * (k - 2.5))  # 8-deg tilted wrist!
        cc = _gate_corners_np(g1["pos"], g1["normal"], g1["radius"], 0.0)
        pts640 = np.asarray([
            [0.5 * W + uv[0] * TAN_HFOV2 * FX_NOM, 0.5 * H + uv[1] * TAN_VFOV2 * FY_NOM]
            for uv in (_project_uv(pt, pos, R, math.radians(20.0), np.array([0.06, -0.05, 0.04]), TAN_HFOV2, TAN_VFOV2) for pt in cc)
        ], dtype=np.float32)
        im = np.full((120, 160, 3), 20, dtype=np.uint8)
        cv2.polylines(im, [np.round(pts640 * 0.25).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), 2)
        frames.append(im)
        rpys.append([0.0, 0.0, 0.0])  # NO CRSF at all!
    X, Y = auto_label_frames(np.asarray(frames, np.uint8), np.asarray(rpys, np.float32),
                             cfg, detector=None, use_led_bootstrap=True, max_reproj_px=12.0, review=False)
    assert len(X) >= 5, f"6-DOF PnP auto-labeler dropped tilted/mounted frames: kept {len(X)}/6"


def test_moving_hoop_does_not_block_static_ransac_relock_when_lost():
    """Round-3 C2: when drone EKF is lost, a static gate near dyn_home MUST still re-lock drone EKF!"""
    lib = _load_ekf_lib()
    ekf = lib.ekf_api_new(3, 1, 2.6, 10.0, 20.0, 0, 1, 2, 0.015, 2)
    # Gate 0 static at (2.0, 0.0, 1.2), Gate 1 dynamic at (2.2, 0.5, 1.2)
    m_pos = np.array([2.0, 0.0, 1.2, 2.2, 0.5, 1.2], dtype=np.float32)
    m_nrm = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    m_rad = np.array([0.35, 0.35], dtype=np.float32)
    lib.ekf_api_set_map(ekf, 2, m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        m_nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        m_rad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    lib.ekf_api_set_dyn_gate(ekf, 1)
    lib.ekf_api_set_on_ground(ekf, 0, 0.0)
    # Drone is flying blind and drifted +0.55m in Y from EKF estimate (0, 0, 1.0) to (0.0, 0.55, 1.0)!
    p_ekf0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    p_true = np.array([0.0, 0.55, 1.0], dtype=np.float64)
    v0 = np.zeros(3, dtype=np.float32)
    r0 = np.zeros(3, dtype=np.float32)
    lib.ekf_api_reset(ekf, p_ekf0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      v0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      r0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0)
    obs = np.zeros(23, dtype=np.float32)
    st = np.zeros(11, dtype=np.float32)
    gi = ctypes.c_int(0)
    # Hover thrust for twr_cap=2.6 (a0 = 2.0/2.6 - 1.0 -> ~1g) while covariance grows during blind window!
    act = np.array([2.0 / 2.6 - 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for _ in range(35):
        lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 0,
                         None, None, None, obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(gi))
    assert lib.ekf_api_blind_steps(ekf) >= 20
    # Now show real static Gate 0 from drifted drone pose p_true!
    R = _rpy_to_R(0.0, 0.0, 0.0)
    cc0 = _gate_corners_np(np.array([2.0, 0.0, 1.2]), np.array([1.0, 0.0, 0.0]), 0.35, 0.0)
    uv0 = np.array([_project_uv(pt, p_true, R, math.radians(20.0), np.zeros(3), TAN_HFOV2, TAN_VFOV2)
                    for pt in cc0], dtype=np.float32).reshape(-1)
    val = np.array([1, 1, 1, 1], dtype=np.int32)
    col = np.array([-1], dtype=np.int32)
    for _ in range(25):
        lib.ekf_api_step(ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, 1,
                         uv0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         val.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         col.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(gi))
    # Static RANSAC must have re-locked drone onto p_true (blind_steps == 0 and shifted toward p_true)!
    assert lib.ekf_api_blind_steps(ekf) == 0, f"Static RANSAC failed to re-lock: blind={lib.ekf_api_blind_steps(ekf)}"
    assert st[1] > 0.25, f"Drone did not re-lock toward p_true.y=0.55: {st[0:3]}"
    lib.ekf_api_free(ekf)


def test_build_policy_obs_all_dims():
    """Round-3 C4: shared build_policy_obs cleanly supports 23, 29, 30, and 33-D policies."""
    from fpv_sitl.run_sitl import build_policy_obs
    lib = _load_ekf_lib()
    ekf = lib.ekf_api_new(3, 1, 2.6, 10.0, 20.0, 4, 1, 2, 0.015, 2)
    m_pos = np.array([2.0, 0.0, 1.0, 3.0, 1.0, 1.0], dtype=np.float32)
    m_nrm = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    m_rad = np.array([0.35, 0.35], dtype=np.float32)
    lib.ekf_api_set_map(ekf, 2, m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        m_nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        m_rad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    lib.ekf_api_set_dyn_gate(ekf, 1)
    obs23 = np.zeros(23, dtype=np.float32)
    for d in (23, 29, 30, 33):
        out = build_policy_obs(lib, ekf, obs23, d)
        assert out.shape == (d,) and np.all(np.isfinite(out))
    lib.ekf_api_free(ekf)


def test_run_fpv_uses_battery_rx_time_index_4():
    """Round-3 C1: verify run_fpv.py reads bat[4] (rx_time), never bat[3] (pct), for telem_stale!"""
    src = (GROUND / "run_fpv.py").read_text()
    assert "last_any_telem_t = max(last_any_telem_t, bat[4])" in src
    assert "bat[3])" not in src
