"""Real-Hardware €200 Autonomous Indoor FPV Tinywhoop Ground Station.

Wires the exact validated simulation stack to real hardware on CPU (< 5 ms/tick):
  - Non-blocking threaded 5.8 GHz USB analog capture (60 fps or 30 fps dual-field 480i unpacking)
  - Calibrated equidistant cv2.fisheye undistortion + color-agnostic CornerNet-Geo (cv2.dnn ONNX)
  - Deployable C 16-state SO(3) ES-EKF + 29-D static room-obstacle SDF (libfpv_ekf.so)
  - 100 KB MinGRU RL policy (ground/policy.py, auto-detects 23-D or 29-D)
  - Physical hover_throttle/gamma stick mapping + full-duplex USB-C CRSF (0xEE TX, 921600 baud)
  - Safe mission state machine:
      GROUND_LOCK -> ARM_IDLE (150ms @ 1000us) -> ANGLE_TAKEOFF -> MODE_SWITCH (60ms)
      -> ACRO_RACE -> MODE_SWITCH_LAND (60ms) -> BRAKE_RETURN -> ANGLE_LANDING -> DISARMED
  - Signal-safe disarm-first shutdown, unconditional SPACE kill switch, debounced 1S sag failsafes.

Usage (from ground/):
  1. Bench test (PROPS OFF — verifies CRSF sticks, 0x1E/0x08/0x14 telemetry, capture FPS & detector):
       uv run python run_fpv.py --track fpv_track.example.json --crsf-port /dev/cu.usbserial-* --bench
  2. Measure true analog capture latency (ms):
       uv run python run_fpv.py --track fpv_track.example.json --measure-latency
  3. Calibrate real 160-deg C03 fisheye camera (equidistant cv2.fisheye, 9x6 checkerboard):
       uv run python run_fpv.py --track fpv_track.example.json --calibrate-fisheye my_room.json
  4. 25-second props-off hand-walk gate & mount calibration:
       uv run python run_fpv.py --track my_room.json --crsf-port /dev/cu.usbserial-* --calibrate-walk my_room_cal.json
  5. Autonomous flight (hands off!):
       uv run python run_fpv.py --track my_room_cal.json --checkpoint ../checkpoints/... --crsf-port /dev/cu.usbserial-* --fly
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

GROUND = Path(__file__).resolve().parent
sys.path.insert(0, str(GROUND))

from betaflight_sitl.run_bf_mujoco import act_to_bf_aetr_us  # noqa: E402
from calibrate_map import calibrate_gate_map  # noqa: E402
from crsf import CRSF_ADDR_TRANSMITTER, CrsfLink  # noqa: E402
from fpv_sitl.analog_render import TAN_HFOV2, TAN_VFOV2  # noqa: E402
from fpv_sitl.run_sitl import _load_ekf_lib  # noqa: E402
from hud import DigitalTwinHUD  # noqa: E402
from mujoco_sitl.cnn_detector import CnnGateDetector  # noqa: E402
from mujoco_sitl.geo_detector import GeoGateDetector  # noqa: E402
from mujoco_sitl.world import FX_NOM, FY_NOM, H, W  # noqa: E402
from policy import Policy  # noqa: E402


def _px_to_ekf_norm(px_corners: np.ndarray) -> np.ndarray:
    xn = (px_corners[:, 0] - 0.5 * W) / FX_NOM
    yn = (px_corners[:, 1] - 0.5 * H) / FY_NOM
    return np.column_stack([xn / TAN_HFOV2, yn / TAN_VFOV2]).reshape(-1).astype(np.float32)


class AnalogCaptureThread:
    """Dedicated non-blocking USB capture reader so V4L2/AVFoundation hiccups never stall 100 Hz CRSF."""

    def __init__(self, device: int | str = 0, width: int = 640, height: int = 480, fps: int = 60):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts: float = 0.0
        self._seq: int = 0
        self._stop = False
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None

    def start(self):
        self._cap = cv2.VideoCapture(self.device)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open analog capture device: {self.device}")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        assert self._cap is not None
        while not self._stop:
            ok, frm = self._cap.read()
            if not ok or frm is None:
                time.sleep(0.002)
                continue
            if frm.shape[1] != W or frm.shape[0] != H:
                frm = cv2.resize(frm, (W, H), interpolation=cv2.INTER_LINEAR)
            ts = time.monotonic()
            with self._lock:
                self._frame = frm
                self._ts = ts
                self._seq += 1

    def latest(self, last_seq: int) -> tuple[np.ndarray | None, float, int]:
        with self._lock:
            if self._seq == last_seq or self._frame is None:
                return None, self._ts, last_seq
            return self._frame.copy(), self._ts, self._seq

    def stop(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()


def load_track_config(path: str | Path) -> dict:
    with open(path, "r") as f:
        cfg = json.load(f)
    for g in cfg["gates"]:
        g["pos"] = np.asarray(g["pos"], dtype=np.float64)
        nrm = np.asarray(g["normal"], dtype=np.float64)
        g["normal"] = nrm / max(float(np.linalg.norm(nrm)), 1e-6)
        g["radius"] = float(g.get("radius", 0.35))
    return cfg


def build_detector(cfg: dict, detector_kind: str, onnx_path: str, thresh: float):
    cam = cfg.get("camera", {})
    fisheye_D = cam.get("fisheye_D", None)
    K_in = cam.get("K_in", None)
    if detector_kind == "geo":
        return GeoGateDetector(
            onnx_path, conf_thresh=thresh,
            fisheye_D=fisheye_D, fx=FX_NOM, fy=FY_NOM,
            K_in=K_in,
        )
    return CnnGateDetector(onnx_path, conf_thresh=thresh)


def calibrate_fisheye_camera(cfg: dict, out_path: str, device: int | str = 0,
                             cols: int = 9, rows: int = 6, square_m: float = 0.025,
                             target_frames: int = 25):
    """Capture 9x6 checkerboard frames through the REAL 5.8 GHz VTX -> UVC receiver chain
    and fit an equidistant cv2.fisheye (K_in, fisheye_D) model matching GeoGateDetector."""
    cap = AnalogCaptureThread(device=device)
    cap.start()
    objp = np.zeros((1, cols * rows, 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    objpoints, imgpoints = [], []
    seq = 0
    last_cap_t = 0.0
    print(f"Show a {cols}x{rows} checkerboard across all corners of the 5.8G FPV frame "
          f"(SPACE=grab, Q=solve, auto-grabs every 0.8s up to {target_frames} frames)...")
    try:
        while len(objpoints) < target_frames:
            frm, _, seq2 = cap.latest(seq)
            if frm is not None:
                seq = seq2
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
                ok, corners = cv2.findChessboardCorners(
                    gray, (cols, rows),
                    cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_NORMALIZE_IMAGE,
                )
                vis = frm.copy()
                grab_now = False
                if ok:
                    cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
                    cv2.drawChessboardCorners(vis, (cols, rows), corners, ok)
                    if time.monotonic() - last_cap_t > 0.8:
                        grab_now = True
                cv2.putText(vis, f"FISHEYE CAL: {len(objpoints)}/{target_frames} (SPACE=grab Q=solve)",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 160), 2)
                cv2.imshow("Equidistant Fisheye Calibration", vis)
            key = cv2.waitKey(10) & 0xFF
            if key == 32 and frm is not None and ok:
                grab_now = True
            if frm is not None and ok and grab_now:
                objpoints.append(objp)
                imgpoints.append(corners.reshape(1, -1, 2))
                last_cap_t = time.monotonic()
                print(f"  captured {len(objpoints)}/{target_frames}", flush=True)
            if key == ord("q") and len(objpoints) >= 10:
                break
            if key == 27:
                return
    finally:
        cap.stop()
        cv2.destroyAllWindows()

    K = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((4, 1), dtype=np.float64)
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_CHECK_COND | cv2.fisheye.CALIB_FIX_SKEW
    try:
        rms, K, D, _, _ = cv2.fisheye.calibrate(
            objpoints, imgpoints, (W, H), K, D, None, None, flags,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6),
        )
    except cv2.error:
        flags_relaxed = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        rms, K, D, _, _ = cv2.fisheye.calibrate(
            objpoints, imgpoints, (W, H), K, D, None, None, flags_relaxed,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6),
        )
    print(f"Equidistant fisheye calibration RMS = {rms:.3f} px\nK_in =\n{np.round(K, 2)}\nD = {np.round(D.ravel(), 5).tolist()}")
    out_cfg = {
        **cfg,
        "gates": [
            {"pos": [round(float(x), 4) for x in g["pos"]],
             "normal": [round(float(x), 4) for x in g["normal"]],
             "radius": float(g["radius"])}
            for g in cfg["gates"]
        ],
        "camera": {
            **cfg.get("camera", {}),
            "K_in": [[round(float(v), 3) for v in row] for row in K.tolist()],
            "fisheye_D": [round(float(v), 6) for v in D.ravel().tolist()],
        },
    }
    Path(out_path).write_text(json.dumps(out_cfg, indent=2))
    print(f"Saved calibrated camera intrinsics -> {out_path}")


def measure_capture_latency(device: int | str = 0, trials: int = 12):
    """Flash the laptop screen black<->white while pointing the whoop camera at it.
    Measures true photon-to-OpenCV capture latency (ms) and real camera frame rate!"""
    cap = AnalogCaptureThread(device=device)
    cap.start()
    win = "LATENCY_FLASH (point whoop cam at this window, Q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 800, 600)
    black = np.zeros((600, 800, 3), np.uint8)
    white = np.full((600, 800, 3), 255, np.uint8)
    try:
        seq = 0
        t_start = time.monotonic()
        n_fr = 0
        while time.monotonic() - t_start < 2.0:
            cv2.imshow(win, black)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return
            frm, _, seq2 = cap.latest(seq)
            if frm is not None:
                seq = seq2
                n_fr += 1
        print(f"Measured USB capture rate: {n_fr / 2.0:.1f} fps", flush=True)

        lags_ms = []
        for k in range(trials):
            cv2.imshow(win, black)
            cv2.waitKey(1)
            time.sleep(0.35)
            frm, _, seq = cap.latest(seq)
            base_luma = float(frm.mean()) if frm is not None else 50.0
            cv2.imshow(win, white)
            cv2.waitKey(1)
            t_flash = time.monotonic()
            deadline = t_flash + 0.50
            while time.monotonic() < deadline:
                frm, ts, seq2 = cap.latest(seq)
                if frm is not None:
                    seq = seq2
                    if float(frm.mean()) > base_luma + 25.0:
                        lag = (ts - t_flash) * 1e3
                        lags_ms.append(lag)
                        print(f"  trial {k+1:2d}/{trials}: {lag:5.1f} ms", flush=True)
                        break
                time.sleep(0.001)
        if lags_ms:
            med = float(np.median(lags_ms))
            print(f"\nMedian end-to-end analog latency: {med:.1f} ms "
                  f"(p90={np.percentile(lags_ms, 90):.1f} ms) -> set camera.delay_ticks = {int(round(med / 10.0))}")
        else:
            print("No screen brightness jump detected — aim whoop VTX/VRX directly at the flash window.")
    finally:
        cap.stop()
        cv2.destroyAllWindows()


def run_bench(cfg: dict, device: int | str, link: CrsfLink | None, detector, show_gui: bool = True):
    """Dedicated interactive PROPS-OFF bench test (R2-C3).
    Always keeps AUX1=1000 (DISARMED!), streams 100 Hz 0x16 RC frames so ELRS links up and returns
    0x1E/0x08/0x14 telemetry, lets you verify stick signs in Betaflight Configurator Receiver tab,
    and prints live capture FPS, detector ms, and telemetry!"""
    cap = AnalogCaptureThread(device=device)
    cap.start()
    print("=== PROPS-OFF BENCH TEST (AUX1 ALWAYS DISARMED!) ===")
    print("Keys: 0=center | 1=+roll | 2=+pitch | 3=+yaw | 4=30% thr | 5=toggle ANGLE/ACRO | Q/ESC=quit")
    stick_mode = 0
    angle_flag = True
    seq = 0
    fr_count = 0
    att_count = 0
    last_att_t = 0.0
    det_ms_ema = 0.0
    t_stat = time.monotonic()
    next_tick = time.monotonic()
    last_vis = np.zeros((H, W, 3), dtype=np.uint8)
    try:
        while True:
            now = time.monotonic()
            # Build strictly DISARMED test stick command (AUX1 = 1000 us ALWAYS!)
            a_test = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            if stick_mode == 1:
                a_test[1] = 0.4
            elif stick_mode == 2:
                a_test[2] = 0.4
            elif stick_mode == 3:
                a_test[3] = 0.4
            elif stick_mode == 4:
                a_test[0] = 0.0  # hover_throttle preview on Betaflight Receiver tab
            ch_us = act_to_bf_aetr_us(
                a_test, twr_cap=float(cfg.get("drone", {}).get("twr_cap", 2.6)),
                hover_throttle=float(cfg.get("drone", {}).get("hover_throttle", 0.28)),
                gamma=float(cfg.get("drone", {}).get("gamma", 2.0)),
                min_idle=float(cfg.get("drone", {}).get("min_idle", 0.04)),
                arm=False, angle_mode=angle_flag,
            )
            if stick_mode == 4:
                u_h = float(cfg.get("drone", {}).get("hover_throttle", 0.28))
                m_idle = float(cfg.get("drone", {}).get("min_idle", 0.04))
                ch_us[2] = 1000.0 + 1000.0 * np.clip((u_h - m_idle) / max(1.0 - m_idle, 1e-3), 0.0, 1.0)
            if link is not None:
                link.send_us(ch_us)
                att = link.telemetry.attitude
                if att is not None and att[3] > last_att_t:
                    last_att_t = att[3]
                    att_count += 1

            frm, _, seq2 = cap.latest(seq)
            if frm is not None:
                seq = seq2
                fr_count += 1
                t0 = time.perf_counter()
                raw = detector.detect(frm)
                ms = (time.perf_counter() - t0) * 1e3
                det_ms_ema = ms if det_ms_ema == 0.0 else (0.9 * det_ms_ema + 0.1 * ms)
                vis = frm.copy()
                for _, _, _, px in raw:
                    cv2.polylines(vis, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
                last_vis = vis

            if now - t_stat >= 1.0:
                dt_s = now - t_stat
                att_s = "NONE"
                bat_s = "NONE"
                lq_s = "NONE"
                if link is not None:
                    if link.telemetry.attitude is not None:
                        r, p, y, _ = link.telemetry.attitude
                        att_s = f"R={math.degrees(r):+5.1f} P={math.degrees(p):+5.1f} Y={math.degrees(y):+5.1f} ({att_count/dt_s:.1f}Hz)"
                    if link.telemetry.battery is not None:
                        bat_s = f"{link.telemetry.battery[0]:.2f}V"
                    if link.telemetry.link_stats is not None:
                        lq_s = f"LQ={link.telemetry.link_stats[0]}% RSSI={link.telemetry.link_stats[1]}dBm"
                print(f"[BENCH] cam={fr_count/dt_s:4.1f}fps det={det_ms_ema:4.1f}ms | "
                      f"mode={stick_mode} {'ANGLE' if angle_flag else 'ACRO'} | "
                      f"ATT:{att_s} | BAT:{bat_s} | {lq_s}", flush=True)
                fr_count = 0
                att_count = 0
                t_stat = now

            if show_gui:
                cv2.imshow("BENCH (PROPS OFF, keys 0-5, Q=quit)", last_vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if ord("0") <= key <= ord("4"):
                    stick_mode = key - ord("0")
                elif key == ord("5"):
                    angle_flag = not angle_flag

            next_tick = max(next_tick + 0.01, now)
            rem = next_tick - time.monotonic()
            if rem > 0.0005:
                time.sleep(rem)
    finally:
        cap.stop()
        if show_gui:
            cv2.destroyAllWindows()


def run_calibrate_walk(cfg: dict, out_path: str, device: int | str, link: CrsfLink | None,
                       detector, duration_s: float = 25.0):
    """Props-off 25s hand-walk recording -> Gauss-Newton refinement of gate poses + camera mount.
    Streams disarmed 0x16 frames at 100 Hz so the ELRS TX stays linked and delivers 0x1E attitude!"""
    cap = AnalogCaptureThread(device=device)
    cap.start()
    disarmed_us = act_to_bf_aetr_us(np.array([-1.0, 0.0, 0.0, 0.0]), arm=False, angle_mode=True)
    walk_frames = []
    seq = 0
    t0 = time.monotonic()
    next_tick = t0
    print(f"Walk slowly around the gates holding the whoop (PROPS OFF) for {duration_s:.0f}s... (Q to finish early)")
    try:
        while time.monotonic() - t0 < duration_s:
            now = time.monotonic()
            rpy = (0.0, 0.0, 0.0)
            if link is not None:
                # Stream disarmed 0x16 frames so ELRS TX maintains link & returns 0x1E attitude (R2-C2)!
                link.send_us(disarmed_us)
                att = link.telemetry.attitude
                if att is not None:
                    rpy = (att[0], att[1], att[2])
            frm, _, seq2 = cap.latest(seq)
            if frm is not None:
                seq = seq2
                raw = detector.detect(frm)
                dets = [(_px_to_ekf_norm(px), val, cid) for _, val, cid, px in raw]
                if dets:
                    walk_frames.append({"crsf_rpy": rpy, "dets": dets})
                vis = frm.copy()
                for _, _, _, px in raw:
                    cv2.polylines(vis, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
                cv2.putText(vis, f"WALK CAL {now-t0:4.1f}s | frames={len(walk_frames)} dets={len(raw)}",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 160), 2)
                cv2.imshow("Hand-Walk Calibration", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
            next_tick = max(next_tick + 0.01, now)
            rem = next_tick - time.monotonic()
            if rem > 0.0005:
                time.sleep(rem)
    finally:
        cap.stop()
        cv2.destroyAllWindows()

    print(f"Collected {len(walk_frames)} detected walk frames — running PnP + Gauss-Newton bundle adjustment...")
    refined, est_mount = calibrate_gate_map(
        cfg["gates"], walk_frames,
        cam_pitch_nom_deg=float(cfg.get("camera", {}).get("pitch_deg", 20.0)),
        tan_hfov2=TAN_HFOV2, tan_vfov2=TAN_VFOV2,
    )
    out_cfg = {
        **cfg,
        "gates": [
            {"pos": [round(float(x), 4) for x in g["pos"]],
             "normal": [round(float(x), 4) for x in g["normal"]],
             "radius": float(g["radius"])}
            for g in refined
        ],
        "camera": {
            **cfg.get("camera", {}),
            "mount_rad": [round(float(x), 5) for x in est_mount],
        },
    }
    Path(out_path).write_text(json.dumps(out_cfg, indent=2))
    print(f"Saved calibrated map -> {out_path} (mount_deg={np.round(np.degrees(est_mount), 2).tolist()})")


class SafetyController:
    """Real-hardware autonomous FPV flight controller with strict interlocks & failsafes."""

    def __init__(self, cfg: dict, policy: Policy, detector, ekf_lib, link: CrsfLink | None,
                 dry_run: bool = False, show_gui: bool = True, dual_field: bool = False):
        self.cfg = cfg
        self.policy = policy
        self.detector = detector
        self.ekf_lib = ekf_lib
        self.link = link
        self.dry_run = dry_run
        self.show_gui = show_gui
        self.dual_field = dual_field
        self.abort_flag = False
        self.land_requested = False

        drone = cfg.get("drone", {})
        self.profile_id = int(drone.get("profile_id", 3))  # default PROFILE_MOBULA8 (85mm 2S)
        self.cells = max(1, int(drone.get("cells", 2)))
        self.twr_cap = float(drone.get("twr_cap", 2.6))
        self.hover_throttle = float(drone.get("hover_throttle", 0.28))
        self.gamma = float(drone.get("gamma", 2.0))
        self.min_idle = float(drone.get("min_idle", 0.04))
        self.floor_z = float(drone.get("floor_z", 0.03))
        self.cam_delay = int(np.clip(int(cfg.get("camera", {}).get("delay_ticks", 5)), 0, 16))
        self.crsf_delay = int(np.clip(int(drone.get("crsf_delay_ticks", 5)), 0, 16))
        self.cam_pitch_deg = float(cfg.get("camera", {}).get("pitch_deg", 20.0))

        self.ekf = ekf_lib.ekf_api_new(
            self.profile_id, 2, self.twr_cap, 10.0, self.cam_pitch_deg,
            self.cam_delay, 1, 2, 0.015, self.crsf_delay,
        )
        gates = cfg["gates"]
        self.ng = len(gates)
        m_pos = np.ascontiguousarray(np.array([g["pos"] for g in gates], dtype=np.float32).ravel())
        m_nrm = np.ascontiguousarray(np.array([g["normal"] for g in gates], dtype=np.float32).ravel())
        m_rad = np.ascontiguousarray(np.array([g["radius"] for g in gates], dtype=np.float32))
        ekf_lib.ekf_api_set_map(
            self.ekf, self.ng,
            m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m_nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m_rad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        rb = cfg.get("room_bounds", [-3.5, 3.5, -3.0, 3.0, 0.0, 2.5])
        self.room_bounds = [float(x) for x in rb]
        ekf_lib.ekf_api_set_room(self.ekf, *self.room_bounds)
        obs_boxes = cfg.get("obstacles", [])
        if obs_boxes:
            arr = np.ascontiguousarray(np.array(obs_boxes, dtype=np.float32).ravel())
            ekf_lib.ekf_api_set_obstacles(self.ekf, len(obs_boxes), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        mount_rad = cfg.get("camera", {}).get("mount_rad", [0.0, 0.0, 0.0])
        ekf_lib.ekf_api_set_mount(self.ekf, float(mount_rad[0]), float(mount_rad[1]), float(mount_rad[2]))
        dyn_gidx = int(cfg.get("moving_gate_idx", -1))
        if 0 <= dyn_gidx < self.ng:
            ekf_lib.ekf_api_set_dyn_gate(self.ekf, dyn_gidx)

    def disarm_now(self):
        self.abort_flag = True
        if self.link is not None and not self.dry_run:
            ch = act_to_bf_aetr_us(np.array([-1.0, 0.0, 0.0, 0.0]), arm=False, angle_mode=True)
            for _ in range(5):
                self.link.send_us(ch)
                time.sleep(0.005)

    def close(self):
        self.disarm_now()
        self.ekf_lib.ekf_api_free(self.ekf)

    def run_flight(self, cap, target_laps: int = 3, max_s: float = 30.0,
                   log_csv: str = "", tick_sleep: bool = True,
                   human_best_lap_s: float | None = None) -> dict:
        pad = self.cfg.get("launch_pad", {})
        g0 = int(pad.get("start_gate_idx", 0)) % self.ng
        pad_xy = np.asarray(pad.get("xy", [0.0, 0.0]), dtype=np.float64)
        pad_yaw_map = float(math.radians(pad.get("yaw_deg", 0.0)))
        hover_z = float(pad.get("hover_z", max(self.cfg["gates"][g0]["pos"][2], 0.50)))
        hover_target = np.array([pad_xy[0], pad_xy[1], hover_z], dtype=np.float64)
        yaw_hover_ref = float(math.atan2(
            self.cfg["gates"][g0]["pos"][1] - pad_xy[1],
            self.cfg["gates"][g0]["pos"][0] - pad_xy[0],
        ))

        # Strict Pre-Arm Telemetry Interlock: MUST stream disarmed 0x16 frames so ELRS links up (R2-C2)!
        yaw_align = 0.0
        disarmed_us = act_to_bf_aetr_us(np.array([-1.0, 0.0, 0.0, 0.0]), arm=False, angle_mode=True)
        if self.link is not None and not self.dry_run:
            print("Streaming disarmed 0x16 frames & waiting for live CRSF 0x1E ATTITUDE...", flush=True)
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 5.0 and not self.abort_flag:
                self.link.send_us(disarmed_us)
                att = self.link.telemetry.attitude
                if att is not None and att[3] >= t_wait:
                    break
                if tick_sleep:
                    time.sleep(0.01)
            att = self.link.telemetry.attitude
            if att is None or att[3] < t_wait:
                raise RuntimeError("PRE-ARM ABORT: No CRSF 0x1E ATTITUDE telemetry received! Check ELRS link & TLM Ratio 1:4.")
            bf_yaw0_flu = att[2]
            yaw_align = float(((pad_yaw_map - bf_yaw0_flu) + math.pi) % (2.0 * math.pi) - math.pi)
            bat = self.link.telemetry.battery
            vbat0 = bat[0] if bat is not None else 0.0
            vcell0 = vbat0 / self.cells
            if vbat0 > 0.1 and vcell0 < 3.65:
                raise RuntimeError(f"PRE-ARM ABORT: {self.cells}S battery too low ({vbat0:.2f} V = {vcell0:.2f} V/cell < 3.65 V/cell).")
            ls = self.link.telemetry.link_stats
            if ls is not None and ls[0] < 50:
                raise RuntimeError(f"PRE-ARM ABORT: ELRS Link Quality too low ({ls[0]}% < 50%).")
            print(f"Pre-arm OK: vbat={vbat0:.2f}V ({self.cells}S), yaw_align={math.degrees(yaw_align):+.1f} deg", flush=True)

        init_p = np.ascontiguousarray([pad_xy[0], pad_xy[1], self.floor_z], dtype=np.float32)
        init_v = np.zeros(3, dtype=np.float32)
        init_rpy = np.ascontiguousarray([0.0, 0.0, pad_yaw_map], dtype=np.float32)
        self.ekf_lib.ekf_api_set_on_ground(self.ekf, 1, self.floor_z)
        self.ekf_lib.ekf_api_set_action_mode(self.ekf, 2)  # ANGLE mode for takeoff
        self.ekf_lib.ekf_api_reset(
            self.ekf,
            init_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            init_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            init_rpy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g0,
        )
        self.policy.reset()
        obs = np.zeros(23, dtype=np.float32)
        prox6 = np.zeros(6, dtype=np.float32)
        ekf_state = np.zeros(11, dtype=np.float32)
        ekf_gidx = ctypes.c_int(g0)
        self.ekf_lib.ekf_api_get_obs(self.ekf, obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        self.ekf_lib.ekf_api_get_prox6(self.ekf, prox6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

        phase = "GROUND_LOCK"
        end_reason = "disarmed"
        prev_ekf_g = g0
        gates_passed = 0
        target_gates = target_laps * self.ng
        lock_streak = 0
        switch_ticks = 0
        arm_t0 = 0
        takeoff_t0 = 0
        brake_t0 = 0
        land_req_t0 = -1
        hover_settle = 0
        land_ticks = 0
        land_z_ref = hover_z
        z_int = 0.0
        cap_span = self.twr_cap - 1.0
        seq = 0
        pending_odd_frm = None
        pending_odd_tick = -1
        last_att_t = 0.0
        last_any_telem_t = time.monotonic()
        saw_telem = False
        low_vbat_ticks = 0
        crit_vbat_ticks = 0
        low_lq_ticks = 0
        race_t0 = 0.0
        t0_loop = time.monotonic()
        last_vis_frm = np.zeros((H, W, 3), dtype=np.uint8)
        last_det_ms = 0.0
        hud = DigitalTwinHUD(
            self.cfg["gates"], self.room_bounds, self.cfg.get("obstacles", []),
            human_best_lap_s=human_best_lap_s,
        ) if self.show_gui else None

        csv_fp = open(log_csv, "w", newline="") if log_csv else None
        csv_wr = csv.writer(csv_fp) if csv_fp else None
        if csv_wr:
            csv_wr.writerow(["t", "phase", "px", "py", "pz", "vx", "vy", "vz", "thr_sc",
                             "r", "p", "y", "ekf_g", "gates", "blind", "vbat", "lq", "nq", "a0", "a1", "a2", "a3"])

        def _angle_hover_cmd(target_xyz, yaw_ref, max_tilt_deg=14.0, kp_xy=1.6, kd_xy=1.5, boost=0.0):
            nonlocal z_int
            pe, ve = ekf_state[0:3], ekf_state[3:6]
            yaw_e = float(ekf_state[10])
            thr_scale = float(np.clip(ekf_state[7], 0.70, 1.35))
            ze = target_xyz[2] - pe[2]
            z_int = float(np.clip(z_int + ze * 0.01, -0.35, 0.45))
            az_des = 5.5 * ze + 3.0 * z_int - 2.8 * ve[2] + boost
            t_ratio = np.clip((1.0 + az_des / 9.81) / thr_scale, 0.45, 1.85)
            a0 = (t_ratio - 1.0) / cap_span if t_ratio >= 1.0 else (t_ratio - 1.0)
            if pe[2] < 0.12:
                return np.array([a0, 0.0, 0.0, 0.0], dtype=np.float32)
            ex_w, ey_w = target_xyz[0] - pe[0], target_xyz[1] - pe[1]
            cy, sy = math.cos(yaw_e), math.sin(yaw_e)
            ex_b, ey_b = cy * ex_w + sy * ey_w, -sy * ex_w + cy * ey_w
            vx_b, vy_b = cy * ve[0] + sy * ve[1], -sy * ve[0] + cy * ve[1]
            mt = math.radians(max_tilt_deg)
            p_des = float(np.clip((kp_xy * ex_b - kd_xy * vx_b) / 9.81, -mt, mt))
            r_des = float(np.clip(-(kp_xy * ey_b - kd_xy * vy_b) / 9.81, -mt, mt))
            dyaw = float(((yaw_ref - yaw_e) + math.pi) % (2.0 * math.pi) - math.pi)
            return np.clip([a0, r_des / math.radians(50.0), p_des / math.radians(50.0), 3.0 * dyaw / 10.0],
                           -1.0, 1.0).astype(np.float32)

        next_tick = time.monotonic()
        tick = 0
        try:
            while not self.abort_flag:
                now = time.monotonic()
                t_rel = now - t0_loop
                # 1. Poll live CRSF downlink via link.telemetry (R2-C1: safe None guards + correct tuple indices!)
                vbat, lq = 4.15 * self.cells, 100
                if self.link is not None:
                    self.link.poll_telemetry()
                    att = self.link.telemetry.attitude
                    if att is not None and att[3] > last_att_t:
                        last_att_t = att[3]
                        last_any_telem_t = now
                        saw_telem = True
                        cr, cp_, cy_flu, _ = att
                        cy_map = float(((cy_flu + yaw_align) + math.pi) % (2.0 * math.pi) - math.pi)
                        self.ekf_lib.ekf_api_push_crsf(self.ekf, cr, cp_, cy_map)
                    bat = self.link.telemetry.battery
                    if bat is not None and bat[0] > 0.1:
                        vbat = float(bat[0])
                        last_any_telem_t = max(last_any_telem_t, bat[4])  # bat = (volts, amps, mah, pct, rx_time)
                    ls = self.link.telemetry.link_stats
                    if ls is not None:
                        # link_stats = (lq, rssi, snr, t) -> index [0] is LQ (0..100%), NEVER index [1] (RSSI dBm)!
                        lq = int(ls[0])
                        last_any_telem_t = max(last_any_telem_t, ls[3])

                # 2. Live Safety Failsafes (per-cell debounced sag + real LQ=0 detection + telemetry staleness + geofence!)
                blind_st = int(self.ekf_lib.ekf_api_blind_steps(self.ekf))
                p_std = float(self.ekf_lib.ekf_api_pos_std(self.ekf))
                vcell = vbat / self.cells
                crit_vbat_ticks = crit_vbat_ticks + 1 if vcell < 3.20 else 0
                low_vbat_ticks = low_vbat_ticks + 1 if vcell < 3.45 else 0
                low_lq_ticks = low_lq_ticks + 1 if lq < 30 else 0
                telem_stale = saw_telem and (now - last_any_telem_t > 1.5)
                if crit_vbat_ticks >= 120 or low_lq_ticks >= 25 or telem_stale:
                    end_reason = "critical_failsafe"
                    print(f"CRITICAL FAILSAFE (vbat={vbat:.2f}V[{crit_vbat_ticks}], lq={lq}%[{low_lq_ticks}], stale={telem_stale}) -> DISARM!", flush=True)
                    break
                if low_vbat_ticks >= 100 and phase == "ACRO_RACE":
                    self.land_requested = True
                if phase in ("ACRO_RACE", "BRAKE_RETURN"):
                    pe = ekf_state[0:3]
                    rb = self.room_bounds
                    oob = (pe[0] < rb[0] - 0.4 or pe[0] > rb[1] + 0.4 or
                           pe[1] < rb[2] - 0.4 or pe[1] > rb[3] + 0.4 or
                           pe[2] > rb[5] + 0.4)
                    if oob or blind_st > 100:
                        end_reason = "safety_abort"
                        print(f"SAFETY ABORT (oob={oob}, blind={blind_st}) -> ANGLE BLIND LAND!", flush=True)
                        phase = "ANGLE_BLIND_LAND"
                        self.ekf_lib.ekf_api_set_action_mode(self.ekf, 2)
                        land_ticks = 0

                # 3. Mission State Machine (with centered-stick MODE_SWITCH on BOTH ANGLE<->ACRO transitions!)
                if phase == "GROUND_LOCK":
                    if tick >= 40 and p_std < 0.22 and blind_st <= 10:
                        phase = "ARM_IDLE"
                        arm_t0 = tick
                        print("GROUND LOCK OK -> ARM IDLE (thr=1000us, 150ms)", flush=True)
                    elif tick >= 250:
                        end_reason = "ground_lock_timeout"
                        print(f"GROUND LOCK TIMEOUT (pos_std={p_std:.2f}m, blind={blind_st}) -> ABORT!", flush=True)
                        break
                elif phase == "ARM_IDLE":
                    if tick - arm_t0 >= 15:
                        phase = "ANGLE_TAKEOFF"
                        takeoff_t0 = tick
                        self.ekf_lib.ekf_api_set_on_ground(self.ekf, 0, self.floor_z)
                        print("ARMED -> ANGLE TAKEOFF", flush=True)
                elif phase == "ANGLE_TAKEOFF":
                    lock_streak = lock_streak + 1 if (tick - takeoff_t0 >= 140 and p_std < 0.18 and blind_st <= 8) else 0
                    if lock_streak >= 8:
                        if target_laps <= 0:
                            # --laps 0: pure hover-and-land bringup test!
                            phase = "ANGLE_LANDING"
                            land_z_ref = float(ekf_state[2])
                            land_ticks = 0
                            print("HOVER LOCK OK (--laps 0) -> ANGLE LANDING", flush=True)
                        else:
                            phase = "MODE_SWITCH"
                            switch_ticks = 0
                    elif tick - takeoff_t0 >= 300:
                        end_reason = "takeoff_abort"
                        print(f"TAKEOFF LOCK FAILED (pos_std={p_std:.2f}m) -> ANGLE BLIND LAND!", flush=True)
                        phase = "ANGLE_BLIND_LAND"
                        land_ticks = 0
                elif phase == "MODE_SWITCH":
                    switch_ticks += 1
                    if switch_ticks >= 6:
                        phase = "ACRO_RACE"
                        race_t0 = now
                        self.ekf_lib.ekf_api_set_action_mode(self.ekf, 1)
                        self.policy.reset()
                        print("ACRO RACE ENGAGED!", flush=True)
                elif phase == "ACRO_RACE":
                    if ekf_gidx.value != prev_ekf_g:
                        gates_passed += 1
                        prev_ekf_g = ekf_gidx.value
                    want_land = (gates_passed >= target_gates or self.land_requested or (now - race_t0) >= max_s)
                    if want_land and land_req_t0 < 0:
                        land_req_t0 = tick
                    # Prefer clean pad approach (ekf_gidx == g0), but never wait > 3.0s if operator requested land!
                    if want_land and (ekf_gidx.value == g0 or (tick - land_req_t0) >= 300):
                        phase = "MODE_SWITCH_LAND"
                        switch_ticks = 0
                        self.ekf_lib.ekf_api_set_action_mode(self.ekf, 2)
                        print("MODE SWITCH (60ms centered) -> BRAKE & LAND!", flush=True)
                elif phase == "MODE_SWITCH_LAND":
                    # 60 ms centered-stick handoff so ELRS AUX2 arrives BEFORE ANGLE tilt commands!
                    switch_ticks += 1
                    if switch_ticks >= 6:
                        phase = "BRAKE_RETURN"
                        brake_t0 = tick
                        z_int = 0.0
                        hover_settle = 0
                elif phase == "BRAKE_RETURN":
                    pe, ve = ekf_state[0:3], ekf_state[3:6]
                    xy_err = float(math.hypot(pe[0] - hover_target[0], pe[1] - hover_target[1]))
                    if xy_err < 0.24 and abs(pe[2] - hover_target[2]) < 0.18 and float(np.linalg.norm(ve)) < 0.35:
                        hover_settle += 1
                    else:
                        hover_settle = 0
                    if hover_settle >= 20 or (tick - brake_t0) >= 500:  # 5s max brake timeout!
                        phase = "ANGLE_LANDING"
                        land_z_ref = float(pe[2])
                        land_ticks = 0
                elif phase == "ANGLE_LANDING":
                    land_ticks += 1
                    land_z_ref = max(0.03, land_z_ref - 0.0032)
                    if blind_st > 30:
                        phase = "ANGLE_BLIND_LAND"
                        land_ticks = 0
                    elif (ekf_state[2] < 0.085 and abs(ekf_state[5]) < 0.25) or land_ticks > 500:
                        end_reason = "landed"
                        print("CLEAN TOUCHDOWN -> DISARMED!", flush=True)
                        break
                elif phase == "ANGLE_BLIND_LAND":
                    land_ticks += 1
                    if land_ticks >= 140:  # 1.4s gentle ramp-down -> disarm (prevents Airmode floor thrashing!)
                        if end_reason == "disarmed":
                            end_reason = "blind_landed"
                        print(f"BLIND ANGLE DESCENT COMPLETE ({end_reason}) -> DISARMED!", flush=True)
                        break

                # 4. Compute control action
                arm_now = phase != "GROUND_LOCK"
                angle_now = phase in (
                    "GROUND_LOCK", "ARM_IDLE", "ANGLE_TAKEOFF",
                    "MODE_SWITCH_LAND", "BRAKE_RETURN", "ANGLE_LANDING", "ANGLE_BLIND_LAND",
                )
                if phase in ("GROUND_LOCK", "ARM_IDLE"):
                    act = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                elif phase == "ANGLE_TAKEOFF":
                    t_air = max(0, tick - takeoff_t0)
                    z_ref = self.floor_z + min(1.0, (t_air + 1) / 110.0) * (hover_target[2] - self.floor_z)
                    act = _angle_hover_cmd(np.array([hover_target[0], hover_target[1], z_ref]), yaw_hover_ref,
                                           max_tilt_deg=12.0, boost=(2.0 if t_air < 18 else 0.0))
                elif phase in ("MODE_SWITCH", "MODE_SWITCH_LAND"):
                    t_ratio = np.clip(1.0 / np.clip(ekf_state[7], 0.70, 1.35), 0.65, 1.40)
                    a0 = (t_ratio - 1.0) / cap_span if t_ratio >= 1.0 else (t_ratio - 1.0)
                    act = np.array([a0, 0.0, 0.0, 0.0], dtype=np.float32)
                elif phase == "ACRO_RACE":
                    if self.policy.obs_size == 33:
                        sn = float(self.ekf_lib.ekf_api_get_slot_narrow(self.ekf))
                        gvb = np.zeros(3, dtype=np.float32)
                        self.ekf_lib.ekf_api_get_dyn_vel_body(self.ekf, gvb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
                        p_obs = np.concatenate([obs, prox6, np.array([sn], dtype=np.float32), gvb])
                    elif self.policy.obs_size == 30:
                        sn = float(self.ekf_lib.ekf_api_get_slot_narrow(self.ekf))
                        p_obs = np.concatenate([obs, prox6, np.array([sn], dtype=np.float32)])
                    elif self.policy.obs_size == 29:
                        p_obs = np.concatenate([obs, prox6])
                    else:
                        p_obs = obs
                    act = np.clip(self.policy.step(p_obs)[0], -1.0, 1.0).astype(np.float32)
                elif phase == "BRAKE_RETURN":
                    act = _angle_hover_cmd(hover_target, yaw_hover_ref, max_tilt_deg=24.0, kp_xy=1.8, kd_xy=2.2)
                elif phase == "ANGLE_LANDING":
                    act = _angle_hover_cmd(np.array([hover_target[0], hover_target[1], land_z_ref]),
                                           yaw_hover_ref, max_tilt_deg=12.0, kp_xy=1.6, kd_xy=1.6)
                else:  # ANGLE_BLIND_LAND: gentle ramp 0.90g -> 0.72g over 1.4s -> disarm!
                    g_tgt = 0.90 - 0.18 * min(1.0, land_ticks / 140.0)
                    t_ratio = np.clip(g_tgt / np.clip(ekf_state[7], 0.70, 1.35), 0.45, 1.05)
                    a0 = (t_ratio - 1.0) / cap_span if t_ratio >= 1.0 else (t_ratio - 1.0)
                    act = np.array([a0, 0.0, 0.0, 0.0], dtype=np.float32)

                ch_us = act_to_bf_aetr_us(
                    act, twr_cap=self.twr_cap, hover_throttle=self.hover_throttle,
                    gamma=self.gamma, min_idle=self.min_idle, arm=arm_now, angle_mode=angle_now,
                )
                if self.link is not None and not self.dry_run:
                    self.link.send_us(ch_us)

                # 5. Non-blocking camera frame grab (with timestamp-exact dual-field 480i unpacking!)
                frm, _, seq2 = cap.latest(seq)
                has_cam = 0
                dets = []
                cam_field = "even"
                cam_lag_use = self.cam_delay
                if frm is not None:
                    seq = seq2
                    has_cam = 1
                    last_vis_frm = frm
                    if self.dual_field:
                        # Interlaced 480i: older field ("even") is ~16.7ms (~2 ticks) older than frame arrival;
                        # newer field ("odd") unpacked 1 tick later is ~1 tick older than that tick!
                        cam_lag_use = self.cam_delay + 2
                        pending_odd_frm = frm
                        pending_odd_tick = tick + 1
                elif self.dual_field and pending_odd_frm is not None and tick >= pending_odd_tick:
                    frm = pending_odd_frm
                    pending_odd_frm = None
                    has_cam = 1
                    cam_field = "odd"
                    cam_lag_use = self.cam_delay + max(0, tick - pending_odd_tick + 1)

                if self.dual_field and has_cam:
                    self.ekf_lib.ekf_api_set_obs_lag(self.ekf, int(cam_lag_use))

                if has_cam and frm is not None and self.detector is not None:
                    t_d0 = time.perf_counter()
                    raw = self.detector.detect(frm, field=cam_field) if isinstance(self.detector, GeoGateDetector) else self.detector.detect(frm)
                    last_det_ms = (time.perf_counter() - t_d0) * 1e3
                    dets = [(_px_to_ekf_norm(px), val, -1, px) for _, val, _, px in raw]

                nq = len(dets)
                if nq > 0:
                    qu = np.ascontiguousarray(np.concatenate([d[0] for d in dets]), dtype=np.float32)
                    qv = np.ascontiguousarray(np.concatenate([np.array(d[1], dtype=np.int32) for d in dets]))
                    qc = np.ascontiguousarray([-1] * nq, dtype=np.int32)
                    self.ekf_lib.ekf_api_step(
                        self.ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), has_cam, nq,
                        qu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        qv.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                        qc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ekf_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.byref(ekf_gidx),
                    )
                else:
                    self.ekf_lib.ekf_api_step(
                        self.ekf, act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), has_cam, 0,
                        ctypes.POINTER(ctypes.c_float)(), ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)(),
                        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ekf_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.byref(ekf_gidx),
                    )
                self.ekf_lib.ekf_api_get_prox6(self.ekf, prox6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

                if csv_wr:
                    csv_wr.writerow([
                        f"{t_rel:.3f}", phase,
                        *(f"{x:.3f}" for x in ekf_state[0:6]), f"{ekf_state[7]:.3f}",
                        *(f"{x:.3f}" for x in ekf_state[8:11]),
                        ekf_gidx.value, gates_passed, blind_st, f"{vbat:.2f}", lq, nq,
                        *(f"{x:.3f}" for x in act),
                    ])

                # 6. UNCONDITIONAL kill-key polling every tick (never dead on camera freeze! R2-C4)
                if self.show_gui:
                    if tick % 3 == 0 and hud is not None:
                        t_disp = (now - race_t0) if race_t0 > 0.0 else 0.0
                        panel = hud.render(
                            last_vis_frm, dets, phase, t_disp, gates_passed,
                            ekf_state[0:3], ekf_state[3:6], float(ekf_state[10]),
                            ekf_gidx.value, prox6=prox6, vbat=vbat, cells=self.cells, lq=lq,
                            ekf_metric_cm=p_std * 100.0, ekf_metric_label="EKF STD",
                            det_ms=last_det_ms,
                        )
                        cv2.imshow("Autonomous FPV Ground Station (SPACE=KILL, L=LAND)", panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord(" "), ord("q")):
                        end_reason = "operator_kill"
                        print("OPERATOR KILL KEY -> DISARM!", flush=True)
                        break
                    if key == ord("l"):
                        self.land_requested = True

                tick += 1
                if tick_sleep:
                    # Clamp next_tick to prevent 1000 Hz burst-spin after any OS stall!
                    next_tick = max(next_tick + 0.01, time.monotonic())
                    rem = next_tick - time.monotonic()
                    if rem > 0.0005:
                        time.sleep(rem)
        finally:
            self.disarm_now()
            if csv_fp:
                csv_fp.close()
            if self.show_gui:
                cv2.destroyAllWindows()
        return {"end_reason": end_reason, "gates": gates_passed, "ticks": tick, "final_phase": phase}


def main():
    ap = argparse.ArgumentParser(description="Real-hardware €200 autonomous indoor FPV ground station")
    ap.add_argument("--track", required=True, help="Path to track JSON (gates, obstacles, camera K/D, drone params)")
    ap.add_argument("--checkpoint", default="", help="Policy .bin checkpoint (23-D or 29-D)")
    ap.add_argument("--device", default="0", help="USB capture device index or path (default 0)")
    ap.add_argument("--crsf-port", default="", help="Serial port for full-duplex CRSF link (empty = dry-run)")
    ap.add_argument("--baud", type=int, default=921600, help="CRSF serial baud rate (921600 for Ranger Micro/Nano USB-C)")
    ap.add_argument("--detector", choices=["geo", "cnn"], default="geo")
    ap.add_argument("--onnx", default=str(GROUND / "mujoco_sitl" / "corner_geo_ugly.onnx"))
    ap.add_argument("--thresh", type=float, default=0.25)
    ap.add_argument("--dual-field", action="store_true", help="Unpack both 480i fields on 30fps UVC receivers for 60Hz vision")
    ap.add_argument("--laps", type=int, default=3, help="Target laps before autonomous brake & land (0 = hover & land test)")
    ap.add_argument("--human-lap", type=float, default=0.0, help="Optional human best lap time (s) for live +/- split HUD")
    ap.add_argument("--max-s", type=float, default=30.0)
    ap.add_argument("--log-csv", default="")
    ap.add_argument("--bench", action="store_true", help="Props-off interactive bench check (CRSF sticks + telemetry + vision)")
    ap.add_argument("--measure-latency", action="store_true", help="Measure real photon-to-OpenCV capture latency")
    ap.add_argument("--calibrate-fisheye", default="", help="Capture 9x6 checkerboard frames & write equidistant fisheye K/D JSON")
    ap.add_argument("--calibrate-walk", default="", help="Record 25s hand-walk and write refined track JSON")
    ap.add_argument("--fly", action="store_true", help="ARM & fly autonomous mission (requires --checkpoint)")
    args = ap.parse_args()

    dev: int | str = int(args.device) if args.device.isdigit() else args.device
    if args.measure_latency:
        measure_capture_latency(device=dev)
        return

    cfg = load_track_config(args.track)
    if args.calibrate_fisheye:
        calibrate_fisheye_camera(cfg, args.calibrate_fisheye, device=dev)
        return

    detector = build_detector(cfg, args.detector, args.onnx, args.thresh)
    link = CrsfLink(args.crsf_port, baud=args.baud, address=CRSF_ADDR_TRANSMITTER) if args.crsf_port else None

    if args.bench:
        try:
            run_bench(cfg, dev, link, detector)
        finally:
            if link is not None:
                link.close()
        return

    if args.calibrate_walk:
        try:
            run_calibrate_walk(cfg, args.calibrate_walk, dev, link, detector)
        finally:
            if link is not None:
                link.close()
        return

    if not args.checkpoint:
        raise SystemExit("--checkpoint is required for --fly")
    ekf_lib = _load_ekf_lib()
    policy = Policy.load(args.checkpoint)
    ctrl = SafetyController(cfg, policy, detector, ekf_lib, link,
                            dry_run=(not args.fly), dual_field=args.dual_field)

    # Signal handler ONLY sets abort_flag (zero re-entrant serial.write — finally block disarms cleanly!)
    def _sig_handler(signum, _frame):
        print(f"\nSignal {signum} -> ABORTING & DISARMING!", flush=True)
        ctrl.abort_flag = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _sig_handler)

    cap = AnalogCaptureThread(device=dev)
    cap.start()
    try:
        ctrl.run_flight(cap, target_laps=args.laps, max_s=args.max_s, log_csv=args.log_csv,
                        human_best_lap_s=(args.human_lap if args.human_lap > 0 else None))
    finally:
        ctrl.close()
        cap.stop()
        if link is not None:
            link.close()


if __name__ == "__main__":
    main()
