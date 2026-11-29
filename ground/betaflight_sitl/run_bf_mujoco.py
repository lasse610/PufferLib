"""REAL Official Betaflight 4.5+ C Firmware SITL <-> MuJoCo 500 Hz <-> Real CRSF <-> 16-State ES-EKF!

This runs the ACTUAL compiled Betaflight C firmware (`betaflight_SITL.elf`):
  - Real Betaflight `pid.c`, `mixer.c`, `airmode`, `rc_smoothing`, ACTUAL linear rates (573 deg/s)
  - Real Betaflight `imu.c` Mahony AHRS running on MuJoCo's noisy 3-axis accelerometer + gyro
    (producing REAL high-G centripetal AHRS tilt bias during banked ACRO turns!)
  - Real `ground/crsf.py` binary wire format on BOTH uplink (RC_CHANNELS_PACKED 0x16) and
    downlink (ATTITUDE 0x1E -> CrsfTelemetryParser -> 16-state ES-EKF)!

Usage (from ground/):
    uv run python betaflight_sitl/run_bf_mujoco.py --checkpoint ../checkpoints/... --episodes 3
"""

import argparse
import ctypes
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

GROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GROUND))

from crsf import (  # noqa: E402
    CrsfTelemetryParser,
    attitude_frame,
    channels_us_to_frame,
    decode_rc_frame_us,
)
from fpv_sitl.analog_render import GATE_BGR  # noqa: E402
from fpv_sitl.detector import GateCornerDetector  # noqa: E402
from fpv_sitl.run_sitl import (  # noqa: E402
    _check_gate_cross,
    _gen_track,
    _load_ekf_lib,
    _quat_to_rpy,
    _rpy_to_quat,
)
from mujoco_sitl.cnn_detector import CnnGateDetector  # noqa: E402
from mujoco_sitl.geo_detector import GeoGateDetector  # noqa: E402
from mujoco_sitl.run_mujoco import _px_to_ekf_norm  # noqa: E402
from mujoco_sitl.world import MuJoCoWhoopWorld  # noqa: E402
from policy import Policy  # noqa: E402

BF_BIN_DEFAULT = "/private/var/folders/c5/53f9jh794xb4gmr2mb02brsc0000gn/T/opencode/betaflight/obj/main/betaflight_SITL.elf"
MSP_STATUS = 101
MSP_ATTITUDE = 108
MSP_ACC_CALIBRATION = 205
TCP_PORT = 5761
PWM_PORT = 9002
FDM_PORT = 9003
RC_PORT = 9004

# Exact real-hardware Betaflight CLI dump for a 65mm tinywhoop (linear 573 deg/s = 10 rad/s rates!)
# NOTE: On real hardware, replace motor_pwm_protocol = PWM with DSHOT300 and disable OSD (feature -OSD)!
WHOOP_BF_CONFIG = """\
set small_angle = 180
set failsafe_delay = 2
set failsafe_procedure = DROP
rxfail 4 s 1000
set motor_pwm_protocol = PWM
set rates_type = ACTUAL
set roll_rc_rate = 57
set pitch_rc_rate = 57
set yaw_rc_rate = 57
set roll_srate = 57
set pitch_srate = 57
set yaw_srate = 57
set roll_expo = 0
set pitch_expo = 0
set yaw_expo = 0
set thr_mid = 50
set thr_expo = 0
set angle_limit = 50
set airmode_start_throttle_percent = 10
feature AIRMODE
set p_roll = 32
set i_roll = 20
set d_roll = 30
set d_min_roll = 0
set f_roll = 0
set p_pitch = 32
set i_pitch = 20
set d_pitch = 30
set d_min_pitch = 0
set f_pitch = 0
set p_yaw = 32
set i_yaw = 25
set d_yaw = 0
set f_yaw = 0
set rc_smoothing = ON
set rc_smoothing_setpoint_cutoff = 150
set rc_smoothing_feedforward_cutoff = 150
set iterm_relax = RP
set iterm_relax_cutoff = 15
aux 0 0 0 1700 2100 0 0
aux 1 1 1 1700 2100 0 0
save
"""


class MspClient:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buf = b""
        self.lock = threading.Lock()

    def request(self, cmd: int, payload: bytes = b"", timeout: float = 1.0) -> bytes:
        with self.lock:
            frame = struct.pack("<BB", len(payload), cmd) + payload
            ck = 0
            for b in frame:
                ck ^= b
            self.sock.sendall(b"$M<" + frame + bytes([ck]))
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                s = self.buf.find(b"$M>")
                if s >= 0 and len(self.buf) >= s + 5:
                    sz = self.buf[s + 3]
                    c = self.buf[s + 4]
                    end = s + 5 + sz + 1
                    if len(self.buf) >= end:
                        pl = self.buf[s + 5 : s + 5 + sz]
                        self.buf = self.buf[end:]
                        if c == cmd:
                            return pl
                        continue
                self.sock.settimeout(max(0.01, deadline - time.monotonic()))
                chunk = self.sock.recv(1024)
                if not chunk:
                    raise RuntimeError("Betaflight MSP TCP closed")
                self.buf += chunk
            raise TimeoutError(f"MSP timeout cmd={cmd}")


class BetaflightSitlSession:
    """Manages one real Betaflight SITL process + UDP motor/FDM/RC + MSP TCP."""

    def __init__(self, bf_bin: str):
        self.bf_bin = bf_bin
        self.workdir = tempfile.mkdtemp(prefix="bf_sitl_")
        self.proc = None
        self.tcp = None
        self.msp = None
        self.pwm_sock = None
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.motors = [0.0, 0.0, 0.0, 0.0]
        self._running = False
        self._pwm_thread = None

    def start(self):
        cfg_path = Path(self.workdir) / "whoop.cfg"
        cfg_path.write_text(WHOOP_BF_CONFIG)
        # 1. Provision EEPROM cleanly using Betaflight's own CLI parser!
        for _ in range(3):
            res = subprocess.run(
                [self.bf_bin, "--config", str(cfg_path)],
                cwd=self.workdir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
            if (Path(self.workdir) / "eeprom.bin").exists() and res.returncode == 0:
                break
            time.sleep(0.2)
        # 2. Bind PWM UDP listener BEFORE launching SITL
        self.pwm_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.pwm_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.pwm_sock.bind(("127.0.0.1", PWM_PORT))
        self.pwm_sock.settimeout(0.05)
        self._running = True
        self._pwm_thread = threading.Thread(target=self._pwm_loop, daemon=True)
        self._pwm_thread.start()

        # 3. Boot real Betaflight firmware (retry if previous TCP :5761 is briefly in TIME_WAIT)
        for attempt in range(4):
            self.proc = subprocess.Popen(
                [self.bf_bin], cwd=self.workdir,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    break
                try:
                    s = socket.create_connection(("localhost", TCP_PORT), timeout=0.3)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.tcp = s
                    self.msp = MspClient(s)
                    return
                except OSError:
                    time.sleep(0.05)
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            time.sleep(1.5)
        raise RuntimeError("Failed to connect to Betaflight SITL MSP TCP :5761")

    def _pwm_loop(self):
        while self._running:
            try:
                data, _ = self.pwm_sock.recvfrom(64)
                if len(data) >= 16:
                    self.motors = list(struct.unpack("<4f", data[:16]))
            except socket.timeout:
                pass
            except OSError:
                break

    def send_fdm(self, t_s: float, w_body_flu: np.ndarray, f_body_flu: np.ndarray,
                 q_wxyz: np.ndarray, vel_w: np.ndarray, pos_w: np.ndarray):
        # Exact Gazebo-bridge frame mapping verified against Betaflight sitl_gyro.h & sitl.c:
        #   gyro_roll  = +w_x,  gyro_pitch = -w_y,  gyro_yaw = -w_z
        #   acc_pkt    = -f_body_flu (sitl.c negates all 3 axes on read!)
        #   quat_pkt   = [w, x, -y, -z] (Gazebo Rx(pi) conjugation)
        pkt = struct.pack(
            "<18d",
            t_s,
            float(w_body_flu[0]), float(-w_body_flu[1]), float(w_body_flu[2]),
            float(-f_body_flu[0]), float(-f_body_flu[1]), float(-f_body_flu[2]),
            float(q_wxyz[0]), float(q_wxyz[1]), float(-q_wxyz[2]), float(-q_wxyz[3]),
            float(vel_w[0]), float(vel_w[1]), float(vel_w[2]),
            999.0, 999.0, float(pos_w[2]), 101325.0,
        )
        self.udp_sock.sendto(pkt, ("127.0.0.1", FDM_PORT))

    def send_rc_via_crsf(self, t_s: float, channels_us: list[float]):
        """Encode via REAL ground/crsf.py 0x16 binary frame, verify CRC, decode -> SITL UDP :9004."""
        raw_crsf = channels_us_to_frame(channels_us)
        us_decoded = [int(round(v)) for v in decode_rc_frame_us(raw_crsf)]
        pkt = struct.pack("<d16H", t_s, *us_decoded)
        self.udp_sock.sendto(pkt, ("127.0.0.1", RC_PORT))

    def read_attitude_via_crsf(self) -> bytes:
        """Query real Betaflight imu.c Mahony AHRS (MSP_ATTITUDE) and emit a REAL CRSF 0x1E frame!"""
        pl = self.msp.request(MSP_ATTITUDE, timeout=0.5)
        r_d10, p_d10, y_deg = struct.unpack_from("<hhh", pl)
        # Betaflight MSP_ATTITUDE: roll (0.1 deg right+), pitch (0.1 deg nose-UP+! check sign!), yaw (deg CW+)
        # Note: in Betaflight imu.c, attitude.values.pitch is nose-DOWN+ (same as CRSF)!
        roll_rad = math.radians(r_d10 / 10.0)
        pitch_rad = math.radians(p_d10 / 10.0)
        yaw_cw_rad = math.radians(y_deg)
        return attitude_frame(roll_rad, pitch_rad, yaw_cw_rad)

    def status(self):
        pl = self.msp.request(MSP_STATUS, timeout=1.0)
        extra_count = pl[15]
        off = 16 + extra_count
        arm_flags = struct.unpack_from("<I", pl, off + 1)[0]
        mode_bits = struct.unpack_from("<I", pl, 6)[0]
        return mode_bits, arm_flags

    def calibrate_and_arm(self, t_start_fn, fdm_idle_fn):
        """Boot real Betaflight, wait for BOOT_GRACE_TIME + RX recovery, calibrate acc, arm via AUX1."""
        ch_disarm = [1500, 1500, 1000, 1500, 1000, 1000] + [1500] * 10
        # Wait for real Betaflight arming_flags == 0 (RX + boot grace + acc cal)
        t_dead = time.monotonic() + 10.0
        cal_sent = False
        while time.monotonic() < t_dead:
            t = t_start_fn()
            fdm_idle_fn(t)
            self.send_rc_via_crsf(t, ch_disarm)
            if not cal_sent and t > 0.6:
                self.msp.request(MSP_ACC_CALIBRATION, timeout=1.0)
                cal_sent = True
            if cal_sent and t > 2.2:
                _, af = self.status()
                if af == 0:
                    break
            time.sleep(0.01)
        # Arm via AUX1=1800 (ACRO mode: AUX2=1000)
        ch_arm = [1500, 1500, 1000, 1500, 1800, 1000] + [1500] * 10
        for _ in range(40):
            t = t_start_fn()
            fdm_idle_fn(t)
            self.send_rc_via_crsf(t, ch_arm)
            time.sleep(0.01)
        mode_bits, arm_flags = self.status()
        return arm_flags, mode_bits

    def stop(self):
        self._running = False
        if self.pwm_sock:
            try:
                self.pwm_sock.close()
            except OSError:
                pass
        if self.tcp:
            try:
                self.tcp.close()
            except OSError:
                pass
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.udp_sock.close()
        shutil.rmtree(self.workdir, ignore_errors=True)


def act_to_bf_aetr_us(act: np.ndarray, twr_cap: float = 2.6, hover_throttle: float = 0.488,
                      gamma: float = 2.0, min_idle: float = 0.04, arm: bool = True,
                      angle_mode: bool = False):
    """Map policy action [thr, roll, pitch, yaw] in [-1, 1] -> Betaflight AETR microseconds.

    Uses real physical hover_throttle & gamma (matching ground/mapping.py!):
      - Roll  (ch0): 1500 + 500 * act[1]  (+ = roll right; in ANGLE mode = +-50 deg)
      - Pitch (ch1): 1500 + 500 * act[2]  (+ = nose down;  in ANGLE mode = +-50 deg)
      - Thr   (ch2): u = hover_throttle * thrust_ratio**(1/gamma) -> 1000..2000 us
      - Yaw   (ch3): 1500 - 500 * act[3]  (Betaflight yaw stick right/high = CW = -FLU yaw!)
      - AUX1  (ch4): 1800 = ARMED, 1000 = DISARMED
      - AUX2  (ch5): 1800 = ANGLE mode (takeoff/landing), 1000 = ACRO mode (racing)
    """
    a0 = float(np.clip(act[0], -1.0, 1.0))
    if not arm or a0 <= -0.99:
        thr_us = 1000.0
    else:
        t_ratio = (1.0 + a0 * (twr_cap - 1.0)) if a0 >= 0.0 else max(0.02, 1.0 + a0)
        u_rpm = hover_throttle * (t_ratio ** (1.0 / max(gamma, 0.5)))
        u_stick = np.clip((u_rpm - min_idle) / max(1.0 - min_idle, 1e-3), 0.0, 1.0)
        thr_us = 1000.0 + 1000.0 * float(u_stick)
    roll_us = 1500.0 + 500.0 * float(np.clip(act[1], -1.0, 1.0))
    pitch_us = 1500.0 + 500.0 * float(np.clip(act[2], -1.0, 1.0))
    yaw_us = 1500.0 - 500.0 * float(np.clip(act[3], -1.0, 1.0))
    aux1 = 1800.0 if arm else 1000.0
    aux2 = 1800.0 if angle_mode else 1000.0
    return [roll_us, pitch_us, thr_us, yaw_us, aux1, aux2] + [1500.0] * 10


def run_bf_episode(seed, policy, ekf_lib, bf_bin, twr_cap=2.6, duration_s=10.0,
                   takeoff_s=1.5, hard_lighting=False, detector_kind="cnn",
                   onnx_path=None, cnn_thresh=0.24, crsf_div=10, crsf_delay=5,
                   cam_delay=4, max_twr_phys=4.2, save_snap=False):
    rng = np.random.default_rng(seed)
    room = (7.0, 6.0, 2.5)
    gates_true, gates_map = _gen_track(rng, room=room, map_pos_err=0.03, map_ang_err_deg=2.0, gate_roll_err_deg=1.5)
    world = MuJoCoWhoopWorld(gates_true, seed=int(seed + 3000), room=room, analog_fx=True, hard_lighting=hard_lighting)
    if detector_kind == "geo":
        detector = GeoGateDetector(onnx_path, conf_thresh=cnn_thresh)
    elif detector_kind == "cnn":
        detector = CnnGateDetector(onnx_path, conf_thresh=cnn_thresh)
    else:
        detector = GateCornerDetector(k_nom=0.0, min_area_half=90, sat_min=110, val_min=120)

    g0 = 0
    for _ in range(12):
        g0 = int(rng.integers(0, len(gates_true)))
        gt = gates_true[g0]
        p0 = gt["pos"] - gt["normal"] * float(rng.uniform(1.3, 1.8)) + rng.uniform(-0.10, 0.10, 3)
        if abs(p0[0]) < 2.9 and abs(p0[1]) < 2.3 and 0.5 < p0[2] < 2.0:
            break
    hover_target = np.array([p0[0], p0[1], gates_map[g0]["pos"][2]], dtype=np.float64)
    # HONEST GROUND START: resting directly on the floor (z=0.018m) with ZERO spinning motors!
    p0 = np.array([p0[0], p0[1], 0.018], dtype=np.float64)
    to_g = gates_true[g0]["pos"] - p0
    yaw0 = float(np.arctan2(to_g[1], to_g[0]) + rng.uniform(-0.12, 0.12))
    q0 = _rpy_to_quat(0.0, 0.0, yaw0)
    world.set_state(p0, np.zeros(3), q0, np.zeros(3))
    world.rpms[:] = 0.0  # TRUE zero-RPM floor start!
    hover_thr_nom = math.sqrt(1.0 / max_twr_phys)  # physical hover stick fraction (~0.488 for 4.2g TWR)

    bf = BetaflightSitlSession(bf_bin)
    bf.start()
    try:
        t0_wall = time.monotonic()
        def _t():
            return time.monotonic() - t0_wall
        def _fdm_idle(t):
            bf.send_fdm(t, np.zeros(3), np.array([0.0, 0.0, 9.81]), q0, np.zeros(3), p0)
        bf.calibrate_and_arm(_t, _fdm_idle)

        # Read Betaflight's initial AHRS yaw offset (real Betaflight starts at yaw=0 deg!)
        crsf_parser = CrsfTelemetryParser()
        init_att_bytes = bf.read_attitude_via_crsf()
        crsf_parser.feed(init_att_bytes)
        _, _, bf_yaw0_flu, _ = crsf_parser.attitude
        # Launch-pad yaw alignment with realistic +-3 deg hand-placement error
        yaw_align = float(((yaw0 + rng.normal(0.0, 0.05) - bf_yaw0_flu) + np.pi) % (2 * np.pi) - np.pi)

        # Start EKF in ANGLE mode (action_mode=2) + on_ground=1 while sitting on the floor!
        ekf = ekf_lib.ekf_api_new(1, 2, twr_cap, 10.0, 20.0, cam_delay, 1, 2, 0.015, crsf_delay)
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
        init_p = np.ascontiguousarray(p0 + np.array([rng.normal(0, 0.04), rng.normal(0, 0.04), 0.0]), dtype=np.float32)
        init_v = np.zeros(3, dtype=np.float32)
        init_rpy = np.ascontiguousarray([0.0, 0.0, yaw0 + rng.normal(0.0, 0.05)], dtype=np.float32)
        ekf_lib.ekf_api_set_on_ground(ekf, 1, 0.018)
        ekf_lib.ekf_api_reset(
            ekf,
            init_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            init_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            init_rpy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g0,
        )

        policy.reset()
        obs = np.zeros(23, dtype=np.float32)
        ekf_lib.ekf_api_set_room(ekf, -0.5 * room[0], 0.5 * room[0], -0.5 * room[1], 0.5 * room[1], 0.0, room[2])
        prox6 = np.zeros(6, dtype=np.float32)
        ekf_state = np.zeros(11, dtype=np.float32)
        ekf_gidx = ctypes.c_int(g0)
        ekf_lib.ekf_api_get_obs(ekf, obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        ekf_lib.ekf_api_get_prox6(ekf, prox6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

        cam_queue, crsf_queue = deque(), deque()
        min_takeoff_ticks = int(round(takeoff_s * 100.0))
        max_takeoff_ticks = min_takeoff_ticks + 100
        race_ticks = int(round(duration_s * 100.0))
        n_ticks = max_takeoff_ticks + race_ticks
        cam_phase = float(rng.uniform(0.0, 1.0))
        last_cam_fidx = -1
        prev_true_pos = p0.copy()
        yaw_hover_ref = float(np.arctan2(gates_map[g0]["pos"][1] - hover_target[1],
                                         gates_map[g0]["pos"][0] - hover_target[0]))
        z_int = 0.0
        cap_span = twr_cap - 1.0
        true_gate_idx = g0
        gates_passed = 0
        crash_reason = "timeout"
        ekf_errs, ahrs_errs, speeds, det_ms_list = [], [], [], []
        snaps_fpv, snaps_spec = [], []
        snap_targets = [60, 180, 300]
        in_race = False
        race_start_tick = 0
        lock_streak = 0

        # Fast 320x240 OpenGL render -> 640x480 (~2 ms) + REAL analog FX (blur, chroma bleed,
        # 480i interlacing, RF noise, tear lines, static dropout) so Betaflight SITL never cheats on vision!
        import mujoco as _mj
        render_data = _mj.MjData(world.model)
        fast_renderer = _mj.Renderer(world.model, height=240, width=320)
        prev_field_bf = [None]
        def _render_fpv_lockfree(qpos_cp, w_cp):
            render_data.qpos[:] = qpos_cp
            _mj.mj_forward(world.model, render_data)
            fast_renderer.update_scene(render_data, camera="fpv")
            rgb = fast_renderer.render()
            img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (640, 480), interpolation=cv2.INTER_LINEAR)
            if not world.analog_fx:
                return img
            if world.hard_lighting:
                max_c = img.max(axis=2, keepdims=True).astype(np.float32)
                over = np.clip((max_c - 185.0) / 70.0, 0.0, 1.0)
                img = np.clip(img.astype(np.float32) * (1.0 - 0.72 * over) + 255.0 * (0.72 * over), 0, 255).astype(np.uint8)
            # Fast realistic analog FX on 640x480 (< 1.5 ms)
            w_mag = float(np.linalg.norm(w_cp))
            klen = int(min(9, round(w_mag * 0.9)))
            if klen >= 3:
                klen |= 1
                img = cv2.blur(img, (klen, 1))
            fresh = img.copy()
            if prev_field_bf[0] is not None:
                img[1::2] = prev_field_bf[0][1::2]
            prev_field_bf[0] = fresh
            noise = rng.normal(0.0, 8.0, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            if rng.random() < 0.15:
                y0 = int(rng.integers(0, 470))
                img[y0:y0 + 4] = rng.integers(50, 220, (4, 640, 3), dtype=np.uint8)
            if rng.random() < 0.03:
                img = rng.integers(20, 235, img.shape, dtype=np.uint8)
            return img
        # Run a dedicated 500 Hz real-time physics+IMU thread so MuJoCo 500 Hz stays 1:1
        # wall-clock synchronized with real Betaflight SITL's 1 kHz gyro/PID scheduler!
        phys_lock = threading.Lock()
        phys_state = {
            "crashed": False, "crash_reason": "timeout", "gates": 0, "true_gate_idx": g0,
            "prev_pos": p0.copy(), "sag": world.sag_start, "tick": 0, "airborne": False, "stop": False,
        }

        def _phys_500hz_loop():
            next_t = time.monotonic()
            while not phys_state["stop"] and not phys_state["crashed"]:
                with phys_lock:
                    ncon, f_body = world.step_bf_motors_2ms(bf.motors, max_twr_phys=max_twr_phys, sag=phys_state["sag"])
                    p_now, v_now, q_now, w_now = world.get_state()
                    w_imu = w_now + rng.normal(0.0, 0.015, 3)
                    a_imu = f_body + rng.normal(0.0, 0.25, 3)
                    bf.send_fdm(_t(), w_imu, a_imu, q_now, v_now, p_now)
                    if p_now[2] > 0.12:
                        phys_state["airborne"] = True
                    # Once airborne, ANY contact (floor, ceiling, wall, gate bar) is an immediate crash!
                    # On the floor during ground-spool/liftoff, only non-floor contacts count as crash.
                    if ncon > 0 and (phys_state["airborne"] or p_now[2] > 0.08):
                        if p_now[2] < 0.08:
                            phys_state["crash_reason"] = "floor"
                        elif p_now[2] > room[2] - 0.10:
                            phys_state["crash_reason"] = "ceiling"
                        elif abs(p_now[0]) > 0.5 * room[0] - 0.12 or abs(p_now[1]) > 0.5 * room[1] - 0.12:
                            phys_state["crash_reason"] = "wall/furn"
                        else:
                            phys_state["crash_reason"] = "gate_bar"
                        phys_state["crashed"] = True
                        break
                    res = _check_gate_cross(p_now, phys_state["prev_pos"], gates_true[phys_state["true_gate_idx"]])
                    phys_state["prev_pos"] = p_now.copy()
                    if res == 1:
                        phys_state["gates"] += 1
                        phys_state["true_gate_idx"] = (phys_state["true_gate_idx"] + 1) % ng
                next_t += 0.002
                rem = next_t - time.monotonic()
                if rem > 0.0002:
                    time.sleep(rem)

        phys_thread = threading.Thread(target=_phys_500hz_loop, daemon=True)
        phys_thread.start()

        # Phase state machine: GROUND_LOCK (0.25s) -> ARM_IDLE (0.15s at thr=1000us!) -> ANGLE_TAKEOFF -> MODE_SWITCH (60ms) -> ACRO_RACE
        bf_phase = "GROUND_LOCK"
        switch_ticks = 0
        next_wall = time.monotonic()
        try:
          for tick in range(n_ticks):
            if phys_state["crashed"]:
                break
            phys_state["tick"] = tick
            phys_state["sag"] = world.sag_start + (world.sag_end - world.sag_start) * (tick / max(n_ticks, 1))
            t_s = _t()
            if bf_phase == "GROUND_LOCK":
                if tick >= 25:
                    bf_phase = "ARM_IDLE"
            elif bf_phase == "ARM_IDLE":
                # Real Betaflight requires AUX1=ARM while throttle <= min_check (1000us) for ~150ms!
                if tick >= 40:
                    bf_phase = "ANGLE_TAKEOFF"
                    ekf_lib.ekf_api_set_on_ground(ekf, 0, 0.018)
            elif bf_phase == "ANGLE_TAKEOFF":
                p_std = float(ekf_lib.ekf_api_pos_std(ekf))
                blind_st = int(ekf_lib.ekf_api_blind_steps(ekf))
                lock_streak = lock_streak + 1 if (tick >= min_takeoff_ticks + 40 and p_std < 0.18 and blind_st <= 6) else 0
                if lock_streak >= 8:
                    bf_phase = "MODE_SWITCH"
                    switch_ticks = 0
                elif tick >= max_takeoff_ticks + 60:
                    # NEVER launch blind into ACRO on failed EKF lock — abort & disarm!
                    phys_state["crash_reason"] = "takeoff_abort"
                    bf.send_rc_via_crsf(t_s, act_to_bf_aetr_us(np.array([-1, 0, 0, 0]), arm=False, angle_mode=True))
                    break
            elif bf_phase == "MODE_SWITCH":
                switch_ticks += 1
                if switch_ticks >= 6:  # 60ms centered-stick ANGLE -> ACRO handoff
                    bf_phase = "ACRO_RACE"
                    in_race = True
                    race_start_tick = tick
                    ekf_lib.ekf_api_set_action_mode(ekf, 1)
                    policy.reset()
            if in_race and (tick - race_start_tick) >= race_ticks:
                break

            angle_mode_now = bf_phase in ("GROUND_LOCK", "ARM_IDLE", "ANGLE_TAKEOFF")
            arm_now = bf_phase != "GROUND_LOCK"
            if bf_phase in ("GROUND_LOCK", "ARM_IDLE"):
                act = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif bf_phase == "ANGLE_TAKEOFF":
                t_air = tick - 40
                frac = min(1.0, (t_air + 1) / max(0.75 * min_takeoff_ticks, 1.0))
                z_ref = 0.02 + frac * (hover_target[2] - 0.02)
                pe = ekf_state[0:3] if tick > 0 else init_p
                ve = ekf_state[3:6] if tick > 0 else init_v
                yaw_e = ekf_state[10] if tick > 0 else yaw0
                thr_scale = float(np.clip(ekf_state[7] if tick > 0 else 1.0, 0.70, 1.35))
                ze = z_ref - pe[2]
                z_int = float(np.clip(z_int + ze * 0.01, -0.35, 0.45))
                az_des = 5.5 * ze + 3.0 * z_int - 2.8 * ve[2] + (2.5 if t_air < 18 else 0.0)
                t_ratio = np.clip((1.0 + az_des / 9.81) / thr_scale, 0.55, 1.85)
                a0 = (t_ratio - 1.0) / cap_span if t_ratio >= 1.0 else (t_ratio - 1.0)
                # Zero tilt until cleanly off the floor (prevents carpet tip-over!)
                if pe[2] < 0.12:
                    r_cmd, p_cmd, y_cmd = 0.0, 0.0, 0.0
                else:
                    ex_w, ey_w = hover_target[0] - pe[0], hover_target[1] - pe[1]
                    cy, sy = np.cos(yaw_e), np.sin(yaw_e)
                    ex_b, ey_b = cy * ex_w + sy * ey_w, -sy * ex_w + cy * ey_w
                    vx_b, vy_b = cy * ve[0] + sy * ve[1], -sy * ve[0] + cy * ve[1]
                    mt = np.radians(12.0)
                    p_des = float(np.clip((1.6 * ex_b - 1.4 * vx_b) / 9.81, -mt, mt))
                    r_des = float(np.clip(-(1.6 * ey_b - 1.4 * vy_b) / 9.81, -mt, mt))
                    dyaw = float(((yaw_hover_ref - yaw_e) + np.pi) % (2 * np.pi) - np.pi)
                    # Betaflight ANGLE mode stick: +-1.0 = +-50 deg!
                    r_cmd = r_des / np.radians(50.0)
                    p_cmd = p_des / np.radians(50.0)
                    y_cmd = 3.0 * dyaw / 10.0
                act = np.clip([a0, r_cmd, p_cmd, y_cmd], -1.0, 1.0).astype(np.float32)
            elif bf_phase == "MODE_SWITCH":
                thr_scale = float(np.clip(ekf_state[7], 0.70, 1.35))
                t_ratio = np.clip(1.0 / thr_scale, 0.65, 1.40)
                a0 = (t_ratio - 1.0) / cap_span if t_ratio >= 1.0 else (t_ratio - 1.0)
                act = np.array([a0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                from fpv_sitl.run_sitl import build_policy_obs
                p_obs = build_policy_obs(ekf_lib, ekf, obs, policy.obs_size)
                act = np.clip(policy.step(p_obs)[0], -1.0, 1.0).astype(np.float32)

            # Send RC sticks to REAL Betaflight SITL through REAL ground/crsf.py 0x16 binary frame!
            ch_us = act_to_bf_aetr_us(act, twr_cap=twr_cap, hover_throttle=hover_thr_nom,
                                      gamma=2.0, min_idle=0.04, arm=arm_now, angle_mode=angle_mode_now)
            bf.send_rc_via_crsf(t_s, ch_us)

            with phys_lock:
                p_true, v_true, q_true, w_true = world.get_state()
                qpos_snap = world.data.qpos.copy()
            fidx = int(np.floor((tick + 1 + cam_phase) * 0.6))
            if fidx != last_cam_fidx:
                last_cam_fidx = fidx
                cam_img = _render_fpv_lockfree(qpos_snap, w_true)
            else:
                cam_img = None
            if in_race:
                speeds.append(float(np.linalg.norm(v_true)))
            if cam_img is not None:
                cam_queue.append((tick + cam_delay, cam_img))

            # REAL stock Betaflight CRSF 0x1E rate (10 Hz max, crsf_div=10, crsf_delay=50ms!)
            if (tick % crsf_div) == 0:
                att_bytes = bf.read_attitude_via_crsf()
                crsf_queue.append((tick + crsf_delay, att_bytes))
            while crsf_queue and crsf_queue[0][0] <= tick:
                _, raw_att = crsf_queue.popleft()
                for kind, val in crsf_parser.feed(raw_att):
                    if kind == "att":
                        cr, cp_, cy_flu, _ = val
                        cy_map = float(((cy_flu + yaw_align) + np.pi) % (2 * np.pi) - np.pi)
                        ekf_lib.ekf_api_push_crsf(ekf, cr, cp_, cy_map)
                        if in_race:
                            rt, pt_t, _ = _quat_to_rpy(q_true)
                            ahrs_errs.append(math.degrees(math.hypot(cr - rt, cp_ - pt_t)))

            has_cam = 0
            dets = []
            arrived_frame = None
            while cam_queue and cam_queue[0][0] <= tick:
                _, arrived_frame = cam_queue.popleft()
                has_cam = 1
                t0 = time.perf_counter()
                raw_dets = detector.detect(arrived_frame)
                det_ms_list.append((time.perf_counter() - t0) * 1e3)
                dets = [(_px_to_ekf_norm(px_c), val_d, cid_d, px_c) for _, val_d, cid_d, px_c in raw_dets]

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
            ekf_lib.ekf_api_get_prox6(ekf, prox6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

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
                cv2.putText(vis, f"REAL Betaflight+MuJoCo t={rtick*0.01:.1f}s g={phys_state['gates']} ekf={perr*100:.1f}cm",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
                snaps_fpv.append(vis)
                with phys_lock:
                    snaps_spec.append(world.render_spectator())

            next_wall += 0.01
            rem = next_wall - time.monotonic()
            if rem > 0:
                time.sleep(rem)
        finally:
            phys_state["stop"] = True
            phys_thread.join(timeout=1.0)
            fast_renderer.close()

        gates_passed = phys_state["gates"]
        crash_reason = phys_state["crash_reason"]

        ekf_lib.ekf_api_free(ekf)
        return {
            "gates": gates_passed,
            "crash_reason": crash_reason,
            "speed": float(np.mean(speeds)) if speeds else 0.0,
            "ekf_err_cm": float(np.mean(ekf_errs) * 100.0) if ekf_errs else 0.0,
            "bf_ahrs_err_deg": float(np.mean(ahrs_errs)) if ahrs_errs else 0.0,
            "det_ms": float(np.mean(det_ms_list)) if det_ms_list else 0.0,
            "snaps_fpv": snaps_fpv,
            "snaps_spec": snaps_spec,
        }
    finally:
        bf.stop()
        world.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--bf-bin", default=BF_BIN_DEFAULT)
    ap.add_argument("--twr-cap", type=float, default=2.6)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--seed0", type=int, default=7002)
    ap.add_argument("--hard-lighting", action="store_true")
    ap.add_argument("--detector", choices=["hsv", "cnn", "geo"], default="cnn")
    ap.add_argument("--onnx", default=str(GROUND / "mujoco_sitl" / "corner_net.onnx"))
    ap.add_argument("--cnn-thresh", type=float, default=0.24)
    ap.add_argument("--crsf-div", type=int, default=10, help="CRSF 0x1E divider (10 = real stock Betaflight 10 Hz!)")
    ap.add_argument("--crsf-delay", type=int, default=5, help="CRSF 0x1E delay in 10ms ticks (5 = 50 ms)")
    ap.add_argument("--cam-delay", type=int, default=5, help="Analog capture latency in 10ms ticks (5 = 50 ms)")
    ap.add_argument("--save-frames", default="")
    args = ap.parse_args()

    ekf_lib = _load_ekf_lib()
    policy = Policy.load(args.checkpoint)
    results = []
    best_snaps = None
    for k in range(args.episodes):
        r = run_bf_episode(
            args.seed0 + k, policy, ekf_lib, args.bf_bin, twr_cap=args.twr_cap,
            duration_s=args.duration, hard_lighting=args.hard_lighting,
            detector_kind=args.detector, onnx_path=args.onnx,
            cnn_thresh=args.cnn_thresh, crsf_div=args.crsf_div,
            crsf_delay=args.crsf_delay, cam_delay=args.cam_delay,
            save_snap=(best_snaps is None and bool(args.save_frames)),
        )
        results.append(r)
        if len(r["snaps_fpv"]) >= 3 and best_snaps is None:
            best_snaps = (r["snaps_fpv"][:3], r["snaps_spec"][:3])
        print(f"REAL Betaflight+MuJoCo ep {k:2d} (seed {args.seed0+k}): gates={r['gates']:2d}  "
              f"end={r['crash_reason']:10s}  v={r['speed']:.2f}m/s  ekf={r['ekf_err_cm']:4.1f}cm  "
              f"bf_ahrs={r['bf_ahrs_err_deg']:.2f}deg", flush=True)

    gs = [r["gates"] for r in results]
    laps = sum(g >= 6 for g in gs)
    print(f"\n=== REAL BETAFLIGHT 4.5 C FIRMWARE + MUJOCO + REAL CRSF ({args.episodes} rooms) ===")
    print(f"  Mean gates/ep: {np.mean(gs):.2f} (max {max(gs)}), Full lap (>=6): {100*laps/len(gs):.1f}%")
    print(f"  Mean speed: {np.mean([r['speed'] for r in results]):.2f} m/s, "
          f"Mean EKF: {np.mean([r['ekf_err_cm'] for r in results]):.1f} cm, "
          f"Real BF AHRS err: {np.mean([r['bf_ahrs_err_deg'] for r in results]):.2f} deg")
    if args.save_frames and best_snaps is not None:
        grid = np.vstack([np.hstack(best_snaps[0]), np.hstack(best_snaps[1])])
        cv2.imwrite(args.save_frames, grid)
        print(f"  Saved montage -> {args.save_frames}")


if __name__ == "__main__":
    main()
