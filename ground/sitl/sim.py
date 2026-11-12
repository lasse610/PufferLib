"""Software-in-the-loop (SITL): the real ground station flies a simulated drone.

Everything between the cameras and the motors is simulated on a 2 ms clock; the ground
station code (tracking, filter, policy, mapping, safety, flight phases) runs unchanged:

    drone (training physics + CTBR rate loop, plant.c)
      -> cameras: fixed fps, random phase, readout + transfer latency, pixel noise,
         dropouts, merged blobs, calibration error, LED layout error
      -> GroundStation.tick() at 100 Hz (+ compute time)
      -> ELRS: packet rate, air latency
      -> virtual Betaflight: CRSF channels -> sticks, setpoint smoothing, linear rates,
         throttle -> thrust with the TRUE curve and battery sag
      -> drone

`Reality` describes the hardware. It is deliberately modelled differently from the
training randomization (throttle curve, battery sag, setpoint smoothing, camera timing),
so a policy that survives here is not just being tested on its training distribution.
"""

import ctypes
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from flight import ratio_to_a0
from policy import Policy
from quat import quat_exp, quat_mul, quat_to_matrix, rotation_angle_deg
from run import GroundStation, load_config
from sitl import render
from tracking import synth
from tracking.camera import Camera
from tracking.detect import DetectConfig

HERE = Path(__file__).resolve().parent
GROUND = HERE.parent
REPO = GROUND.parent
ROOM = synth.ROOM            # 3 x 3.5 x 2.5 m, origin at a floor corner (ground frame)
DRONE_RADIUS = 0.05          # m, as in task_room.h
FLOOR_CRASH_SPEED = 2.0      # m/s, vertical impact that counts as a crash (a 65 mm whoop
                             # shrugs off a drop from ~20 cm, which is ~2 m/s)
FLOOR_CRASH_TILT = 60.0      # deg, touching the floor this tilted counts as a crash


# --- plant -------------------------------------------------------------------------------

def _load_lib():
    src = HERE / "plant.c"
    deps = [src, REPO / "ocean/drone/physics.h", REPO / "ocean/drone/dronelib.h"]
    lib = HERE / "build" / "libplant.so"
    if not lib.exists() or lib.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        # Build to a private name, then rename: parallel workers never load a half-written
        # library (sitl_eval also builds once before starting its pool).
        lib.parent.mkdir(exist_ok=True)
        tmp = lib.with_name(f"libplant.{os.getpid()}.so")
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-w", f"-I{REPO / 'ocean/drone'}",
                        str(src), "-lm", "-o", str(tmp)], check=True)
        os.replace(tmp, lib)
    so = ctypes.CDLL(str(lib))
    f, i, u, p = ctypes.c_float, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p
    fp = ctypes.POINTER(ctypes.c_float)
    so.plant_new.argtypes, so.plant_new.restype = [i, f, u, f, f, f, f, f, f], p
    so.plant_reset_iterm.argtypes = [p]
    so.plant_free.argtypes = [p]
    so.plant_get_state.argtypes = [p, fp]
    so.plant_set_state.argtypes = [p, fp]
    so.plant_set_thrust_scale.argtypes = [p, f]
    so.plant_step.argtypes = [p, fp, i]
    so.plant_dt.restype = f
    so.plant_nominal_twr.argtypes, so.plant_nominal_twr.restype = [p], f
    return so


_LIB = None


class Plant:
    """One drone: training physics + CTBR rate loop. State: pos vel quat(wxyz) omega rpm."""

    def __init__(self, profile, dr, seed, max_rate, kp, kd, ki=0.0, i_limit=0.3, relax_hz=0.0):
        global _LIB
        _LIB = _LIB or _load_lib()
        self.lib = _LIB
        self.h = self.lib.plant_new(profile, dr, seed, max_rate, kp, kd, ki, i_limit, relax_hz)
        self.dt = float(self.lib.plant_dt())
        self.twr = float(self.lib.plant_nominal_twr(self.h))   # physical, uncapped
        self._buf = (ctypes.c_float * 17)()
        self._a = (ctypes.c_float * 4)()

    def state(self):
        self.lib.plant_get_state(self.h, self._buf)
        return np.array(self._buf, dtype=np.float64)

    def set_state(self, s):
        for k in range(17):
            self._buf[k] = float(s[k])
        self.lib.plant_set_state(self.h, self._buf)

    def reset_iterm(self):
        self.lib.plant_reset_iterm(self.h)

    def set_thrust_scale(self, scale):
        self.lib.plant_set_thrust_scale(self.h, float(scale))

    def step(self, action, armed):
        for k in range(4):
            self._a[k] = float(action[k])
        self.lib.plant_step(self.h, self._a, int(bool(armed)))

    def close(self):
        if self.h:
            self.lib.plant_free(self.h)
            self.h = None


# --- hardware model ----------------------------------------------------------------------

@dataclass
class Reality:
    seed: int = 0
    # airframe (plant = training physics with this much randomization around the profile)
    profile: int = 1
    dr: float = 0.0
    # Betaflight rate loop actually on the drone (scales the plant's CTBR gains)
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    # Betaflight's rate I-term, as I-gain / P-gain (1/s). Betaflight scales P by 0.032 and I
    # by 0.244 per second, so its 45/80 roll defaults are ~13.5/s; whoop tunes ~7-12/s.
    # 0 = no I-term (what the policies trained with). iterm_relax (RP, setpoint) at relax_hz.
    ki_ratio: float = 0.0
    relax_hz: float = 15.0
    airmode_start: float = 0.25      # airmode activates when the throttle first passes this;
    min_check: float = 0.05          # before that the I-term is zeroed while throttle < this
    rate_scale: float = 1.0          # actual deg/s per stick vs the configured linear rates
    rc_smoothing_tau: float = 0.010  # s, first-order setpoint smoothing in the FC
    # thrust: thrust/(m g) = sag * (u / hover_true) ** gamma_true, hover_true = cfg * (1 + err)
    hover_throttle_err: float = 0.0
    gamma_true: float = 2.0
    sag_start: float = 1.0
    sag_end: float = 1.0
    # radio and ground station
    packet_hz: float = 250.0
    air_latency_s: float = 0.002
    aux_slots: int = 7               # ELRS hybrid: AUX2..AUX8 share one slot per packet, so
                                     # the ANGLE switch (AUX2) updates every aux_slots packets
    angle_trim_deg: float = 0.0      # FC accelerometer trim: ANGLE mode levels this far off
    angle_limit_scale: float = 1.0   # FC angle_limit / the configured bf_angle_limit_deg
    compute_s: float = 0.004         # tracking + policy time before the frame is sent
    # cameras
    width: int = 320
    fps: float = 187.0
    cam_extra_latency_s: float = 0.003   # after one frame period of readout/transfer
    noise_px: float = 0.2
    dropout: float = 0.0
    merge_px: float = 1.5
    calib_pos_mm: float = 0.0        # error of the calibrated camera centres
    calib_rot_deg: float = 0.0       # error of the calibrated camera orientations
    calib_scale_err: float = 0.0     # common scale error of the calibration (scale stick)
    led_err_mm: float = 0.0          # true LED positions vs the configured layout
    # Image-level camera model (sitl/render.py). Off: projected points + noise_px, merged
    # below merge_px (the old model, optimistic: real blobs are 2-4 px and merge sooner).
    render: bool = False
    psf_sigma: float = 0.8           # px, blur of an LED spot
    led_gain: float = 2.5            # LED brightness at 3 m on its axis, x full scale
    led_half_angle_deg: float = 60.0 # LED axis = body up; brightness halves at this angle
    bg_noise: float = 2.0            # grey levels
    floor_reflect: float = 0.0       # floor reflection brightness (0 = matte floor). With the
                                     # LEDs facing up nothing reaches a camera above the floor
                                     # (the mirrored LED faces away), unless tilted > ~50 deg
    readout_s: float = 0.0           # rolling shutter: top-to-bottom row time offset

    @classmethod
    def random(cls, seed, cam_mode=None):
        """A plausible home setup: calibration a bit off, battery anywhere in the pack."""
        r = np.random.default_rng(seed)
        # 640x480@60 is not sampled: with unsynced cameras most frame pairs are more than
        # max_skew_s apart, so tracking only succeeds ~40-50% of ticks (see HOME_FLIGHT.md).
        width, fps = cam_mode or (320, 187.0)
        sag = r.uniform(0.75, 1.05)
        return cls(
            seed=seed, dr=r.uniform(0.0, 0.15),
            kp_scale=r.uniform(0.7, 1.3), kd_scale=r.uniform(0.7, 1.3),
            rate_scale=r.uniform(0.9, 1.1), rc_smoothing_tau=r.uniform(0.005, 0.02),
            hover_throttle_err=r.uniform(-0.15, 0.15), gamma_true=r.uniform(1.6, 2.4),
            sag_start=sag, sag_end=sag - r.uniform(0.0, 0.05),
            packet_hz=float(r.choice([150.0, 250.0, 500.0])), air_latency_s=r.uniform(0.001, 0.004),
            aux_slots=7, angle_trim_deg=r.uniform(0.0, 3.0), angle_limit_scale=r.uniform(0.9, 1.1),
            compute_s=r.uniform(0.002, 0.010), width=int(width), fps=float(fps),
            cam_extra_latency_s=r.uniform(0.002, 0.006), noise_px=r.uniform(0.05, 0.3),
            # Calibration error: above what the idealized synthetic calibration gives (that
            # one keeps the true intrinsics and sees the wand from all cameras at once), but
            # within the README's acceptance (reprojection < 0.5 px; 0.25 deg ~ 0.9 px).
            dropout=r.uniform(0.0, 0.05), calib_pos_mm=r.uniform(0.0, 4.0),
            calib_rot_deg=r.uniform(0.0, 0.25), led_err_mm=r.uniform(0.0, 1.5),
            # Drawn last so every earlier field keeps its value for a given seed.
            ki_ratio=r.uniform(6.0, 14.0),
            render=True, psf_sigma=r.uniform(0.6, 1.1), led_gain=r.uniform(2.0, 4.0),
            led_half_angle_deg=r.uniform(60.0, 70.0), bg_noise=r.uniform(1.0, 4.0),
            floor_reflect=float(r.uniform(0.05, 0.3) * (r.random() < 0.5)),
            readout_s=r.uniform(0.0035, 0.005), calib_scale_err=r.normal(0.0, 0.003),
        )


@dataclass
class Scenario:
    duration_s: float = 32.0
    arm_at_s: float = 1.0            # the operator presses a, and again every 0.5 s if refused
    land_at_s: float = 22.0
    hover_s: float = 4.0             # first target held this long before waypoints start
    waypoint_every_s: float = 3.0
    waypoint_step_m: float = 0.8     # the policy trained on moves of up to 1 m
    start_xy_jitter_m: float = 0.3
    # Camera layout (tracking/synth.py LAYOUTS). It sets the cameras, the safety box, hard
    # margin and target (replacing ground.toml's), and the waypoint range: inside the
    # policy's training range (0.5 m from walls, z 0.5-2.0) and well inside the box.
    layout: str = "walls"
    cameras: int = 3
    led_scale: float = 1.0           # scales [leds] layout (true and configured)


# --- cameras -----------------------------------------------------------------------------

def _perturb_camera(cam, rng, pos_mm, rot_deg):
    """Calibration error: rotate the camera and move its centre a little."""
    dR = quat_to_matrix(quat_exp(np.radians(rot_deg) * rng.normal(0, 1, 3) / np.sqrt(3)))
    R = dR @ cam.R
    c = cam.center + 1e-3 * pos_mm * rng.normal(0, 1, 3) / np.sqrt(3)
    return Camera(cam.name, cam.K, cam.dist, cam.size, R, -R @ c)


class SitlCameras:
    """Frame k of camera c is exposed at t_k = phase_c + k / fps and becomes available one
    frame period plus `cam_extra_latency_s` later. Pixels come from the true drone pose at
    t_k (state history at the 2 ms plant step)."""

    def __init__(self, cams, layout_true, reality, history, rng, stamp_offset_s, det_cfg=DetectConfig()):
        self.cams, self.layout, self.re, self.hist, self.rng = cams, layout_true, reality, history, rng
        self.det_cfg = det_cfg
        self.period = 1.0 / reality.fps
        self.phase = rng.uniform(0, self.period, len(cams))
        self.latency = self.period + reality.cam_extra_latency_s
        # Like capture.CameraStream: the frame is stamped on arrival, then the configured
        # nominal offset is subtracted. The residual (true latency - offset) is a real error.
        self.stamp_offset_s = stamp_offset_s
        self.cache = {}

    def frames(self, now):
        out = []
        for c, cam in enumerate(self.cams):
            k = int(np.floor((now - self.latency - self.phase[c]) / self.period))
            if k < 0:
                out.append(None)
                continue
            key = (c, k)
            if key not in self.cache:
                tk = self.phase[c] + k * self.period
                if self.re.render:
                    blobs = self._render(cam, tk)
                else:
                    pos, quat = self.hist.pose_at(tk)
                    X = synth.led_world(self.layout, pos, quat)
                    px, _ = synth.observe([cam], X, self.re.noise_px, self.re.dropout,
                                          self.re.merge_px, rng=self.rng)
                    blobs = px[0]
                self.cache[key] = (tk + self.latency - self.stamp_offset_s, blobs)
                if len(self.cache) > 64:
                    self.cache.pop(next(iter(self.cache)))
            out.append(self.cache[key])
        return out

    def _render(self, cam, tk):
        """tk = exposure time of the image centre row. Rolling shutter: row y is exposed at
        tk + (y / H - 0.5) * readout_s; each LED is placed at its own row's time."""
        re, H = self.re, cam.size[1]
        pos, quat = self.hist.pose_at(tk)
        X = synth.led_world(self.layout, pos, quat)
        if re.readout_s > 0:
            y = cam.project(X)[0][:, 1]
            ti = tk + (np.clip(y, 0, H) / H - 0.5) * re.readout_s
            X = np.array([synth.led_world(self.layout[i:i + 1], *self.hist.pose_at_interp(t))[0]
                          for i, t in enumerate(ti)])
            quat = self.hist.pose_at(tk)[1]
        up = quat_to_matrix(quat)[:, 2]
        axes = np.repeat(up[None, :], len(X), axis=0)
        level = render.brightness(X, axes, cam.center, re.led_gain, re.led_half_angle_deg)
        level[self.rng.random(len(X)) < re.dropout] = 0.0
        if re.floor_reflect > 0:
            Xr, ar = X * [1, 1, -1], axes * [1, 1, -1]      # mirror image in the floor z = 0
            X = np.vstack([X, Xr])
            level = np.concatenate([level, re.floor_reflect *
                                    render.brightness(Xr, ar, cam.center, re.led_gain,
                                                      re.led_half_angle_deg)])
        px, depth = cam.project(X)
        level = np.where(depth > 0.05, level, 0.0)
        px = px + self.rng.normal(0, re.noise_px, px.shape)
        return render.render_detect(px, level, cam.size, re.psf_sigma, re.bg_noise, self.rng,
                                    self.det_cfg)

    def close(self):
        pass


class History:
    def __init__(self, dt):
        self.dt, self.t0, self.states = dt, 0.0, []

    def add(self, s):
        self.states.append(s)

    def pose_at(self, t):
        i = int(round((t - self.t0) / self.dt))
        s = self.states[min(max(i, 0), len(self.states) - 1)]
        return s[0:3], s[6:10]

    def pose_at_interp(self, t):
        """Position interpolated between plant steps (attitude: nearest step)."""
        f = (t - self.t0) / self.dt
        i = min(max(int(np.floor(f)), 0), len(self.states) - 1)
        j = min(i + 1, len(self.states) - 1)
        a = min(max(f - i, 0.0), 1.0)
        pos = (1 - a) * self.states[i][0:3] + a * self.states[j][0:3]
        return pos, self.pose_at(t)[1]


class RecordingLink:
    """Stands in for CrsfLink: keeps the frames the ground station sends."""

    def __init__(self):
        self.frames_sent = 0
        self.sent = []

    def send_us(self, channels_us):
        self.frames_sent += 1
        self.sent.append(list(channels_us))
        return None

    def close(self):
        pass


# --- the loop ----------------------------------------------------------------------------

STAND_POLE_R = 0.03     # m
STAND_LEG_R = 0.40      # m, tripod footprint radius at the floor ...
STAND_LEG_H = 0.70      # m, ... shrinking to the pole at this height


def _hits_stand(p, cam_center, r):
    """Light stand under a camera: a pole up to the camera plus tripod legs, modelled as a
    cone from STAND_LEG_R at the floor to the pole at STAND_LEG_H."""
    if p[2] > cam_center[2]:
        return False
    d = np.hypot(p[0] - cam_center[0], p[1] - cam_center[1])
    legs = STAND_LEG_R * max(0.0, 1.0 - p[2] / STAND_LEG_H)
    return d < max(STAND_POLE_R, legs) + r


def _tilt_deg(q):
    return float(np.degrees(np.arccos(np.clip(quat_to_matrix(q)[2, 2], -1.0, 1.0))))


def run(reality=None, scenario=None, config=None, checkpoint=None, sim_twr=None, verbose=False):
    """Fly one scenario. Returns a dict of metrics (see the end of this function).
    sim_twr: the policy's training thrust scale (ctbr_max_thrust if it was capped), for the
    ground station's mapping; the plant always has its physical thrust."""
    re, sc = reality or Reality(), scenario or Scenario()
    cfg = load_config(config or GROUND / "ground.toml")
    if checkpoint is not None:
        cfg["policy"]["checkpoint"] = str(Path(checkpoint).resolve())
    if sim_twr is not None:
        cfg["mapping"]["sim_twr"] = float(sim_twr)
    rng = np.random.default_rng(re.seed)
    m = cfg["mapping"]
    lay = synth.LAYOUTS[sc.layout]
    cfg["safety"]["box_min"], cfg["safety"]["box_max"] = list(lay["box"][0]), list(lay["box"][1])
    cfg["safety"]["box_hard_margin"] = lay["hard_margin"]
    cfg["target"]["position"] = list(lay["target"])
    centre_xy = 0.5 * (np.array(lay["box"][0][:2]) + np.array(lay["box"][1][:2]))
    max_rate = m["sim_max_rate"]

    # Rate gains for the plant's rate loop: the training defaults (drone.h) times the
    # reality scale. Whoop profile: kp 60, kd 1.0.
    kp, kd = {0: (16.0, 1.0), 1: (60.0, 1.0)}[re.profile]
    plant = Plant(re.profile, re.dr, re.seed + 1, max_rate, kp * re.kp_scale, kd * re.kd_scale,
                  ki=re.ki_ratio * kp * re.kp_scale, relax_hz=re.relax_hz)
    airmode_on = False
    dt, plant_twr = plant.dt, plant.twr
    yaw = rng.uniform(-np.pi, np.pi)
    start = np.zeros(17)
    start[0:2] = centre_xy + rng.uniform(-1, 1, 2) * sc.start_xy_jitter_m
    start[6:10] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    plant.set_state(start)

    size = (re.width, re.width * 3 // 4)
    cams_true = synth.room_cameras(sc.cameras, seed=re.seed, size=size, layout=sc.layout)
    cams_cal = [_perturb_camera(c, rng, re.calib_pos_mm, re.calib_rot_deg) for c in cams_true]
    if re.calib_scale_err:
        s = 1.0 + re.calib_scale_err
        cams_cal = [Camera(c.name, c.K, c.dist, c.size, c.R, -c.R @ (c.center * s)) for c in cams_cal]
    if sc.led_scale != 1.0:
        cfg["leds"]["layout"] = (np.array(cfg["leds"]["layout"]) * sc.led_scale).tolist()
    layout_cfg = np.array(cfg["leds"]["layout"])
    layout_true = layout_cfg + 1e-3 * re.led_err_mm * rng.normal(0, 1, layout_cfg.shape) / np.sqrt(3)
    hist = History(dt)
    hist.add(plant.state())
    stamp_offset = cfg["cameras"].get("stamp_offset_s", 1.0 / re.fps + 0.002)
    source = SitlCameras(cams_true, layout_true, re, hist, rng, stamp_offset,
                         DetectConfig(**cfg.get("detect", {})))
    link = RecordingLink()
    logs = []

    def log(msg):
        logs.append((t, msg))
        if verbose:
            print(f"{t:7.3f} {msg}")

    t = 0.0
    policy = Policy.load(cfg["_dir"] / cfg["policy"]["checkpoint"], cfg["policy"]["obs_size"],
                         cfg["policy"]["num_actions"], cfg["policy"]["hidden"], cfg["policy"]["layers"])
    gs = GroundStation(cfg, cams_cal, source, link, policy, log=log)

    # Waypoints: hold the first target, then moves of up to waypoint_step_m.
    lo, hi = (np.array(b, float) for b in lay["waypoints"])
    targets = [(0.0, np.clip(np.array(cfg["target"]["position"], float), lo, hi))]
    tw = sc.arm_at_s + sc.hover_s
    while tw < sc.land_at_s:
        prev = targets[-1][1]
        step = rng.normal(0, 1, 3)
        step *= rng.uniform(0.3, 1.0) * sc.waypoint_step_m / np.linalg.norm(step)
        targets.append((tw, np.clip(prev + step, lo, hi)))
        tw += sc.waypoint_every_s
    gs.target = targets[0][1].copy()

    # Radio / FC state.
    gs_period, next_gs = 0.01, 0.0
    pending = []                   # (time it reaches the TX module, channels)
    tx_latest = None
    next_packet = rng.uniform(0, 1.0 / re.packet_hz)
    in_air = []                    # (delivery time at the FC, channels)
    fc_ch = None
    sm = np.array([0.0, 0.0, 0.0, 0.0])   # smoothed roll, pitch, yaw sticks and throttle
    hover_true = m["hover_throttle"] * (1.0 + re.hover_throttle_err)
    land_done = False
    next_arm_try = sc.arm_at_s
    ch_arm, ch_angle = m.get("ch_arm", 4), m.get("ch_angle", 5)
    angle_gain = 6.0               # 1/s: Betaflight ANGLE mode, rate per rad of tilt error
    packet_i, aux_phase = 0, int(rng.integers(re.aux_slots))
    fc_angle = False               # ANGLE switch as the FC last received it (round-robin)
    trim_dir = rng.uniform(0, 2 * np.pi)
    trim = np.radians(re.angle_trim_deg) * np.array([np.cos(trim_dir), np.sin(trim_dir)])

    crash, crash_reason, crash_t = False, "", None
    airborne = False
    last_sag = 1.0
    samples = []                   # per GS tick: t, true pos, tracked pos, target, phase, tilt, omega err
    n_steps = int(round(sc.duration_s / dt))
    target_idx = 0
    for step_i in range(n_steps):
        t = step_i * dt
        while target_idx + 1 < len(targets) and t >= targets[target_idx + 1][0]:
            target_idx += 1
            gs.target = targets[target_idx][1].copy()

        # Ground station tick (100 Hz). Frames available now; the output leaves after compute_s.
        if t >= next_gs - 1e-9:
            keys = ""
            if (t >= next_arm_try and gs.safety.state == "disarmed" and not land_done
                    and t < sc.arm_at_s + 5.0 and gs.flight.phase == "idle"):
                keys += "a"           # operator (re)tries arming until tracking is healthy
                next_arm_try = t + 0.5
            if t >= sc.land_at_s and not land_done:
                keys += "l"            # retried each tick until the ground station accepts it
            ch = gs.tick(t, keys)
            if "l" in keys and gs.flight.phase in ("approach", "descend", "done", "idle"):
                land_done = True
            pending.append((t + re.compute_s, list(ch)))
            next_gs += gs_period
            s = hist.states[-1]
            st = gs.tracker.state(t)
            samples.append((t, s[0:3].copy(), None if st is None else st[0].copy(),
                            gs.target.copy(), gs.flight.phase,
                            "blind" if gs.was_blind else gs.safety.state, _tilt_deg(s[6:10]),
                            None if st is None else float(np.linalg.norm(st[3] - s[10:13])),
                            None if st is None else st[4]))

        # TX module: each packet carries the newest frame that reached it.
        while pending and pending[0][0] <= t:
            tx_latest = pending.pop(0)[1]
        if t >= next_packet:
            if tx_latest is not None:
                in_air.append((t + re.air_latency_s, tx_latest, packet_i % re.aux_slots == aux_phase))
            packet_i += 1
            next_packet += 1.0 / re.packet_hz
        while in_air and in_air[0][0] <= t:
            _, fc_ch, aux_slot = in_air.pop(0)
            if aux_slot:
                fc_angle = fc_ch[ch_angle] > 1500

        # Virtual Betaflight.
        armed = fc_ch is not None and fc_ch[ch_arm] > 1500
        if fc_ch is not None:
            raw = np.array([(fc_ch[m["ch_roll"]] - 1500) / 500, (fc_ch[m["ch_pitch"]] - 1500) / 500,
                            (fc_ch[m["ch_yaw"]] - 1500) / 500, (fc_ch[m["ch_throttle"]] - 1000) / 1000])
            a_s = 1.0 - np.exp(-dt / re.rc_smoothing_tau) if re.rc_smoothing_tau > 0 else 1.0
            sm = sm + a_s * (raw - sm)
        if not armed:
            sm[:] = [0.0, 0.0, 0.0, 0.0]
            airmode_on = False
        elif sm[3] > re.airmode_start:
            airmode_on = True
        if not airmode_on and sm[3] < re.min_check:   # Betaflight: pidResetIterm at low throttle
            plant.reset_iterm()
        u = max(sm[3], 0.0)
        frac = min(t / sc.duration_s, 1.0)
        sag = re.sag_start + frac * (re.sag_end - re.sag_start)
        if abs(sag - last_sag) > 1e-4:   # battery sag lowers thrust at every throttle, max included
            plant.set_thrust_scale(sag)
            last_sag = sag
        ratio = (u / hover_true) ** re.gamma_true if u > 0 else 0.0
        rate = np.radians(m["bf_rate_dps"]) * re.rate_scale
        # Physical truth (see mapping.py): roll high = +wx, pitch high = +wy, yaw high = -wz.
        w = np.array([sm[0], sm[1], -sm[2]]) * rate
        if fc_ch is not None and fc_angle:
            # ANGLE mode: roll/pitch sticks are attitude setpoints (full stick = angle limit),
            # yaw stick stays a rate. Euler ZYX in the FLU body frame: +roll = roll right,
            # +pitch = nose down.
            R = quat_to_matrix(hist.states[-1][6:10])
            pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
            roll = np.arctan2(R[2, 1], R[2, 2])
            lim = np.radians(m.get("bf_angle_limit_deg", 60.0)) * re.angle_limit_scale
            w[0] = angle_gain * (sm[0] * lim + trim[0] - roll)
            w[1] = angle_gain * (sm[1] * lim + trim[1] - pitch)
        plant.step([ratio_to_a0(ratio, plant_twr), *(w / max_rate)], armed)

        # Floor, walls, ceiling.
        s = plant.state()
        if s[2] > 0.03:
            airborne = True
        if s[2] < 0.0:
            if airborne and not crash and (-s[5] > FLOOR_CRASH_SPEED or _tilt_deg(s[6:10]) > FLOOR_CRASH_TILT):
                crash, crash_reason, crash_t = True, f"floor impact {-s[5]:.2f} m/s, tilt {_tilt_deg(s[6:10]):.0f} deg", t
            yaw_now = 2 * np.arctan2(s[9], s[6])
            s[2], s[3:6], s[10:13] = 0.0, 0.0, 0.0
            s[6:10] = [np.cos(yaw_now / 2), 0.0, 0.0, np.sin(yaw_now / 2)]
            plant.set_state(s)
            airborne = False
        r = DRONE_RADIUS
        if not crash and (s[0] < r or s[0] > ROOM[0] - r or s[1] < r or s[1] > ROOM[1] - r
                          or s[2] > ROOM[2] - r):
            crash, crash_reason, crash_t = True, "wall/ceiling", t
        if not crash and lay.get("stand_obstacles"):
            for c in cams_true:
                if _hits_stand(s[0:3], c.center, r):
                    crash, crash_reason, crash_t = True, "camera stand", t
                    break
        hist.add(s)
        if crash:
            break

    plant.close()
    return _metrics(samples, logs, crash, crash_reason, crash_t, re, sc)


def _metrics(samples, logs, crash, crash_reason, crash_t, re, sc):
    handover = next((t for t, msg in logs if "handover" in msg), None)
    blind = sum(msg.startswith("SAFETY") and "blind hold" in msg for _, msg in logs)
    box_exits = sum("outside safety box" in msg for _, msg in logs)
    disarms = [msg for _, msg in logs if "-> disarmed" in msg or "-> killed" in msg]
    landed = any("landed" in msg for _, msg in logs)
    policy_samples = [s for s in samples if s[4] == "policy" and s[5] != "blind"]
    fly = [s for s in policy_samples if handover is not None and s[0] >= handover + 1.0]
    err = np.array([np.linalg.norm(s[1] - s[3]) for s in fly]) if fly else np.array([np.nan])
    trk = np.array([np.linalg.norm(s[1] - s[2]) for s in samples if s[2] is not None and s[0] > sc.arm_at_s])
    werr = np.array([s[7] for s in samples if s[7] is not None and s[0] > sc.arm_at_s])
    age = np.array([s[8] for s in samples if s[8] is not None and s[0] > sc.arm_at_s])
    tilt = np.array([s[6] for s in fly]) if fly else np.array([np.nan])
    return {
        "seed": re.seed,
        "crash": crash, "crash_reason": crash_reason, "crash_t": crash_t,
        "handover_t": handover, "landed": landed and not crash,
        "disarms": disarms,
        "blind_events": blind,
        "box_exits": box_exits,
        "err_mean_m": float(np.nanmean(err)), "err_p95_m": float(np.nanpercentile(err, 95)),
        "near10_frac": float(np.mean(err < 0.10)) if fly else 0.0,
        "tilt_max_deg": float(np.nanmax(tilt)),
        "track_err_mm": float(1e3 * np.mean(trk)) if len(trk) else float("nan"),
        "omega_err_rms": float(np.sqrt(np.mean(werr ** 2))) if len(werr) else float("nan"),
        "track_age_ms": float(1e3 * np.mean(age)) if len(age) else float("nan"),
        "policy_s": len(policy_samples) * 0.01,   # all policy-flown time (excl. blind holds)
        "reality": asdict(re),
    }
