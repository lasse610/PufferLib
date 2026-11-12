"""Ground station main loop (100 Hz): cameras -> tracking -> observation -> policy ->
RC channels -> CRSF.

    uv run python run.py                      # real cameras + TX module
    uv run python run.py --dry-run            # real cameras, log CRSF frames instead of sending
    uv run python run.py --dry-run --synthetic  # no hardware at all (synthetic cameras)
    uv run python run.py --bench              # sign test: send test sticks, never arm

Keys: a = arm (then scripted take-off, then the policy), l = scripted landing, d = disarm,
SPACE = kill (latched disarm until restart), q = quit.
Bench keys: 0 = zero action, 1/2/3 = +roll/+pitch/+yaw rate (sim body axes), 4/5 = thrust up/down.
Bench mode also prints the tracked position, nose/up axes and body rates at 5 Hz.
"""

import argparse
import csv
import os
import select
import signal
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from crsf import CrsfLink
from flight import Flight, FlightConfig
from mapping import (MappingConfig, action_to_sticks, angle_to_sticks, channels_us,
                     disarm_channels, thrust_ratio)
from obs import build_observation
from policy import Policy
from quat import quat_to_matrix
from safety import Safety, SafetyConfig
from tracking.detect import DetectConfig
from tracking.filter import FilterConfig
from tracking.pose import layout_separation
from tracking.tracker import Tracker, TrackerConfig

RATE_HZ = 100.0

BENCH_ACTIONS = {
    "0": [0.0, 0.0, 0.0, 0.0],
    "1": [0.0, 0.3, 0.0, 0.0],   # +wx: roll right  -> roll channel high
    "2": [0.0, 0.0, 0.3, 0.0],   # +wy: nose down   -> pitch channel high
    "3": [0.0, 0.0, 0.0, 0.3],   # +wz: nose left   -> yaw channel LOW
    "4": [0.3, 0.0, 0.0, 0.0],
    "5": [-0.5, 0.0, 0.0, 0.0],
}


def load_config(path):
    path = Path(path)
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_dir"] = path.resolve().parent
    return cfg


def _tuple_fields(d):
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


class CameraSource:
    """Real cameras: one capture thread each; returns the newest (t, blobs) per camera."""

    def __init__(self, cfg):
        from tracking.capture import CameraStream
        c = cfg["cameras"]
        det = DetectConfig(**cfg.get("detect", {}))
        self.streams = [CameraStream(dev, det, width=c["width"], height=c["height"], fps=c["fps"],
                                     exposure=c.get("exposure"), gain=c.get("gain"),
                                     buffers=c.get("buffers", 2), controls=c.get("v4l2_controls"),
                                     stamp_offset_s=c.get("stamp_offset_s"))
                        for dev in c["devices"]]
        self.fps = c["fps"]
        self.next_report = None
        for s in self.streams:
            s.start()

    def report(self, now):
        """Every 5 s: measured frame rate and dropped frames per camera."""
        if self.next_report is None:
            self.next_report = now + 5.0
        if now < self.next_report:
            return
        self.next_report = now + 5.0
        parts = [f"{s.fps_measured:5.1f} fps {s.gaps:4d} gaps" for s in self.streams]
        slow = any(s.fps_measured < 0.9 * self.fps for s in self.streams)
        print(("WARNING: camera frame rate low (USB bandwidth? buffers?): " if slow else "cameras: ")
              + " | ".join(parts))

    def frames(self, now):
        self.report(now)
        out = []
        for s in self.streams:
            latest = s.get()
            out.append(None if latest is None else (latest[1], latest[2]))
        return out

    def close(self):
        for s in self.streams:
            s.stop()


class SyntheticSource:
    """Synthetic cameras watching a drone that sits still at `pos` (or follows `motion`).
    For dry runs and tests without hardware. Frames are unsynced at 187 fps."""

    def __init__(self, cams, layout, pos, noise_px=0.2, fps=187.0, seed=0):
        from tracking import synth
        self.synth, self.cams, self.layout = synth, cams, np.asarray(layout)
        self.pos, self.quat = np.asarray(pos, float), np.array([1.0, 0, 0, 0])
        self.noise, self.fps = noise_px, fps
        self.rng = np.random.default_rng(seed)
        self.phases = self.rng.uniform(0, 1 / fps, len(cams))
        self.visible = True

    def frames(self, now):
        if not self.visible:
            return [None] * len(self.cams)
        out = []
        for c, cam in enumerate(self.cams):
            tc = np.floor((now - 0.004 - self.phases[c]) * self.fps) / self.fps + self.phases[c]
            px, _ = self.synth.observe([cam], self.synth.led_world(self.layout, self.pos, self.quat),
                                       self.noise, rng=self.rng)
            out.append((tc, px[0]))
        return out

    def close(self):
        pass


class GroundStation:
    def __init__(self, cfg, cams, source, link, policy, log=print, log_path=None, bench=False):
        self.cfg, self.source, self.link, self.policy, self.log = cfg, source, link, policy, log
        self.bench = bench
        self.mapping = MappingConfig.from_dict(cfg["mapping"])
        self.safety = Safety(SafetyConfig(**_tuple_fields(cfg["safety"])), log=log)
        layout = np.array(cfg["leds"]["layout"])
        sep = layout_separation(layout)
        if sep < 0.008:
            log(f"WARNING: LED pair distances differ by only {1000 * sep:.1f} mm; labeling may flip")
        self.tracker = Tracker(cams, layout, TrackerConfig(**cfg.get("tracker", {})),
                               FilterConfig(**cfg.get("filter", {})))
        self.target = np.array(cfg["target"]["position"], float)
        self.flight = Flight(FlightConfig(**cfg.get("flight", {})), self.mapping.sim_twr)
        # The bedroom policy only saw targets 0.5 m from walls, floor and ceiling.
        lo, hi = np.array(self.safety.cfg.box_min), np.array(self.safety.cfg.box_max)
        if not (0.5 <= self.target[2] <= 2.0 and np.all(self.target[:2] >= lo[:2] + 0.2)
                and np.all(self.target[:2] <= hi[:2] - 0.2)):
            log(f"WARNING: target {self.target.tolist()} is outside what the policy trained on "
                "(z 0.5-2.0 m, 0.5 m from walls)")
        # Hover throttle: configured (thrust stand / manual hover), then adapted in flight.
        # Battery sag alone moves the real hover throttle by ~30% over a pack; if the mapping
        # keeps the configured value the policy has to hold a large constant collective
        # offset, outside its training range (SITL: overshoots into the ceiling). The
        # adapted value also drives the blind hold.
        ad = cfg.get("adapt", {})
        self.adapt_on = bool(ad.get("enabled", True))
        self.adapt_tau_s = float(ad.get("tau_s", 3.0))
        self.adapt_range = float(ad.get("range", 0.4))
        self.adapt_space = str(ad.get("space", "stick"))   # "stick" or "thrust", see tick()
        self.hover_cfg = self.mapping.hover_throttle
        self.hover_est = self.mapping.hover_throttle
        self.was_blind = False
        self.blind_u = self.hover_est
        self.last_tick = None
        self.last_angle = False
        self.mode_switch_until = -1.0   # centre roll/pitch/yaw around ACRO <-> ANGLE switches
        self.mode_switch_centre_s = float(cfg.get("link", {}).get("mode_switch_centre_s", 0.06))
        self.track_since = None   # start of the current run of fresh tracking (resume gate)
        self.bench_action = BENCH_ACTIONS["0"]
        self.last_action = np.zeros(4)
        self.ticks = 0
        self.csv = None
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.csv_file = open(log_path, "w", newline="")
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow(["t", "state", "track_age", "px", "py", "pz", "vx", "vy", "vz",
                               "qw", "qx", "qy", "qz", "wx", "wy", "wz",
                               "a0", "a1", "a2", "a3", "ch_roll", "ch_pitch", "ch_thr", "ch_yaw", "ch_arm"])

    def handle_key(self, key, now):
        if key == " ":
            self.safety.kill("kill key")
        elif self.bench and key in BENCH_ACTIONS:
            self.bench_action = BENCH_ACTIONS[key]
            self.log(f"BENCH action {self.bench_action} -> sticks "
                     f"{np.round(action_to_sticks(self.bench_action, self.mapping), 3).tolist()}")
        elif key == "a" and not self.bench:
            st = self.tracker.state(now)
            if self.safety.request_arm(now, None if st is None else st[4], None if st is None else st[0]):
                # Each flight starts from the configured hover throttle (a new battery may be
                # in); the take-off seed and in-flight adaptation calibrate from there.
                self._set_hover(self.hover_cfg)
        elif key == "l":
            st = self.tracker.state(now)
            if st is not None:
                self.flight.land(now, st[0], self.safety.cfg.box_min, self.safety.cfg.box_max)
        elif key == "d":
            self.safety.request_disarm()

    def tick(self, now, keys=""):
        """One control step. Returns the channel values sent (us)."""
        dt = 0.01 if self.last_tick is None else min(max(now - self.last_tick, 0.0), 0.05)
        self.last_tick = now
        for k in keys:
            self.handle_key(k, now)
        self.tracker.update(self.source.frames(now))
        st = self.tracker.state(now)
        age = None if st is None else st[4]
        pos = None if st is None else st[0]
        fresh = age is not None and age <= self.safety.cfg.tracking_timeout_s
        if not fresh:
            self.track_since = None
        elif self.track_since is None:
            self.track_since = now
        in_flight = self.flight.phase in ("policy", "approach", "descend")
        if self.safety.update(now, age, pos, in_flight=in_flight):
            self.flight.start(now, pos)  # arm hold done: scripted take-off first
        if self.safety.box_exit and self.safety.policy_active and self.flight.recover(
                now, pos, self.safety.cfg.box_min, self.safety.cfg.box_max):
            self.log(f"FLIGHT outside safety box at {np.round(pos, 2).tolist()}: scripted landing")
        if not self.safety.policy_active:
            self.flight.stop()
        action = np.zeros(4)
        m = self.mapping
        if self.bench:
            action = np.array(self.bench_action)
            ch = channels_us(action_to_sticks(action, m), False, m)  # arm switch stays LOW
            self.ticks += 1
            if st is not None and self.ticks % 20 == 0:  # 5 Hz tracked state for the sign test
                R = quat_to_matrix(st[2])
                self.log(f"pos {np.round(st[0], 3)} nose {np.round(R[:, 0], 2)} up {np.round(R[:, 2], 2)} "
                         f"omega_body {np.round(st[3], 1)} age {1000 * st[4]:.0f} ms")
        elif self.safety.policy_active and (self.safety.blind or (
                self.was_blind and (self.track_since is None or now - self.track_since < 0.15))):
            # Tracking lost in flight: Betaflight self-levels in ANGLE mode. Hold the last
            # hover throttle for 1 s; then 0.9x for 0.5 s (~0.19 g down -> ~0.9 m/s), then
            # hover throttle again, so the drone descends at a roughly constant speed
            # instead of accelerating, until tracking is back or the blind timeout disarms.
            # After tracking returns, keep holding 0.15 s so the restarted filter has a
            # velocity estimate before the policy sees it.
            if self.safety.blind:
                blind_s = now - self.safety.blind_since
                self.blind_u = self.hover_est * (0.9 if 1.0 <= blind_s < 1.5 else 1.0)
            ch = channels_us((0.0, 0.0, 0.0, self.blind_u), True, m, angle=True)
            self.was_blind = True
        elif self.safety.policy_active:
            p, v, q, w, _ = st
            if self.was_blind:
                self.was_blind = False
                if self.flight.phase in ("policy", "approach"):
                    self.policy.reset()  # resume from an unknown state: fresh episode
                    self.log("FLIGHT policy resumes after blind hold")
            scripted, event = self.flight.step(now, p, v, q)
            if event == "handover":
                self.policy.reset()  # episode start, like a sim reset at handover height
                if self.adapt_on:
                    # The climb controller's integral already measured the thrust error.
                    ratio = max(1.0 + self.flight.cfg.speed_ki * self.flight.iz, 0.3)
                    self._set_hover(self.mapping.hover_throttle * ratio ** (1.0 / m.gamma))
                self.log(f"FLIGHT handover to policy at z={p[2]:.2f} m, hover throttle "
                         f"{m.hover_throttle:.3f} (configured {self.hover_cfg:.3f})")
            elif event is not None and event.startswith("disarm:"):
                self.safety.request_disarm(event[len("disarm:"):])
            if scripted is not None:
                # Scripted phases fly in ANGLE mode: throttle from the collective, sticks are
                # tilt setpoints (Betaflight: full stick = angle_limit).
                action = np.array([scripted.a0, 0.0, 0.0, 0.0])
                thr = action_to_sticks(action, m)[3]
                ch = channels_us(angle_to_sticks(scripted.roll, scripted.pitch, thr, m),
                                 self.safety.arm_switch, m, angle=True)
            else:
                target = self.flight.target_override
                target = self.target if target is None else target
                obs = build_observation(p, v, q, w, target, max_vel=self.cfg["sim"]["max_vel"],
                                        max_omega=self.cfg["sim"]["max_omega"])
                action, _ = self.policy.step(obs)
                sticks = action_to_sticks(action, m)
                # Policy flying: track where its throttle sits and move the mapping's hover
                # throttle there. "thrust" integrates the thrust error (mean thrust = weight,
                # unbiased); "stick" averages the throttle stick, which settles 5-9% low
                # (jittery collective, concave throttle curve) but flew clearly better in SITL
                # (ground.toml [adapt]); the thrust integrator passes the collective's jitter
                # straight into the hover estimate.
                if self.adapt_on and self.adapt_space == "thrust":
                    r = thrust_ratio(action[0], m.sim_twr)
                    self._set_hover(m.hover_throttle *
                                    max(1.0 + (dt / self.adapt_tau_s) * (r - 1.0), 0.5) ** (1.0 / m.gamma))
                elif self.adapt_on:
                    self._set_hover(self.hover_est + (dt / self.adapt_tau_s) * (sticks[3] - self.hover_est))
                ch = channels_us(sticks, self.safety.arm_switch, m)
        elif self.safety.arm_switch:
            ch = channels_us(None, True, m)  # arming: switch high, zero throttle
        else:
            ch = disarm_channels(m)
        # ELRS sends AUX2 (ANGLE) round-robin, so a mode switch reaches the FC a few packets
        # after the sticks. Centre roll/pitch/yaw for 60 ms around each switch: centred sticks
        # mean "zero rate" in ACRO and "level" in ANGLE, safe whichever mode the FC is in.
        angle_now = ch[m.ch_angle] > 1500
        if angle_now != self.last_angle:
            self.mode_switch_until = now + self.mode_switch_centre_s
            self.last_angle = angle_now
        if now < self.mode_switch_until:
            ch = list(ch)
            ch[m.ch_roll] = ch[m.ch_pitch] = ch[m.ch_yaw] = 1500.0
        self.link.send_us(ch)
        self.last_action = action
        if self.csv is not None:
            row = [f"{now:.4f}", f"{self.safety.state}/{self.flight.phase}", "" if age is None else f"{age:.4f}"]
            row += [f"{x:.5f}" for x in (np.concatenate(st[:4]) if st is not None else np.full(13, np.nan))]
            row += [f"{x:.4f}" for x in action]
            row += [int(round(ch[i])) for i in (m.ch_roll, m.ch_pitch, m.ch_throttle, m.ch_yaw, m.ch_arm)]
            self.csv.writerow(row)
        return ch

    def _set_hover(self, u):
        lo, hi = self.hover_cfg * (1.0 - self.adapt_range), self.hover_cfg * (1.0 + self.adapt_range)
        self.mapping.hover_throttle = float(np.clip(u, lo, hi))
        self.hover_est = self.mapping.hover_throttle

    def send_disarm(self, seconds=0.5):
        """Keep sending disarm for a while so the TX module surely transmits it."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.link.send_us(disarm_channels(self.mapping))
            time.sleep(1.0 / RATE_HZ)

    def close(self):
        if self.csv is not None:
            self.csv_file.close()


# Signals that end the program through shutdown() instead of killing or suspending it.
SHUTDOWN_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP, signal.SIGQUIT)


def _quiet_print(msg):
    try:
        print(msg, file=sys.stderr)
    except OSError:          # terminal gone (hangup): nowhere to report
        pass


def shutdown(gs, reason):
    """Disarm FIRST, then bookkeeping. Further signals are ignored (a second Ctrl-C, or the
    SIGHUP/SIGCONT that follow a closed terminal, must not cut the disarm short), and a dead
    terminal cannot stop it: after a hangup every print raises OSError, and the safety
    log prints."""
    for sig in SHUTDOWN_SIGNALS + (signal.SIGINT,):
        try:
            signal.signal(sig, signal.SIG_IGN)
        except (ValueError, OSError):     # not the main thread
            pass
    try:
        gs.send_disarm()
    except Exception as e:                # e.g. the USB-UART was unplugged
        _quiet_print(f"disarm could not be sent: {e!r}")
    try:
        gs.safety.kill(reason)
    except Exception:
        pass


class Keyboard:
    """Non-blocking single-key input from the terminal (cbreak mode)."""

    def __enter__(self):
        self.fd, self.old = None, None
        if sys.stdin.isatty():
            import termios
            import tty
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def read(self):
        if self.fd is None:
            return ""
        keys = ""
        while select.select([sys.stdin], [], [], 0)[0]:
            keys += os.read(self.fd, 1).decode(errors="ignore")
        return keys

    def __exit__(self, *exc):
        if self.fd is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).with_name("ground.toml")))
    ap.add_argument("--dry-run", action="store_true", help="do not open the serial port; log frames")
    ap.add_argument("--synthetic", action="store_true", help="synthetic cameras, no hardware")
    ap.add_argument("--bench", action="store_true", help="sign test: test sticks, arm switch low")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this long")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = cfg["_dir"]
    policy = Policy.load(root / cfg["policy"]["checkpoint"], cfg["policy"]["obs_size"],
                         cfg["policy"]["num_actions"], cfg["policy"]["hidden"], cfg["policy"]["layers"])
    if args.synthetic:
        from tracking import synth
        cams = synth.room_cameras(3)
        source = SyntheticSource(cams, cfg["leds"]["layout"], pos=np.array(cfg["target"]["position"]) - [0, 0, 0.3])
    else:
        from tracking.camera import load_cameras
        cams = load_cameras(root / cfg["cameras"]["calibration"])
        source = CameraSource(cfg)

    printed = [0]

    def log_frame(line):  # dry run: print one frame in 50 (2 Hz) to keep the terminal readable
        printed[0] += 1
        if printed[0] % 50 == 1:
            print(line)

    c = cfg["crsf"]
    link = CrsfLink(c["port"], c["baud"], c.get("address", 0xC8), dry_run=args.dry_run, log=log_frame)
    log_path = root / "logs" / time.strftime("run-%Y%m%d-%H%M%S.csv")
    gs = GroundStation(cfg, cams, source, link, policy, log_path=log_path, bench=args.bench)
    print(f"logging to {log_path}\nkeys: a=arm d=disarm SPACE=kill q=quit")

    # Terminal closed, SSH dropped, `kill`, Ctrl-Z, Ctrl-\: raise instead of dying or
    # suspending, so the except branch below sends disarm. Without this the TX module keeps
    # transmitting the last frame for ~1 s (ExpressLRS handset timeout) before the receiver
    # fails over. SIGKILL, a frozen laptop or an unplugged USB-UART cannot be caught: see the
    # README (Betaflight setup, Failsafe) for the flight-controller side.
    def on_signal(signum, frame):
        raise SystemExit(f"signal {signal.Signals(signum).name}")

    for sig in SHUTDOWN_SIGNALS:
        signal.signal(sig, on_signal)

    period = 1.0 / RATE_HZ
    start = next_tick = time.monotonic()
    try:
        with Keyboard() as kb:
            while True:
                keys = kb.read()
                if "q" in keys:
                    break
                now = time.monotonic()
                gs.tick(now, keys)
                if args.seconds is not None and now - start > args.seconds:
                    break
                next_tick += period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -5 * period:
                    print(f"WARNING: loop {-delay * 1000:.0f} ms behind")
                    next_tick = time.monotonic()
    except BaseException as e:  # including KeyboardInterrupt and signals: disarm, then report
        shutdown(gs, f"exception: {e!r}")
        raise
    else:
        shutdown(gs, "quit")
    finally:
        gs.close()
        source.close()
        link.close()


if __name__ == "__main__":
    main()
