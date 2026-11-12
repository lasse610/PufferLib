"""Main loop with synthetic cameras and a dry-run link: arming rules and failsafes."""

import numpy as np
import pytest

from conftest import CHECKPOINT, GROUND
from crsf import CrsfLink
from policy import Policy
from run import GroundStation, SyntheticSource, load_config
from tracking import synth

pytestmark = pytest.mark.skipif(not CHECKPOINT.exists(), reason="checkpoint not present")


@pytest.fixture
def station():
    cfg = load_config(GROUND / "ground.toml")
    cams = synth.room_cameras(3, seed=0)
    source = SyntheticSource(cams, cfg["leds"]["layout"], pos=[1.5, 1.75, 0.8])
    link = CrsfLink(None, dry_run=True)
    policy = Policy.load(CHECKPOINT)
    logs = []
    gs = GroundStation(cfg, cams, source, link, policy, log=logs.append)
    gs.logs = logs
    return gs


def run_ticks(gs, t0, n, keys=None):
    keys = keys or {}
    ch = None
    for k in range(n):
        ch = gs.tick(t0 + 0.01 * k, keys.get(k, ""))
    return ch, t0 + 0.01 * n


def armed(ch):
    return ch[4] > 1500


def test_disarmed_until_operator_arms(station):
    ch, t = run_ticks(station, 10.0, 50)
    assert not armed(ch) and ch[2] == 1000 and station.link.frames_sent == 50
    assert station.tracker.state(t) is not None  # tracking works on synthetic frames


def test_arm_sequence_then_policy(station):
    ch, t = run_ticks(station, 10.0, 20)
    ch, t = run_ticks(station, t, 1, {0: "a"})
    assert armed(ch) and ch[2] == 1000 and station.safety.state == "arming"
    ch, t = run_ticks(station, t, 60)  # arm_hold_s = 0.5
    assert station.safety.state == "armed" and armed(ch)
    assert ch[2] != 1000 or np.any(np.array(ch[:4]) != 1500)  # policy output is being sent


def test_arm_refused_without_tracking(station):
    station.source.visible = False
    ch, t = run_ticks(station, 10.0, 20, {5: "a"})
    assert not armed(ch) and station.safety.state == "disarmed"
    assert any("arm refused" in m for m in station.logs)


def angle_mode(ch):
    return ch[5] > 1500


def test_tracking_loss_in_flight_blind_hold_then_resume(station):
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})   # synthetic drone at 0.8 m: policy flying
    assert station.safety.state == "armed" and station.flight.phase == "policy"
    station.source.visible = False
    ch, t = run_ticks(station, t, 9)             # < 100 ms: filter coasts, policy still flies
    assert armed(ch) and not angle_mode(ch)
    ch, t = run_ticks(station, t, 5)             # stale: ANGLE-mode hold, still armed
    assert armed(ch) and angle_mode(ch) and station.safety.blind
    assert abs((ch[2] - 1000) / 1000 - station.hover_est) < 1e-3
    station.source.visible = True
    ch, t = run_ticks(station, t, 5)             # tracking back, but hold 0.15 s for the filter
    assert armed(ch) and angle_mode(ch) and not station.safety.blind
    ch, t = run_ticks(station, t, 15)
    assert armed(ch) and not angle_mode(ch)
    assert any("resumes" in m for m in station.logs)


def test_tracking_loss_in_flight_disarms_after_blind_timeout(station):
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})
    station.source.visible = False
    ch, t = run_ticks(station, t, 120)           # 1.2 s blind: 0.9x hover throttle (sink)
    assert armed(ch) and angle_mode(ch)
    assert abs((ch[2] - 1000) / 1000 - 0.9 * station.hover_est) < 1e-3
    ch, t = run_ticks(station, t, 100)           # 2.2 s: back to hover throttle (steady descent)
    assert armed(ch) and angle_mode(ch) and abs((ch[2] - 1000) / 1000 - station.hover_est) < 1e-3
    ch, t = run_ticks(station, t, 200)           # past blind_timeout_s = 4 s
    assert not armed(ch) and ch[2] == 1000 and station.safety.state == "disarmed"


def test_tracking_loss_during_takeoff_disarms():
    cfg = load_config(GROUND / "ground.toml")
    cams = synth.room_cameras(3, seed=0)
    source = SyntheticSource(cams, cfg["leds"]["layout"], pos=[1.5, 1.75, 0.04])  # on the floor
    gs = GroundStation(cfg, cams, source, CrsfLink(None, dry_run=True), Policy.load(CHECKPOINT),
                       log=lambda m: None)
    _, t = run_ticks(gs, 10.0, 20)
    _, t = run_ticks(gs, t, 70, {0: "a"})
    assert gs.flight.phase == "takeoff"
    source.visible = False
    ch, t = run_ticks(gs, t, 15)
    assert not armed(ch) and gs.safety.state == "disarmed"


def test_leaving_safety_box_lands_then_hard_box_disarms(station):
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})
    # Sideways at 1 m/s from x = 1.5 (stays in camera view, unlike flying up past the
    # cameras, where tracking loss would trigger the blind hold instead).
    edge, hard = station.safety.cfg.box_max[0], station.safety.cfg.box_hard_margin
    while station.source.pos[0] < edge + 0.5 * hard:
        station.source.pos = station.source.pos + [0.01, 0, 0]
        ch, t = run_ticks(station, t, 1)
    # Outside the soft box but inside the hard margin: scripted landing, still armed.
    assert armed(ch) and station.flight.phase == "descend" and angle_mode(ch)
    assert any("scripted landing" in m for m in station.logs)
    while station.source.pos[0] < edge + hard + 0.1:
        station.source.pos = station.source.pos + [0.01, 0, 0]
        ch, t = run_ticks(station, t, 1)
    assert not armed(ch) and "outside safety box" in station.safety.reason


def test_kill_key_latches(station):
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})
    ch, t = run_ticks(station, t, 1, {0: " "})
    assert not armed(ch) and ch[2] == 1000 and station.safety.state == "killed"
    ch, t = run_ticks(station, t, 50, {10: "a"})  # re-arm attempt is refused
    assert not armed(ch) and station.safety.state == "killed"


def test_bench_mode_never_arms(station):
    station.bench = True
    ch, t = run_ticks(station, 10.0, 10, {0: "a", 1: "1"})
    assert not armed(ch) and ch[0] > 1500 and ch[2] > 1000  # +roll rate -> roll high
    ch, t = run_ticks(station, t, 2, {0: "3"})
    assert ch[3] < 1500  # +yaw rate (nose left) -> yaw low


def test_takeoff_hands_over_above_handover_height(station):
    # Synthetic drone sits at 0.8 m: take-off hands over on its first armed tick.
    ch, t = run_ticks(station, 10.0, 20)
    ch, t = run_ticks(station, t, 1, {0: "a"})
    ch, t = run_ticks(station, t, 60)
    assert station.safety.state == "armed" and station.flight.phase == "policy"
    assert any("handover" in m for m in station.logs)


def test_takeoff_timeout_disarms_on_the_floor():
    cfg = load_config(GROUND / "ground.toml")
    cams = synth.room_cameras(3, seed=0)
    source = SyntheticSource(cams, cfg["leds"]["layout"], pos=[1.5, 1.75, 0.04])  # never lifts
    logs = []
    gs = GroundStation(cfg, cams, source, CrsfLink(None, dry_run=True), Policy.load(CHECKPOINT),
                       log=logs.append)
    ch, t = run_ticks(gs, 10.0, 20)
    ch, t = run_ticks(gs, t, 1, {0: "a"})
    ch, t = run_ticks(gs, t, 60)                     # arm hold
    assert gs.flight.phase == "takeoff" and ch[2] > 1000  # throttle ramping, arm switch high
    ch, t = run_ticks(gs, t, 320)                    # past takeoff_timeout_s
    assert gs.safety.state == "disarmed" and not armed(ch) and ch[2] == 1000
    assert any("takeoff timeout" in m for m in logs)


def test_landing_approach_then_descend(station):
    # Synthetic drone stays at 0.95 m: the policy approach (to land_z = 0.7 m, tolerance
    # 0.1 m) never converges, so after approach_timeout_s the scripted descent starts, then
    # times out -> disarm. (At 0.8 m the drone sat right at the tolerance: flaky.)
    station.source.pos = np.array([1.5, 1.75, 0.95])
    ch, t = run_ticks(station, 10.0, 20)
    ch, t = run_ticks(station, t, 1, {0: "a"})
    ch, t = run_ticks(station, t, 60)
    ch, t = run_ticks(station, t, 1, {0: "l"})
    assert station.flight.phase == "approach" and armed(ch)
    assert abs(station.flight.target_override[2] - 0.7) < 1e-9
    ch, t = run_ticks(station, t, 510)               # approach timeout 5 s
    assert station.flight.phase == "descend" and armed(ch)
    # Descent deadline: 5 s + 2 x the expected descent time from this height (~10.7 s).
    wait = station.flight.descend_deadline - t
    assert 10.0 < wait < 11.5
    ch, t = run_ticks(station, t, int(wait / 0.01) - 10)
    assert station.flight.phase == "descend" and armed(ch)
    ch, t = run_ticks(station, t, 20)
    assert station.safety.state == "disarmed" and not armed(ch)
    assert any("descend timeout" in m for m in station.logs)


def test_land_during_takeoff_descends_without_policy():
    cfg = load_config(GROUND / "ground.toml")
    cams = synth.room_cameras(3, seed=0)
    source = SyntheticSource(cams, cfg["leds"]["layout"], pos=[1.5, 1.75, 0.04])
    gs = GroundStation(cfg, cams, source, CrsfLink(None, dry_run=True), Policy.load(CHECKPOINT),
                       log=lambda m: None)
    _, t = run_ticks(gs, 10.0, 20)
    _, t = run_ticks(gs, t, 70, {0: "a"})
    assert gs.flight.phase == "takeoff"
    source.pos = np.array([1.5, 1.75, 0.15])     # climbing, still below handover_z
    _, t = run_ticks(gs, t, 10)
    assert gs.flight.phase == "takeoff"
    _, t = run_ticks(gs, t, 1, {0: "l"})
    assert gs.flight.phase == "descend" and gs.flight.target_override is None


def test_tracking_loss_near_floor_disarms(station):
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})
    station.source.pos = np.array([1.5, 1.75, 0.10])   # in flight but below blind_min_z
    _, t = run_ticks(station, t, 20)
    station.source.visible = False
    ch, t = run_ticks(station, t, 15)
    assert not armed(ch) and station.safety.state == "disarmed"


def test_hover_adaptation_settles_on_mean_thrust(station):
    """Jittery collective whose MEAN THRUST is hover: the adapted hover throttle must not
    drift (averaging throttle sticks instead would drift ~5-9% low). Drives run.py's tick
    with the policy output replaced by alternating collectives."""
    from mapping import thrust_ratio
    m = station.mapping
    a_hi = 0.6
    r_hi = thrust_ratio(a_hi, m.sim_twr)
    a_lo = (2.0 - r_hi) - 1.0                        # mean thrust ratio of the pair = 1
    assert abs(0.5 * (r_hi + thrust_ratio(a_lo, m.sim_twr)) - 1.0) < 1e-9
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})       # synthetic drone at 0.8 m: policy flies
    assert station.flight.phase == "policy"
    station.adapt_space = "thrust"                   # this test is about the thrust-space mode
    seq = iter([a_hi, a_lo] * 2000)
    station.policy.step = lambda obs: (np.array([next(seq), 0.0, 0.0, 0.0]), None)
    h0 = m.hover_throttle
    _, t = run_ticks(station, t, 3000)               # 30 s
    assert abs(m.hover_throttle / h0 - 1.0) < 0.01
    # Mean thrust above hover -> the hover throttle must rise (and vice versa).
    station.policy.step = lambda obs: (np.array([0.2, 0.0, 0.0, 0.0]), None)
    _, t = run_ticks(station, t, 300)
    assert m.hover_throttle > h0 * 1.02


def test_shutdown_disarms_first_even_if_logging_fails(monkeypatch):
    """After a terminal hangup every print raises OSError; the safety log prints. Disarm
    frames must go out before anything that logs, and further signals are ignored."""
    import signal
    import run

    class Link:
        def __init__(self):
            self.sent = []

        def send_us(self, ch):
            self.sent.append(list(ch))

    class Safety:
        def kill(self, reason):
            raise OSError(5, "Input/output error")

    class GS:
        link = Link()
        safety = Safety()

        def send_disarm(self):
            self.link.send_us([1500, 1500, 1000, 1500, 1000, 1000, 1500, 1500])

    saved = {s: signal.getsignal(s) for s in run.SHUTDOWN_SIGNALS + (signal.SIGINT,)}
    monkeypatch.setattr("builtins.print", lambda *a, **k: (_ for _ in ()).throw(OSError(5, "EIO")))
    try:
        gs = GS()
        run.shutdown(gs, "signal SIGHUP")           # must not raise
        assert gs.link.sent and gs.link.sent[-1][4] == 1000
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        for s, h in saved.items():
            signal.signal(s, h)


@pytest.mark.skipif(not hasattr(__import__("os"), "openpty"), reason="needs ptys")
def test_closed_terminal_sends_disarm(tmp_path):
    """End to end: run.py on a pseudo-terminal, its radio port another pty that this test
    reads. Arm, then close the terminal (a real hangup: SIGHUP, and every tty write fails).
    Disarm frames must reach the radio port. Before the fix none did."""
    import os
    import pty
    import re
    import select
    import sys
    import time
    import tty

    rm, rs = os.openpty()
    tty.setraw(rm)
    cfg = (GROUND / "ground.toml").read_text()
    cfg = cfg.replace('checkpoint = "../', f'checkpoint = "{GROUND.parent}/')
    cfg = re.sub(r"^port = .*$", f'port = "{os.ttyname(rs)}"', cfg, flags=re.M)
    cfg = re.sub(r"^baud = \d+", "baud = 115200", cfg, flags=re.M)   # ptys: standard rates
    (tmp_path / "g.toml").write_text(cfg)

    buf = bytearray()

    def read_radio(t):
        end = time.time() + t
        while time.time() < end:
            if select.select([rm], [], [], 0.05)[0]:
                buf.extend(os.read(rm, 65536))

    def frames(b):
        out, i = [], 0
        while i + 26 <= len(b):
            if b[i] in (0xC8, 0xEE) and b[i + 1] == 24 and b[i + 2] == 0x16:
                p = int.from_bytes(bytes(b[i + 3:i + 25]), "little")
                out.append([(p >> (11 * k)) & 0x7FF for k in range(16)])
                i += 26
            else:
                i += 1
        return out

    pid, kfd = pty.fork()
    if pid == 0:
        os.chdir(GROUND)
        os.execv(sys.executable, [sys.executable, "run.py", "--synthetic", "--config", str(tmp_path / "g.toml")])
    try:
        for _ in range(300):                           # up to 30 s for start-up
            read_radio(0.1)
            if select.select([kfd], [], [], 0)[0]:
                os.read(kfd, 65536)
            if len(frames(buf)) > 20:
                break
        os.write(kfd, b"a")
        for _ in range(100):                           # until armed frames appear
            read_radio(0.05)
            if select.select([kfd], [], [], 0)[0]:
                os.read(kfd, 65536)
            if any(f[4] > 1500 for f in frames(buf)[-5:]):
                break
        assert frames(buf)[-1][4] > 1500, "never armed"
        mark = len(buf)
        os.close(kfd)                                  # hang up the terminal
        read_radio(2.0)
    finally:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
    after = frames(buf[mark:])
    assert len(after) >= 20 and all(f[4] < 1500 and f[2] < 300 for f in after[-20:])
