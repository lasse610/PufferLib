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


def test_tracking_loss_disarms(station):
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})
    assert station.safety.state == "armed"
    station.source.visible = False
    ch, t = run_ticks(station, t, 9)  # < 100 ms: still armed (filter coasts)
    assert armed(ch)
    ch, t = run_ticks(station, t, 5)
    assert not armed(ch) and ch[2] == 1000 and station.safety.state == "disarmed"


def test_leaving_safety_box_disarms(station):
    _, t = run_ticks(station, 10.0, 20)
    _, t = run_ticks(station, t, 70, {0: "a"})
    for _ in range(150):  # climb at 1 m/s past box_max z = 2.0
        station.source.pos = station.source.pos + [0, 0, 0.01]
        ch, t = run_ticks(station, t, 1)
        if station.source.pos[2] < 1.95:
            assert armed(ch)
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


def test_landing_key_disarms_after_timeout(station):
    ch, t = run_ticks(station, 10.0, 20)
    ch, t = run_ticks(station, t, 1, {0: "a"})
    ch, t = run_ticks(station, t, 60)
    ch, t = run_ticks(station, t, 1, {0: "l"})
    assert station.flight.phase == "landing" and armed(ch)
    ch, t = run_ticks(station, t, 420)               # stays at 0.8 m -> landing timeout
    assert station.safety.state == "disarmed" and not armed(ch)
