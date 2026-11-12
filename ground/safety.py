"""Arming state machine.

States:
    disarmed  arm switch low, throttle zero. The operator may request arming.
    arming    arm switch high, throttle zero for arm_hold_s (Betaflight arms only at low
              throttle), then the policy takes over with a fresh recurrent state.
    armed     policy in control.
    killed    latched until restart: kill key or an exception. Sends disarm forever.

Auto-disarm (back to disarmed, operator must re-arm explicitly): position outside the hard
box (safety box + box_hard_margin), or tracking older than tracking_timeout_s while on the
ground or taking off. Leaving the (soft) safety box only sets `box_exit`: the ground station
then lands the drone with the scripted descent, which beats dropping it from up to 2 m.

Tracking loss in flight does not cut the motors (a whoop dropping from 1 m hits the floor at
~4.5 m/s). Instead `blind` is set and the ground station holds the drone in Betaflight ANGLE
mode at the last hover throttle; tracking back -> `blind` clears; blind longer than
blind_timeout_s -> disarm.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SafetyConfig:
    box_min: tuple = (0.3, 0.3, -0.1)   # world frame, m
    box_max: tuple = (2.7, 3.2, 2.0)
    box_hard_margin: float = 0.15        # m beyond the box: disarm (keep < wall clearance)
    tracking_timeout_s: float = 0.1
    arm_hold_s: float = 0.5
    blind_timeout_s: float = 4.0
    blind_min_z: float = 0.15        # tracking lost below this: disarm (near the floor)


class Safety:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        size = np.asarray(cfg.box_max) - np.asarray(cfg.box_min)
        assert np.all(size[:2] > 0.6), "safety box must be wider than 0.6 m (recovery holds 0.3 m inside)"
        self.state = "disarmed"
        self.reason = "start"
        self.arm_time = None
        self.blind = False
        self.blind_since = None
        self.box_exit = False

    @property
    def arm_switch(self):
        return self.state in ("arming", "armed")

    @property
    def policy_active(self):
        return self.state == "armed"

    def in_box(self, pos, margin=0.0):
        p = np.asarray(pos, dtype=float)
        return bool(np.all(p >= np.asarray(self.cfg.box_min) - margin)
                    and np.all(p <= np.asarray(self.cfg.box_max) + margin))

    def _set(self, state, reason):
        if state != self.state:
            self.log(f"SAFETY {self.state} -> {state}: {reason}")
        self.state, self.reason = state, reason

    def kill(self, reason):
        self._set("killed", reason)

    def request_arm(self, now, track_age, pos):
        """Operator arm request. Returns True if arming started."""
        if self.state != "disarmed":
            self.log(f"SAFETY arm refused: state is {self.state}")
            return False
        problem = self._problem(track_age, pos)
        if problem is None and not self.in_box(pos):
            problem = f"outside safety box at {np.round(pos, 2).tolist()}"
        if problem:
            self.log(f"SAFETY arm refused: {problem}")
            return False
        self.arm_time = now
        self._set("arming", "operator")
        return True

    def request_disarm(self, reason="operator"):
        if self.state in ("arming", "armed"):
            self._set("disarmed", reason)

    def _problem(self, track_age, pos):
        if track_age is None or pos is None or track_age > self.cfg.tracking_timeout_s:
            return "tracking lost" if track_age is None else f"tracking stale ({track_age * 1000:.0f} ms)"
        if not self.in_box(pos, self.cfg.box_hard_margin):
            return f"outside safety box at {np.round(pos, 2).tolist()}"
        return None

    def update(self, now, track_age, pos, in_flight=False):
        self.box_exit = (pos is not None and track_age is not None
                         and track_age <= self.cfg.tracking_timeout_s and not self.in_box(pos))
        return self._update(now, track_age, pos, in_flight)

    def _update(self, now, track_age, pos, in_flight=False):
        """Call every tick. Returns True on the tick arming completes (start the take-off).
        in_flight: the drone is airborne under the policy, so tracking loss means a blind
        hold rather than an immediate disarm."""
        if self.state not in ("arming", "armed"):
            self.blind = False
            return False
        problem = self._problem(track_age, pos)
        stale = problem is not None and problem.startswith("tracking")
        low = pos is not None and pos[2] < self.cfg.blind_min_z
        if stale and self.state == "armed" and in_flight and not low:
            if not self.blind:
                self.blind, self.blind_since = True, now
                self.log(f"SAFETY {problem}: blind hold (ANGLE mode, hover throttle)")
            elif now - self.blind_since > self.cfg.blind_timeout_s:
                self.blind = False
                self._set("disarmed", "blind timeout")
            return False
        if self.blind and not stale:
            self.blind = False
            self.log(f"SAFETY tracking back after {1000 * (now - self.blind_since):.0f} ms")
        if problem:
            self._set("disarmed", problem)
            return False
        if self.state == "arming" and now - self.arm_time >= self.cfg.arm_hold_s:
            self._set("armed", "arm hold done")
            return True
        return False
