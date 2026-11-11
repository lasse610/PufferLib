"""Arming state machine.

States:
    disarmed  arm switch low, throttle zero. The operator may request arming.
    arming    arm switch high, throttle zero for arm_hold_s (Betaflight arms only at low
              throttle), then the policy takes over with a fresh recurrent state.
    armed     policy in control.
    killed    latched until restart: kill key or an exception. Sends disarm forever.

Auto-disarm (back to disarmed, operator must re-arm explicitly): tracking older than
tracking_timeout_s, or position outside the safety box.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SafetyConfig:
    box_min: tuple = (0.3, 0.3, -0.1)   # world frame, m
    box_max: tuple = (2.7, 3.2, 2.0)
    tracking_timeout_s: float = 0.1
    arm_hold_s: float = 0.5


class Safety:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.state = "disarmed"
        self.reason = "start"
        self.arm_time = None

    @property
    def arm_switch(self):
        return self.state in ("arming", "armed")

    @property
    def policy_active(self):
        return self.state == "armed"

    def in_box(self, pos):
        p = np.asarray(pos, dtype=float)
        return bool(np.all(p >= self.cfg.box_min) and np.all(p <= self.cfg.box_max))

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
        if not self.in_box(pos):
            return f"outside safety box at {np.round(pos, 2).tolist()}"
        return None

    def update(self, now, track_age, pos):
        """Call every tick. Returns True on the tick the policy takes over (reset its state)."""
        if self.state not in ("arming", "armed"):
            return False
        problem = self._problem(track_age, pos)
        if problem:
            self._set("disarmed", problem)
            return False
        if self.state == "arming" and now - self.arm_time >= self.cfg.arm_hold_s:
            self._set("armed", "arm hold done")
            return True
        return False
