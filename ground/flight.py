"""Flight phases while armed: scripted take-off -> policy -> approach -> scripted descent.

The bedroom policy (ocean/drone/task_room.h) never trained on the floor: its episodes start
at 0.15-0.5 m with a little tilt and ~0.2 m/s drift, and its targets are never below 0.5 m.
So the phases near the floor are scripted, with zero body rates (Betaflight ACRO holds the
attitude rate at zero) and collective thrust from a vertical-speed P controller on the
tracked velocity:

    takeoff   thrust ramps up (motor spool-up), capped by the climb controller at
              climb_speed; above handover_z the policy takes over with a fresh state
    policy    the policy flies to the ground station's target
    approach  (key l) the policy flies to land_z above the landing spot
    descend   scripted descent at descend_speed; disarm below land_cut_z

A constant thrust would keep accelerating: 1.3 g to 25 cm hands over climbing at ~1.1 m/s,
and 0.88 g from 1.5 m reaches the floor at ~1.9 m/s. Speed control avoids both.

Actions are in the sim's CTBR convention (see mapping.py): a[0] = 0 is nominal hover
thrust. Thrust ratios (thrust / m g) convert with the training profile's thrust-to-weight.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class FlightConfig:
    handover_z: float = 0.25       # m, policy takes over above this (sim spawn: 0.15-0.5)
    climb_speed: float = 0.3       # m/s during take-off
    spool_s: float = 0.6           # thrust ratio cap ramps from 0 to max_ratio over this
    max_ratio: float = 2.0         # thrust / m g cap during the scripted phases (a weak
                                   # battery + calibration error can need ~1.4 just to hover)
    min_ratio: float = 0.6
    speed_gain: float = 1.0        # thrust ratio per m/s of vertical speed error
    speed_ki: float = 1.5          # thrust ratio per m of integrated speed error (thrust
                                   # calibration / battery sag can be 20-30% off)
    takeoff_timeout_s: float = 3.0 # not above handover_z by then -> disarm
    land_z: float = 0.5            # m, approach height (lowest trained target)
    approach_tol_m: float = 0.10   # start descending when this close ...
    approach_speed: float = 0.2    # ... and slower than this (m/s)
    approach_timeout_s: float = 5.0
    descend_speed: float = 0.3     # m/s
    land_cut_z: float = 0.03       # m above the floor height recorded at take-off
    descend_timeout_s: float = 5.0 # disarm anyway after this


def ratio_to_a0(ratio, twr):
    """thrust / (m g) -> sim CTBR collective (inverse of mapping.thrust_ratio)."""
    a0 = (ratio - 1.0) / (twr - 1.0) if ratio >= 1.0 else ratio - 1.0
    return float(np.clip(a0, -1.0, 1.0))


class Flight:
    def __init__(self, cfg, twr):
        self.cfg, self.twr = cfg, twr
        self.phase = "idle"   # idle | takeoff | policy | approach | descend | done
        self.t0 = 0.0
        self.land_target = None
        self.iz, self.last_now = 0.0, None
        self.floor_z = 0.0      # tracked height of the drone resting on the floor

    def start(self, now, z=0.0):
        """Called when arming completes; z = tracked height on the floor (FC above ground)."""
        self.phase, self.t0 = "takeoff", now
        self.iz, self.last_now = 0.0, None
        # Capped: armed on the floor the FC is a few cm up; never trust a higher value.
        self.floor_z = min(z, 0.10)

    def land(self, now, pos):
        if self.phase == "takeoff":
            # Still below handover height: the policy never flew there, descend directly.
            self.phase, self.t0 = "descend", now
            self.iz, self.last_now = 0.0, None
        elif self.phase == "policy":
            self.land_target = np.array([pos[0], pos[1], self.cfg.land_z])
            self.phase, self.t0 = "approach", now

    def stop(self):
        self.phase = "idle"

    @property
    def target_override(self):
        """Target the policy should fly to instead of the operator's, or None."""
        return self.land_target if self.phase == "approach" else None

    def _speed_hold(self, now, vz_ref, vz, cap):
        c = self.cfg
        dt = 0.0 if self.last_now is None else min(now - self.last_now, 0.05)
        self.last_now = now
        e = vz_ref - vz
        ratio = 1.0 + c.speed_gain * e + c.speed_ki * self.iz
        if c.min_ratio < ratio < cap:            # anti-windup: integrate only when unsaturated
            self.iz += e * dt
        ratio = np.clip(1.0 + c.speed_gain * e + c.speed_ki * self.iz, c.min_ratio, cap)
        return np.array([ratio_to_a0(ratio, self.twr), 0.0, 0.0, 0.0])

    def step(self, now, pos, vel):
        """Returns (scripted action or None when the policy flies, event).
        event: 'handover' (reset the policy), 'disarm:<reason>', or None."""
        c, dt = self.cfg, now - self.t0
        z, vz = pos[2], vel[2]
        if self.phase == "takeoff":
            if z >= c.handover_z:
                self.phase = "policy"
                return None, "handover"
            if dt > c.takeoff_timeout_s:
                self.phase = "done"
                return np.array([-1.0, 0, 0, 0]), "disarm:takeoff timeout"
            cap = c.max_ratio * min(dt / c.spool_s, 1.0)
            return self._speed_hold(now, c.climb_speed, vz, max(cap, 1e-3)), None
        if self.phase == "policy":
            return None, None
        if self.phase == "approach":
            close = np.linalg.norm(np.asarray(pos) - self.land_target) < c.approach_tol_m
            if (close and np.linalg.norm(vel) < c.approach_speed) or dt > c.approach_timeout_s:
                self.phase, self.t0 = "descend", now
                self.iz, self.last_now = 0.0, None
            else:
                return None, None
        if self.phase == "descend":
            landed = z < self.floor_z + c.land_cut_z
            if landed or now - self.t0 > c.descend_timeout_s:
                self.phase = "done"
                return np.array([-1.0, 0, 0, 0]), ("disarm:landed" if landed else "disarm:descend timeout")
            return self._speed_hold(now, -c.descend_speed, vz, c.max_ratio), None
        return np.array([-1.0, 0, 0, 0]), None
