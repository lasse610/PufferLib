"""Flight phases while armed: scripted take-off -> policy -> scripted landing.

The bedroom policy (ocean/drone/task_room.h) never trained on the floor: its episodes start
at 0.15-0.5 m with a little tilt and drift. So take-off is open loop here: zero body rates
(Betaflight ACRO holds the attitude rate at zero) and a collective thrust ramp until the
tracked height passes `handover_z`, then the policy takes over with a fresh recurrent state.
Its targets were never below 0.5 m, so landing is scripted too: slightly less than hover
thrust until the drone is just above the floor, then disarm.

Actions are in the sim's CTBR convention (see mapping.py): a[0] = 0 is hover thrust.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class FlightConfig:
    handover_z: float = 0.25       # m, policy takes over above this (sim spawn: 0.15-0.5)
    takeoff_thrust: float = 0.10   # a[0] at the end of the ramp (~1.3 g for the whoop profile)
    takeoff_ramp_s: float = 0.8    # a[0] ramps from -1 (no thrust) to takeoff_thrust
    takeoff_timeout_s: float = 3.0 # not above handover_z by then -> disarm
    land_thrust: float = -0.12     # a[0] while descending (~0.88 g)
    land_cut_z: float = 0.08       # m, disarm below this
    land_timeout_s: float = 4.0    # disarm anyway after this


class Flight:
    def __init__(self, cfg):
        self.cfg = cfg
        self.phase = "idle"   # idle | takeoff | policy | landing | done
        self.t0 = 0.0

    def start(self, now):
        """Called when arming completes."""
        self.phase, self.t0 = "takeoff", now

    def land(self, now):
        if self.phase in ("takeoff", "policy"):
            self.phase, self.t0 = "landing", now

    def stop(self):
        self.phase = "idle"

    def step(self, now, z):
        """Returns (scripted action or None when the policy flies, event).
        event: 'handover' (reset the policy), 'disarm:<reason>', or None."""
        c, dt = self.cfg, now - self.t0
        if self.phase == "takeoff":
            if z >= c.handover_z:
                self.phase = "policy"
                return None, "handover"
            if dt > c.takeoff_timeout_s:
                self.phase = "done"
                return np.array([-1.0, 0, 0, 0]), "disarm:takeoff timeout"
            u = min(dt / c.takeoff_ramp_s, 1.0)
            return np.array([-1.0 + u * (c.takeoff_thrust + 1.0), 0, 0, 0]), None
        if self.phase == "policy":
            return None, None
        if self.phase == "landing":
            if z < c.land_cut_z or dt > c.land_timeout_s:
                self.phase = "done"
                return np.array([-1.0, 0, 0, 0]), "disarm:landed" if z < c.land_cut_z else "disarm:landing timeout"
            return np.array([c.land_thrust, 0, 0, 0]), None
        return np.array([-1.0, 0, 0, 0]), None
