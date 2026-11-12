"""Flight phases while armed: scripted take-off -> policy -> approach -> scripted descent.

The bedroom policy (ocean/drone/task_room.h) never trained on the floor: its episodes start
at 0.15-0.5 m with a little tilt and ~0.2 m/s drift, and its targets are never below 0.5 m.
So the phases near the floor are scripted. They fly in Betaflight ANGLE mode (self-levelling)
with a small horizontal position hold (tilt setpoints from tracked position and velocity,
limited to max_tilt_deg) and collective thrust from a vertical-speed P + I controller.
In ACRO with zero rates the drone keeps whatever tilt it has: SITL showed a 3 deg tilt
drifting ~0.6 m during a descent into the safety-box edge, which disarmed it mid-air.

    takeoff   thrust ramps up (motor spool-up), capped by the climb controller at
              climb_speed; above handover_z the policy takes over with a fresh state
    policy    the policy flies to the ground station's target
    approach  (key l) the policy flies to land_z above the landing spot
    descend   scripted descent at descend_speed; disarm below land_cut_z

A constant thrust would keep accelerating: 1.3 g to 25 cm hands over climbing at ~1.1 m/s,
and 0.88 g from 1.5 m reaches the floor at ~1.9 m/s. Speed control avoids both.

Scripted commands are `Scripted(a0, roll, pitch)`: a0 in the sim's CTBR collective
convention (see mapping.py; 0 = nominal hover thrust, ratios convert with the policy's
thrust scale) and ANGLE-mode attitude setpoints in rad (roll right / nose down positive).
"""

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass
class Scripted:
    a0: float           # CTBR collective
    roll: float = 0.0   # rad, ANGLE-mode setpoint, positive = roll right
    pitch: float = 0.0  # rad, positive = nose down


CUT = Scripted(-1.0)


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
    land_z: float = 0.7            # m, approach height (targets trained down to 0.5 m; at
                                   # that edge SITL showed the policy bouncing)
    approach_tol_m: float = 0.10   # start descending when this close ...
    approach_speed: float = 0.2    # ... and slower than this (m/s)
    approach_timeout_s: float = 5.0
    descend_speed: float = 0.3     # m/s
    land_cut_z: float = 0.03       # m above the floor height recorded at take-off
    descend_timeout_s: float = 5.0 # disarm anyway after this plus 2x the expected descent time
    hold_kp: float = 2.0           # horizontal hold: accel (m/s^2) per m of position error
    hold_kd: float = 1.5           # ... and per m/s of velocity
    hold_ki: float = 0.5           # ... and per m*s of integrated error (FC level trim is
                                   # often 1-3 deg off: ~0.25 m steady offset without it)
    max_tilt_deg: float = 12.0
    tilt_fade_m: float = 0.15      # tilt setpoints fade out over this height above the floor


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
        self.hold_xy = np.zeros(2)
        self.hold_i = np.zeros(2)
        self.descend_deadline = 0.0
        self.descend_top = 0.0

    def start(self, now, pos):
        """Called when arming completes; pos = tracked position on the floor."""
        self.phase, self.t0 = "takeoff", now
        self.iz, self.last_now = 0.0, None
        # Capped: armed on the floor the FC is a few cm up; never trust a higher value.
        self.floor_z = min(float(pos[2]), 0.10)
        self.hold_xy = np.array(pos[:2], float)
        self.hold_i = np.zeros(2)

    def land(self, now, pos, box_min=None, box_max=None):
        if self.phase == "takeoff":
            # Still below handover height: the policy never flew there, descend directly.
            hold = np.asarray(pos[:2], float)
            if box_min is not None:
                hold = np.clip(hold, np.asarray(box_min[:2]) + 0.3, np.asarray(box_max[:2]) - 0.3)
            self._descend(now, pos, hold)
        elif self.phase == "policy":
            self.land_target = np.array([pos[0], pos[1], self.cfg.land_z])
            self.phase, self.t0 = "approach", now

    def recover(self, now, pos, box_min, box_max):
        """Out of the safety box: scripted landing, steering back inside it."""
        if self.phase in ("takeoff", "policy", "approach"):
            hold = np.clip(pos[:2], np.asarray(box_min[:2]) + 0.3, np.asarray(box_max[:2]) - 0.3)
            self._descend(now, pos, hold)
            return True
        return False

    def _descend(self, now, pos, hold_xy):
        c = self.cfg
        self.phase, self.t0 = "descend", now
        self.iz, self.last_now = 0.0, None
        self.hold_xy = np.array(hold_xy, float)
        self.hold_i = np.zeros(2)
        height = max(float(pos[2]) - self.floor_z, 0.0)
        self.descend_deadline = now + c.descend_timeout_s + 2.0 * height / c.descend_speed
        self.descend_top = float(pos[2])

    def stop(self):
        self.phase = "idle"

    @property
    def target_override(self):
        """Target the policy should fly to instead of the operator's, or None."""
        return self.land_target if self.phase == "approach" else None

    def _tilt(self, pos, vel, quat, dt=0.0):
        """ANGLE-mode roll/pitch setpoints (rad) that steer toward hold_xy."""
        c = self.cfg
        err = self.hold_xy - np.asarray(pos[:2])
        self.hold_i = np.clip(self.hold_i + err * dt, -0.3, 0.3)   # anti-windup: <= 0.15 m/s^2
        a = c.hold_kp * err - c.hold_kd * np.asarray(vel[:2]) + c.hold_ki * self.hold_i
        w, x, y, z = quat
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        ax = np.cos(yaw) * a[0] + np.sin(yaw) * a[1]       # body forward
        ay = -np.sin(yaw) * a[0] + np.cos(yaw) * a[1]      # body left
        lim = np.radians(c.max_tilt_deg)
        # Fade out close to the floor so the drone touches down level.
        fade = float(np.clip((pos[2] - self.floor_z) / c.tilt_fade_m, 0.0, 1.0))
        # Nose down accelerates forward (+x); roll right accelerates to the right (-y).
        return (fade * float(np.clip(np.arctan2(-ay, G), -lim, lim)),
                fade * float(np.clip(np.arctan2(ax, G), -lim, lim)))

    def _speed_hold(self, now, vz_ref, vz, cap):
        c = self.cfg
        dt = 0.0 if self.last_now is None else min(now - self.last_now, 0.05)
        self.last_now = now
        e = vz_ref - vz
        ratio = 1.0 + c.speed_gain * e + c.speed_ki * self.iz
        if c.min_ratio < ratio < cap:            # anti-windup: integrate only when unsaturated
            self.iz += e * dt
        ratio = np.clip(1.0 + c.speed_gain * e + c.speed_ki * self.iz, c.min_ratio, cap)
        return ratio_to_a0(ratio, self.twr)

    def step(self, now, pos, vel, quat=(1.0, 0.0, 0.0, 0.0)):
        """Returns (Scripted command, or None when the policy flies, and an event).
        event: 'handover' (reset the policy), 'disarm:<reason>', or None."""
        c, dt = self.cfg, now - self.t0
        z, vz = pos[2], vel[2]
        if self.phase == "takeoff":
            if z >= c.handover_z:
                self.phase = "policy"
                return None, "handover"
            if dt > c.takeoff_timeout_s:
                self.phase = "done"
                return CUT, "disarm:takeoff timeout"
            cap = c.max_ratio * min(dt / c.spool_s, 1.0)
            hdt = 0.0 if self.last_now is None else min(now - self.last_now, 0.05)
            a0 = self._speed_hold(now, c.climb_speed, vz, max(cap, 1e-3))
            # No tilt while still on the floor (no thrust yet): only steer once airborne.
            roll, pitch = self._tilt(pos, vel, quat, hdt) if z > self.floor_z + 0.03 else (0.0, 0.0)
            return Scripted(a0, roll, pitch), None
        if self.phase == "policy":
            return None, None
        if self.phase == "approach":
            close = np.linalg.norm(np.asarray(pos) - self.land_target) < c.approach_tol_m
            if (close and np.linalg.norm(vel) < c.approach_speed) or dt > c.approach_timeout_s:
                self._descend(now, pos, self.land_target[:2])
            else:
                return None, None
        if self.phase == "descend":
            if z > self.descend_top:      # rose (overshoot): extend the deadline to match
                self.descend_deadline += 2.0 * (z - self.descend_top) / c.descend_speed
                self.descend_top = z
            landed = z < self.floor_z + c.land_cut_z
            if landed or now > self.descend_deadline:
                self.phase = "done"
                return CUT, ("disarm:landed" if landed else "disarm:descend timeout")
            hdt = 0.0 if self.last_now is None else min(now - self.last_now, 0.05)
            a0 = self._speed_hold(now, -c.descend_speed, vz, c.max_ratio)
            roll, pitch = self._tilt(pos, vel, quat, hdt)
            return Scripted(a0, roll, pitch), None
        return CUT, None
