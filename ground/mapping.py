"""Policy action (CTBR) -> Betaflight RC channels in microseconds.

Sim action (ocean/drone/physics.h ctbr_motor_rpms), each clamped to [-1, 1]:
    a[0] collective thrust: 0 = hover (m*g), +1 = all motors at max, -1 = zero thrust
    a[1..3] body rates about sim body x, y, z = a * max_rate rad/s

Sim body frame is FLU (x nose, y left, z up), rates are right-handed about those axes:
    +wx  rotates the left side up            = roll right
    +wy  rotates the nose down               = pitch forward
    +wz  rotates the nose left (CCW from top) = yaw left
Betaflight stick conventions (Receiver tab, channel > 1500 us):
    roll  high = roll right, pitch high = pitch forward (nose down), yaw high = yaw right
So by default roll and pitch keep their sign and yaw is flipped. Verify with the bench
procedure in README.md before every first flight of a new airframe or radio setup.

Betaflight must use linear ACRO rates: rates type ACTUAL, center sensitivity = max rate =
bf_rate_dps, expo 0, deadband 0. Then stick s in [-1, 1] commands s * bf_rate_dps deg/s.

Thrust -> throttle: Betaflight throttle sets motor output, not thrust. The calibration
model is thrust / (m g) = (u / hover_throttle) ** gamma, u = throttle stick in [0, 1]
(1000..2000 us), i.e. u = hover_throttle * (thrust / (m g)) ** (1 / gamma). Measure
hover_throttle in a manual hover and gamma on a thrust stand.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AxisMap:
    source: int  # sim body rate index: 0 = x (roll), 1 = y (pitch), 2 = z (yaw)
    sign: float  # +1 or -1


@dataclass
class MappingConfig:
    sim_max_rate: float = 10.0     # rad/s at action +-1 (drone.ini max_rate)
    sim_twr: float = 3.80          # nominal thrust-to-weight of the training profile
    bf_rate_dps: float = 570.0     # Betaflight center sensitivity = max rate (deg/s)
    hover_throttle: float = 0.30   # throttle stick fraction that hovers (MEASURE)
    gamma: float = 2.0             # thrust ~ throttle^gamma (MEASURE)
    throttle_min: float = 0.0      # stick fraction limits applied to the policy
    throttle_max: float = 1.0
    roll: AxisMap = field(default_factory=lambda: AxisMap(0, 1.0))
    pitch: AxisMap = field(default_factory=lambda: AxisMap(1, 1.0))
    yaw: AxisMap = field(default_factory=lambda: AxisMap(2, -1.0))
    # 0-based CRSF channel indices; Betaflight default map AETR -> roll, pitch, thr, yaw
    ch_roll: int = 0
    ch_pitch: int = 1
    ch_throttle: int = 2
    ch_yaw: int = 3
    ch_arm: int = 4                # AUX1
    arm_on_us: float = 2000.0
    arm_off_us: float = 1000.0
    ch_angle: int = 5              # AUX2: Betaflight ANGLE mode (failsafe + scripted phases)
    bf_angle_limit_deg: float = 60.0  # Betaflight angle_limit: tilt at full stick in ANGLE

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for axis in ("roll", "pitch", "yaw"):
            if axis in d:
                d[axis] = AxisMap(**d[axis])
        return cls(**d)


def thrust_ratio(a0, twr):
    """Sim collective action -> thrust / (m g), as in ctbr_motor_rpms."""
    a0 = float(np.clip(a0, -1.0, 1.0))
    return 1.0 + a0 * (twr - 1.0) if a0 >= 0 else 1.0 + a0


def action_to_sticks(action, cfg):
    """Return (roll, pitch, yaw) sticks in [-1, 1] and throttle stick fraction in [0, 1]."""
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    rates = a[1:4] * cfg.sim_max_rate  # rad/s, sim body frame
    scale = np.degrees(1.0) / cfg.bf_rate_dps

    def stick(m):
        return float(np.clip(m.sign * rates[m.source] * scale, -1.0, 1.0))

    u = cfg.hover_throttle * thrust_ratio(a[0], cfg.sim_twr) ** (1.0 / cfg.gamma)
    u = float(np.clip(u, cfg.throttle_min, cfg.throttle_max))
    return stick(cfg.roll), stick(cfg.pitch), stick(cfg.yaw), u


def angle_to_sticks(roll, pitch, thr, cfg):
    """ANGLE-mode attitude setpoints (rad, sim body axes: +roll = rotation about +x = roll
    right, +pitch = about +y = nose down) -> sticks, through the same [mapping] axis
    source/sign as the policy's rates, so a sign fixed in the bench test fixes both."""
    lim = np.radians(cfg.bf_angle_limit_deg)
    ang = (roll, pitch, 0.0)

    def stick(m):
        return float(np.clip(m.sign * ang[m.source] / lim, -1.0, 1.0))

    return stick(cfg.roll), stick(cfg.pitch), stick(cfg.yaw), thr


def channels_us(sticks, armed, cfg, n=16, angle=False):
    """Sticks -> 16 channel values in us. sticks=None sends centered sticks, zero throttle.
    angle=True switches Betaflight to ANGLE mode (centred sticks = level)."""
    roll, pitch, yaw, thr = sticks if sticks is not None else (0.0, 0.0, 0.0, 0.0)
    ch = [1500.0] * n
    ch[cfg.ch_roll] = 1500.0 + 500.0 * roll
    ch[cfg.ch_pitch] = 1500.0 + 500.0 * pitch
    ch[cfg.ch_yaw] = 1500.0 + 500.0 * yaw
    ch[cfg.ch_throttle] = 1000.0 + 1000.0 * thr
    ch[cfg.ch_arm] = cfg.arm_on_us if armed else cfg.arm_off_us
    ch[cfg.ch_angle] = 2000.0 if angle else 1000.0
    return ch


def disarm_channels(cfg):
    return channels_us(None, False, cfg)
