"""Alpha-beta filter for position/velocity and attitude/body rate, with real timestamps.

Position: predict p + v dt, correct with the residual r: p += alpha r, v += beta r / dt.
Attitude: the same on SO(3). The prediction rotates by the body rate (body frame, like
the sim's q_dot = 0.5 q * omega), the residual is the body-frame rotation vector from the
prediction to the measurement. Beta ~ alpha^2 / (2 - alpha) is the usual tracking choice.
"""

from dataclasses import dataclass

import numpy as np

from quat import quat_exp, quat_inverse, quat_log, quat_mul


@dataclass
class FilterConfig:
    # Defaults from tools/synth_accuracy.py: lower gains = less noise but more lag.
    alpha_pos: float = 0.3
    beta_pos: float = 0.05
    alpha_rot: float = 0.3
    beta_rot: float = 0.05
    max_gap_s: float = 0.1   # longer gaps restart the filter (velocity and rate unknown)


class PoseFilter:
    def __init__(self, cfg=FilterConfig()):
        self.cfg = cfg
        self.t = None

    def reset(self):
        self.t = None

    def update(self, t, pos, quat):
        pos, quat = np.asarray(pos, float), np.asarray(quat, float)
        if self.t is None or t - self.t > self.cfg.max_gap_s:
            self.t, self.pos, self.vel = t, pos.copy(), np.zeros(3)
            self.quat, self.omega = quat / np.linalg.norm(quat), np.zeros(3)
            return
        dt = t - self.t
        if dt <= 0:
            return
        c = self.cfg
        pred = self.pos + self.vel * dt
        r = pos - pred
        self.pos = pred + c.alpha_pos * r
        self.vel = self.vel + c.beta_pos * r / dt

        q_pred = quat_mul(self.quat, quat_exp(self.omega * dt))
        r_rot = quat_log(quat_mul(quat_inverse(q_pred), quat))  # body frame
        q = quat_mul(q_pred, quat_exp(c.alpha_rot * r_rot))
        self.quat = q / np.linalg.norm(q)
        self.omega = self.omega + c.beta_rot * r_rot / dt
        self.t = t

    def predict(self, t):
        """State extrapolated to time t: (pos, vel, quat, omega body)."""
        dt = max(0.0, t - self.t)
        q = quat_mul(self.quat, quat_exp(self.omega * dt))
        return self.pos + self.vel * dt, self.vel.copy(), q / np.linalg.norm(q), self.omega.copy()
