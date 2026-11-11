"""Blob detections from N cameras -> filtered drone state.

Cameras are not hardware-synced. Each update takes the newest frame of every camera and
combines only frames within max_skew_s of the newest one; the measurement time is the
mean of the used frame timestamps. The filter then extrapolates the state to the time
the policy runs, so the latency between exposure and control is compensated.

LED labeling: (re)acquisition needs all LEDs visible; while tracking, the predicted
attitude disambiguates labelings (see pose.estimate_pose), and 3 LEDs are enough.
"""

from dataclasses import dataclass

import numpy as np

from quat import matrix_to_quat, quat_exp, quat_to_matrix, rotation_angle_deg
from tracking.filter import FilterConfig, PoseFilter
from tracking.pose import estimate_pose
from tracking.triangulate import match_and_triangulate


@dataclass
class TrackerConfig:
    max_skew_s: float = 0.006      # at 187 fps one frame period is 5.3 ms
    epi_thresh_px: float = 2.5
    reproj_thresh_px: float = 2.5
    max_pose_rms_m: float = 0.006
    max_points: int = 6            # keep the pose search small if there are reflections
    prior_weight: float = 0.02     # m per rad of deviation from the predicted attitude
    gate_deg: float = 15.0         # reject poses this far from the prediction...
    gate_m: float = 0.05           # ...or this far in position,
    # plus what unmodelled acceleration can add since the last accepted measurement
    # (the filter has no acceleration state): 0.5 a dt^2. A whoop reaches ~30 m/s^2 and
    # several hundred rad/s^2; without this the gate rejects real fast motion as a
    # mislabeling, tracking goes stale, and the prediction drifts further each frame.
    gate_accel: float = 40.0       # m/s^2
    gate_ang_accel: float = 400.0  # rad/s^2


@dataclass
class Measurement:
    t: float
    pos: np.ndarray
    quat: np.ndarray
    rms: float
    num_points: int


def frames_time(use):
    return float(np.mean([f[0] for _, f in use]))


class Tracker:
    def __init__(self, cams, layout, cfg=TrackerConfig(), filter_cfg=FilterConfig()):
        self.cams, self.layout, self.cfg = cams, np.asarray(layout, float), cfg
        self.filter = PoseFilter(filter_cfg)
        self.last = None  # last accepted Measurement
        self.raw_vel = np.zeros(3)  # finite-difference velocity of accepted measurements
        self.rejected = 0  # poses rejected by the innovation gate (diagnostics)
        # Why measure() returned None, per reason (diagnostics).
        self.fail = {"cams": 0, "skew": 0, "points": 0, "pose": 0, "gate": 0}

    def measure(self, frames):
        """frames[c] = (timestamp, (N,2) pixel blobs) or None. Returns Measurement or None."""
        avail = [(c, f) for c, f in enumerate(frames) if f is not None]
        if len(avail) < 2:
            self.fail["cams"] += 1
            return None
        newest = max(f[0] for _, f in avail)
        use = [(c, f) for c, f in avail if newest - f[0] <= self.cfg.max_skew_s]
        if len(use) < 2:
            self.fail["skew"] += 1
            return None
        points = [np.zeros((0, 2))] * len(self.cams)
        for c, (_, px) in use:
            points[c] = self.cams[c].undistort(px)
        found = match_and_triangulate(self.cams, points, self.cfg.epi_thresh_px,
                                      self.cfg.reproj_thresh_px)
        if len(found) < 3:
            self.fail["points"] += 1
            return None
        X = np.array([p[0] for p in found[:self.cfg.max_points]])
        tm = frames_time(use)
        prior_R = prior_pos = None
        if self.last is not None and tm - self.last.t < self.filter.cfg.max_gap_s:
            # Predict from the last raw measurement, not the filtered state: under hard
            # acceleration the filter lags by centimetres, which alone would exceed the gate.
            dt = tm - self.last.t
            _, _, _, omega = self.filter.predict(tm)
            prior_pos = self.last.pos + self.raw_vel * dt
            prior_R = quat_to_matrix(self.last.quat) @ quat_to_matrix(quat_exp(omega * dt))
        pose = estimate_pose(X, self.layout, max_rms=self.cfg.max_pose_rms_m, prior_R=prior_R,
                             prior_weight=self.cfg.prior_weight)
        if pose is None:
            self.fail["pose"] += 1
            return None
        R, t, rms, _ = pose
        if prior_R is not None:
            # Innovation gate: a pose far from the prediction is a wrong labeling or a
            # merged/ghost blob. Reject it and let the filter coast; after max_gap_s the
            # tracker re-acquires with all LEDs visible.
            dt = tm - self.last.t
            gate_m = self.cfg.gate_m + 0.5 * self.cfg.gate_accel * dt * dt
            gate_deg = self.cfg.gate_deg + np.degrees(0.5 * self.cfg.gate_ang_accel * dt * dt)
            if (rotation_angle_deg(R, prior_R) > gate_deg
                    or np.linalg.norm(t - prior_pos) > gate_m):
                self.rejected += 1
                self.fail["gate"] += 1
                return None
        return Measurement(tm, t, matrix_to_quat(R), rms, len(found))

    def update(self, frames):
        m = self.measure(frames)
        if m is not None and (self.last is None or m.t > self.last.t):
            self.filter.update(m.t, m.pos, m.quat)
            if self.last is not None and 0 < m.t - self.last.t < self.filter.cfg.max_gap_s:
                v = (m.pos - self.last.pos) / (m.t - self.last.t)
                self.raw_vel = 0.5 * self.raw_vel + 0.5 * v   # light smoothing, gating only
            else:
                self.raw_vel = np.zeros(3)
            self.last = m
        return m

    def state(self, now):
        """(pos, vel, quat, omega_body, age_s) at time now, or None if never tracked."""
        if self.last is None:
            return None
        pos, vel, quat, omega = self.filter.predict(now)
        return pos, vel, quat, omega, now - self.last.t
