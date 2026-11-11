"""Policy observation, a port of compute_drone_observations in ocean/drone/dronelib.h.

Inputs are in the sim's conventions: world frame z up, quaternion (w,x,y,z) body->world,
velocity in the world frame, angular rate omega in the BODY frame (FLU), positions in m.

Layout (23 floats):
    0-2   body-frame velocity / (max_vel * sqrt(3))
    3-5   omega / max_omega
    6-8   world down (0,0,-1) in body frame
    9-11  world x axis (1,0,0) in body frame
    12-14 tanh(0.1 * to_target_body)
    15-17 tanh(10 * to_target_body)
    18-20 target normal in body frame (zero for hover)
    21-22 task one-hot [hover, race]
"""

import numpy as np

from quat import quat_to_matrix

OBS_SIZE = 23


def build_observation(pos, vel, quat, omega, target_pos, target_normal=(0.0, 0.0, 0.0),
                      max_vel=20.0, max_omega=35.0, is_race=False):
    R = quat_to_matrix(np.asarray(quat, dtype=float))  # body -> world
    Rt = R.T  # world -> body (quat_rotate(quat_inverse(q), v))
    vel_body = Rt @ np.asarray(vel, dtype=float)
    to_target = Rt @ (np.asarray(target_pos, dtype=float) - np.asarray(pos, dtype=float))
    obs = np.concatenate([
        vel_body / (max_vel * 1.7320508),
        np.asarray(omega, dtype=float) / max_omega,
        Rt @ np.array([0.0, 0.0, -1.0]),
        Rt @ np.array([1.0, 0.0, 0.0]),
        np.tanh(to_target * 0.1),
        np.tanh(to_target * 10.0),
        Rt @ np.asarray(target_normal, dtype=float),
        [0.0, 1.0] if is_race else [1.0, 0.0],
    ])
    return obs.astype(np.float32)
