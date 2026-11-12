"""Scripted-phase horizontal hold: tilt setpoints point back toward the hold position."""

import numpy as np

from flight import Flight, FlightConfig


def tilt(pos, vel, yaw_deg, hold=(1.0, 1.0)):
    f = Flight(FlightConfig(), twr=2.0)
    f.hold_xy = np.array(hold, float)
    y = np.radians(yaw_deg)
    q = (np.cos(y / 2), 0.0, 0.0, np.sin(y / 2))
    return f._tilt(np.array(pos, float), np.array(vel, float), q)


def test_hold_signs_nose_along_world_x():
    # Drone 0.2 m past the hold point along +x, nose along +x: brake = nose up (pitch < 0).
    roll, pitch = tilt([1.2, 1.0, 0.5], [0, 0, 0], yaw_deg=0)
    assert pitch < 0 and abs(roll) < 1e-9
    # Drone 0.2 m to the left (+y) of it: needs to go right = roll right (roll > 0).
    roll, pitch = tilt([1.0, 1.2, 0.5], [0, 0, 0], yaw_deg=0)
    assert roll > 0 and abs(pitch) < 1e-9


def test_hold_signs_rotate_with_yaw():
    # Nose along +y (yaw 90 deg): body left (+y_body) points along world -x, so moving
    # toward -x means rolling left (roll < 0).
    roll, pitch = tilt([1.2, 1.0, 0.5], [0, 0, 0], yaw_deg=90)
    assert roll < 0 and abs(pitch) < 1e-6
    # And moving toward +y (straight ahead) means nose down.
    roll, pitch = tilt([1.0, 0.8, 0.5], [0, 0, 0], yaw_deg=90)
    assert pitch > 0 and abs(roll) < 1e-6


def test_hold_damps_velocity_and_limits_tilt():
    roll, pitch = tilt([1.0, 1.0, 0.5], [1.0, 0, 0], yaw_deg=0)   # moving +x at the hold point
    assert pitch < 0
    roll, pitch = tilt([5.0, 1.0, 0.5], [0, 0, 0], yaw_deg=0)     # far away: clipped
    assert abs(pitch) <= np.radians(12.0) + 1e-9
