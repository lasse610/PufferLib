import numpy as np
import pytest

from mapping import (AxisMap, MappingConfig, action_to_sticks, channels_us, disarm_channels,
                     thrust_ratio)


def test_thrust_ratio_matches_sim():
    assert thrust_ratio(0.0, 3.8) == 1.0
    assert thrust_ratio(1.0, 3.8) == pytest.approx(3.8)
    assert thrust_ratio(-1.0, 3.8) == 0.0
    assert thrust_ratio(0.5, 3.8) == pytest.approx(2.4)
    assert thrust_ratio(-0.25, 3.8) == pytest.approx(0.75)
    assert thrust_ratio(7.0, 3.8) == pytest.approx(3.8)  # clamped like the sim


def test_hover_action_gives_hover_throttle():
    cfg = MappingConfig(hover_throttle=0.3, gamma=2.0)
    roll, pitch, yaw, thr = action_to_sticks([0, 0, 0, 0], cfg)
    assert (roll, pitch, yaw) == (0, 0, 0) and thr == pytest.approx(0.3)
    # thrust = (u / u_hover)^gamma: double thrust needs sqrt(2) x throttle
    a0 = 1.0 / (cfg.sim_twr - 1.0)  # thrust ratio 2
    assert action_to_sticks([a0, 0, 0, 0], cfg)[3] == pytest.approx(0.3 * np.sqrt(2))
    assert action_to_sticks([-1, 0, 0, 0], cfg)[3] == 0.0
    # full sim thrust (3.8 x hover) needs hover * sqrt(3.8) = 0.97 here, clipped to 0.8
    assert action_to_sticks([1, 0, 0, 0], MappingConfig(hover_throttle=0.5, throttle_max=0.8))[3] == 0.8


def test_rate_scaling_and_default_signs():
    cfg = MappingConfig(sim_max_rate=10.0, bf_rate_dps=np.degrees(10.0))
    # +x (roll right) -> roll stick +, +y (nose down) -> pitch +, +z (nose left) -> yaw -
    assert action_to_sticks([0, 0.5, 0, 0], cfg)[:3] == pytest.approx((0.5, 0, 0))
    assert action_to_sticks([0, 0, 0.5, 0], cfg)[:3] == pytest.approx((0, 0.5, 0))
    assert action_to_sticks([0, 0, 0, 0.5], cfg)[:3] == pytest.approx((0, 0, -0.5))
    # Betaflight max rate below the sim's: stick saturates at +-1
    cfg2 = MappingConfig(sim_max_rate=10.0, bf_rate_dps=300.0)
    s = action_to_sticks([0, 0.2, 0, 0], cfg2)[0]
    assert s == pytest.approx(2.0 * np.degrees(1.0) / 300.0)
    assert action_to_sticks([0, 1.0, 0, 0], cfg2)[0] == 1.0


def test_configurable_axis_map():
    cfg = MappingConfig(roll=AxisMap(1, -1.0), pitch=AxisMap(0, 1.0),
                        bf_rate_dps=np.degrees(10.0))
    roll, pitch, _, _ = action_to_sticks([0, 0.2, 0.4, 0], cfg)
    assert roll == pytest.approx(-0.4) and pitch == pytest.approx(0.2)


def test_channels():
    cfg = MappingConfig()
    ch = channels_us((0.5, -0.5, 1.0, 0.25), True, cfg)
    assert len(ch) == 16
    assert ch[0] == 1750 and ch[1] == 1250 and ch[3] == 2000 and ch[2] == 1250 and ch[4] == 2000
    d = disarm_channels(cfg)
    assert d[2] == 1000 and d[4] == 1000 and d[0] == d[1] == d[3] == 1500
    with pytest.raises(TypeError):
        MappingConfig.from_dict({"bogus": 1})
    m = MappingConfig.from_dict({"yaw": {"source": 2, "sign": 1.0}, "hover_throttle": 0.4})
    assert m.yaw.sign == 1.0 and m.hover_throttle == 0.4


def test_angle_sticks_follow_axis_signs():
    from mapping import angle_to_sticks
    cfg = MappingConfig()
    r, p, y, thr = angle_to_sticks(0.1, 0.2, 0.3, cfg)
    assert r > 0 and p > 0 and y == 0 and thr == 0.3
    flipped = MappingConfig.from_dict({"pitch": {"source": 1, "sign": -1.0}})
    r2, p2, _, _ = angle_to_sticks(0.1, 0.2, 0.3, flipped)
    assert r2 == r and p2 == -p      # a sign fixed in the bench test also fixes the tilt hold
