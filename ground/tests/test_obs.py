import numpy as np

from conftest import run_c
from obs import build_observation
from quat import quat_exp


def random_states(rng, n):
    rows = []
    for i in range(n):
        q = quat_exp(rng.normal(0, 1.5, 3))
        if i % 2:
            q = -q  # both quaternion signs
        normal = rng.normal(size=3) if i % 3 == 0 else np.zeros(3)
        rows.append(np.concatenate([
            rng.uniform(-5, 5, 3), rng.normal(0, 3, 3), q, rng.normal(0, 10, 3),
            rng.uniform(-5, 5, 3), normal, [20.0, 35.0, float(i % 4 == 0)]]))
    return np.array(rows)


def test_observation_parity_with_c(parity_bin):
    rows = random_states(np.random.default_rng(0), 500)
    c = run_c(parity_bin, ["obs", len(rows)], rows)
    py = np.array([build_observation(r[0:3], r[3:6], r[6:10], r[10:13], r[13:16], r[16:19],
                                     r[19], r[20], bool(r[21])) for r in rows])
    diff = np.abs(c - py).max()
    print(f"\nobservation parity: max |C - numpy| = {diff:.3g} over {c.size} values")
    assert diff < 1e-5


def test_observation_hover_upright_at_target():
    o = build_observation([1, 2, 1], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0], [1, 2, 1])
    expected = np.zeros(23)
    expected[8] = -1.0   # down in body frame
    expected[9] = 1.0    # world x in body frame
    expected[21] = 1.0   # hover task
    np.testing.assert_allclose(o, expected, atol=1e-7)


def test_observation_yawed_90_deg():
    # Nose along world +y (yaw +90 deg): world x appears at body -y; target 1 m ahead of
    # the nose appears at body +x.
    q = quat_exp([0, 0, np.pi / 2])
    o = build_observation([0, 0, 0], [0, 1, 0], q, [0, 0, 0], [0, 1, 0])
    np.testing.assert_allclose(o[9:12], [0, -1, 0], atol=1e-6)
    np.testing.assert_allclose(o[12:15], [np.tanh(0.1), 0, 0], atol=1e-6)
    np.testing.assert_allclose(o[0:3], [1 / (20 * np.sqrt(3)), 0, 0], atol=1e-6)
