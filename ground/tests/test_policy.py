import numpy as np
import pytest

from conftest import CHECKPOINT, run_c
from obs import build_observation
from policy import Policy, weight_layout
from quat import quat_exp

pytestmark = pytest.mark.skipif(not CHECKPOINT.exists(), reason="checkpoint not present")


def test_weight_layout_matches_file_size():
    _, need = weight_layout(23, 4, 64, 2)
    floats = CHECKPOINT.stat().st_size // 4
    assert need == 26376 and need - 7 <= floats <= need


def test_wrong_architecture_rejected():
    with pytest.raises(ValueError):
        Policy.load(CHECKPOINT, hidden=128)


def realistic_obs(rng, n):
    return np.array([build_observation(rng.normal(0, 0.5, 3), rng.normal(0, 0.5, 3),
                                       quat_exp(rng.normal(0, 0.4, 3)), rng.normal(0, 2, 3),
                                       rng.normal(0, 0.3, 3)) for _ in range(n)])


def parity(parity_bin, obs, terminals):
    c = run_c(parity_bin, ["policy", CHECKPOINT, 23, 4, 64, 2, len(obs)],
              np.column_stack([terminals, obs]))
    pol = Policy.load(CHECKPOINT)
    py = []
    for o, term in zip(obs, terminals):
        if term:
            pol.reset()
        py.append(pol.step(o)[0])
    return c, np.array(py)


def test_policy_parity_with_c(parity_bin):
    rng = np.random.default_rng(0)
    obs = realistic_obs(rng, 400)
    terminals = np.zeros(400)
    terminals[[150, 151, 300]] = 1  # episode resets mid-sequence, including back-to-back
    c, py = parity(parity_bin, obs, terminals)
    diff = np.abs(c - py).max()
    print(f"\npolicy parity: max |C - numpy| = {diff:.3g} over {c.size} action values "
          f"(|a| max {np.abs(c).max():.2f})")
    assert diff < 1e-5


def test_policy_parity_out_of_distribution(parity_bin):
    """Uniform [-1, 1] observations push pre-clamp actions to ~10; the float32 rounding
    differences (summation order) then scale with the values, so check relative error."""
    rng = np.random.default_rng(1)
    obs = rng.uniform(-1, 1, (200, 23)).astype(np.float32)
    c, py = parity(parity_bin, obs, np.zeros(200))
    rel = (np.abs(c - py) / np.maximum(1.0, np.abs(c))).max()
    print(f"\npolicy parity (uniform obs): max relative diff {rel:.3g}")
    assert rel < 5e-5


def test_recurrent_state_matters():
    pol = Policy.load(CHECKPOINT)
    o = realistic_obs(np.random.default_rng(2), 1)[0]
    a1 = pol.step(o)[0]
    a2 = pol.step(o)[0]
    pol.reset()
    a3 = pol.step(o)[0]
    assert not np.allclose(a1, a2) and np.allclose(a1, a3)
