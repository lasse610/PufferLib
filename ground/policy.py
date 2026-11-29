"""Numpy port of the PufferNet forward pass in src/puffercpu.c.

Architecture (make_puffernet / forward_puffernet):
    Linear encoder (no bias)            obs_size -> hidden
    num_layers x MinGRU                 hidden -> hidden, recurrent state per layer
    Linear decoder (no bias)            hidden -> num_actions + 1 (last output = value)
Continuous actions: the deterministic action is the first num_actions decoder outputs
(_gaussian_mean); log_std is loaded but unused.

Checkpoint file: flat little-endian float32 tensors in this order, each tensor start
aligned to 8 floats (get_weights_aligned, matching the native trainer's bf16 builds):
    encoder (hidden x obs_size), decoder ((num_actions+1) x hidden), log_std (num_actions),
    mingru[l] (3*hidden x hidden) for each layer.
The trailing alignment pad after the last tensor is not stored, so the file may be up to
7 floats shorter than the aligned layout (puffercpu.c checks need - file_floats <= 7).

Float32 checkpoints (trained with --float) are laid out with a different alignment and
are NOT supported: they load without error but give wrong actions. Use the default bf16
build for checkpoints you want to fly.
"""

from pathlib import Path

import numpy as np


def _align8(n):
    return (n + 7) & ~7


def weight_layout(obs_size, num_actions, hidden, layers):
    """Return [(name, offset, shape)] and the aligned total size in floats."""
    shapes = [("encoder", (hidden, obs_size)),
              ("decoder", (num_actions + 1, hidden)),
              ("log_std", (num_actions,))]
    shapes += [(f"mingru{l}", (3 * hidden, hidden)) for l in range(layers)]
    layout, idx = [], 0
    for name, shape in shapes:
        layout.append((name, idx, shape))
        idx = _align8(idx + int(np.prod(shape)))
    return layout, idx


def _sigmoid(x):
    with np.errstate(over="ignore"):  # exp overflow -> inf -> sigmoid 0, same as expf
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


class Policy:
    def __init__(self, weights, obs_size, num_actions, hidden, layers):
        self.obs_size, self.num_actions = obs_size, num_actions
        self.hidden, self.layers = hidden, layers
        self.encoder = weights["encoder"]
        self.decoder = weights["decoder"]
        self.log_std = weights["log_std"]
        self.mingru = [weights[f"mingru{l}"] for l in range(layers)]
        self.reset()

    @classmethod
    def load(cls, path, obs_size=None, num_actions=4, hidden=64, layers=2):
        data = np.fromfile(Path(path), dtype="<f4")
        candidates = [obs_size] if obs_size is not None else [33, 30, 29, 23]
        chosen = None
        for cand in candidates:
            layout, need = weight_layout(cand, num_actions, hidden, layers)
            if need - 7 <= data.size <= need:
                chosen = (cand, layout, need)
                break
        if chosen is None:
            layout, need = weight_layout(candidates[0], num_actions, hidden, layers)
            raise ValueError(
                f"{path}: {data.size} floats, expected {need - 7}..{need} for "
                f"obs={candidates} atn={num_actions} hidden={hidden} layers={layers}")
        obs_size, layout, need = chosen
        data = np.concatenate([data, np.zeros(need - data.size, np.float32)])
        weights = {name: data[off:off + int(np.prod(shape))].reshape(shape)
                   for name, off, shape in layout}
        return cls(weights, obs_size, num_actions, hidden, layers)

    def reset(self):
        """Zero the recurrent state (episode start, like mingru_zero_term)."""
        self.state = np.zeros((self.layers, self.hidden), np.float32)

    def step(self, obs):
        """One forward pass. Returns (action[num_actions], value)."""
        x = self.encoder @ np.asarray(obs, np.float32)
        H = self.hidden
        for l, w in enumerate(self.mingru):
            c = w @ x
            hidden, gate, hw = c[:H], c[H:2 * H], c[2 * H:]
            s = self.state[l]
            h_tilde = np.where(hidden >= 0, hidden + np.float32(0.5), _sigmoid(hidden))
            out = s + _sigmoid(gate) * (h_tilde - s)
            hw_s = _sigmoid(hw)
            x = hw_s * out + (np.float32(1.0) - hw_s) * x
            self.state[l] = out
        y = self.decoder @ x
        return y[:self.num_actions].copy(), float(y[self.num_actions])
