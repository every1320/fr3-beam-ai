"""Numpy-only feature extraction and inference (used by the dashboard).

Keeping inference free of PyTorch lets the Streamlit app run on the free
Community Cloud tier with a small dependency footprint.
"""
from __future__ import annotations

import numpy as np

REL_SCALE_DB = 10.0
ABS_REF_DBM = -80.0
ABS_SCALE_DB = 20.0


def features(meas_b: np.ndarray) -> np.ndarray:
    """Set B L1-RSRP (..., 16) -> model input (..., 17).

    16 values relative to the strongest wide beam (the spatial signature)
    plus the strongest level itself (coarse distance / blockage cue).
    """
    mx = meas_b.max(-1, keepdims=True)
    rel = (meas_b - mx) / REL_SCALE_DB
    lvl = (mx - ABS_REF_DBM) / ABS_SCALE_DB
    return np.concatenate([rel, lvl], -1).astype(np.float32)


def _layernorm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def mlp_forward(w: dict, x: np.ndarray) -> np.ndarray:
    """Spatial beam predictor: (S, 17) -> (S, 256) logits."""
    n = int(w["n_hidden"])
    h = x
    for i in range(n):
        h = h @ w[f"W{i}"].T + w[f"b{i}"]
        h = _layernorm(h, w[f"g{i}"], w[f"beta{i}"])
        h = np.maximum(h, 0.0)
    return h @ w["Wout"].T + w["bout"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


LOGP_FLOOR = -20.0
LOGP_SCALE = 5.0


def _log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def temporal_inputs(mlp_w: dict, meas_hist: np.ndarray) -> np.ndarray:
    """Per-report GRU input: Set B features (17) + spatial-model beam log-probabilities (256).

    Feeding the spatial model's beam map at every report lets the GRU see how
    the beam distribution moves over time instead of re-learning geometry.
    """
    f = features(meas_hist)                                   # (S, T, 17)
    lead = f.shape[:-1]
    lp = _log_softmax(mlp_forward(mlp_w, f.reshape(-1, f.shape[-1]))).reshape(*lead, -1)
    lp = np.maximum(lp, LOGP_FLOOR) / LOGP_SCALE
    return np.concatenate([f, lp], -1).astype(np.float32)


def gru_forward(w: dict, x: np.ndarray) -> np.ndarray:
    """Temporal beam predictor: (S, T, 273) -> (S, H, 256) logits (PyTorch GRU maths).

    Output = spatial log-probabilities of the latest report (hold) + learned
    temporal correction for each horizon.
    """
    Wih, Whh, bih, bhh = w["W_ih"], w["W_hh"], w["b_ih"], w["b_hh"]
    hs = Whh.shape[1]
    h = np.zeros((x.shape[0], hs), np.float32)
    for t in range(x.shape[1]):
        e = np.maximum(x[:, t] @ w["W_in"].T + w["b_in"], 0.0)
        gi = e @ Wih.T + bih
        gh = h @ Whh.T + bhh
        r = _sigmoid(gi[:, :hs] + gh[:, :hs])
        z = _sigmoid(gi[:, hs:2 * hs] + gh[:, hs:2 * hs])
        n = np.tanh(gi[:, 2 * hs:] + r * gh[:, 2 * hs:])
        h = (1 - z) * n + z * h
    h = _layernorm(h, w["ln_g"], w["ln_b"])
    n_h = int(w["n_horizons"])
    delta = (h @ w["Wout"].T + w["bout"]).reshape(x.shape[0], n_h, -1)
    base = x[:, -1, 17:] * LOGP_SCALE
    return base[:, None, :] + delta


def load(path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
