"""PyTorch models and training loops (training only; inference also exists in numpy)."""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from torch import nn

from .channel import measure
from .infer import LOGP_SCALE, features, temporal_inputs

torch.set_num_threads(max(1, os.cpu_count() or 1))


def soft_targets(rsrp: np.ndarray, tau_db: float = 0.5) -> np.ndarray:
    """Label distribution over Set A: beams within ~1 dB of the best share credit.

    The 256-beam grid is oversampled, so neighbouring beams are often almost
    equally good; soft labels teach the model that ranking instead of a single
    arbitrary winner.
    """
    z = (rsrp - rsrp.max(-1, keepdims=True)) / tau_db
    p = np.exp(z)
    return (p / p.sum(-1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class SpatialMLP(nn.Module):
    """BM-Case1: 16 wide-beam RSRPs -> scores for 256 narrow beams."""

    def __init__(self, n_in: int = 17, n_out: int = 256, hidden=(256, 256, 256), p_drop: float = 0.1):
        super().__init__()
        self.hidden = hidden
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(p_drop)]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, n_out)

    def forward(self, x):
        return self.out(self.body(x))

    def export(self) -> dict:
        w = {"n_hidden": np.array(len(self.hidden))}
        lin = [m for m in self.body if isinstance(m, nn.Linear)]
        ln = [m for m in self.body if isinstance(m, nn.LayerNorm)]
        for i, (l, n) in enumerate(zip(lin, ln)):
            w[f"W{i}"] = l.weight.detach().numpy()
            w[f"b{i}"] = l.bias.detach().numpy()
            w[f"g{i}"] = n.weight.detach().numpy()
            w[f"beta{i}"] = n.bias.detach().numpy()
        w["Wout"] = self.out.weight.detach().numpy()
        w["bout"] = self.out.bias.detach().numpy()
        return w


class TemporalGRU(nn.Module):
    """BM-Case2: history of Set B reports -> future Set A scores for several horizons.

    Input per report = Set B features (17) + spatial-model log-probabilities
    (256). The output is a residual on top of the latest spatial prediction,
    so the network starts from "hold the current beam" and learns how the
    beam map moves.
    """

    def __init__(self, n_in: int = 273, n_out: int = 256, n_horizons: int = 4, hidden: int = 256):
        super().__init__()
        self.n_h, self.n_out = n_horizons, n_out
        self.inp = nn.Linear(n_in, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.ln = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, n_horizons * n_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        _, h = self.gru(torch.relu(self.inp(x)))
        base = x[:, -1, 17:] * LOGP_SCALE
        return base[:, None, :] + self.out(self.ln(h[-1])).view(-1, self.n_h, self.n_out)

    def export(self) -> dict:
        g = self.gru
        return {
            "W_in": self.inp.weight.detach().numpy(), "b_in": self.inp.bias.detach().numpy(),
            "W_ih": g.weight_ih_l0.detach().numpy(), "W_hh": g.weight_hh_l0.detach().numpy(),
            "b_ih": g.bias_ih_l0.detach().numpy(), "b_hh": g.bias_hh_l0.detach().numpy(),
            "ln_g": self.ln.weight.detach().numpy(), "ln_b": self.ln.bias.detach().numpy(),
            "Wout": self.out.weight.detach().numpy(), "bout": self.out.bias.detach().numpy(),
            "n_horizons": np.array(self.n_h),
        }


def n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, bs: int = 8192) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(x[i:i + bs])).numpy() for i in range(0, len(x), bs)])


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def _soft_ce(logits, target):
    return -(target * torch.log_softmax(logits, -1)).sum(-1).mean()


def train(model: nn.Module, make_x, y: np.ndarray, epochs: int, lr: float = 2e-3, bs: int = 1024,
          seed: int = 0, val=None, wd: float = 1e-5, log=print, tag: str = "") -> dict:
    """Generic soft-label training.

    make_x(rng) returns fresh inputs each epoch, so measurement noise is
    re-drawn (acts as data augmentation). val = (x_val, metric_fn) keeps the
    best epoch by metric_fn(scores).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = len(y)
    steps = epochs * int(np.ceil(n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    yt = torch.from_numpy(y)
    hist, best, best_state = [], -np.inf, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        xt = torch.from_numpy(make_x(rng))
        perm = torch.from_numpy(rng.permutation(n))
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            out = model(xt[idx])
            loss = _soft_ce(out.reshape(-1, out.shape[-1]), yt[idx].reshape(-1, yt.shape[-1]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        rec = {"epoch": ep + 1, "loss": tot / n}
        if val is not None:
            m = float(val[1](predict(model, val[0])))
            rec["val"] = m
            if m > best:
                best, best_state = m, {k: v.clone() for k, v in model.state_dict().items()}
        hist.append(rec)
        if log and ((ep + 1) % max(1, epochs // 6) == 0 or ep == epochs - 1):
            log(f"  {tag} ep {ep + 1:3d}/{epochs}  loss {rec['loss']:.4f}"
                + (f"  val {rec['val']:.4f}" if "val" in rec else "") + f"  ({time.time() - t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": hist, "best_val": best if val is not None else None, "train_s": time.time() - t0}


def spatial_inputs(true_b: np.ndarray):
    """Input factory: fresh L1-RSRP measurement noise each epoch."""
    return lambda rng: features(measure(true_b, rng))


def temporal_input_factory(true_hist: np.ndarray, mlp_w: dict):
    """Fresh measurement noise on the whole history each epoch."""
    return lambda rng: temporal_inputs(mlp_w, measure(true_hist, rng))


def fixed_inputs(meas_b: np.ndarray):
    x = features(meas_b)
    return lambda rng: x


def load_spatial(w: dict, p_drop: float = 0.1) -> SpatialMLP:
    """Rebuild a torch SpatialMLP from exported numpy weights."""
    n = int(w["n_hidden"])
    m = SpatialMLP(hidden=tuple(w[f"W{i}"].shape[0] for i in range(n)), p_drop=p_drop)
    lin = [x for x in m.body if isinstance(x, nn.Linear)]
    ln = [x for x in m.body if isinstance(x, nn.LayerNorm)]
    with torch.no_grad():
        for i, (l, n_) in enumerate(zip(lin, ln)):
            l.weight.copy_(torch.from_numpy(w[f"W{i}"]))
            l.bias.copy_(torch.from_numpy(w[f"b{i}"]))
            n_.weight.copy_(torch.from_numpy(w[f"g{i}"]))
            n_.bias.copy_(torch.from_numpy(w[f"beta{i}"]))
        m.out.weight.copy_(torch.from_numpy(w["Wout"]))
        m.out.bias.copy_(torch.from_numpy(w["bout"]))
    return m


def finetune(meas_a: np.ndarray, meas_b: np.ndarray, init: dict | None = None, steps: int = 800,
             lr: float = 3e-4, tau_db: float = 1.0, l2sp: float = 1e-2, seed: int = 0) -> dict:
    """Adapt the spatial model to a real array from a few field samples.

    Field labels come from a *measured* (noisy) full sweep, so soft labels use a
    wider temperature, and an L2-SP penalty keeps the weights close to the
    simulation-pretrained ones to avoid over-fitting a small, noisy set.
    init=None trains from scratch (no penalty).
    """
    torch.manual_seed(seed)
    m = SpatialMLP() if init is None else load_spatial(init)
    ref = [p.detach().clone() for p in m.parameters()] if init is not None and l2sp > 0 else None
    x = torch.from_numpy(features(meas_b))
    y = torch.from_numpy(soft_targets(meas_a, tau_db))
    n = len(x)
    bs = int(min(256, n))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    m.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g)
        loss = _soft_ce(m(x[idx]), y[idx])
        if ref is not None:
            loss = loss + l2sp * sum(((p - r) ** 2).sum() for p, r in zip(m.parameters(), ref))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.export()
