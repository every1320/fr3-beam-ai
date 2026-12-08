"""Non-AI beam-selection baselines and shared evaluation metrics."""
from __future__ import annotations

import numpy as np

from .array import element_gain_db, narrow_codebook, narrow_grid, steering, wide_children, wide_codebook, wide_grid
from .config import ARRAY, CODEBOOK


# --------------------------------------------------------------------------
# Selection with Top-K refinement
# --------------------------------------------------------------------------
def select_topk(scores: np.ndarray, meas_a: np.ndarray, k: int) -> np.ndarray:
    """Measure the K best-scored Set A beams and keep the strongest *measured* one.

    k = 1 means the predicted beam is used directly (no extra measurement).
    """
    if k == 1:
        return scores.argmax(1)
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    pick = np.take_along_axis(meas_a, top, 1).argmax(1)
    return top[np.arange(len(top)), pick]


def n_meas(k: int, n_b: int = 16) -> int:
    """Total beam measurements for Set B + Top-K refinement."""
    return n_b + (k if k > 1 else 0)


def evaluate(selected: np.ndarray, true_a: np.ndarray) -> dict:
    """Beam-selection KPIs against the noise-free ground truth."""
    best = true_a.max(1)
    loss = best - true_a[np.arange(len(true_a)), selected]
    return dict(
        top1=float((selected == true_a.argmax(1)).mean()),
        within1db=float((loss <= 1.0).mean()),
        within3db=float((loss <= 3.0).mean()),
        loss_mean_db=float(loss.mean()),
        loss_p90_db=float(np.percentile(loss, 90)),
        loss_p99_db=float(np.percentile(loss, 99)),
    )


def topk_accuracy(scores: np.ndarray, true_a: np.ndarray, ks=(1, 2, 3, 4, 5, 8)) -> dict:
    """Probability that the true best beam is among the K highest scores."""
    order = np.argsort(-scores, 1)
    best = true_a.argmax(1)[:, None]
    hit = order == best
    return {int(k): float(hit[:, :k].any(1).mean()) for k in ks}


# --------------------------------------------------------------------------
# Classical procedures
# --------------------------------------------------------------------------
def exhaustive(meas_a: np.ndarray) -> np.ndarray:
    """Sweep all 256 beams, keep the strongest measured one (256 measurements)."""
    return meas_a.argmax(1)


def hierarchical(meas_b: np.ndarray, meas_a: np.ndarray) -> np.ndarray:
    """Best wide beam, then sweep its 16 narrow children (16 + 16 = 32 measurements)."""
    ch = wide_children()[meas_b.argmax(1)]                       # (S, 16)
    pick = np.take_along_axis(meas_a, ch, 1).argmax(1)
    return ch[np.arange(len(ch)), pick]


def wide_best_scores(meas_b: np.ndarray) -> np.ndarray:
    """Rank Set A beams by closeness to the centre of the strongest wide beam (16 meas.)."""
    uy_b, uz_b = wide_grid()
    uy_a, uz_a = narrow_grid()
    j = meas_b.argmax(1)
    d2 = (uy_a[None] - uy_b[j][:, None]) ** 2 + (uz_a[None] - uz_b[j][:, None]) ** 2
    return -d2


class ModelBased:
    """Single-path angle estimation from Set B using the *ideal* beam patterns.

    Fits  y_B ~ G_B(u) + c  (dB domain, unknown path gain c) over a fine
    direction grid, then ranks Set A beams by their ideal gain toward the
    estimated direction. This is the best one can do without learning when
    only the nominal (datasheet) patterns are known.
    """

    def __init__(self, step: float = 0.01, Wb: np.ndarray | None = None, Wa: np.ndarray | None = None):
        uy = np.arange(-0.95, 0.95 + 1e-9, step)
        uz = np.arange(-0.60, 0.30 + 1e-9, step)
        UZ, UY = np.meshgrid(uz, uy, indexing="ij")
        uy, uz = UY.ravel(), UZ.ravel()
        ok = uy ** 2 + uz ** 2 < 0.999
        self.uy, self.uz = uy[ok], uz[ok]
        ux = np.sqrt(1 - self.uy ** 2 - self.uz ** 2)
        v = np.stack([ux, self.uy, self.uz], -1)
        a = steering(self.uy, self.uz)
        eg = element_gain_db(v)[:, None]
        Wb = wide_codebook() if Wb is None else Wb
        Wa = narrow_codebook() if Wa is None else Wa
        self.gb = (eg + 10 * np.log10(np.abs(a @ np.conj(Wb).T) ** 2 + 1e-12)).astype(np.float32)
        self.ga = (eg + 10 * np.log10(np.abs(a @ np.conj(Wa).T) ** 2 + 1e-12)).astype(np.float32)
        nb = self.gb.shape[1]
        self._gg = (self.gb ** 2).sum(1) - self.gb.sum(1) ** 2 / nb  # grid-only part of the cost

    def estimate(self, meas_b: np.ndarray, chunk: int = 2048) -> np.ndarray:
        """Index of the best-fitting grid direction for each sample."""
        nb = self.gb.shape[1]
        out = np.empty(len(meas_b), np.int64)
        sg = self.gb.sum(1)
        for s in range(0, len(meas_b), chunk):
            y = meas_b[s:s + chunk].astype(np.float32)
            # cost = |y-g|^2 - (sum(y-g))^2/nb, dropping the y-only terms
            cost = -2 * y @ self.gb.T + self._gg[None] + 2 * y.sum(1, keepdims=True) * sg[None] / nb
            out[s:s + chunk] = cost.argmin(1)
        return out

    def scores(self, meas_b: np.ndarray) -> np.ndarray:
        return self.ga[self.estimate(meas_b)]

    def direction(self, meas_b: np.ndarray) -> np.ndarray:
        i = self.estimate(meas_b)
        return np.stack([self.uy[i], self.uz[i]], -1)

    def scores_from_direction(self, u: np.ndarray) -> np.ndarray:
        """Ideal Set A gains toward arbitrary (uy, uz) directions (for tracking)."""
        uy = np.clip(u[:, 0], -0.98, 0.98)
        uz = np.clip(u[:, 1], -0.6, 0.3)
        ux = np.sqrt(np.clip(1 - uy ** 2 - uz ** 2, 1e-3, 1))
        a = steering(uy, uz)
        eg = element_gain_db(np.stack([ux, uy, uz], -1))[:, None]
        return eg + 10 * np.log10(np.abs(a @ np.conj(narrow_codebook()).T) ** 2 + 1e-12)
