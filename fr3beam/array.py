"""Array geometry, element pattern, beam codebooks and hardware impairments."""
from __future__ import annotations

import numpy as np

from .config import ARRAY, CODEBOOK, ArrayCfg, CodebookCfg, ImpairmentCfg


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def element_index(arr: ArrayCfg = ARRAY) -> tuple[np.ndarray, np.ndarray]:
    """Element (iy, iz) indices, flattened with n = iz * ny + iy."""
    iz, iy = np.meshgrid(np.arange(arr.nz), np.arange(arr.ny), indexing="ij")
    return iy.ravel().astype(np.float32), iz.ravel().astype(np.float32)


def steering(uy: np.ndarray, uz: np.ndarray, arr: ArrayCfg = ARRAY) -> np.ndarray:
    """Array response a(u) with unit-modulus entries, shape (..., N)."""
    iy, iz = element_index(arr)
    k = 2.0 * np.pi * arr.spacing_wl
    phase = k * (np.asarray(uy, np.float32)[..., None] * iy + np.asarray(uz, np.float32)[..., None] * iz)
    return np.exp(1j * phase).astype(np.complex64)


def element_gain_db(v: np.ndarray, arr: ArrayCfg = ARRAY) -> np.ndarray:
    """3GPP TR 38.901 single-element pattern for panel-frame unit vectors v (..., 3)."""
    el = np.degrees(np.arcsin(np.clip(v[..., 2], -1.0, 1.0)))
    az = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    a_v = -np.minimum(12.0 * (el / arr.elem_hpbw_deg) ** 2, arr.elem_fb_db)
    a_h = -np.minimum(12.0 * (az / arr.elem_hpbw_deg) ** 2, arr.elem_fb_db)
    return arr.elem_gain_dbi - np.minimum(-(a_v + a_h), arr.elem_fb_db)


# --------------------------------------------------------------------------
# Codebooks
# --------------------------------------------------------------------------
def narrow_grid(cb: CodebookCfg = CODEBOOK) -> tuple[np.ndarray, np.ndarray]:
    """Set A beam centres in sine space; beam index b = i_el * n_az + i_az."""
    uy = np.linspace(-cb.uy_max, cb.uy_max, cb.n_az)
    uz = np.linspace(cb.uz_min, cb.uz_max, cb.n_el)
    UZ, UY = np.meshgrid(uz, uy, indexing="ij")
    return UY.ravel(), UZ.ravel()


def wide_grid(cb: CodebookCfg = CODEBOOK) -> tuple[np.ndarray, np.ndarray]:
    """Set B wide-beam centres. Each wide beam covers a block of 4 x 4 narrow beams."""
    uy_n = np.linspace(-cb.uy_max, cb.uy_max, cb.n_az)
    uz_n = np.linspace(cb.uz_min, cb.uz_max, cb.n_el)
    ay = cb.n_az // cb.wide_n_az
    az = cb.n_el // cb.wide_n_el
    uy = uy_n.reshape(cb.wide_n_az, ay).mean(axis=1)
    uz = uz_n.reshape(cb.wide_n_el, az).mean(axis=1)
    UZ, UY = np.meshgrid(uz, uy, indexing="ij")
    return UY.ravel(), UZ.ravel()


def narrow_codebook(arr: ArrayCfg = ARRAY, cb: CodebookCfg = CODEBOOK) -> np.ndarray:
    """Set A weights, shape (256, N), unit norm (full-array DFT beams)."""
    uy, uz = narrow_grid(cb)
    return steering(uy, uz, arr) / np.sqrt(arr.n_elem)


def wide_codebook(arr: ArrayCfg = ARRAY, cb: CodebookCfg = CODEBOOK) -> np.ndarray:
    """Set B weights, shape (16, N): centred 8 x 4 sub-array, unit norm.

    Total radiated power equals that of a narrow beam; the wider beam simply
    has 9 dB less array gain (32 vs 256 active elements).
    """
    uy, uz = wide_grid(cb)
    iy, iz = element_index(arr)
    y0 = (arr.ny - cb.wide_sub_y) // 2
    z0 = (arr.nz - cb.wide_sub_z) // 2
    mask = (iy >= y0) & (iy < y0 + cb.wide_sub_y) & (iz >= z0) & (iz < z0 + cb.wide_sub_z)
    w = steering(uy, uz, arr) * mask
    return (w / np.sqrt(mask.sum())).astype(np.complex64)


def subset_indices(cb: CodebookCfg = CODEBOOK) -> np.ndarray:
    """Ablation Set B: 16 evenly spread beams taken from Set A (8 az x 2 el)."""
    iaz = np.arange(cb.wide_n_az) * (cb.n_az // cb.wide_n_az) + (cb.n_az // cb.wide_n_az) // 2
    iel = np.array([1, cb.n_el - 3]) if cb.wide_n_el == 2 else np.arange(cb.wide_n_el) * (cb.n_el // cb.wide_n_el)
    return (iel[:, None] * cb.n_az + iaz[None, :]).ravel()


def wide_children(cb: CodebookCfg = CODEBOOK) -> np.ndarray:
    """Narrow-beam indices under each wide beam, shape (16, 16) for hierarchical search."""
    ay = cb.n_az // cb.wide_n_az
    az = cb.n_el // cb.wide_n_el
    out = []
    for jb_el in range(cb.wide_n_el):
        for jb_az in range(cb.wide_n_az):
            el_idx = np.arange(jb_el * az, (jb_el + 1) * az)
            az_idx = np.arange(jb_az * ay, (jb_az + 1) * ay)
            out.append((el_idx[:, None] * cb.n_az + az_idx[None, :]).ravel())
    return np.array(out)


# --------------------------------------------------------------------------
# Hardware impairments
# --------------------------------------------------------------------------
def element_errors(imp: ImpairmentCfg, arr: ArrayCfg = ARRAY) -> np.ndarray:
    """Static per-element complex error (gain/phase error, dead elements)."""
    rng = np.random.default_rng(imp.seed)
    n = arr.n_elem
    gain = 10 ** (rng.normal(0.0, imp.gain_err_db, n) / 20.0)
    phase = np.radians(rng.normal(0.0, imp.phase_err_deg, n))
    alive = np.ones(n)
    n_dead = int(round(imp.fail_rate * n))
    if n_dead:
        alive[rng.choice(n, n_dead, replace=False)] = 0.0
    return (gain * np.exp(1j * phase) * alive).astype(np.complex64)


def apply_impairments(w: np.ndarray, imp: ImpairmentCfg, arr: ArrayCfg = ARRAY) -> np.ndarray:
    """Weights actually radiated by a non-ideal array.

    The beam controller still *commands* the ideal codebook; quantisation and
    static element errors distort what is actually transmitted.
    """
    w = np.asarray(w, np.complex64)
    if imp.phase_bits:
        step = 2.0 * np.pi / (2 ** imp.phase_bits)
        mag = np.abs(w)
        w = mag * np.exp(1j * np.round(np.angle(w) / step) * step)
    return (w * element_errors(imp, arr)[None, :]).astype(np.complex64)
