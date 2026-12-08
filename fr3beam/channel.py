"""Geometric multipath channel, UE trajectories and L1-RSRP measurement model.

A scene is a list of propagation paths seen from the gNB panel:
  V : (..., P, 3) unit departure vectors in the *panel* frame
  G : (..., P)    received power of each path with a 0 dBi beam [mW]
                  (includes Tx power per RE, path loss, element gain)
Wideband L1-RSRP of beam w is then  sum_p G_p * |w^H a(V_p)|^2  (paths add
in power because the 100 MHz measurement bandwidth averages small-scale fading).
"""
from __future__ import annotations

import numpy as np

from .array import element_gain_db, steering
from .config import ARRAY, LINK, TIME, ArrayCfg, LinkCfg, ScenarioCfg, TimeCfg


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def to_panel(d: np.ndarray, arr: ArrayCfg = ARRAY) -> np.ndarray:
    """Rotate global direction vectors (..., 3) into the down-tilted panel frame."""
    a = np.radians(arr.downtilt_deg)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([x * np.cos(a) - z * np.sin(a), y, x * np.sin(a) + z * np.cos(a)], axis=-1)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _angles(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.arctan2(v[..., 1], v[..., 0]), np.arcsin(np.clip(v[..., 2], -1, 1))


def _from_angles(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)


def los_probability(d2d: np.ndarray, sc: ScenarioCfg) -> np.ndarray:
    """3GPP TR 38.901 LOS probability (outdoor UE, h_UT <= 13 m)."""
    d = np.maximum(d2d, 1e-3)
    p = sc.los_d1_m / d + np.exp(-d / sc.los_d2_m) * (1.0 - sc.los_d1_m / d)
    return np.where(d <= sc.los_d1_m, 1.0, p)


def los_pathloss_db(d3d: np.ndarray, sc: ScenarioCfg, arr: ArrayCfg = ARRAY) -> np.ndarray:
    f = arr.fc_hz / 1e9
    if sc.name == "UMi":
        return 32.4 + 21.0 * np.log10(d3d) + 20.0 * np.log10(f)
    return 28.0 + 22.0 * np.log10(d3d) + 20.0 * np.log10(f)


# --------------------------------------------------------------------------
# Scene geometry (shared by static and moving UEs)
# --------------------------------------------------------------------------
def _draw_geometry(n: int, sc: ScenarioCfg, rng: np.random.Generator, ue_xy=None):
    """UE positions, scatterers and ray offsets for n independent scenes."""
    if ue_xy is None:
        d = np.sqrt(rng.uniform(sc.d_min_m ** 2, sc.d_max_m ** 2, n))
        phi = np.radians(rng.uniform(-sc.sector_deg, sc.sector_deg, n))
        ue_xy = np.stack([d * np.cos(phi), d * np.sin(phi)], axis=-1)
    nc_max = sc.n_clusters_max
    n_cl = rng.integers(sc.n_clusters_min, sc.n_clusters_max + 1, n)
    active = np.arange(nc_max)[None, :] < n_cl[:, None]               # (n, C)
    r = rng.uniform(sc.scat_r_min_m, sc.scat_r_max_m, (n, nc_max))
    psi = rng.uniform(-np.pi, np.pi, (n, nc_max))
    sx = ue_xy[:, None, 0] + r * np.cos(psi)
    sy = ue_xy[:, None, 1] + r * np.sin(psi)
    sx = np.maximum(sx, 5.0)                                          # keep in front of the panel
    sz = rng.uniform(0.0, sc.scat_h_max_m, (n, nc_max))
    scat = np.stack([sx, sy, sz], axis=-1)                            # (n, C, 3)
    R = sc.rays_per_cluster
    ray_daz = np.radians(rng.normal(0, sc.ray_az_spread_deg, (n, nc_max, R)))
    ray_del = np.radians(rng.normal(0, sc.ray_el_spread_deg, (n, nc_max, R)))
    ray_w = 10 ** (rng.normal(0, 2.0, (n, nc_max, R)) / 10)
    ray_w /= ray_w.sum(-1, keepdims=True)
    refl = rng.uniform(*sc.refl_loss_db, (n, nc_max))
    shadow = rng.normal(0, sc.shadow_db, (n, nc_max))
    los_shadow = rng.normal(0, 2.0, n)
    block_loss = rng.uniform(*sc.blockage_db, n)
    return dict(ue_xy=ue_xy, scat=scat, active=active, ray_daz=ray_daz, ray_del=ray_del,
                ray_w=ray_w, refl=refl, shadow=shadow, los_shadow=los_shadow, block_loss=block_loss)


def _paths(geo: dict, ue_xy: np.ndarray, blocked_frac: np.ndarray, sc: ScenarioCfg,
           arr: ArrayCfg = ARRAY, link: LinkCfg = LINK):
    """Path directions (panel frame) and powers for given UE positions.

    blocked_frac in [0, 1] scales the LOS blockage loss (0 = clear LOS).
    Returns V (n, P, 3), G (n, P) with P = 1 + C * R.
    """
    n = ue_xy.shape[0]
    f_ghz = arr.fc_hz / 1e9
    bs = np.array([0.0, 0.0, sc.h_bs_m])
    ue = np.concatenate([ue_xy, np.full((n, 1), sc.h_ue_m)], axis=-1)

    # LOS path
    d_los = ue - bs
    d3d = np.linalg.norm(d_los, axis=-1)
    v_los = to_panel(_unit(d_los), arr)
    pl_los = los_pathloss_db(d3d, sc, arr) + geo["los_shadow"] + blocked_frac * geo["block_loss"]

    # Reflected (single-bounce) clusters
    scat = geo["scat"]
    d_bs_s = scat - bs
    L = np.linalg.norm(d_bs_s, axis=-1) + np.linalg.norm(ue[:, None, :] - scat, axis=-1)
    pl_cl = (32.45 + 20 * np.log10(f_ghz) + 10 * sc.nlos_exponent * np.log10(L)
             + geo["refl"] + geo["shadow"])
    az_c, el_c = _angles(_unit(d_bs_s))
    az_r = az_c[..., None] + geo["ray_daz"]
    el_r = el_c[..., None] + geo["ray_del"]
    v_ray = to_panel(_from_angles(az_r, el_r), arr)                   # (n, C, R, 3)
    p_ray = geo["ray_w"] * 10 ** (-pl_cl[..., None] / 10) * geo["active"][..., None]

    V = np.concatenate([v_los[:, None, :], v_ray.reshape(n, -1, 3)], axis=1)
    P = np.concatenate([10 ** (-pl_los / 10)[:, None], p_ray.reshape(n, -1)], axis=1)
    G = P * 10 ** ((link.p_re_dbm + element_gain_db(V, arr)) / 10)
    return V.astype(np.float32), G.astype(np.float64)


# --------------------------------------------------------------------------
# Public generators
# --------------------------------------------------------------------------
def sample_static(n: int, sc: ScenarioCfg, seed: int, arr: ArrayCfg = ARRAY,
                  ue_xy: np.ndarray | None = None, los: np.ndarray | None = None) -> dict:
    """Independent snapshots (BM-Case1)."""
    rng = np.random.default_rng(seed)
    geo = _draw_geometry(n, sc, rng, ue_xy)
    d2d = np.linalg.norm(geo["ue_xy"], axis=-1)
    if los is None:
        los = rng.random(n) < los_probability(d2d, sc)
    V, G = _paths(geo, geo["ue_xy"], (~np.asarray(los, bool)).astype(float), sc, arr)
    return dict(V=V, G=G, los=np.asarray(los, bool), ue_xy=geo["ue_xy"].astype(np.float32))


def sample_trajectories(n: int, n_steps: int, sc: ScenarioCfg, seed: int,
                        arr: ArrayCfg = ARRAY, tm: TimeCfg = TIME, los_share: float | None = None) -> dict:
    """Moving UEs with spatially consistent multipath (BM-Case2).

    Scatterers are fixed, the UE moves on a straight line, and the LOS path
    can be blocked/unblocked by a two-state Markov process (stationary LOS share =
    38.901 LOS probability) with a diffraction ramp. Returns V (n, T, P, 3), G (n, T, P), los (n, T), speed_kmh (n,).
    """
    rng = np.random.default_rng(seed)
    geo = _draw_geometry(n, sc, rng)
    speed = rng.uniform(*tm.speed_kmh, n)
    heading = rng.uniform(-np.pi, np.pi, n)
    vel = (speed / 3.6)[:, None] * np.stack([np.cos(heading), np.sin(heading)], -1)
    t = np.arange(n_steps) * tm.dt_s
    ue_t = geo["ue_xy"][:, None, :] + vel[:, None, :] * t[None, :, None]   # (n, T, 2)
    ue_t[..., 0] = np.maximum(ue_t[..., 0], 10.0)

    # Blockage process: two-state Markov chain whose stationary LOS share equals the
    # 38.901 LOS probability at the starting distance (p_unblock = p_block * P / (1 - P)).
    d0 = np.linalg.norm(geo["ue_xy"], axis=-1)
    p_los = los_probability(d0, sc) if los_share is None else np.full(n, float(los_share))
    p_unblock = np.clip(tm.p_block * p_los / np.maximum(1.0 - p_los, 1e-6), 1e-3, 0.5)
    state = rng.random(n) < p_los                                            # True = LOS
    los = np.zeros((n, n_steps), bool)
    for k in range(n_steps):
        los[:, k] = state
        u = rng.random(n)
        state = np.where(state, u >= tm.p_block, u < p_unblock)
    kern = np.ones(tm.block_ramp_steps) / tm.block_ramp_steps
    blocked = (~los).astype(float)
    pad = np.concatenate([np.repeat(blocked[:, :1], tm.block_ramp_steps - 1, 1), blocked], 1)
    blocked_frac = np.stack([np.convolve(b, kern, "valid") for b in pad])

    Vs, Gs = [], []
    for k in range(n_steps):
        V, G = _paths(geo, ue_t[:, k], blocked_frac[:, k], sc, arr)
        Vs.append(V)
        Gs.append(G)
    return dict(V=np.stack(Vs, 1), G=np.stack(Gs, 1), los=los,
                speed_kmh=speed.astype(np.float32), ue_xy=ue_t.astype(np.float32))


# --------------------------------------------------------------------------
# Beam RSRP and measurement model
# --------------------------------------------------------------------------
def beam_rsrp_dbm(V: np.ndarray, G: np.ndarray, W: np.ndarray, arr: ArrayCfg = ARRAY,
                  chunk: int = 1024) -> np.ndarray:
    """True (noise-free) wideband RSRP of every beam in W. V (..., P, 3) -> (..., B)."""
    lead = V.shape[:-2]
    P = V.shape[-2]
    Vf = V.reshape(-1, P, 3)
    Gf = G.reshape(-1, P)
    Wc = np.conj(W).T.astype(np.complex64)                  # (N, B)
    out = np.empty((Vf.shape[0], W.shape[0]), np.float32)
    for s in range(0, Vf.shape[0], chunk):
        v = Vf[s:s + chunk]
        a = steering(v[..., 1], v[..., 2], arr)            # (c, P, N)
        bg = np.abs(a @ Wc) ** 2                            # (c, P, B)
        p = np.einsum("cp,cpb->cb", Gf[s:s + chunk], bg)
        out[s:s + chunk] = 10 * np.log10(np.maximum(p, 1e-30))
    return out.reshape(*lead, W.shape[0])


def measure(rsrp_dbm: np.ndarray, rng: np.random.Generator, link: LinkCfg = LINK) -> np.ndarray:
    """L1-RSRP as reported by the UE: measurement error, 1 dB steps, report range."""
    m = rsrp_dbm + rng.normal(0.0, link.meas_noise_db, rsrp_dbm.shape)
    m = np.round(m / link.quant_db) * link.quant_db
    return np.clip(m, link.floor_dbm, link.ceil_dbm).astype(np.float32)
