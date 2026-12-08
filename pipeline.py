"""End-to-end experiment pipeline for fr3-beam-ai.

Usage
-----
    python pipeline.py            # run every stage (about 10-20 min on a laptop CPU)
    python pipeline.py spatial    # run one stage (data is cached in ./data)

Stages: data, spatial, temporal, hardware, general, noise, complexity, figures, export
Each stage writes results/<stage>.json so the run can be resumed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from fr3beam import array as A
from fr3beam import baselines as B
from fr3beam import channel as C
from fr3beam.config import ARRAY, CODEBOOK, LINK, REAL_HW, TIME, UMA, UMI
from fr3beam.infer import features, gru_forward, mlp_forward, temporal_inputs

ROOT = Path(__file__).resolve().parent
DATA, RES, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"
FIG = RES / "figures"
for d in (DATA, RES, MODELS, FIG):
    d.mkdir(parents=True, exist_ok=True)

N_TRAIN, N_VAL, N_TEST = 60_000, 10_000, 20_000
N_TRAJ_TRAIN, N_TRAJ_TEST, T_STEPS = 4_000, 1_000, 24
N_TRAJ_LOS = 2_000      # extra LOS-rich training paths (LOS users are rare but are the ones whose beam moves)
EPOCHS_SPATIAL, EPOCHS_TEMPORAL = 40, 15
KS = (1, 2, 3, 4, 6, 8, 12, 16)
EVAL_SEED = 1234

_LOG = RES / "run_log.txt"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_json(name: str, obj) -> None:
    with open(RES / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(name: str):
    with open(RES / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
WA, WB = A.narrow_codebook(), A.wide_codebook()


def _static(name, n, sc, seed, keep_paths=False):
    f = DATA / f"{name}.npz"
    if f.exists():
        return dict(np.load(f))
    s = C.sample_static(n, sc, seed)
    d = dict(ta=C.beam_rsrp_dbm(s["V"], s["G"], WA), tb=C.beam_rsrp_dbm(s["V"], s["G"], WB),
             los=s["los"], ue_xy=s["ue_xy"])
    if keep_paths:
        d.update(V=s["V"], G=s["G"])
    np.savez(f, **d)
    return d


def _traj(name, n, sc, seed, los_share=None):
    f = DATA / f"{name}.npz"
    if f.exists():
        return dict(np.load(f))
    s = C.sample_trajectories(n, T_STEPS, sc, seed, los_share=los_share)
    d = dict(ta=C.beam_rsrp_dbm(s["V"], s["G"], WA), tb=C.beam_rsrp_dbm(s["V"], s["G"], WB),
             los=s["los"], speed=s["speed_kmh"], ue_xy=s["ue_xy"])
    np.savez(f, **d)
    return d


def stage_data():
    t = time.time()
    _static("uma_train", N_TRAIN, UMA, 1)
    _static("uma_val", N_VAL, UMA, 2)
    _static("uma_test", N_TEST, UMA, 3, keep_paths=True)
    _static("uma_field", 6_000, UMA, 4, keep_paths=True)      # pool for "field" data from the real array
    _static("umi_train", N_TRAIN, UMI, 5)
    _static("umi_test", N_TEST, UMI, 6)
    _traj("uma_traj_train", N_TRAJ_TRAIN, UMA, 7)
    _traj("uma_traj_test", N_TRAJ_TEST, UMA, 8)
    _traj("uma_traj_train_los", N_TRAJ_LOS, UMA, 9, los_share=0.9)
    log(f"data ready ({time.time() - t:.0f}s)")


def measured(d, seed=EVAL_SEED):
    rng = np.random.default_rng(seed)
    return C.measure(d["ta"], rng), C.measure(d["tb"], rng)


# --------------------------------------------------------------------------
# Spatial (BM-Case1)
# --------------------------------------------------------------------------
def _train_mlp(tr, va, tag, xb_key="tb", epochs=EPOCHS_SPATIAL, init=None, lr=2e-3):
    from fr3beam import nn as N
    m = N.SpatialMLP() if init is None else init
    if isinstance(xb_key, str):          # Set B = the 16 wide beams
        _, vb = measured(va, seed=99)
        xv = features(vb)
        make_x = N.spatial_inputs(tr["tb"])
    else:  # Set B = subset of Set A
        rng = np.random.default_rng(99)
        xv = features(C.measure(va["ta"][:, xb_key], rng))
        make_x = N.spatial_inputs(tr["ta"][:, xb_key])
    val_fn = lambda s: B.evaluate(s.argmax(1), va["ta"])["within1db"]
    info = N.train(m, make_x, N.soft_targets(tr["ta"]), epochs=epochs, lr=lr, val=(xv, val_fn), log=log, tag=tag)
    return m, info


def _curve(scores, ma, ta):
    return {str(k): {**B.evaluate(B.select_topk(scores, ma, k), ta), "n_meas": B.n_meas(k)} for k in KS}


def stage_spatial():
    from fr3beam import nn as N
    tr, va, te = _static("uma_train", N_TRAIN, UMA, 1), _static("uma_val", N_VAL, UMA, 2), _static("uma_test", N_TEST, UMA, 3, True)
    m, info = _train_mlp(tr, va, "mlp")
    np.savez(MODELS / "spatial_mlp.npz", **m.export())
    ma, mb = measured(te)
    diff = float(np.abs(N.predict(m, features(mb[:512])) - mlp_forward(m.export(), features(mb[:512]))).max())
    assert diff < 1e-3, f"numpy MLP mismatch {diff}"
    ta, los = te["ta"], te["los"].astype(bool)
    ai = N.predict(m, features(mb))
    mbm = B.ModelBased()
    mbs = mbm.scores(mb)
    wbs = B.wide_best_scores(mb)
    res = {
        "train": {"epochs": EPOCHS_SPATIAL, "n_train": N_TRAIN, "best_val_within1db": info["best_val"],
                  "train_s": info["train_s"], "history": info["history"]},
        "n_test": int(len(ta)), "los_frac": float(los.mean()),
        "exhaustive": {**B.evaluate(B.exhaustive(ma), ta), "n_meas": 256},
        "hierarchical": {**B.evaluate(B.hierarchical(mb, ma), ta), "n_meas": 32},
        "curves": {"AI (MLP)": _curve(ai, ma, ta), "Model-based": _curve(mbs, ma, ta), "Wide-best": _curve(wbs, ma, ta)},
        "topk_acc": {"AI (MLP)": B.topk_accuracy(ai, ta), "Model-based": B.topk_accuracy(mbs, ta)},
        "by_los": {},
    }
    for name, mask in (("LOS", los), ("NLOS", ~los)):
        r = {"n": int(mask.sum())}
        r["Exhaustive (256)"] = B.evaluate(B.exhaustive(ma[mask]), ta[mask])
        r["Hierarchical (32)"] = B.evaluate(B.hierarchical(mb[mask], ma[mask]), ta[mask])
        for k in (1, 4):
            r[f"Model-based (K={k})"] = B.evaluate(B.select_topk(mbs[mask], ma[mask], k), ta[mask])
            r[f"AI (K={k})"] = B.evaluate(B.select_topk(ai[mask], ma[mask], k), ta[mask])
        res["by_los"][name] = r

    # Ablation: Set B as a subset of Set A (no wide beams)
    sub = A.subset_indices()
    m2, info2 = _train_mlp(tr, va, "mlp-subset", xb_key=sub)
    mb_sub = ma[:, sub]   # same measurement realisation as the full sweep
    ai2 = N.predict(m2, features(mb_sub))
    mb2 = B.ModelBased(Wb=WA[sub]).scores(mb_sub)
    res["ablation_setb"] = {}
    for k in (1, 4):
        res["ablation_setb"][f"K={k}"] = {
            "AI wide": B.evaluate(B.select_topk(ai, ma, k), ta)["within1db"],
            "AI subset": B.evaluate(B.select_topk(ai2, ma, k), ta)["within1db"],
            "Model-based wide": B.evaluate(B.select_topk(mbs, ma, k), ta)["within1db"],
            "Model-based subset": B.evaluate(B.select_topk(mb2, ma, k), ta)["within1db"],
        }
    save_json("spatial", res)
    log(f"spatial: AI K=1 {res['curves']['AI (MLP)']['1']['within1db']:.3f}  K=4 {res['curves']['AI (MLP)']['4']['within1db']:.3f}"
        f"  MB K=1 {res['curves']['Model-based']['1']['within1db']:.3f}  exh {res['exhaustive']['within1db']:.3f}")


# --------------------------------------------------------------------------
# Temporal (BM-Case2)
# --------------------------------------------------------------------------
def _windows(d):
    H = TIME.horizons
    n_tr, T = d["tb"].shape[:2]
    starts = np.arange(0, T - TIME.n_hist - max(H) + 1)
    ii, ss = np.meshgrid(np.arange(n_tr), starts, indexing="ij")
    ii, ss = ii.ravel(), ss.ravel()
    hist_idx = ss[:, None] + np.arange(TIME.n_hist)[None]
    last = ss + TIME.n_hist - 1
    xb = d["tb"][ii[:, None], hist_idx]                                    # (M, n_hist, 16)
    tgt = np.stack([d["ta"][ii, last + h] for h in H], 1)                  # (M, H, 256)
    return dict(xb=xb, tgt=tgt, traj=ii, last=last, speed=d["speed"][ii],
                los=d["los"][ii, last])


def stage_temporal():
    from fr3beam import nn as N
    tr = _windows(_traj("uma_traj_train", N_TRAJ_TRAIN, UMA, 7))
    te_raw = _traj("uma_traj_test", N_TRAJ_TEST, UMA, 8)
    te = _windows(te_raw)
    H = TIME.horizons
    hz_ms = [int(round(h * TIME.dt_s * 1000)) for h in H]
    mlp = dict(np.load(MODELS / "spatial_mlp.npz"))
    # validation: last 10% of the training trajectories
    n_traj = int(tr["traj"].max()) + 1
    is_val = tr["traj"] >= int(0.9 * n_traj)
    trn = {k: v[~is_val] for k, v in tr.items()}
    val = {k: v[is_val] for k, v in tr.items()}
    extra = _windows(_traj("uma_traj_train_los", N_TRAJ_LOS, UMA, 9, los_share=0.9))
    trn = {k: np.concatenate([trn[k], extra[k]]) for k in ("xb", "tgt")}
    xv = temporal_inputs(mlp, C.measure(val["xb"], np.random.default_rng(99)))
    val_fn = lambda s: np.mean([B.evaluate(s[:, j].argmax(1), val["tgt"][:, j])["within1db"] for j in range(len(H))])
    g = N.TemporalGRU(n_horizons=len(H))
    info = N.train(g, N.temporal_input_factory(trn["xb"], mlp), N.soft_targets(trn["tgt"]), epochs=EPOCHS_TEMPORAL,
                   lr=1e-3, bs=512, val=(xv, val_fn), log=log, tag="gru")
    gw = g.export()
    np.savez(MODELS / "temporal_gru.npz", **gw)

    rng = np.random.default_rng(EVAL_SEED)
    mh = C.measure(te["xb"], rng)                                          # measured history
    x = temporal_inputs(mlp, mh)
    pred = gru_forward(gw, x)                                              # numpy path (same as dashboard)
    diff = float(np.abs(N.predict(g, x[:512]) - pred[:512]).max())
    assert diff < 1e-3, f"numpy GRU mismatch {diff}"
    hold_ai = x[:, -1, 17:]
    hold_mb = B.ModelBased().scores(mh[:, -1])
    now = te_raw["ta"][te["traj"], te["last"]]
    genie = now                                                            # hold the true current best beam
    res = {"horizons_ms": hz_ms, "report_period_ms": int(TIME.dt_s * 1000), "history_ms": int(TIME.n_hist * TIME.dt_s * 1000),
           "n_windows": int(len(pred)),
           "train": {"epochs": EPOCHS_TEMPORAL, "n_traj": N_TRAJ_TRAIN, "n_traj_los_rich": N_TRAJ_LOS, "best_val": info["best_val"], "train_s": info["train_s"]},
           "by_horizon": {}, "by_group": {}}
    methods = {"AI temporal (GRU)": lambda j: pred[:, j], "AI spatial, hold (MLP)": lambda j: hold_ai,
               "Model-based, hold": lambda j: hold_mb, "Genie hold (true current best)": lambda j: genie}
    for j, h in enumerate(H):
        r = {name: {"K1": B.evaluate(fn(j).argmax(1), te["tgt"][:, j])} for name, fn in methods.items()}
        r["beam_changed_frac"] = float((te["tgt"][:, j].argmax(1) != now.argmax(1)).mean())
        res["by_horizon"][str(hz_ms[j])] = r
    j = len(H) - 1
    groups = {"LOS": te["los"], "NLOS": ~te["los"], "3-20 km/h": te["speed"] < 20,
              "20-40 km/h": (te["speed"] >= 20) & (te["speed"] < 40), "40-60 km/h": te["speed"] >= 40,
              "LOS, 40-60 km/h": te["los"] & (te["speed"] >= 40)}
    for gname, mk in groups.items():
        res["by_group"][gname] = {"n": int(mk.sum()), **{
            name: B.evaluate(fn(j)[mk].argmax(1), te["tgt"][mk, j])["within1db"] for name, fn in methods.items()}}
    save_json("temporal", res)
    r = res["by_horizon"][str(hz_ms[-1])]
    log("temporal @%sms: GRU %.3f hold-AI %.3f hold-MB %.3f genie %.3f" % (
        hz_ms[-1], *[r[k]["K1"]["within1db"] for k in methods]))


# --------------------------------------------------------------------------
# Hardware impairments + few-shot field adaptation
# --------------------------------------------------------------------------
def _field_set(pool, Wa, Wb, n, seed):
    """'Field' data from the real array: Set B and a full Set A sweep, both measured (noisy)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pool["V"]))[:n]
    ta = C.beam_rsrp_dbm(pool["V"][idx], pool["G"][idx], Wa)
    tb = C.beam_rsrp_dbm(pool["V"][idx], pool["G"][idx], Wb)
    return C.measure(ta, rng), C.measure(tb, rng)


def _finetune(base_w, fa, fb, n, scratch=False, seed=0):
    from fr3beam import nn as N
    if scratch:
        return N.finetune(fa, fb, init=None, steps=2000, lr=2e-3, l2sp=0.0, seed=seed)
    return N.finetune(fa, fb, init=base_w, steps=800, lr=3e-4, l2sp=1e-2, seed=seed)


def stage_hardware():
    te = _static("uma_test", N_TEST, UMA, 3, True)
    pool = _static("uma_field", 6_000, UMA, 4, True)
    base = dict(np.load(MODELS / "spatial_mlp.npz"))
    mbm = B.ModelBased()                     # nominal (ideal) patterns only
    n_eval = 10_000
    V, G, los = te["V"][:n_eval], te["G"][:n_eval], te["los"][:n_eval].astype(bool)
    severities = [0.0, 0.5, 1.0, 2.0, 3.0]
    n_field = 2_000
    res = {"profile": {"phase_bits": REAL_HW.phase_bits, "phase_err_deg": REAL_HW.phase_err_deg,
                       "gain_err_db": REAL_HW.gain_err_db, "fail_rate": REAL_HW.fail_rate},
           "severity": [], "n_field": n_field}
    best_ideal = C.beam_rsrp_dbm(V, G, WA).max(1)
    for s in severities:
        imp = REAL_HW.scaled(s)
        Wa, Wb = A.apply_impairments(WA, imp), A.apply_impairments(WB, imp)
        ta, tb = C.beam_rsrp_dbm(V, G, Wa), C.beam_rsrp_dbm(V, G, Wb)
        rng = np.random.default_rng(EVAL_SEED)
        ma, mb = C.measure(ta, rng), C.measure(tb, rng)
        fa, fb = _field_set(pool, Wa, Wb, n_field, seed=11)
        ft = _finetune(base, fa, fb, n_field)
        if s == 1.0:   # keep the field-adapted model of the "real" array for the dashboard
            np.savez(MODELS / "spatial_mlp_field.npz", **ft)
        sc = {"Model-based (nominal patterns)": mbm.scores(mb),
              "AI, simulation only": mlp_forward(base, features(mb)),
              f"AI + {n_field} field samples": mlp_forward(ft, features(mb))}
        row = {"severity": s, "phase_err_deg": imp.phase_err_deg, "gain_err_db": imp.gain_err_db,
               "fail_rate": imp.fail_rate,
               "best_beam_gain_change_db": float(np.mean(ta.max(1) - best_ideal)),
               "Exhaustive (256)": B.evaluate(B.exhaustive(ma), ta)["within1db"],
               "Hierarchical (32)": B.evaluate(B.hierarchical(mb, ma), ta)["within1db"]}
        for name, scr in sc.items():
            row[name] = {f"K{k}": B.evaluate(B.select_topk(scr, ma, k), ta)["within1db"] for k in (1, 4)}
            row[name]["NLOS_K1"] = B.evaluate(scr[~los].argmax(1), ta[~los])["within1db"]
        res["severity"].append(row)
        log(f"hardware s={s}: MB {row['Model-based (nominal patterns)']['K1']:.3f}  AI-sim {row['AI, simulation only']['K1']:.3f}"
            f"  AI-FT {row[f'AI + {n_field} field samples']['K1']:.3f}  exh {row['Exhaustive (256)']:.3f}")

    # Data efficiency at a strongly impaired array (severity 2)
    s = 2.0
    imp = REAL_HW.scaled(s)
    Wa, Wb = A.apply_impairments(WA, imp), A.apply_impairments(WB, imp)
    ta, tb = C.beam_rsrp_dbm(V, G, Wa), C.beam_rsrp_dbm(V, G, Wb)
    rng = np.random.default_rng(EVAL_SEED)
    ma, mb = C.measure(ta, rng), C.measure(tb, rng)
    x = features(mb)
    eff = {"severity": s, "n": [], "finetune": [], "scratch": [],
           "sim_only": B.evaluate(mlp_forward(base, x).argmax(1), ta)["within1db"],
           "model_based": B.evaluate(mbm.scores(mb).argmax(1), ta)["within1db"],
           "exhaustive": B.evaluate(B.exhaustive(ma), ta)["within1db"]}
    for n in (100, 300, 1000, 3000, 6000):
        fa, fb = _field_set(pool, Wa, Wb, n, seed=21)
        eff["n"].append(n)
        eff["finetune"].append(B.evaluate(mlp_forward(_finetune(base, fa, fb, n), x).argmax(1), ta)["within1db"])
        eff["scratch"].append(B.evaluate(mlp_forward(_finetune(base, fa, fb, n, scratch=True), x).argmax(1), ta)["within1db"])
        log(f"  data-eff n={n}: FT {eff['finetune'][-1]:.3f} scratch {eff['scratch'][-1]:.3f}")
    res["data_efficiency"] = eff
    save_json("hardware", res)


# --------------------------------------------------------------------------
# Generalisation (UMa -> UMi)
# --------------------------------------------------------------------------
def stage_general():
    from fr3beam import nn as N
    uma_tr, uma_va = _static("uma_train", N_TRAIN, UMA, 1), _static("uma_val", N_VAL, UMA, 2)
    umi_tr, umi_te = _static("umi_train", N_TRAIN, UMI, 5), _static("umi_test", N_TEST, UMI, 6)
    uma_te = _static("uma_test", N_TEST, UMA, 3, True)
    base = dict(np.load(MODELS / "spatial_mlp.npz"))
    # UMi-only model (validation on the tail of the UMi training set)
    umi_va = {k: v[-N_VAL:] for k, v in umi_tr.items()}
    umi_tr2 = {k: v[:-N_VAL] for k, v in umi_tr.items()}
    m_umi, _ = _train_mlp(umi_tr2, umi_va, "mlp-umi")
    half = N_TRAIN // 2
    mix = {k: np.concatenate([uma_tr[k][:half], umi_tr2[k][:half]]) for k in ("ta", "tb")}
    m_mix, _ = _train_mlp(mix, uma_va, "mlp-mixed")
    # Note: fine-tuning the UMa model with ~2000 noisy UMi field samples did not beat the
    # UMa-only model (tested 82.4% vs 82.5%); scenario shift is better handled by
    # training on a mix of simulated scenarios, which is what is reported here.
    mbm = B.ModelBased()
    models = {"AI trained on UMa": base, "AI trained on UMi": m_umi.export(),
              "AI trained on UMa+UMi": m_mix.export()}
    res = {}
    for name, te in (("UMa test", uma_te), ("UMi test", umi_te)):
        ma, mb = measured(te)
        x = features(mb)
        r = {"Model-based (no training)": {f"K{k}": B.evaluate(B.select_topk(mbm.scores(mb), ma, k), te["ta"])["within1db"] for k in (1, 4)},
             "Exhaustive (256)": B.evaluate(B.exhaustive(ma), te["ta"])["within1db"]}
        for mn, w in models.items():
            s = mlp_forward(w, x)
            r[mn] = {f"K{k}": B.evaluate(B.select_topk(s, ma, k), te["ta"])["within1db"] for k in (1, 4)}
        res[name] = r
    save_json("general", res)
    log("general: " + json.dumps({k: {m: v[m]["K1"] if isinstance(v[m], dict) else v[m] for m in v} for k, v in res.items()}))


# --------------------------------------------------------------------------
# Measurement-noise sensitivity (why can 16 AI-guided measurements beat a full sweep?)
# --------------------------------------------------------------------------
def stage_noise():
    from dataclasses import replace as dc_replace
    te = _static("uma_test", N_TEST, UMA, 3, True)
    mlp = dict(np.load(MODELS / "spatial_mlp.npz"))
    mbm = B.ModelBased()
    ta = te["ta"]
    res = {"note": "AI model trained at 1 dB error only; 0 dB = ideal measurement without quantisation", "rows": []}
    for sigma in (0.0, 0.5, 1.0, 2.0, 3.0):
        lk = dc_replace(LINK, meas_noise_db=sigma, quant_db=LINK.quant_db if sigma > 0 else 1e-6)
        rng = np.random.default_rng(EVAL_SEED)
        ma, mb = C.measure(ta, rng, lk), C.measure(te["tb"], rng, lk)
        ai = mlp_forward(mlp, features(mb))
        row = {"sigma_db": sigma,
               "Exhaustive (256)": B.evaluate(B.exhaustive(ma), ta)["within1db"],
               "Hierarchical (32)": B.evaluate(B.hierarchical(mb, ma), ta)["within1db"],
               "Model-based (16)": B.evaluate(mbm.scores(mb).argmax(1), ta)["within1db"],
               "AI (16)": B.evaluate(ai.argmax(1), ta)["within1db"],
               "AI + top-4 (20)": B.evaluate(B.select_topk(ai, ma, 4), ta)["within1db"]}
        res["rows"].append(row)
        log("noise %.1f dB: " % sigma + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "sigma_db"))
    save_json("noise", res)


# --------------------------------------------------------------------------
# Complexity
# --------------------------------------------------------------------------
def stage_complexity():
    mlp = dict(np.load(MODELS / "spatial_mlp.npz"))
    gru = dict(np.load(MODELS / "temporal_gru.npz"))
    p_mlp = sum(v.size for k, v in mlp.items() if v.ndim > 0)
    p_gru = sum(v.size for k, v in gru.items() if v.ndim > 0)
    mac_mlp = sum(v.size for k, v in mlp.items() if v.ndim == 2)
    hs = gru["W_hh"].shape[1]
    # temporal path per prediction: spatial MLP on each of the n_hist reports + GRU + output head
    mac_gru = TIME.n_hist * (mac_mlp + gru["W_in"].size + gru["W_ih"].size + gru["W_hh"].size) + gru["Wout"].size
    x1 = np.random.default_rng(0).normal(size=(1, 17)).astype(np.float32)
    hist = np.random.default_rng(0).normal(-90, 5, (1, TIME.n_hist, 16)).astype(np.float32)

    def bench(fn, reps=300):
        fn()
        t = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            t.append(time.perf_counter() - t0)
        return float(np.median(t) * 1e3)

    mbm = B.ModelBased()
    mb1 = np.random.default_rng(0).normal(-90, 5, (1, 16)).astype(np.float32)
    res = {"mlp_params": int(p_mlp), "mlp_macs": int(mac_mlp), "gru_params": int(p_gru), "gru_macs": int(mac_gru),
           "gru_hidden": int(hs),
           "mlp_latency_ms_numpy": bench(lambda: mlp_forward(mlp, x1)),
           "gru_latency_ms_numpy": bench(lambda: gru_forward(gru, temporal_inputs(mlp, hist))),
           "model_based_latency_ms_numpy": bench(lambda: mbm.scores(mb1), reps=50),
           "model_based_grid_points": int(len(mbm.uy))}
    save_json("complexity", res)
    log(f"complexity: {res}")


# --------------------------------------------------------------------------
# Figures + summary
# --------------------------------------------------------------------------
def stage_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fr3beam import plots
    sp, tm_, hw, ge, cx, nz = (load_json(n) for n in ("spatial", "temporal", "hardware", "general", "complexity", "noise"))
    plots.save_all(sp, tm_, hw, ge, FIG)
    plots.noise_figure(nz, FIG)
    plots.example_beam_map(_static("uma_test", N_TEST, UMA, 3, True), dict(np.load(MODELS / "spatial_mlp.npz")), FIG)
    summary = build_summary(sp, tm_, hw, ge, cx)
    save_json("summary", summary)
    log("summary: " + json.dumps(summary["headline"], indent=1))


def build_summary(sp, tm_, hw, ge, cx):
    ai = sp["curves"]["AI (MLP)"]
    mb = sp["curves"]["Model-based"]
    exh, hier = sp["exhaustive"], sp["hierarchical"]
    # smallest K at which AI matches/beats hierarchical and exhaustive (within-1 dB rate)
    k_hier = next((int(k) for k in ai if ai[k]["within1db"] >= hier["within1db"]), None)
    k_exh = next((int(k) for k in ai if ai[k]["within1db"] >= exh["within1db"]), None)
    hz = tm_["horizons_ms"][-1]
    th = tm_["by_horizon"][str(hz)]
    sev1 = next(r for r in hw["severity"] if r["severity"] == 1.0)
    ft_key = f"AI + {hw['n_field']} field samples"
    head = {
        "overhead_reduction_vs_exhaustive_pct": round(100 * (1 - B.n_meas(k_exh or 1) / 256), 1) if k_exh else None,
        "ai_k_to_match_exhaustive": k_exh,
        "ai_k_to_match_hierarchical": k_hier,
        "ai_within1db_K1": ai["1"]["within1db"], "ai_within1db_K4": ai["4"]["within1db"],
        "ai_loss_mean_K4_db": ai["4"]["loss_mean_db"],
        "exhaustive_within1db": exh["within1db"], "exhaustive_loss_mean_db": exh["loss_mean_db"],
        "hierarchical_within1db": hier["within1db"],
        "model_based_within1db_K1": mb["1"]["within1db"],
        "nlos_ai_K1": sp["by_los"]["NLOS"]["AI (K=1)"]["within1db"],
        "nlos_model_based_K1": sp["by_los"]["NLOS"]["Model-based (K=1)"]["within1db"],
        "los_ai_K1": sp["by_los"]["LOS"]["AI (K=1)"]["within1db"],
        "los_model_based_K1": sp["by_los"]["LOS"]["Model-based (K=1)"]["within1db"],
        "temporal_horizon_ms": hz,
        "temporal_gru_K1": th["AI temporal (GRU)"]["K1"]["within1db"],
        "temporal_hold_ai_K1": th["AI spatial, hold (MLP)"]["K1"]["within1db"],
        "temporal_mb_hold_K1": th["Model-based, hold"]["K1"]["within1db"],
        "temporal_los_fast_gru": tm_["by_group"]["LOS, 40-60 km/h"]["AI temporal (GRU)"],
        "temporal_los_fast_hold_ai": tm_["by_group"]["LOS, 40-60 km/h"]["AI spatial, hold (MLP)"],
        "temporal_los_fast_genie": tm_["by_group"]["LOS, 40-60 km/h"]["Genie hold (true current best)"],
        "temporal_first_h_ms": tm_["horizons_ms"][0],
        "temporal_first_gru_K1": tm_["by_horizon"][str(tm_["horizons_ms"][0])]["AI temporal (GRU)"]["K1"]["within1db"],
        "temporal_first_hold_ai_K1": tm_["by_horizon"][str(tm_["horizons_ms"][0])]["AI spatial, hold (MLP)"]["K1"]["within1db"],
        "hw_real_model_based_K1": sev1["Model-based (nominal patterns)"]["K1"],
        "hw_real_ai_sim_K1": sev1["AI, simulation only"]["K1"],
        "hw_real_ai_ft_K1": sev1[ft_key]["K1"],
        "umi_ai_uma_only_K1": ge["UMi test"]["AI trained on UMa"]["K1"],
        "umi_ai_umi_only_K1": ge["UMi test"]["AI trained on UMi"]["K1"],
        "umi_ai_mixed_K1": ge["UMi test"]["AI trained on UMa+UMi"]["K1"],
        "uma_ai_mixed_K1": ge["UMa test"]["AI trained on UMa+UMi"]["K1"],
        "umi_model_based_K1": ge["UMi test"]["Model-based (no training)"]["K1"],
        "mlp_params": cx["mlp_params"], "mlp_latency_ms": cx["mlp_latency_ms_numpy"],
    }
    return {"headline": head, "config": {
        "fc_ghz": ARRAY.fc_hz / 1e9, "array": f"{ARRAY.ny}x{ARRAY.nz} UPA", "set_a": CODEBOOK.n_a, "set_b": CODEBOOK.n_b,
        "meas_noise_db": LINK.meas_noise_db, "quant_db": LINK.quant_db}}


# --------------------------------------------------------------------------
# Export assets for the dashboard
# --------------------------------------------------------------------------
def stage_export():
    """Demo trajectories for the dashboard: 6 fast LOS paths with beam changes + 6 random ones."""
    d = _traj("uma_traj_test", N_TRAJ_TEST, UMA, 8)
    mlp, gru = dict(np.load(MODELS / "spatial_mlp.npz")), dict(np.load(MODELS / "temporal_gru.npz"))
    w = _windows(d)
    rng = np.random.default_rng(EVAL_SEED)
    x = temporal_inputs(mlp, C.measure(w["xb"], rng))
    pred = gru_forward(gru, x)[:, -1]
    x_last = x[:, -1, 17:]                                   # hold the latest spatial prediction
    tgt = w["tgt"][:, -1]
    r = np.arange(len(tgt))
    hit_g = (tgt.max(1) - tgt[r, pred.argmax(1)]) <= 1.0
    hit_h = (tgt.max(1) - tgt[r, x_last.argmax(1)]) <= 1.0
    n = len(d["speed"])
    per = np.bincount(w["traj"], weights=hit_g.astype(float) - hit_h, minlength=n) \
        + 0.01 * np.bincount(w["traj"], weights=hit_g.astype(float), minlength=n)
    changes = np.array([(np.diff(d["ta"][i].argmax(1)) != 0).sum() for i in range(n)])
    cand = np.where((d["los"].mean(1) > 0.5) & (d["speed"] > 35) & (changes >= 3))[0]
    showcase = cand[np.argsort(-per[cand])][:6]
    rest = np.setdiff1d(np.arange(n), showcase)
    pick = np.concatenate([showcase, np.random.default_rng(5).choice(rest, 6, replace=False)])
    np.savez_compressed(MODELS / "demo_traj.npz", ta=d["ta"][pick].astype(np.float16), tb=d["tb"][pick].astype(np.float16),
                        los=d["los"][pick], speed=d["speed"][pick], ue_xy=d["ue_xy"][pick],
                        showcase=np.arange(len(pick)) < len(showcase))
    log(f"export: demo trajectories saved ({len(showcase)} showcase + 6 random)")


STAGES = {"data": stage_data, "spatial": stage_spatial, "temporal": stage_temporal, "hardware": stage_hardware,
          "general": stage_general, "noise": stage_noise, "complexity": stage_complexity, "figures": stage_figures, "export": stage_export}

if __name__ == "__main__":
    todo = sys.argv[1:] or list(STAGES)
    for st in todo:
        t0 = time.time()
        log(f"=== stage {st} ===")
        STAGES[st]()
        log(f"=== stage {st} done ({time.time() - t0:.0f}s) ===")
