"""Physics and implementation sanity checks.  Run: python -m tests.test_sanity"""
from dataclasses import replace

import numpy as np

from fr3beam import array as A
from fr3beam import baselines as B
from fr3beam import channel as C
from fr3beam.config import ARRAY, LINK, UMA
from fr3beam.infer import features, load, mlp_forward


def check(name, cond, info=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")
    return bool(cond)


def main():
    ok = True
    Wa, Wb = A.narrow_codebook(), A.wide_codebook()
    uy, uz = A.narrow_grid()
    a = A.steering(uy, uz)
    g = np.abs(np.sum(np.conj(Wa) * a, 1)) ** 2
    ok &= check("narrow beam peak gain = 256 (24.1 dB)", np.allclose(g, ARRAY.n_elem, rtol=1e-3), f"{10*np.log10(g.mean()):.2f} dB")
    uyb, uzb = A.wide_grid()
    gb = np.abs(np.sum(np.conj(Wb) * A.steering(uyb, uzb), 1)) ** 2
    ok &= check("wide beam peak gain = 32 (15.1 dB)", np.allclose(gb, 32, rtol=1e-3), f"{10*np.log10(gb.mean()):.2f} dB")
    ch = A.wide_children()
    ok &= check("hierarchical children cover all 256 beams once", np.array_equal(np.sort(ch.ravel()), np.arange(256)))
    # each wide-beam centre lies inside the block of its children
    inside = all(uy[c].min() <= uyb[i] <= uy[c].max() and uz[c].min() <= uzb[i] <= uz[c].max() for i, c in enumerate(ch))
    ok &= check("wide-beam centres lie inside their child blocks", inside)

    # Link budget: 100 m LOS, boresight-ish
    s = C.sample_static(1, UMA, 0, ue_xy=np.array([[100.0, 0.0]]), los=np.array([True]))
    r = C.beam_rsrp_dbm(s["V"], s["G"], Wa).max()
    ok &= check("100 m LOS best-beam RSRP in a plausible range (-60..-35 dBm)", -60 < r < -35, f"{r:.1f} dBm")

    # Noise-free measurement: exhaustive must be perfect
    d = C.sample_static(3000, UMA, 11)
    ta, tb = C.beam_rsrp_dbm(d["V"], d["G"], Wa), C.beam_rsrp_dbm(d["V"], d["G"], Wb)
    exact = replace(LINK, meas_noise_db=0.0, quant_db=1e-6, ceil_dbm=100.0)
    rng = np.random.default_rng(0)
    ma, mb = C.measure(ta, rng, exact), C.measure(tb, rng, exact)
    ok &= check("noise-free exhaustive sweep = 100 % top-1", B.evaluate(B.exhaustive(ma), ta)["top1"] == 1.0)

    # Model-based angle fit must be near perfect for a single clean LOS path
    v = np.array([[[np.cos(np.radians(-8)) * np.cos(np.radians(20)), np.cos(np.radians(-8)) * np.sin(np.radians(20)), np.sin(np.radians(-8))]]], np.float32)
    G1 = np.array([[1e-9]])
    m1 = C.beam_rsrp_dbm(v, G1, Wb)
    sc = B.ModelBased().scores(m1)
    t1 = C.beam_rsrp_dbm(v, G1, Wa)
    ok &= check("model-based picks the best beam for a single clean path",
                B.evaluate(sc.argmax(1), t1)["within1db"] == 1.0)

    # Exported numpy model loads and gives sensible accuracy
    try:
        w = load("models/spatial_mlp.npz")
        rng = np.random.default_rng(1)
        acc = B.evaluate(mlp_forward(w, features(C.measure(tb, rng))).argmax(1), ta)["within1db"]
        ok &= check("numpy MLP within-1 dB > 80 % on fresh data", acc > 0.8, f"{acc:.3f}")
    except FileNotFoundError:
        print("[SKIP] models/spatial_mlp.npz not found (run pipeline.py first)")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
