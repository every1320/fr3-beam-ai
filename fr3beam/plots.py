"""Static figures for the README (matplotlib)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.ticker import NullFormatter

# Validated categorical palette (fixed slot order) + text inks
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

COLORS = {"AI (MLP)": BLUE, "Model-based": ORANGE, "Wide-best": AQUA}


def _style(plt):
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 130, "savefig.bbox": "tight", "lines.linewidth": 2,
    })


def _bars(ax, groups, series, values, colors, ylabel, ylim=(0, 100), fmt="{:.0f}"):
    x = np.arange(len(groups))
    n = len(series)
    w = 0.8 / n
    for i, (s, c) in enumerate(zip(series, colors)):
        v = np.array([values[g][s] for g in groups]) * 100
        b = ax.bar(x + (i - (n - 1) / 2) * w, v, w * 0.92, color=c, label=s, edgecolor="white", linewidth=1)
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, val + 1, fmt.format(val), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def save_all(sp: dict, tm: dict, hw: dict, ge: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    _style(plt)

    # 1. Accuracy vs. measurement overhead -------------------------------------------------
    # Linear x-axis for 16..32 measurements; the 256-beam sweep sits after an axis break.
    X_EXH = 36.0
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, cur in sp["curves"].items():
        n = [cur[k]["n_meas"] for k in cur]
        axs[0].plot(n, [cur[k]["within1db"] * 100 for k in cur], "-o", ms=4, color=COLORS[name], label=name + " + top-K")
        axs[1].plot(n, [cur[k]["loss_mean_db"] for k in cur], "-o", ms=4, color=COLORS[name], label=name + " + top-K")
    for ax, key, f in ((axs[0], "within1db", 100), (axs[1], "loss_mean_db", 1)):
        r = sp["hierarchical"]
        ax.plot(r["n_meas"], r[key] * f, "s", ms=8, color=YELLOW, markeredgecolor="white", label=f"Hierarchical ({r['n_meas']})")
        r = sp["exhaustive"]
        ax.plot(X_EXH, r[key] * f, "D", ms=8, color=INK2, markeredgecolor="white", label=f"Exhaustive ({r['n_meas']})")
        ax.axhline(r[key] * f, color=INK2, lw=1, ls=":", zorder=0)
        ax.set_xlim(14.5, 37.5)
        ax.set_xticks([16, 20, 24, 28, 32, X_EXH], ["16", "20", "24", "28", "32", "256"])
        # axis-break marks between 32 and 256
        for dx in (-0.35, 0.35):
            ax.plot([34 + dx - 0.25, 34 + dx + 0.25], [-0.02, 0.02], transform=ax.get_xaxis_transform(),
                    color=INK2, lw=1.2, clip_on=False)
        ax.axvspan(33.3, 34.7, color="white", zorder=1)
        ax.set_xlabel("Beam measurements per selection (axis break before 256)")
    axs[0].set_ylabel("Selections within 1 dB of best beam [%]")
    axs[1].set_ylabel("Mean RSRP loss vs. best beam [dB]")
    axs[0].legend(loc="lower right", fontsize=8)
    axs[0].set_title("Accuracy vs. overhead (UMa, 7 GHz, 16x16)", loc="left", fontsize=11)
    axs[1].set_title("Beam-selection loss", loc="left", fontsize=11)
    fig.savefig(out / "fig1_overhead_tradeoff.png")
    plt.close(fig)

    # 2. LOS / NLOS --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    series = ["Model-based (K=1)", "AI (K=1)", "Hierarchical (32)", "Exhaustive (256)"]
    vals = {g: {s: sp["by_los"][g][s]["within1db"] for s in series} for g in ("LOS", "NLOS")}
    _bars(ax, ["LOS", "NLOS"], series, vals, [ORANGE, BLUE, YELLOW, INK2], "Within 1 dB of best beam [%]")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Where AI helps: multipath (NLOS) breaks single-path angle estimation", loc="left", fontsize=11)
    fig.savefig(out / "fig2_los_nlos.png")
    plt.close(fig)

    # 3. Temporal ---------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    hz = tm["horizons_ms"]
    tcol = {"AI temporal (GRU)": BLUE, "AI spatial, hold (MLP)": AQUA, "Model-based, hold": ORANGE}
    for name, c in tcol.items():
        axs[0].plot(hz, [tm["by_horizon"][str(h)][name]["K1"]["within1db"] * 100 for h in hz], "-o", ms=4, color=c, label=name)
    g = "Genie hold (true current best)"
    axs[0].plot(hz, [tm["by_horizon"][str(h)][g]["K1"]["within1db"] * 100 for h in hz], "--", color=INK2, lw=1.5, label=g)
    axs[0].set_xlabel("Prediction horizon [ms]")
    axs[0].set_ylabel("Within 1 dB of future best beam [%]")
    axs[0].set_title(f"Predicting ahead from {tm['history_ms']} ms of Set B reports", loc="left", fontsize=11)
    axs[0].set_ylim(40, 102)
    axs[0].legend(fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.42))
    groups = ["LOS", "NLOS", "40-60 km/h", "LOS, 40-60 km/h"]
    _bars(axs[1], groups, list(tcol), tm["by_group"], list(tcol.values()), "Within 1 dB [%]")
    axs[1].set_title(f"By link and speed (horizon {hz[-1]} ms)", loc="left", fontsize=11)
    axs[1].tick_params(axis="x", labelsize=8)
    axs[1].set_ylim(0, 110)
    axs[1].legend(fontsize=7, ncol=3, loc="upper center")
    fig.savefig(out / "fig3_temporal.png")
    plt.close(fig)

    # 4. Hardware impairments ---------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = hw["severity"]
    xs = [r["severity"] for r in rows]
    ft = f"AI + {hw['n_field']} field samples"
    hcol = {"Model-based (nominal patterns)": ORANGE, "AI, simulation only": AQUA, ft: BLUE}
    for name, c in hcol.items():
        axs[0].plot(xs, [r[name]["K1"] * 100 for r in rows], "-o", ms=4, color=c, label=name)
    axs[0].plot(xs, [r["Exhaustive (256)"] * 100 for r in rows], "--", color=INK2, lw=1.5, label="Exhaustive (256)")
    axs[0].set_xticks(xs, [f"x{s:g}\n{r['phase_err_deg']:.0f} deg\n{r['fail_rate'] * 100:.0f}% dead" for s, r in zip(xs, rows)], fontsize=8)
    axs[0].set_xlabel("Array impairment severity (5-bit phase shifters + random errors)")
    axs[0].set_ylabel("Within 1 dB of best beam [%]")
    axs[0].set_title("Real (imperfect) array: AI adapts from field data", loc="left", fontsize=11)
    axs[0].set_ylim(0, 100)
    axs[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2)
    eff = hw["data_efficiency"]
    axs[1].plot(eff["n"], np.array(eff["finetune"]) * 100, "-o", ms=4, color=BLUE, label="Sim-pretrained + fine-tune")
    axs[1].plot(eff["n"], np.array(eff["scratch"]) * 100, "-o", ms=4, color=VIOLET, label="Trained from scratch")
    axs[1].axhline(eff["sim_only"] * 100, color=AQUA, lw=1.5, ls=":", label="Simulation only (0 field samples)")
    axs[1].axhline(eff["model_based"] * 100, color=ORANGE, lw=1.5, ls=":", label="Model-based")
    axs[1].set_xscale("log")
    axs[1].xaxis.set_minor_formatter(NullFormatter())
    axs[1].set_xticks(eff["n"], [f"{n:,}" for n in eff["n"]])
    axs[1].set_xlabel("Field samples from the real array")
    axs[1].set_ylabel("Within 1 dB of best beam [%]")
    axs[1].set_title(f"Data efficiency (severity x{eff['severity']:g})", loc="left", fontsize=11)
    axs[1].set_ylim(0, 100)
    axs[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig(out / "fig4_hardware.png")
    plt.close(fig)

    # 5. Generalisation ---------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4))
    series = ["Model-based (no training)", "AI trained on UMa", "AI trained on UMi", "AI trained on UMa+UMi"]
    vals = {g: {s: ge[g][s]["K1"] for s in series} for g in ge}
    _bars(ax, list(ge), series, vals, [ORANGE, AQUA, YELLOW, BLUE], "Within 1 dB of best beam [%]")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Generalisation to an unseen deployment (UMa -> UMi), K = 1", loc="left", fontsize=11)
    fig.savefig(out / "fig5_generalization.png")
    plt.close(fig)


def example_beam_map(te: dict, mlp: dict, out: Path, seed: int = 3) -> None:
    """One NLOS test case: true 256-beam RSRP map with the AI and model-based picks."""
    import matplotlib.pyplot as plt
    from . import baselines as B
    from .channel import measure
    from .config import CODEBOOK
    from .infer import features, mlp_forward
    _style(plt)
    rng = np.random.default_rng(seed)
    ma, mb = measure(te["ta"], rng), measure(te["tb"], rng)
    ai = mlp_forward(mlp, features(mb))
    mbs = B.ModelBased().scores(mb[:2000])
    ta = te["ta"]
    best = ta[:2000].argmax(1)
    good = np.where((~te["los"][:2000].astype(bool)) & (ai[:2000].argmax(1) == best) & (mbs.argmax(1) != best)
                    & (ta[:2000].max(1) - ta[np.arange(2000), mbs.argmax(1)] > 3))[0]
    i = int(good[0]) if len(good) else 0
    na, ne = CODEBOOK.n_az, CODEBOOK.n_el
    img = (ta[i] - ta[i].max()).reshape(ne, na)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(img, origin="lower", cmap="Blues", vmin=-25, vmax=0, aspect="auto")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("RSRP rel. to best [dB]")
    bi = best[i]
    top4 = np.argsort(-ai[i])[:4]
    ax.plot(top4 % na, top4 // na, "o", ms=11, mfc="none", mec=INK, mew=1.5, label="AI top-4 candidates")
    ax.plot(bi % na, bi // na, "*", ms=14, color=YELLOW, mec=INK, label="True best beam")
    m = mbs[i].argmax()
    ax.plot(m % na, m // na, "X", ms=11, color=ORANGE, mec="white", label=f"Model-based pick (-{ta[i].max() - ta[i, m]:.1f} dB)")
    wb = mb[i].argmax()
    wy, wz = wb % CODEBOOK.wide_n_az, wb // CODEBOOK.wide_n_az
    ax.add_patch(plt.Rectangle((wy * 4 - 0.5, wz * 4 - 0.5), 4, 4, fill=False, ec=INK2, ls="--", lw=1.2))
    ax.set_xlabel("Azimuth beam index (32)")
    ax.set_ylabel("Elevation beam (8)")
    ax.grid(False)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_title("NLOS example: AI ranks the true best beam, single-path angle fit misses (dashed = strongest wide beam)", loc="left", fontsize=10)
    fig.savefig(out / "fig6_example_beam_map.png")
    plt.close(fig)


def noise_figure(nz: dict, out: Path) -> None:
    """Accuracy vs. L1-RSRP measurement error."""
    import matplotlib.pyplot as plt
    _style(plt)
    rows = nz["rows"]
    x = [r["sigma_db"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name, c, ls in (("Exhaustive (256)", INK2, "--"), ("Hierarchical (32)", YELLOW, "-"), ("Model-based (16)", ORANGE, "-"),
                        ("AI (16)", BLUE, "-"), ("AI + top-4 (20)", VIOLET, "-")):
        ax.plot(x, [r[name] * 100 for r in rows], ls, marker="o", ms=4, color=c, label=name)
    ax.set_xticks(x, ["ideal" if v == 0 else f"{v:g}" for v in x])
    ax.set_xlabel("L1-RSRP measurement error, std [dB] (1 dB quantisation except 'ideal')")
    ax.set_ylabel("Within 1 dB of best beam [%]")
    ax.set_ylim(0, 102)
    ax.axvline(1.0, color=GRID, lw=6, zorder=0)
    ax.text(1.03, 4, "training / default", fontsize=8, color=INK2)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Why fewer AI-guided measurements can beat a full sweep", loc="left", fontsize=11)
    fig.savefig(out / "fig7_noise.png")
    plt.close(fig)
