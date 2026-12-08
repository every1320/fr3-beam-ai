"""fr3-beam-ai dashboard — AI beam prediction for a 7 GHz (6G FR3) 16x16 array.

Runs with numpy only (no PyTorch): `streamlit run streamlit_app.py`
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fr3beam import array as A
from fr3beam import baselines as B
from fr3beam import channel as C
from fr3beam.config import ARRAY, CODEBOOK, LINK, REAL_HW, TIME, UMA, UMI
from fr3beam.infer import features, gru_forward, load, mlp_forward, temporal_inputs

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#666666"

st.set_page_config(page_title="fr3-beam-ai | AI beam prediction", layout="wide")


# --------------------------------------------------------------------------
# Cached assets
# --------------------------------------------------------------------------
@st.cache_data
def results(name: str) -> dict:
    with open(RES / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def assets():
    out = {"mlp": load(MODELS / "spatial_mlp.npz"), "gru": load(MODELS / "temporal_gru.npz"),
           "mb": B.ModelBased(), "Wa": A.narrow_codebook(), "Wb": A.wide_codebook()}
    f = MODELS / "spatial_mlp_field.npz"
    out["mlp_field"] = load(f) if f.exists() else None
    out["Wa_real"] = A.apply_impairments(out["Wa"], REAL_HW)
    out["Wb_real"] = A.apply_impairments(out["Wb"], REAL_HW)
    return out


@st.cache_data
def demo_traj():
    with np.load(MODELS / "demo_traj.npz") as f:
        return {k: f[k].astype(np.float32) if f[k].dtype == np.float16 else f[k] for k in f.files}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _layout(fig, h=380, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.28),
                      plot_bgcolor="white", **kw)
    fig.update_xaxes(gridcolor="#e6e6e6", zeroline=False)
    fig.update_yaxes(gridcolor="#e6e6e6", zeroline=False)
    return fig


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_overview():
    sm = results("summary")["headline"]
    sp = results("spatial")
    st.title("AI beam prediction for a 7 GHz (6G FR3) 16x16 array")
    st.markdown(
        "A base station with a 256-element array has **256 narrow beams** to choose from. Sweeping all of them "
        "costs time and reference-signal overhead every time a user moves. Here the gNB measures only **16 wide "
        "beams** and a small neural network predicts which of the 256 narrow beams is best "
        "(3GPP Rel-18 *AI/ML for beam management*, BM-Case1 spatial and BM-Case2 temporal).")
    c = st.columns(4)
    k = sm["ai_k_to_match_exhaustive"]
    c[0].metric("Beam measurements", f"{B.n_meas(k) if k else '-'} vs 256",
                f"-{sm['overhead_reduction_vs_exhaustive_pct']}% vs full sweep" if k else None, delta_color="inverse",
                help="Measurements the AI needs to match the accuracy of sweeping all 256 beams")
    c[1].metric("Within 1 dB, 20 meas.", pct(sm["ai_within1db_K4"]),
                f"{100 * (sm['ai_within1db_K4'] - sm['exhaustive_within1db']):+.1f} pts vs full sweep",
                help="16 wide beams + 4 narrow-beam checks of the AI's top-4 candidates")
    c[2].metric("NLOS accuracy, 16 meas.", pct(sm["nlos_ai_K1"]),
                f"{100 * (sm['nlos_ai_K1'] - sm['nlos_model_based_K1']):+.1f} pts vs model-based")
    c[3].metric("Model size", f"{sm['mlp_params'] / 1e3:.0f} k", f"{sm['mlp_latency_ms']:.2f} ms CPU", delta_color="off")

    st.subheader("Accuracy vs. measurement overhead")
    fig = go.Figure()
    cols = {"AI (MLP)": BLUE, "Model-based": ORANGE, "Wide-best": AQUA}
    for name, cur in sp["curves"].items():
        ks = list(cur)
        fig.add_trace(go.Scatter(
            x=[cur[k]["n_meas"] for k in ks], y=[100 * cur[k]["within1db"] for k in ks], mode="lines+markers",
            name=f"{name} + top-K", line=dict(color=cols[name], width=2), marker=dict(size=8),
            customdata=[[int(k), cur[k]["loss_mean_db"]] for k in ks],
            hovertemplate="%{x} meas. (K=%{customdata[0]})<br>within 1 dB: %{y:.1f}%<br>mean loss %{customdata[1]:.2f} dB<extra>" + name + "</extra>"))
    X_EXH = 36   # the 256-beam sweep is drawn after an axis break
    for nm, r, sym, col, x in (("Hierarchical", sp["hierarchical"], "square", YELLOW, 32),
                               ("Exhaustive", sp["exhaustive"], "diamond", GRAY, X_EXH)):
        fig.add_trace(go.Scatter(x=[x], y=[100 * r["within1db"]], mode="markers", name=f"{nm} ({r['n_meas']})",
                                 marker=dict(size=13, symbol=sym, color=col, line=dict(color="white", width=2)),
                                 hovertemplate=f"{nm}: {r['n_meas']} meas.<br>within 1 dB: %{{y:.1f}}%<extra></extra>"))
    fig.add_hline(y=100 * sp["exhaustive"]["within1db"], line=dict(color=GRAY, width=1, dash="dot"))
    fig.add_annotation(x=34, y=0, yref="paper", text="//", showarrow=False, font=dict(size=14, color=GRAY), yshift=-10)
    fig.update_xaxes(range=[14.5, 37.5], tickvals=[16, 20, 24, 28, 32, X_EXH], ticktext=["16", "20", "24", "28", "32", "256"],
                     title="Beam measurements per selection (axis break before 256)")
    fig.update_yaxes(title="Selections within 1 dB of best [%]")
    st.plotly_chart(_layout(fig, 420), width="stretch")

    st.subheader("What AI brings")
    st.markdown(f"""
1. **Far less overhead.** With only the 16 wide-beam measurements the AI already matches a 256-beam sweep
   ({pct(sm['ai_within1db_K1'])} vs {pct(sm['exhaustive_within1db'])} within 1 dB of the best beam); checking its top-4
   candidates (20 measurements) raises this to {pct(sm['ai_within1db_K4'])}. The full sweep is not perfect: with 1 dB
   L1-RSRP error, the maximum of 256 noisy values often lands on a slightly worse neighbour.
2. **Works in multipath.** A classical single-path angle fit is fine in LOS ({pct(sm['los_model_based_K1'])}) but drops to
   {pct(sm['nlos_model_based_K1'])} in NLOS; the network learns the multi-cluster signatures ({pct(sm['nlos_ai_K1'])}).
3. **Looks ahead.** A GRU over the last 8 wide-beam reports predicts the beam {sm['temporal_horizon_ms']} ms ahead
   ({pct(sm['temporal_gru_K1'])} vs {pct(sm['temporal_hold_ai_K1'])} holding the AI beam and {pct(sm['temporal_mb_hold_K1'])}
   holding the model-based beam). Combining reports filters measurement noise, and for fast LOS users it anticipates
   the motion ({pct(sm['temporal_los_fast_gru'])} vs {pct(sm['temporal_los_fast_hold_ai'])}; even knowing the current best
   beam perfectly gives only {pct(sm['temporal_los_fast_genie'])}).
4. **Learns the real array.** With phase-shifter quantisation, calibration error and dead elements, 2,000
   field samples adapt the model ({pct(sm['hw_real_ai_sim_K1'])} -> {pct(sm['hw_real_ai_ft_K1'])}); the model-based
   method needs chamber-measured patterns to do the same.
5. **Cheap to run.** {sm['mlp_params'] / 1e3:.0f} k parameters, about {sm['mlp_latency_ms']:.2f} ms on a laptop CPU in plain numpy.
""")
    st.caption("Limits: models are trained on simulated channels; a new deployment type (UMa -> UMi) costs about 4 points "
               "until that scenario is in the simulated training mix (see Robustness page). Top-K refinement is the "
               "built-in fallback.")


def _scene(scn, dist, az_deg, los, seed, hw):
    sc = UMA if scn == "UMa" else UMI
    ue = np.array([[dist * np.cos(np.radians(az_deg)), dist * np.sin(np.radians(az_deg))]])
    s = C.sample_static(1, sc, seed, ue_xy=ue, los=np.array([los]))
    a = assets()
    Wa, Wb = (a["Wa_real"], a["Wb_real"]) if hw else (a["Wa"], a["Wb"])
    return C.beam_rsrp_dbm(s["V"], s["G"], Wa)[0], C.beam_rsrp_dbm(s["V"], s["G"], Wb)[0]


def page_explorer():
    st.title("Live beam explorer")
    st.markdown("Drop a UE in the cell, generate its multipath channel and compare how each method picks one of "
                "the 256 beams. Everything here is computed live.")
    a = assets()
    c = st.columns(6)
    scn = c[0].selectbox("Scenario", ["UMa", "UMi"])
    sc = UMA if scn == "UMa" else UMI
    dist = c[1].slider("Distance [m]", int(sc.d_min_m), int(sc.d_max_m), int(min(150, sc.d_max_m)))
    az = c[2].slider("Azimuth [deg]", -60, 60, 20)
    los = c[3].radio("Link", ["LOS", "NLOS"], horizontal=True) == "LOS"
    seed = c[4].number_input("Scene seed", 0, 9999, 42)
    hw = c[5].toggle("Real array", value=False,
                     help="5-bit phase shifters, 10 deg phase / 1 dB gain error, 6% dead elements")
    K = st.select_slider("Top-K refinement (extra narrow-beam measurements)", options=[1, 2, 3, 4, 6, 8], value=4)
    ta, tb = _scene(scn, dist, az, los, int(seed), hw)
    rng = np.random.default_rng(int(seed) + 1)
    ma, mb = C.measure(ta[None], rng), C.measure(tb[None], rng)
    ai = mlp_forward(a["mlp"], features(mb))
    methods = {"Exhaustive sweep": (B.exhaustive(ma)[0], 256),
               "Hierarchical (wide -> 16 children)": (B.hierarchical(mb, ma)[0], 32),
               "Model-based angle fit": (B.select_topk(a["mb"].scores(mb), ma, K)[0], B.n_meas(K)),
               "AI (simulation-trained)": (B.select_topk(ai, ma, K)[0], B.n_meas(K))}
    if hw and a["mlp_field"] is not None:
        aif = mlp_forward(a["mlp_field"], features(mb))
        methods["AI (field-adapted)"] = (B.select_topk(aif, ma, K)[0], B.n_meas(K))
    best = int(ta.argmax())
    na, ne = CODEBOOK.n_az, CODEBOOK.n_el
    rel = (ta - ta.max()).reshape(ne, na)
    fig = go.Figure(go.Heatmap(z=rel, zmin=-25, zmax=0, colorscale="Blues", colorbar=dict(title="dB rel. best"),
                               hovertemplate="az beam %{x}, el beam %{y}<br>%{z:.1f} dB<extra></extra>"))
    top = np.argsort(-ai[0])[:K]
    fig.add_trace(go.Scatter(x=top % na, y=top // na, mode="markers", name=f"AI top-{K}",
                             marker=dict(size=16, symbol="circle-open", color="#191919", line=dict(width=2))))
    m_pick = methods["Model-based angle fit"][0]
    fig.add_trace(go.Scatter(x=[m_pick % na], y=[m_pick // na], mode="markers", name="Model-based pick",
                             marker=dict(size=14, symbol="x", color=ORANGE, line=dict(color="white", width=1))))
    fig.add_trace(go.Scatter(x=[best % na], y=[best // na], mode="markers", name="True best",
                             marker=dict(size=18, symbol="star", color=YELLOW, line=dict(color="#191919", width=1))))
    wb = int(mb[0].argmax())
    wy, wz = wb % CODEBOOK.wide_n_az, wb // CODEBOOK.wide_n_az
    fig.add_shape(type="rect", x0=wy * 4 - 0.5, x1=wy * 4 + 3.5, y0=wz * 4 - 0.5, y1=wz * 4 + 3.5,
                  line=dict(color=GRAY, dash="dash"))
    fig.update_xaxes(title="Azimuth beam index (32)")
    fig.update_yaxes(title="Elevation beam index (8)")
    st.plotly_chart(_layout(fig, 360, title="True RSRP of all 256 beams (dashed box: strongest wide beam)"),
                    width="stretch")
    rows = []
    for name, (i, n) in methods.items():
        rows.append({"Method": name, "Measurements": n, "Selected beam (az, el)": f"({i % na}, {i // na})",
                     "Loss vs best [dB]": round(float(ta[best] - ta[i]), 2),
                     "Within 1 dB": "yes" if ta[best] - ta[i] <= 1 else "no"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Best beam RSRP {ta[best]:.1f} dBm. L1-RSRP reports carry {LINK.meas_noise_db} dB error and "
               f"{LINK.quant_db} dB quantisation, so even the exhaustive sweep can pick a near-best neighbour.")


def page_tracking():
    st.title("Beam prediction ahead of time (BM-Case2)")
    tm = results("temporal")
    hz = tm["horizons_ms"]
    st.markdown(f"The UE reports the 16 wide beams every {tm['report_period_ms']} ms. A GRU reads the last "
                f"{tm['history_ms']} ms of reports and predicts the best narrow beam {', '.join(map(str, hz))} ms ahead, "
                "so the gNB can switch before the link degrades and sweep less often. It is built as a correction on top "
                "of the spatial model, so it starts from \"hold the current prediction\" and learns how the beam map moves. "
                "LOS users are rare in a macro cell (about 1 in 9) but are the ones whose beam moves, so training adds "
                "LOS-rich paths; all results below use the natural mix.")
    fig = go.Figure()
    cols = {"AI temporal (GRU)": BLUE, "AI spatial, hold (MLP)": AQUA, "Model-based, hold": ORANGE}
    for name, c in cols.items():
        fig.add_trace(go.Scatter(x=hz, y=[100 * tm["by_horizon"][str(h)][name]["K1"]["within1db"] for h in hz],
                                 mode="lines+markers", name=name, line=dict(color=c, width=2), marker=dict(size=8),
                                 hovertemplate="%{x} ms ahead: %{y:.1f}%<extra>" + name + "</extra>"))
    g = "Genie hold (true current best)"
    fig.add_trace(go.Scatter(x=hz, y=[100 * tm["by_horizon"][str(h)][g]["K1"]["within1db"] for h in hz], mode="lines",
                             name=g, line=dict(color=GRAY, width=2, dash="dash")))
    fig.update_xaxes(title="Prediction horizon [ms]")
    fig.update_yaxes(title="Within 1 dB of future best beam [%]")
    st.plotly_chart(_layout(fig, 380), width="stretch")
    grp = pd.DataFrame(tm["by_group"]).T
    show = grp[["n", *cols]].copy()
    for c in cols:
        show[c] = show[c].map(lambda v: f"{100 * v:.1f}%")
    show["n"] = show["n"].astype(int)
    st.markdown(f"**By link type and speed, {hz[-1]} ms ahead**")
    st.dataframe(show, width="stretch")

    st.subheader("Demo trajectory")
    d = demo_traj()
    a = assets()
    j = st.selectbox("Trajectory", range(len(d["speed"])),
                     format_func=lambda i: f"#{i}  {'[showcase] ' if d['showcase'][i] else '[random] '}"
                                           f"{d['speed'][i]:.0f} km/h, start {np.linalg.norm(d['ue_xy'][i, 0]):.0f} m, "
                                           f"LOS {100 * d['los'][i].mean():.0f}% of the time")
    st.caption("Showcase = fast LOS test paths with frequent beam changes, picked where the GRU helps most; "
               "random = unselected test paths. The aggregate numbers above use all test paths.")
    h_idx = st.radio("Horizon", list(range(len(hz))), format_func=lambda i: f"{hz[i]} ms", horizontal=True, index=len(hz) - 1)
    h = TIME.horizons[h_idx]
    ta, tb = d["ta"][j], d["tb"][j]
    mbs = C.measure(tb, np.random.default_rng(j))
    T = ta.shape[0]
    starts = np.arange(0, T - TIME.n_hist - h + 1)
    x = temporal_inputs(a["mlp"], np.stack([mbs[s:s + TIME.n_hist] for s in starts]))
    gru = gru_forward(a["gru"], x)[:, h_idx].argmax(1)
    hold = x[:, -1, 17:].argmax(1)
    tgt_t = starts + TIME.n_hist - 1 + h
    true_b = ta[tgt_t].argmax(1)
    t_ms = tgt_t * TIME.dt_s * 1000
    loss_g = ta[tgt_t].max(1) - ta[tgt_t, gru]
    loss_h = ta[tgt_t].max(1) - ta[tgt_t, hold]
    na = CODEBOOK.n_az
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_ms, y=true_b % na, name="True best (az index)", mode="lines+markers",
                             line=dict(color=GRAY, width=4)))
    fig.add_trace(go.Scatter(x=t_ms, y=gru % na, name="GRU prediction", mode="lines+markers", line=dict(color=BLUE, width=2),
                             customdata=loss_g, hovertemplate="t=%{x:.0f} ms, az %{y}, loss %{customdata:.1f} dB<extra>GRU</extra>"))
    fig.add_trace(go.Scatter(x=t_ms, y=hold % na, name="Hold last (MLP)", mode="lines+markers",
                             line=dict(color=AQUA, width=2, dash="dot"), customdata=loss_h,
                             hovertemplate="t=%{x:.0f} ms, az %{y}, loss %{customdata:.1f} dB<extra>Hold</extra>"))
    fig.update_xaxes(title="Time of the predicted beam [ms]")
    fig.update_yaxes(title="Azimuth beam index")
    st.plotly_chart(_layout(fig, 340), width="stretch")
    c = st.columns(3)
    c[0].metric("GRU within 1 dB", pct(float((loss_g <= 1).mean())))
    c[1].metric("Hold-last within 1 dB", pct(float((loss_h <= 1).mean())))
    c[2].metric("Mean loss GRU / hold", f"{loss_g.mean():.2f} / {loss_h.mean():.2f} dB")


def page_robust():
    st.title("Robustness, adaptation and generalisation")
    hw, ge, sp = results("hardware"), results("general"), results("spatial")
    rows = hw["severity"]
    ft = f"AI + {hw['n_field']} field samples"
    cols = {"Model-based (nominal patterns)": ORANGE, "AI, simulation only": AQUA, ft: BLUE}
    labels = [f"x{r['severity']:g} ({r['phase_err_deg']:.0f} deg, {100 * r['fail_rate']:.0f}% dead)" for r in rows]
    fig = go.Figure()
    for name, c in cols.items():
        fig.add_trace(go.Scatter(x=labels, y=[100 * r[name]["K1"] for r in rows], name=name, mode="lines+markers",
                                 line=dict(color=c, width=2), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=labels, y=[100 * r["Exhaustive (256)"] for r in rows], name="Exhaustive (256)",
                             mode="lines", line=dict(color=GRAY, width=2, dash="dash")))
    fig.update_yaxes(title="Within 1 dB of best [%]")
    fig.update_xaxes(title="Impairment severity (5-bit phase shifters + random errors)")
    st.subheader("Imperfect hardware")
    st.plotly_chart(_layout(fig, 380), width="stretch")
    eff = hw["data_efficiency"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eff["n"], y=[100 * v for v in eff["finetune"]], name="Sim-pretrained + fine-tune",
                             mode="lines+markers", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=eff["n"], y=[100 * v for v in eff["scratch"]], name="From scratch",
                             mode="lines+markers", line=dict(color=VIOLET, width=2)))
    for nm, v, c in (("Simulation only", eff["sim_only"], AQUA), ("Model-based", eff["model_based"], ORANGE)):
        fig.add_hline(y=100 * v, line=dict(color=c, dash="dot"), annotation_text=nm, annotation_position="bottom right")
    fig.update_xaxes(type="log", title="Field samples from the real array", tickvals=eff["n"])
    fig.update_yaxes(title="Within 1 dB of best [%]")
    st.subheader(f"How much field data is needed (severity x{eff['severity']:g})")
    st.plotly_chart(_layout(fig, 360), width="stretch")

    st.subheader("New deployment (UMa -> UMi)")
    series = ["Model-based (no training)", "AI trained on UMa", "AI trained on UMi", "AI trained on UMa+UMi"]
    colors = [ORANGE, AQUA, YELLOW, BLUE]
    fig = go.Figure()
    for s, c in zip(series, colors):
        fig.add_trace(go.Bar(x=list(ge), y=[100 * ge[g][s]["K1"] for g in ge], name=s, marker_color=c,
                             text=[f"{100 * ge[g][s]['K1']:.0f}" for g in ge], textposition="outside",
                             hovertemplate="%{x}: %{y:.1f}%<extra>" + s + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    fig.update_yaxes(title="Within 1 dB of best [%] (K=1)", range=[0, 100])
    st.plotly_chart(_layout(fig, 380), width="stretch")

    st.subheader("Measurement error: why AI can beat a full sweep")
    nz = results("noise")
    fig = go.Figure()
    for name, c, dash in (("Exhaustive (256)", GRAY, "dash"), ("Hierarchical (32)", YELLOW, None), ("Model-based (16)", ORANGE, None),
                          ("AI (16)", BLUE, None), ("AI + top-4 (20)", VIOLET, None)):
        fig.add_trace(go.Scatter(x=["ideal" if r["sigma_db"] == 0 else f"{r['sigma_db']:g} dB" for r in nz["rows"]],
                                 y=[100 * r[name] for r in nz["rows"]], name=name, mode="lines+markers",
                                 line=dict(color=c, width=2, dash=dash), marker=dict(size=8)))
    fig.update_xaxes(title="L1-RSRP measurement error (std)")
    fig.update_yaxes(title="Within 1 dB of best [%]", range=[0, 102])
    st.plotly_chart(_layout(fig, 360), width="stretch")
    st.caption("With ideal measurements the full sweep is best (it sees every beam exactly). With realistic report error "
               "the maximum of 256 noisy values is often a slightly worse neighbour, while the AI uses the shape of the "
               "whole 16-beam pattern. The AI was trained at 1 dB error only.")

    st.subheader("Set B design: wide beams vs. a subset of narrow beams")
    st.dataframe(pd.DataFrame(sp["ablation_setb"]).T.map(lambda v: f"{100 * v:.1f}%"), width="stretch")


def page_method():
    st.title("Method and assumptions")
    sm = results("summary")
    cx = results("complexity")
    st.markdown(f"""
**System.** {ARRAY.fc_hz / 1e9:.0f} GHz carrier (6G FR3 candidate band), {ARRAY.ny}x{ARRAY.nz} UPA, lambda/2 spacing
({ARRAY.wavelength_m * 1e3 / 2:.1f} mm, panel {ARRAY.ny * ARRAY.wavelength_m / 2 * 100:.0f} cm), {ARRAY.downtilt_deg:.0f} deg downtilt,
3GPP TR 38.901 element pattern (8 dBi, 65 deg).

**Beams.** Set A = 256 narrow DFT beams on a 32 (az) x 8 (el) grid over +/-60 deg azimuth and the elevation range
actually used by a macro cell (a 16x16 grid would put most elevation beams where no user is).
Set B = 16 wide beams from a centred 8x4 sub-array (8 az x 2 el), each covering 4x4 narrow beams.

**Channel.** Geometric single-bounce model: LOS path with 38.901 LOS probability and blockage (20-35 dB),
3-8 scatterer clusters with 5 rays each, reflection loss, shadowing. Paths add in power (wideband RSRP).
Moving UEs keep the same scatterers (spatially consistent), with a Markov blockage process.

**Measurements.** L1-RSRP with {LINK.meas_noise_db} dB error, {LINK.quant_db} dB quantisation, -140...-44 dBm report range.
Ground truth = noise-free RSRP.

**Methods compared.** Exhaustive sweep (256), hierarchical wide->narrow (32), wide-best (16), model-based
single-path angle fit using nominal patterns (16 + K), AI MLP (16 + K), AI GRU over 8 past Set B reports.

**Models.** MLP 17-256-256-256-256 with LayerNorm ({cx['mlp_params']:,} parameters, {cx['mlp_macs']:,} MACs);
GRU hidden {cx['gru_hidden']} ({cx['gru_params']:,} parameters). Soft labels: beams within ~1 dB of the best share credit.
Measurement noise is re-drawn every epoch.

**Limitations.** Simulated channels only; no UE-side beams; one sector; the hardware study uses one random
realisation of element errors. Real deployment would collect field data through occasional full sweeps
(which is exactly what the fine-tuning experiment emulates).
""")
    st.json(sm["config"])


PAGES = {"Overview": page_overview, "Live beam explorer": page_explorer, "Beam tracking": page_tracking,
         "Robustness": page_robust, "Method": page_method}
with st.sidebar:
    st.markdown("### fr3-beam-ai")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption("7 GHz | 16x16 UPA | 256-beam Set A | 16-beam Set B")
PAGES[choice]()
