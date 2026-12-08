# fr3-beam-ai — AI beam prediction for a 7 GHz (6G FR3) 16×16 array

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fr3-beam-ai.streamlit.app)

**Live demo:** <https://fr3-beam-ai.streamlit.app>. Drop a user in the cell, toggle an imperfect array, and compare how
the full sweep, hierarchical search, model-based fit and AI pick one of 256 beams. No install needed. A sleeping app
takes about 30 s to wake up.

**Full write-up:** [fr3-beam-ai report (PDF, 10 pages)](fr3-beam-ai_report.pdf).

A 256-element base-station array has **256 narrow beams**. Finding the best one by sweeping all of them costs
reference-signal overhead and latency every time a user moves. This project measures only **16 wide beams** and
uses small neural networks to predict the best narrow beam — now (spatial, 3GPP BM-Case1) and up to 640 ms ahead
(temporal, BM-Case2) — and compares them honestly with classical, non-AI procedures.

**License:** MIT

![Accuracy vs overhead](results/figures/fig1_overhead_tradeoff.png)

## What AI brings (UMa test set, 20 000 users)

| # | Benefit | AI | Best non-AI comparison |
|---|---|---|---|
| 1 | **93.8 % less beam-measurement overhead** | 16 measurements: **88.3 %** of selections within 1 dB of the best beam | Full 256-beam sweep: 86.5 % · Hierarchical (32): 84.0 % |
| 2 | Better than a full sweep with 4 extra checks | 16 + 4 = 20 measurements: **91.7 %**, mean loss **0.24 dB** | Full sweep: 0.33 dB mean loss |
| 3 | **Works in multipath (NLOS)** | **87.8 %** | Single-path angle fit with the same 16 measurements: 50.0 % |
| 4 | Predicts ahead of time | GRU, 640 ms ahead: **85.2 %** (fast LOS users **71.7 %**) | Hold current AI beam: 83.4 % (63.0 %) · model-based hold: 50.9 % |
| 5 | **Learns the real (imperfect) array** | 2 000 field samples restore **83.1 %** | Same AI without field data: 63.5 % · model-based with nominal patterns: 30.9 % |
| 6 | Cheap | 204 k parameters, 0.2 M MACs, **0.05 ms** per prediction in plain numpy on a laptop CPU | — |

*"Within 1 dB" = the selected beam's true RSRP is at most 1 dB below the best of all 256 beams.*

Why can 16 AI-guided measurements beat a full sweep? L1-RSRP reports carry measurement error (1 dB rms here) and
1 dB quantisation. Picking the maximum of 256 noisy values often lands on a slightly worse neighbour (the
"winner's curse"); the network instead uses the shape of the whole 16-beam pattern, and its top-K candidates are
then checked directly. The noise sweep below confirms this: with **ideal** measurements the full sweep is best
(99.9 % vs 92.9 % for AI with 16 and 99.0 % with 20 measurements); from 1 dB error upward the AI is ahead
(at 2 dB: 77.4 % vs 69.5 %). Averaging repeated full sweeps would close the gap, but at a multiple of the 256-beam cost.

![Noise](results/figures/fig7_noise.png)

## System

| Item | Value |
|---|---|
| Carrier | 7 GHz (6G FR3 / upper mid-band candidate), λ = 42.8 mm |
| gNB array | 16 × 16 UPA, λ/2 spacing (panel ≈ 34 cm), 6° mechanical downtilt, 3GPP TR 38.901 element (8 dBi, 65°) |
| Set A (targets) | 256 narrow DFT beams: 32 azimuth × 8 elevation, ±60° sector |
| Set B (measured) | 16 wide beams from a centred 8 × 4 sub-array (8 az × 2 el), each covering 4 × 4 narrow beams |
| Channel | Geometric single-bounce clusters + LOS with 38.901 LOS probability, blockage, reflection loss, shadowing; UMa (training) and UMi (unseen) |
| Mobility | 3–60 km/h straight paths, fixed scatterers (spatially consistent), Markov blockage; Set B reported every 80 ms |
| Measurements | L1-RSRP with 1 dB error, 1 dB quantisation, −140…−44 dBm range; ground truth is noise-free |

Why 32 × 8 instead of 16 × 16 beams: in a macro cell, users occupy roughly −27° … +9° around boresight in elevation,
so a uniform 16 × 16 grid would spend most of its elevation beams where nobody is. The 32 × 8 grid keeps 256 beams
but oversamples azimuth by 2×, which also makes neighbouring beams nearly equal — hence the "within 1 dB" metric
next to exact top-1 accuracy.

## Methods compared

| Method | Measurements | Idea |
|---|---|---|
| Exhaustive sweep | 256 | Measure every narrow beam, keep the strongest |
| Hierarchical | 32 | Strongest wide beam, then sweep its 16 narrow children |
| Wide-best | 16 (+K) | Narrow beams nearest to the strongest wide beam's centre |
| Model-based | 16 (+K) | Fit the nominal wide-beam patterns to the 16 RSRPs (single-path angle estimate), rank narrow beams |
| **AI spatial (MLP)** | 16 (+K) | 17 inputs (16 relative RSRPs + level) → 3 × 256 hidden (LayerNorm) → 256 beam scores |
| **AI temporal (GRU)** | 16 per report | 8 past reports (640 ms) → best beam 80/160/320/640 ms ahead, as a correction on top of the spatial model |

+K = "top-K refinement": the K best-scored narrow beams are measured and the strongest is kept (16 + K measurements).
Training uses soft labels (beams within ~1 dB of the best share credit) and re-draws the measurement noise every epoch.

## Results

### Where AI helps most: multipath
![LOS/NLOS](results/figures/fig2_los_nlos.png)

In LOS the classical angle fit works (86.3 %), but most macro-cell users are NLOS (88 % here), where several
clusters overlap and a single-path model fails (50.0 %). The network learns these multi-cluster signatures (87.8 %).

![Example](results/figures/fig6_example_beam_map.png)

### Predicting ahead (BM-Case2)
![Temporal](results/figures/fig3_temporal.png)

The GRU sees the spatial model's beam map at every report and learns how it moves, so it starts from "hold the current
beam" and adds two things:

- **Noise filtering.** Combining 8 reports instead of trusting the latest one adds about 2 points at every horizon
  (89.2 % vs 87.5 % at 80 ms).
- **Anticipating motion.** For fast LOS users, whose beam really drifts, the GRU reaches 71.7 % at 640 ms vs 63.0 %
  for holding the AI beam — and beats even a genie that knows the *current* best beam perfectly (64.5 %).

In a macro cell most users are NLOS and their beams point at fixed scatterers, so the best beam changes in only
12 % of cases within 640 ms (dashed "genie hold" line). That is also why AI-predicted beams stay usable with sparse
reporting: an AI beam from a 640 ms-old report (83.4 %) is still close to a fresh 256-beam sweep (86.5 %), while
the model-based beam drops to 50.9 %. LOS users are rare (about 1 in 9), so the GRU's training set adds 2 000
LOS-rich paths; all reported numbers use the natural mix. A linear-extrapolation tracker on the model-based angle
estimates was also tried and performed worse than simply holding, so it is not shown.

### Imperfect hardware: AI learns the real array
![Hardware](results/figures/fig4_hardware.png)

The real array has 5-bit phase shifters, residual calibration error (6° / 0.6 dB rms at ×1) and dead elements (3 % at ×1).
The beam controller still *commands* the nominal codebook, so the actual wide-beam patterns differ from the ones in
the datasheet. Both the model-based method and the simulation-only network degrade. Fine-tuning the network with
2 000 field samples (Set B + one full sweep each, both noisy) brings it back to 81–85 % at every severity, with no
chamber measurement of the patterns. Pre-training in simulation matters: with 1 000 field samples the pretrained
model reaches 81 % vs 72 % from scratch.

### New deployment
![Generalisation](results/figures/fig5_generalization.png)

A model trained only on UMa loses about 4 points in an unseen UMi cell (82.5 % vs 86.9 % for a UMi-trained model).
Training on a mix of simulated scenarios recovers most of it (86.3 % on UMi, 87.6 % on UMa). Fine-tuning the UMa model
with ~2 000 noisy UMi field samples did **not** help (82.4 %), so scenario diversity is best added in simulation,
while array-specific effects are best learned from field data.

### Set B design (ablation)
Using 16 evenly spread narrow beams instead of 16 wide beams lowers AI accuracy from 88.3 % to 78.5 % (K = 1):
narrow beams leave blind spots between them, while wide beams see every direction.

## Run it

```bash
pip install -r requirements-train.txt
python pipeline.py              # data -> spatial -> temporal -> hardware -> general -> noise -> complexity -> figures -> export
python -m tests.test_sanity     # physics / implementation checks (beam gains, noise-free sweep = 100 %, ...)
python make_report.py           # PDF report (fr3-beam-ai_report.pdf) from the current results
streamlit run streamlit_app.py  # dashboard (numpy only; needs requirements.txt), deployed at https://fr3-beam-ai.streamlit.app
```

The full pipeline takes about 15 minutes on a 2-core laptop CPU and needs no GPU. Each stage can be run alone
(`python pipeline.py temporal`); generated data is cached in `data/` (git-ignored), results go to `results/*.json`
and `results/figures/`, models to `models/*.npz`.

The dashboard needs only `streamlit`, `numpy`, `pandas`, `plotly`: inference is re-implemented in numpy
(`fr3beam/infer.py`), and the pipeline checks it against PyTorch.

## Repository layout

```
fr3beam/
  config.py      system, codebook, scenario, link, mobility and hardware parameters
  array.py       UPA geometry, 38.901 element, Set A / Set B codebooks, hardware impairments
  channel.py     geometric multipath, trajectories, wideband RSRP, L1-RSRP measurement model
  baselines.py   exhaustive, hierarchical, wide-best, model-based angle fit, metrics
  nn.py          PyTorch models, training, field fine-tuning (L2-SP)
  infer.py       numpy inference used by the dashboard
  plots.py       README figures
pipeline.py      all experiments
tests/           sanity checks
streamlit_app.py dashboard: overview, live beam explorer, beam tracking, robustness, method
make_report.py   builds fr3-beam-ai_report.pdf
results/         JSON results + figures      models/  trained weights (.npz) + demo trajectories
```

## Limitations

- Channels are simulated (geometric model inspired by 3GPP TR 38.901, not a full 38.901 implementation or ray tracing).
- gNB-side beams only (UE assumed quasi-omni); one sector; single carrier.
- The hardware study uses one random realisation of element errors per severity.
- Field data is emulated: in a real network it would come from occasional full sweeps during normal operation.
- The AI's edge over a full sweep depends on measurement error; with ideal measurements the full sweep is best.
- Results vary by about +/-1 point between training runs (PyTorch CPU non-determinism).
