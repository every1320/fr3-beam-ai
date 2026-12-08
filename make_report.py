"""Build the project report (PDF) from results/*.json and results/figures/*.png.

Usage: python make_report.py   ->  fr3-beam-ai_report.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (CondPageBreak, Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
OUT = ROOT / "fr3-beam-ai_report.pdf"

R = {n: json.load(open(RES / f"{n}.json", encoding="utf-8"))
     for n in ("summary", "spatial", "temporal", "hardware", "general", "noise", "complexity")}
H = R["summary"]["headline"]
SP, TM, HW, GE, NZ, CX = R["spatial"], R["temporal"], R["hardware"], R["general"], R["noise"], R["complexity"]


def p(x: float) -> str:
    return f"{100 * x:.1f}%"


# =========================================================================== fonts
def _register_fonts():
    """Fira Sans (Linux) or Segoe UI (Windows) if present, otherwise Helvetica."""
    cands = [
        ("/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-Regular.ttf",
         "/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-Medium.ttf",
         "/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-SemiBold.ttf"),
        ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
    ]
    for reg, med, bold in cands:
        if all(Path(f).exists() for f in (reg, med, bold)):
            pdfmetrics.registerFont(TTFont("Body", reg))
            pdfmetrics.registerFont(TTFont("Body-Medium", med))
            pdfmetrics.registerFont(TTFont("Body-Bold", bold))
            pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
            return "Body", "Body-Medium", "Body-Bold"
    return "Helvetica", "Helvetica-Bold", "Helvetica-Bold"


F, FM, FB = _register_fonts()
MONO = "Courier"
for mono in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "C:/Windows/Fonts/consola.ttf"):
    if Path(mono).exists():
        pdfmetrics.registerFont(TTFont("Mono", mono))
        MONO = "Mono"
        break

# =========================================================================== design tokens
ACCENT = colors.HexColor("#1f5fae")
ACCENT_L = colors.HexColor("#eaf2fc")
INK, INK2, INK3 = colors.HexColor("#1a1d21"), colors.HexColor("#5b6470"), colors.HexColor("#8a929c")
RULE, ZEBRA, CODEBG = colors.HexColor("#dde2e8"), colors.HexColor("#f6f8fa"), colors.HexColor("#f3f5f7")
GOOD, WARN = colors.HexColor("#0f7b4f"), colors.HexColor("#9a5b00")

PAGE_W, PAGE_H = A4
LM = RM = 20 * mm
TM_, BM = 22 * mm, 20 * mm
W = PAGE_W - LM - RM

BODY = ParagraphStyle("body", fontName=F, fontSize=9.8, leading=14.2, textColor=INK, spaceAfter=6)
LEAD = ParagraphStyle("lead", parent=BODY, fontSize=11, leading=16, textColor=INK2, spaceAfter=10)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.3, leading=11.5, textColor=INK2, spaceAfter=0)
CAP = ParagraphStyle("cap", parent=SMALL, spaceBefore=3, spaceAfter=8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.7, leading=11.6, spaceAfter=0)
CELLH = ParagraphStyle("cellh", parent=CELL, fontName=FB, textColor=INK)
CELLK = ParagraphStyle("cellk", parent=CELL, fontName=FM)
H1 = ParagraphStyle("h1", fontName=FB, fontSize=16, leading=20, textColor=INK, spaceBefore=4, spaceAfter=2)
H2 = ParagraphStyle("h2", fontName=FB, fontSize=11.5, leading=15, textColor=INK, spaceBefore=10, spaceAfter=5)
KICK = ParagraphStyle("kick", fontName=FM, fontSize=8.5, leading=11, textColor=ACCENT, spaceAfter=1)
CODE = ParagraphStyle("code", fontName=MONO, fontSize=8.6, leading=12.5, textColor=INK, spaceAfter=0)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=11, bulletIndent=0, spaceAfter=4)
NUM = ParagraphStyle("num", parent=BODY, leftIndent=15, bulletIndent=0, spaceAfter=4)


# =========================================================================== building blocks
class Section(Flowable):
    """Numbered section heading with an accent rule."""

    def __init__(self, num: str, title: str):
        super().__init__()
        self.num, self.title = num, title
        self.height = 34

    def wrap(self, aw, ah):
        self.width = aw
        return aw, self.height

    def draw(self):
        c = self.canv
        c.setFillColor(ACCENT)
        c.setFont(FB, 10)
        c.drawString(0, 20, f"{self.num:>02}")
        c.setFillColor(INK)
        c.setFont(FB, 16)
        c.drawString(22, 18, self.title)
        c.setStrokeColor(RULE)
        c.setLineWidth(0.8)
        c.line(0, 6, self.width, 6)
        c.setStrokeColor(ACCENT)
        c.setLineWidth(2.2)
        c.line(0, 6, 40, 6)


def section(num, title):
    return [CondPageBreak(60 * mm), Section(num, title), Spacer(1, 4)]


def bullets(items, numbered=False):
    out = []
    for i, t in enumerate(items, 1):
        if numbered:
            out.append(Paragraph(f"<font name='{FB}' color='#1f5fae'>{i}</font>&nbsp;&nbsp;{t}", NUM,
                                 bulletText=None))
        else:
            out.append(Paragraph(t, BUL, bulletText="\u2022"))
    return out


def callout(title, text, tone=ACCENT, bg=ACCENT_L):
    t = Table([[Paragraph(f"<font name='{FB}' color='#{tone.hexval()[2:]}'>{title}</font>"
                          f"&nbsp;&nbsp;{text}", ParagraphStyle('co', parent=BODY, spaceAfter=0))]],
              colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 2.5, tone),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return [Spacer(1, 2), t, Spacer(1, 8)]


def table(rows, widths, num_cols=(), first_col_key=False):
    data = []
    for i, r in enumerate(rows):
        row = []
        for j, c in enumerate(r):
            st = CELLH if i == 0 else (CELLK if first_col_key and j == 0 else CELL)
            if j in num_cols:
                st = ParagraphStyle(f"r{j}{i}", parent=st, alignment=2)
            row.append(Paragraph(str(c), st))
        data.append(row)
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5), ("LEFTPADDING", (0, 0), (-1, -1), 6),
          ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("LINEBELOW", (0, 0), (-1, 0), 1.0, INK),
          ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE)]
    for i in range(1, len(rows)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    t.setStyle(TableStyle(st))
    return [t, Spacer(1, 6)]


def figure(name, num, caption, width=1.0, heading=None, note=None):
    path = FIG / name
    w, h = PILImage.open(path).size
    iw = W * width
    img = Image(str(path), width=iw, height=iw * h / w)
    img.hAlign = "CENTER"
    parts = [Paragraph(heading, H2)] if heading else []
    parts += [img, Paragraph(f"<font name='{FB}' color='#1a1d21'>Figure {num}.</font> {caption}", CAP)]
    if note:
        parts += callout(*note)
    return [KeepTogether(parts)]


def code(lines):
    t = Table([[Paragraph("<br/>".join(lines), CODE)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODEBG), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return [t, Spacer(1, 8)]


def kpi_tiles(items):
    """Row of big-number tiles: (value, label, sublabel)."""
    cells = []
    for v, lab, sub in items:
        cells.append([Paragraph(f"<font name='{FB}' size='20' color='#1f5fae'>{v}</font>",
                                ParagraphStyle("kv", parent=BODY, leading=24, spaceAfter=2)),
                      Paragraph(f"<font name='{FM}'>{lab}</font>", ParagraphStyle("kl", parent=CELL, leading=11.5)),
                      Paragraph(sub, ParagraphStyle("ks", parent=SMALL, fontSize=7.8, leading=10))])
    t = Table([cells], colWidths=[W / len(items)] * len(items))
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, -1), ZEBRA),
                           ("LINEBEFORE", (1, 0), (-1, -1), 4, colors.white),
                           ("LINEABOVE", (0, 0), (-1, 0), 2, ACCENT),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    return t


def concept_diagram():
    """16 wide-beam RSRPs -> MLP -> 256 scores -> top-K check -> serving beam."""
    d = Drawing(W, 70)
    boxes = [("16 wide-beam", "L1-RSRP reports"), ("Spatial MLP", "17 -> 3x256 -> 256"), ("256 beam scores", "ranked Set A"),
             ("Top-K check", "measure K beams"), ("Serving beam", "16 + K meas.")]
    n = len(boxes)
    gap = 14
    bw = (W - gap * (n - 1)) / n
    for i, (a, b) in enumerate(boxes):
        x = i * (bw + gap)
        fill = ACCENT if i == 1 else (ACCENT_L if i in (2, 3) else ZEBRA)
        d.add(Rect(x, 14, bw, 44, rx=5, ry=5, fillColor=fill, strokeColor=ACCENT if i else RULE, strokeWidth=0.8))
        tc = colors.white if i == 1 else INK
        d.add(String(x + bw / 2, 39, a, fontName=FB, fontSize=8.6, fillColor=tc, textAnchor="middle"))
        d.add(String(x + bw / 2, 26, b, fontName=F, fontSize=7.4, fillColor=colors.white if i == 1 else INK2,
                     textAnchor="middle"))
        if i < n - 1:
            x0 = x + bw + 2
            x1 = x + bw + gap - 2
            d.add(Line(x0, 36, x1 - 4, 36, strokeColor=INK3, strokeWidth=1))
            d.add(Polygon([x1, 36, x1 - 5, 39, x1 - 5, 33], fillColor=INK3, strokeColor=INK3))
    d.add(String(0, 2, "BM-Case2: the GRU reads the last 8 reports (every 80 ms) and corrects the scores for 80-640 ms ahead.",
                 fontName=F, fontSize=7.6, fillColor=INK2))
    return d


# =========================================================================== page furniture
class NumberedCanvas(rl_canvas.Canvas):
    """Running header/footer with 'page x / y'."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._pages = []

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._pages)
        for st in self._pages:
            self.__dict__.update(st)
            self._furniture(total)
            super().showPage()
        super().save()

    def _furniture(self, total):
        n = self._pageNumber
        if n == 1:
            # cover band
            self.setFillColor(ACCENT)
            self.rect(0, PAGE_H - 62 * mm, PAGE_W, 62 * mm, fill=1, stroke=0)
            self.setFillColor(colors.HexColor("#ffffff"))
            self.setFont(FM, 9)
            self.drawString(LM, PAGE_H - 16 * mm, "TECHNICAL REPORT  |  AI x RF PORTFOLIO")
            self.setFont(FB, 30)
            self.drawString(LM, PAGE_H - 33 * mm, "fr3-beam-ai")
            self.setFont(F, 13)
            self.drawString(LM, PAGE_H - 42 * mm, "AI beam prediction for a 7 GHz (6G FR3) 16 x 16 phased array")
            self.setFont(F, 9)
            self.setFillColor(colors.HexColor("#d6e4f7"))
            self.drawString(LM, PAGE_H - 53 * mm, "Jaeyoung (Jack) Kim   \u00b7   December 2026   \u00b7   Python / PyTorch / Streamlit   \u00b7   MIT license")
        else:
            self.setFont(F, 7.8)
            self.setFillColor(INK3)
            self.drawString(LM, PAGE_H - 12 * mm, "fr3-beam-ai  \u00b7  AI beam prediction, 7 GHz 16 x 16 array")
            self.drawRightString(PAGE_W - RM, PAGE_H - 12 * mm, "Technical report \u00b7 December 2026")
            self.setStrokeColor(RULE)
            self.setLineWidth(0.6)
            self.line(LM, PAGE_H - 14 * mm, PAGE_W - RM, PAGE_H - 14 * mm)
        self.setFont(F, 7.8)
        self.setFillColor(INK3)
        self.drawRightString(PAGE_W - RM, 11 * mm, f"{n} / {total}")
        self.drawString(LM, 11 * mm, "All results are from simulation; see Section 5 for limits.")


# =========================================================================== content
s = [Spacer(1, 50 * mm)]

# ---- cover ---------------------------------------------------------------------------
s += [Paragraph(
    "A 256-element base-station array can form 256 narrow beams. Sweeping all of them every time a user moves costs "
    "reference-signal overhead and latency. This study measures only <b>16 wide beams</b> and lets small neural networks "
    "predict the best narrow beam, now and up to 640 ms ahead, then compares them with classical procedures on the same "
    "simulated channels and the same noisy measurements.", LEAD)]
s += [kpi_tiles([
    (f"-{H['overhead_reduction_vs_exhaustive_pct']:.1f}%", "beam measurements", f"16 vs 256 at {p(H['ai_within1db_K1'])} vs {p(H['exhaustive_within1db'])} accuracy"),
    (p(H["ai_within1db_K4"]), "within 1 dB, 20 meas.", f"full 256-beam sweep: {p(H['exhaustive_within1db'])}"),
    (f"+{100 * (H['nlos_ai_K1'] - H['nlos_model_based_K1']):.0f} pts", "in multipath (NLOS)", f"{p(H['nlos_ai_K1'])} vs {p(H['nlos_model_based_K1'])} model-based"),
    (f"{CX['mlp_latency_ms_numpy']:.2f} ms", "per prediction", f"{CX['mlp_params'] / 1e3:.0f} k parameters, laptop CPU"),
]), Spacer(1, 12)]
s += [Paragraph("Contents", H2)]
toc = [("1", "Executive summary"), ("2", "Concept"), ("3", "Simulation set-up and methods"), ("4", "Results"),
       ("5", "Benefits and limits of AI"), ("6", "How to use"), ("7", "Review log")]
s += [Table([[Paragraph(f"<font name='{FB}' color='#1f5fae'>{a}</font>", CELL), Paragraph(b, CELL)] for a, b in toc],
            colWidths=[10 * mm, W - 10 * mm],
            style=TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE), ("TOPPADDING", (0, 0), (-1, -1), 4),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 0)])),
      Spacer(1, 10)]
s += callout("Metric.", "Unless noted, results are the share of beam selections whose true RSRP is at most 1 dB below "
             "the best of all 256 beams (UMa test set, 20,000 users, 1 dB L1-RSRP measurement error).")

# ---- 1 executive summary ----------------------------------------------------------------
s += section("1", "Executive summary")
s += table([
    ["Benefit", "AI", "Best non-AI comparison"],
    [f"Measurement overhead cut by {H['overhead_reduction_vs_exhaustive_pct']}%",
     f"16 measurements: <b>{p(H['ai_within1db_K1'])}</b>",
     f"Full 256-beam sweep {p(H['exhaustive_within1db'])}; hierarchical (32) {p(H['hierarchical_within1db'])}"],
    ["Higher accuracy with 4 extra checks",
     f"20 measurements: <b>{p(H['ai_within1db_K4'])}</b>, mean loss {H['ai_loss_mean_K4_db']:.2f} dB",
     f"Full sweep mean loss {H['exhaustive_loss_mean_db']:.2f} dB"],
    ["Works in multipath (NLOS)", f"<b>{p(H['nlos_ai_K1'])}</b>", f"Single-path angle fit, same 16 meas.: {p(H['nlos_model_based_K1'])}"],
    ["Learns the real (imperfect) array", f"2,000 field samples: <b>{p(H['hw_real_ai_ft_K1'])}</b>",
     f"AI without field data {p(H['hw_real_ai_sim_K1'])}; model-based {p(H['hw_real_model_based_K1'])}"],
    [f"Predicts {H['temporal_horizon_ms']} ms ahead", f"GRU <b>{p(H['temporal_gru_K1'])}</b>; fast LOS users <b>{p(H['temporal_los_fast_gru'])}</b>",
     f"Hold AI beam {p(H['temporal_hold_ai_K1'])} ({p(H['temporal_los_fast_hold_ai'])}); model-based hold {p(H['temporal_mb_hold_K1'])}"],
    ["Cheap to run", f"{CX['mlp_params'] / 1e3:.0f} k params, {CX['mlp_macs'] / 1e6:.1f} M MACs, {CX['mlp_latency_ms_numpy']:.2f} ms", "-"],
], [0.3, 0.33, 0.37], first_col_key=True)
s += callout("Main limits.", "All channels are simulated. The AI beats a full sweep because real measurements are noisy; "
             "with ideal measurements the full sweep is best. Temporal prediction adds little for most macro-cell users. "
             "A new deployment type costs about 4 points until it is in the simulated training mix.",
             tone=WARN, bg=colors.HexColor("#fdf6ea"))

# ---- 2 concept -----------------------------------------------------------------------
s += section("2", "Concept")
s += [Paragraph(
    "Narrow beams give high gain but must be pointed at the user. The classical options are to sweep all beams (accurate, "
    "slow) or to sweep a few wide beams and then the narrow beams under the best one (hierarchical, 32 measurements). "
    "The AI approach measures the 16 wide beams once and treats the 16-value RSRP pattern as a fingerprint of the user's "
    "multipath. A network maps the fingerprint to a score for each of the 256 narrow beams; the gNB uses the top beam "
    "directly (16 measurements) or checks the top-K candidates (16 + K).", BODY), Spacer(1, 4), concept_diagram(), Spacer(1, 8)]
s += bullets([
    "<b>Set A</b> (prediction target): 256 narrow DFT beams on a 32 (azimuth) x 8 (elevation) grid, full 16 x 16 array.",
    "<b>Set B</b> (measured): 16 wide beams from a centred 8 x 4 sub-array (8 az x 2 el), each covering a 4 x 4 block of Set A.",
    "<b>Spatial model</b> (MLP, 3GPP BM-Case1): 16 relative RSRPs + strongest level -> 256 beam scores.",
    "<b>Temporal model</b> (GRU, BM-Case2): last 8 Set B reports -> best beam 80 / 160 / 320 / 640 ms ahead, as a correction "
    "on top of the spatial model.",
])

# ---- 3 setup -------------------------------------------------------------------------
s += section("3", "Simulation set-up and methods")
s += table([
    ["Item", "Value"],
    ["Carrier / array", "7 GHz (6G FR3 candidate), lambda = 42.8 mm; 16 x 16 UPA, lambda/2 spacing (panel approx. 34 cm), 6 deg downtilt"],
    ["Element", "3GPP TR 38.901 pattern, 8 dBi, 65 deg beamwidth"],
    ["Why 32 x 8 beams", "Macro-cell users sit within about -27 to +9 deg of boresight in elevation; a 16 x 16 grid would waste "
                         "most elevation beams. 32 x 8 keeps 256 beams with 2x azimuth oversampling."],
    ["Channel", "Geometric single-bounce model: LOS path (38.901 LOS probability, 20-35 dB blockage) + 3-8 clusters x 5 rays, "
                "reflection loss, shadowing; wideband RSRP. UMa for training, UMi as unseen deployment."],
    ["Mobility", "3-60 km/h straight paths, fixed scatterers, Markov blockage with the 38.901 LOS share"],
    ["Measurement", "L1-RSRP: 1 dB rms error, 1 dB quantisation, -140...-44 dBm range. Ground truth is noise-free."],
    ["Data", "UMa: 60k train / 10k val / 20k test users; UMi: 60k train / 20k test; paths: 4,000 + 2,000 LOS-rich train, 1,000 test"],
], [0.2, 0.8], first_col_key=True)
s += [Paragraph("Methods compared", H2)]
s += table([
    ["Method", "Meas.", "How it selects a beam"],
    ["Exhaustive sweep", "256", "Measure every narrow beam, keep the strongest measured one"],
    ["Hierarchical", "32", "Strongest wide beam, then sweep its 16 narrow children"],
    ["Wide-best", "16 (+K)", "Narrow beams nearest the strongest wide beam's centre"],
    ["Model-based", "16 (+K)", "Fit nominal wide-beam patterns to the 16 RSRPs (single-path angle estimate), rank narrow beams"],
    ["AI spatial (MLP)", "16 (+K)", "17 -> 3 x 256 (LayerNorm, ReLU) -> 256 scores; soft labels, fresh noise every epoch"],
    ["AI temporal (GRU)", "16 / report", "Per report: features + spatial log-probabilities -> GRU(256) -> correction per horizon"],
], [0.22, 0.12, 0.66], first_col_key=True)

# ---- 4 results -----------------------------------------------------------------------
s += [PageBreak()]
s += section("4", "Results")
s += figure("fig1_overhead_tradeoff.png", 1,
            f"Left: share within 1 dB vs. measurements (axis break before 256). Right: mean RSRP loss. Dotted line: full sweep.",
            width=0.9, heading="4.1  Accuracy vs. measurement overhead",
            note=("Result.", f"With 16 measurements the AI ({p(H['ai_within1db_K1'])}) already exceeds the 256-beam sweep "
             f"({p(H['exhaustive_within1db'])}); with 20 it reaches {p(H['ai_within1db_K4'])}. Classical methods need 28-32 "
             f"measurements to approach the sweep. The true best beam is in the AI's top-4 list "
             f"{p(SP['topk_acc']['AI (MLP)']['4'])} of the time (model-based {p(SP['topk_acc']['Model-based']['4'])})."))
r0, r3 = NZ["rows"][0], NZ["rows"][3]
s += figure("fig7_noise.png", 2, "Accuracy vs. L1-RSRP measurement error; the AI was trained at 1 dB only.", 0.6,
            heading="4.2  Why fewer AI-guided measurements can beat a full sweep",
            note=("Result.", f"With ideal measurements the full sweep is best ({p(r0['Exhaustive (256)'])} vs {p(r0['AI (16)'])} "
             f"for AI-16, {p(r0['AI + top-4 (20)'])} for AI-20). With realistic error, the maximum of 256 noisy values is often "
             f"a slightly worse neighbour, while the AI uses the shape of the whole pattern: at 2 dB, AI-16 {p(r3['AI (16)'])} "
             f"vs sweep {p(r3['Exhaustive (256)'])}."))
s += figure("fig2_los_nlos.png", 3, "Accuracy by link type (K = 1 for model-based and AI).", 0.74,
            heading="4.3  Multipath: where AI helps most",
            note=("Result.", f"The single-path angle fit works in LOS ({p(H['los_model_based_K1'])}) but fails in NLOS "
             f"({p(H['nlos_model_based_K1'])}), which is {p(1 - SP['los_frac'])} of macro-cell users. The AI learns the "
             f"multi-cluster signatures ({p(H['nlos_ai_K1'])} NLOS, {p(H['los_ai_K1'])} LOS)."))
s += figure("fig6_example_beam_map.png", 4, "One NLOS test user: true RSRP of all 256 beams. The AI's top-4 list contains "
            "the best beam; the model-based pick is one elevation row off and loses about 12 dB.", 1.0)
s += figure("fig3_temporal.png", 5, f"Left: accuracy vs. prediction horizon (dashed: genie that holds the true current best "
            f"beam). Right: by link type and speed at {H['temporal_horizon_ms']} ms.", width=1.0,
            heading="4.4  Predicting ahead (BM-Case2)")
s += bullets([
    f"<b>Noise filtering:</b> combining 8 reports adds about 2 points at every horizon "
    f"({p(H['temporal_first_gru_K1'])} vs {p(H['temporal_first_hold_ai_K1'])} at {H['temporal_first_h_ms']} ms).",
    f"<b>Anticipating motion:</b> fast LOS users {p(H['temporal_los_fast_gru'])} vs {p(H['temporal_los_fast_hold_ai'])} "
    f"holding the AI beam, above the genie hold ({p(H['temporal_los_fast_genie'])}).",
    f"<b>Sparse reporting:</b> an AI beam from a 640 ms-old report ({p(H['temporal_hold_ai_K1'])}) is close to a fresh "
    f"256-beam sweep ({p(H['exhaustive_within1db'])}); the model-based beam drops to {p(H['temporal_mb_hold_K1'])}.",
    "<b>Limit:</b> NLOS beams point at fixed scatterers, so the best beam changes in only about 12% of cases within 640 ms; "
    "the remaining gap is mostly blockage. LOS users are rare (about 1 in 9), so training adds 2,000 LOS-rich paths; "
    "all results use the natural mix.",
])
hzs = TM["horizons_ms"]
_m = [("AI temporal (GRU)", "AI temporal (GRU)"), ("AI spatial, hold (MLP)", "AI spatial, hold"),
      ("Model-based, hold", "Model-based, hold"), ("Genie hold (true current best)", "Genie hold (reference)")]
s += [Spacer(1, 2)] + table([["Within 1 dB of the future best beam"] + [f"{h} ms" for h in hzs]] +
                            [[lab] + [p(TM["by_horizon"][str(h)][k]["K1"]["within1db"]) for h in hzs] for k, lab in _m],
                            [0.4, 0.15, 0.15, 0.15, 0.15], num_cols=(1, 2, 3, 4), first_col_key=True)
s += [KeepTogether([Paragraph("4.5  Complexity", H2)] + table([
    ["Model", "Parameters", "MACs / prediction", "Latency (numpy, CPU)"],
    ["Spatial MLP", f"{CX['mlp_params']:,}", f"{CX['mlp_macs']:,}", f"{CX['mlp_latency_ms_numpy']:.3f} ms"],
    ["Temporal GRU (incl. 8 MLP passes)", f"{CX['gru_params']:,}", f"{CX['gru_macs']:,}", f"{CX['gru_latency_ms_numpy']:.2f} ms"],
    ["Model-based grid search", f"{CX['model_based_grid_points']:,} points", "-", f"{CX['model_based_latency_ms_numpy']:.3f} ms"],
], [0.4, 0.18, 0.2, 0.22], num_cols=(1, 2, 3), first_col_key=True))]
ft = [r["AI + 2000 field samples"]["K1"] for r in HW["severity"]]
s += figure("fig4_hardware.png", 6, "Left: accuracy vs. impairment severity (5-bit phase shifters plus random phase/gain "
            "error and dead elements; x1 = 6 deg / 0.6 dB rms, 3% dead). Right: field samples needed at severity x2.",
            width=0.84, heading="4.6  Imperfect hardware: AI learns the real array",
            note=("Result.", f"The beam controller still commands the nominal codebook, so the real wide-beam patterns no longer "
             f"match the datasheet; the model-based method and the simulation-only AI degrade. 2,000 field samples (one noisy "
             f"Set B report plus one noisy full sweep each) keep the AI at {p(min(ft))}-{p(max(ft))} at every severity, with no "
             f"chamber measurement. With 1,000 samples, simulation pre-training gives {p(HW['data_efficiency']['finetune'][2])} "
             f"vs {p(HW['data_efficiency']['scratch'][2])} from scratch."))
s += figure("fig5_generalization.png", 7, "UMa-trained, UMi-trained and mixed models on both deployments (K = 1).", 0.56,
            heading="4.7  New deployment and Set B design",
            note=("Result.", f"A UMa-trained model loses about 4 points in an unseen UMi cell ({p(H['umi_ai_uma_only_K1'])} vs "
             f"{p(H['umi_ai_umi_only_K1'])} UMi-trained); training on both recovers it ({p(H['umi_ai_mixed_K1'])} UMi, "
             f"{p(H['uma_ai_mixed_K1'])} UMa). Fine-tuning with ~2,000 noisy UMi field samples did not help (82.4%), so scenario "
             f"diversity belongs in simulation. Using 16 narrow beams instead of 16 wide beams as Set B lowers AI accuracy from "
             f"{p(SP['ablation_setb']['K=1']['AI wide'])} to {p(SP['ablation_setb']['K=1']['AI subset'])} (blind spots)."))
# ---- 5 benefits / limits ---------------------------------------------------------------
ben = bullets([
    f"<b>Overhead:</b> {H['overhead_reduction_vs_exhaustive_pct']}% fewer beam measurements than a full sweep at equal or "
    "better accuracy; fewer SSB / CSI-RS beams and faster acquisition.",
    "<b>Robust to report error:</b> uses all 16 values instead of single noisy maxima.",
    "<b>Multipath:</b> learns multi-cluster signatures a single-path model cannot represent (+38 points in NLOS).",
    "<b>Hardware-aware:</b> adapts to quantised, mis-calibrated, partly failed arrays from routine field data.",
    "<b>Prediction:</b> filters noise over time, anticipates fast LOS users, allows sparser reporting.",
    "<b>Cheap:</b> 0.2 M parameters, well under 1 ms on a CPU.",
], numbered=True)
lim = bullets([
    "Simulated channels only (geometric model after 3GPP TR 38.901; no full 38.901 or ray tracing).",
    "With ideal measurements the full sweep is more accurate; the AI's edge needs realistic report error.",
    "Needs matching training data; a new scenario type costs about 4 points until it is in the mix.",
    "Temporal gains are small for typical NLOS users; blockage onsets are not predictable from wide beams.",
    "gNB-side beams only, one sector and carrier; one random error realisation per severity.",
    "About +/-1 point run-to-run variation; 0.4% of users saturate the -44 dBm report ceiling.",
])
two = Table([[Paragraph("Benefits", ParagraphStyle("bh", parent=H2, textColor=GOOD, spaceBefore=0)),
              Paragraph("Limits", ParagraphStyle("lh", parent=H2, textColor=WARN, spaceBefore=0))], [ben, lim]],
            colWidths=[W / 2, W / 2])
two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                         ("RIGHTPADDING", (0, 0), (0, -1), 12), ("RIGHTPADDING", (1, 0), (1, -1), 0),
                         ("LINEABOVE", (0, 0), (0, 0), 2, GOOD), ("LINEABOVE", (1, 0), (1, 0), 2, WARN),
                         ("TOPPADDING", (0, 0), (-1, 0), 6)]))
s += [PageBreak(), Section("5", "Benefits and limits of AI"), Spacer(1, 4), two, Spacer(1, 8)]
s += [Paragraph("Which method when", H2)]
s += table([
    ["Situation", "Recommended", "Why (from the results)"],
    ["Measurements are accurate and sweep time is not an issue", "Exhaustive sweep",
     f"Best with ideal measurements ({p(NZ['rows'][0]['Exhaustive (256)'])})"],
    ["Strict overhead budget", "AI, 16 measurements",
     f"{p(H['ai_within1db_K1'])} with 6% of the sweep's measurements"],
    ["Best accuracy at low overhead", "AI + top-4 check (20 meas.)",
     f"{p(H['ai_within1db_K4'])}, mean loss {H['ai_loss_mean_K4_db']:.2f} dB"],
    ["LOS-only cell, no training data", "Model-based angle fit", f"{p(H['los_model_based_K1'])} in LOS, no training needed"],
    ["Array with unknown errors / ageing", "AI + field fine-tuning",
     f"{p(H['hw_real_ai_ft_K1'])} vs {p(H['hw_real_model_based_K1'])} model-based"],
    ["Fast-moving LOS users, sparse reports", "AI temporal (GRU)",
     f"{p(H['temporal_los_fast_gru'])} vs {p(H['temporal_los_fast_hold_ai'])} holding the beam"],
], [0.36, 0.26, 0.38], first_col_key=True)

# ---- 6 how to use --------------------------------------------------------------------
s += [PageBreak()] + section("6", "How to use")
s += [Paragraph("Run the full study (about 15 minutes on a 2-core laptop CPU, no GPU), the checks, the dashboard and this report:", BODY)]
s += code(["pip install -r requirements-train.txt", "python pipeline.py              # all stages",
           "python -m tests.test_sanity     # physics / implementation checks",
           "streamlit run streamlit_app.py  # dashboard", "python make_report.py           # this PDF"])
s += table([
    ["Topic", "Details"],
    ["Stages", "data, spatial, temporal, hardware, general, noise, complexity, figures, export. One stage: "
               f"<font name='{MONO}'>python pipeline.py temporal</font>. Generated data is cached in <font name='{MONO}'>data/</font>."],
    ["Outputs", f"<font name='{MONO}'>results/*.json</font> (all numbers), <font name='{MONO}'>results/figures/</font>, "
                f"<font name='{MONO}'>models/*.npz</font> (weights, also used by the dashboard)."],
    ["Settings", f"Carrier, array, codebooks, scenarios, measurement error, mobility, hardware: <font name='{MONO}'>fr3beam/config.py</font>."],
    ["Dashboard", "Overview, Live beam explorer (place a user, toggle a real array, compare methods), Beam tracking, "
                  "Robustness (hardware, field data, deployment, noise), Method."],
    ["Deploy", f"Push to GitHub, create a Streamlit Community Cloud app with main file <font name='{MONO}'>streamlit_app.py</font>. "
               "The dashboard needs only streamlit, numpy, pandas, plotly; inference is numpy, checked against PyTorch."],
], [0.17, 0.83], first_col_key=True)
s += [KeepTogether([Paragraph("Repository layout", H2)] + table([
    ["Path", "Content"],
    ["fr3beam/config.py", "System, codebook, scenario, link, mobility and hardware parameters"],
    ["fr3beam/array.py", "UPA geometry, 38.901 element, Set A / Set B codebooks, hardware impairments"],
    ["fr3beam/channel.py", "Geometric multipath, trajectories, wideband RSRP, L1-RSRP measurement model"],
    ["fr3beam/baselines.py", "Exhaustive, hierarchical, wide-best, model-based angle fit, metrics"],
    ["fr3beam/nn.py, infer.py", "PyTorch models, training, field fine-tuning / numpy inference"],
    ["pipeline.py, tests/", "All experiments / sanity checks"],
    ["streamlit_app.py, make_report.py", "Dashboard / this report"],
], [0.32, 0.68], first_col_key=True))]

# ---- 7 review log --------------------------------------------------------------------
s += [PageBreak()] + section("7", "Review log")
s += [Paragraph("Issues found while checking the code and results, and how they were resolved.", BODY)]
s += table([
    ["Issue", "Resolution"],
    ["First GRU (20 ms reports) was worse than holding the spatial prediction",
     "80 ms reports, 640 ms history, GRU sees the spatial beam map, output is a residual on the latest prediction"],
    ["Trajectory blockage drifted to about 58% LOS (38.901: about 11%)",
     "Per-user unblocking rate keeps the 38.901 LOS share; LOS-rich paths added to training only"],
    ["Field fine-tuning hurt accuracy at low impairment", "Wider soft labels (1 dB), lower learning rate, L2-SP penalty"],
    ["Linear extrapolation of angle estimates was worse than holding", "Dropped as a baseline"],
    ["Overhead figure: log axis left 32-256 empty", "Linear axis with a break before 256"],
    ["AI beating a full sweep needed an explanation", "Measurement-noise sweep added (sweep is best with ideal measurements)"],
    ["Reproducibility", "Clean run from an empty data folder within about 1 point; sanity tests pass "
                        "(beam gains, noise-free sweep = 100%, single-path fit exact, numpy = PyTorch)"],
], [0.45, 0.55])

s += [Paragraph("Next steps", H2)]
s += bullets([
    "Deploy the dashboard on Streamlit Community Cloud and link it from the README.",
    "Replace the geometric channel with a full 3GPP TR 38.901 CDL/UMa implementation or ray-traced data (e.g. DeepMIMO) "
    "to check how far the gains carry over.",
    "Add UE-side beams (joint gNB-UE beam pairs) and multi-cell interference.",
    "Use measured array patterns from a real 16 x 16 panel to validate the hardware-adaptation result.",
    "Quantise the MLP to 8-bit and estimate on-chip memory and latency for a baseband or BFIC controller.",
])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=TM_, bottomMargin=BM,
                        title="fr3-beam-ai: AI beam prediction for a 7 GHz 16x16 array", author="Jaeyoung Kim")
doc.build(s, canvasmaker=NumberedCanvas)
print(f"wrote {OUT}")
