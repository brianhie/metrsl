"""Figure 4: MetRS-L in the E. coli glnS1(ts) complementation assay.

the replicate experiment is the main example. AB4143 and AB4135 (both glnS1(ts) glnX44); pAM014 clones V00-V03, V13,
V14; in each strain two transformant colonies carrying the same plasmid clone ("replicates"); 15 cm LB-Spec plates, 3 uL spots of a 1:5
series (8 steps) from OD600 1.0, spotted 2026-12-16 09:30, read at 22 h. The first experiment (AB4143, 10-fold
series, 2026-12-11) moves to Extended Data. Main figure kept simple:
  A  the assay (cartoon; redrawn 2026-12-17 in the Fig 1A vocabulary)
  B  spot strips of one replicate: 42 C on glucose, 0.02% and 0.2% arabinose, and a 30 C reference. The replicate shown is the one whose
     42 C spot densities are closest to the median of the four (representative()).
  C  spot density along the dilution series, 42 C, 0.2% arabinose, all four replicates
  D  dense spots (>= half the E. coli GlnRS density) per construct across glucose and the arabinose titration, all four replicates
Extended Data: ED_SPOTS every plate of the replicate experiment; ED_SPOTS_Q its quantification; ED_SPOTS_1 the first experiment.
Quantification: experiments/src/spot_assay_quant_15cm.py -> spot_assays/glnS1_2026-12-16/<h>h/spots.tsv (+ tiles on large storage);
first experiment: experiments/src/spot_assay_quant.py -> spot_assays/ab4143_2026-12-11/.
Density = spot disk minus surrounding agar (luminance). Relative density (replicate experiment) = density / the mean of the two E. coli
GlnRS (V14) spots of the same plate and dilution; (first experiment) = density / the V14 spot of the same plate, replicate and dilution."""
import json
import os
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from figstyle import *

S = "fig4.py"
ROWS = ["V14", "V00", "V01", "V02", "V03", "V13"]
LABEL = {"V14": "$\\mathit{E.\\ coli}$ GlnRS", "V00": "Vector", "V01": "FLAG–MetRS-L", "V02": "MetRS-L",
         "V03": "FLAG–MetRS-L, catalytic mutant", "V13": "FLAG–canonical MetRS"}       # V03 'dead' until 2026-12-21 (as the manuscript now)
CONDS = ["0.2pct_Glc", "0pct_Ara", "0.002pct_Ara", "0.02pct_Ara", "0.2pct_Ara"]
CTICK = ["Glucose", "0", "0.002", "0.02", "0.2"]
CNAME = {"0.2pct_Glc": "glucose", "0pct_Ara": "0% arabinose", "0.002pct_Ara": "0.002% arabinose", "0.02pct_Ara": "0.02% arabinose",
         "0.2pct_Ara": "0.2% arabinose"}
ARA = ["0.002pct_Ara", "0.02pct_Ara", "0.2pct_Ara"]
NEG = ["V00", "V01", "V02", "V03", "V13"]
CTRL = ["V00", "V03", "V13"]
METRSL = ["V01", "V02"]
STY = {"V00": dict(c=PAL["codon_CAA"], m="D", fill=True, ls="-"),
       "V01": dict(c=PAL["metrsl"], m="o", fill=True, ls="-"),
       "V02": dict(c=PAL["metrsl"], m="s", fill=True, ls="-"),
       "V03": dict(c=PAL["metrsl"], m="o", fill=False, ls=(0, (2.2, 1.4))),
       "V13": dict(c=CANON, m="^", fill=True, ls="-")}

# ---- replicate experiment (main example)
EXP = os.path.join(DATA, "experiments", "spot_assays", "glnS1_2026-12-16")
READ_H = "22"
QUANT2 = f"{RELEASE}/experiments/src/spot_assay_quant_15cm.py"
STRAINS = ["AB4143", "AB4135"]
REPS = [(s, r) for s in STRAINS for r in (1, 2)]
NDIL = 8
DENSE = 0.5                  # a spot counts as dense when its density is >= DENSE x the E. coli GlnRS spot (robustness: 0.3, 0.7)
B_CONDS = [("0.2pct_Glc", "42C"), ("0.02pct_Ara", "42C"), ("0.2pct_Ara", "42C"), ("0.2pct_Ara", "30C")]
C_COND = "0.2pct_Ara"

# ---- first experiment (Extended Data)
SPOT1 = f"{DATA}/experiments/spot_assays/ab4143_2026-12-11"
QUANT1 = f"{RELEASE}/experiments/src/spot_assay_quant.py"
PLATE1 = {c: f"0{i + 1}_{c}" for i, c in enumerate(CONDS)}
# Replicate halves where every construct, the vector included, grew several dilutions further than on the other half of the same
# plate (visual read of the photographs; first_affected() recomputes the flag from spots.tsv and the build stops if the two disagree).
AFFECTED = {("0.2pct_Glc", 1), ("0.2pct_Ara", 1)}          # (condition, replicate) at 42 C


def clabel(c):
    """Condition label in sentence case ('Glucose', '0.2% arabinose')."""
    return cap1(CNAME[c]) if CNAME[c][0].isalpha() else CNAME[c]


def spots():
    d = pd.read_csv(f"{EXP}/{READ_H}h/spots.tsv", sep="\t")
    if len(d) != 20 * 96:
        raise ValueError(f"spots.tsv ({READ_H} h): {len(d)} rows, expected 1920 (20 plates x 96 spots)")
    if d.rel_density.isna().any():
        raise ValueError("spots.tsv: missing rel_density values")
    return d


def image_dir():
    p = json.load(open(f"{EXP}/{READ_H}h/meta.json"))["image_dir"]
    p = p if os.path.isabs(p) else os.path.join(DATA, p)           # meta.json gives the tile directory relative to the data root
    if not os.path.isdir(f"{p}/tiles"):
        raise FileNotFoundError(f"tiles not found under {p} (meta.json image_dir)")
    return p


def tile(strain, temp, cond, rep):
    return np.asarray(Image.open(f"{image_dir()}/tiles/{strain}_{temp}_{cond}_rep{rep}.png").convert("RGB"))


def representative(d, R=None, panel=None):
    """The replicate (strain, colony) whose 42 C relative densities (V00-V03, V13; every condition and dilution) are closest to the
    median of the four replicates (sum of absolute differences)."""
    x = d[(d.temp == "42C") & d.construct.isin(NEG)]
    med = x.groupby(["condition", "construct", "dil_index"]).rel_density.transform("median")
    dev = (x.rel_density - med).abs().groupby([x.strain, x.replicate]).sum()
    best = dev.idxmin()
    if R is not None:
        R.num(panel, "representative", dict(strain=best[0], replicate=int(best[1]),
                                            sum_abs_dev_from_median={f"{s} rep{r}": round(float(v), 2) for (s, r), v in dev.items()}))
    return best[0], int(best[1])


def _mm_canvas(ax):
    """Axes in mm units, origin top-left (y down), equal aspect."""
    w, h = ax_mm(ax)
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_aspect("equal")
    blank_ax(ax)
    return w, h


# ---------------------------------------------------------------- A: assay cartoon (Fig 1A vocabulary: nodes, enzyme pills, arrows)
AGAR, SPOT_FC, SPOT_EC, FILM_FC, FILM2_FC, TIP = "#cbcdce", "#f6f4ef", "#b9b6ae", "#dddcd8", "#d5d6d5", "#a9abad"
COLONIES = {6: [(0.0, 0.0), (0.62, 0.22), (-0.55, 0.42), (0.2, -0.62), (-0.42, -0.5), (0.66, -0.4), (-0.12, 0.7)],
            7: [(0.35, 0.3), (-0.45, -0.05), (0.08, -0.55)]}     # colony positions (x r) in the last two spots of a growth row


def _pt(cx, cy, r, deg):
    a = np.radians(deg)
    return cx + r * np.cos(a), cy - r * np.sin(a)          # y down; angles counter-clockwise on the page


def _arc_arrow(ax, cx, cy, r, d0, d1, w, fc):
    """Block arrow along a circle from angle d0 to d1 (degrees, page counter-clockwise), width w (mm), head at d1."""
    hl = np.degrees(1.5 * w / r) * np.sign(d1 - d0)
    body = np.linspace(d0, d1 - hl, 40)
    outer = [_pt(cx, cy, r + w / 2, d) for d in body]
    inner = [_pt(cx, cy, r - w / 2, d) for d in body[::-1]]
    head = [_pt(cx, cy, r + w, body[-1]), _pt(cx, cy, r, d1), _pt(cx, cy, r - w, body[-1])]
    ax.add_patch(Polygon(outer + head + inner, closed=True, fc=fc, ec="none", lw=0, zorder=3))


def _block_arrow(ax, x0, x1, y, h, fc, ec):
    hl = min(1.6, 0.35 * (x1 - x0))
    ax.add_patch(Polygon([(x0, y - h / 2), (x1 - hl, y - h / 2), (x1, y), (x1 - hl, y + h / 2), (x0, y + h / 2)], closed=True,
                         fc=fc, ec=ec, lw=0.5, zorder=3))


def _arrow(ax, x0, x1, y, dashed=False):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=5, color=DARK, lw=0.9,
                                 ls=(0, (2.0, 1.5)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=2))


def _node(ax, x0, w, y, s, NH=5.0, dashed=False):
    ax.add_patch(FancyBboxPatch((x0, y - NH / 2), w, NH, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=AXIS, lw=0.5,
                                ls=(0, (2.0, 1.2)) if dashed else "-", zorder=3))
    ax.text(x0 + w / 2, y, s, ha="center", va="center", fontsize=FS_SMALL, color=INK, zorder=4)


def _pill(ax, xc, y, s, fc, ec="none", dashed=False, PH=3.8):
    w = text_mm(s, FS_SMALL) + 2.0
    ax.add_patch(FancyBboxPatch((xc - w / 2, y - PH / 2), w, PH, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=0.6,
                                ls=(0, (1.6, 1.0)) if dashed else "-", zorder=4))
    ax.text(xc, y, s, ha="center", va="center", fontsize=FS_SMALL, color=INK, zorder=5)


def _spot_strip(ax, x0, y, grows, n=NDIL, pitch=4.6, r=1.75):
    """n spots of a 1:5 series on an agar strip: dense spots thinning to single colonies, or (no growth) a faint film of the inoculum
    in the first two spots and only the pipette-tip mark after that."""
    sh = min(2 * r + 1.0, 6.0)
    ax.add_patch(FancyBboxPatch((x0, y - sh / 2), n * pitch + 0.6, sh, boxstyle="round,pad=0,rounding_size=1.2", fc=AGAR, ec="none",
                                zorder=1))
    for i in range(n):
        cx = x0 + 0.3 + pitch * (i + 0.5)
        if grows and i < n - 2:
            ax.add_patch(Circle((cx, y), r, fc=SPOT_FC, ec=SPOT_EC, lw=0.35, zorder=2))
        elif grows:
            for qx, qy in COLONIES[i - (n - 8)]:
                ax.add_patch(Circle((cx + qx * r, y + qy * r), 0.2 * r, fc=SPOT_FC, ec=SPOT_EC, lw=0.25, zorder=2))
        else:
            if i < 2:
                ax.add_patch(Circle((cx, y), r, fc=FILM_FC if i == 0 else FILM2_FC, ec="none", zorder=2))
            ax.add_patch(Circle((cx, y), 0.2, fc=TIP, ec="none", zorder=3))


def _agar_strip(ax, x0, y, grows, n=NDIL, pitch=4.6, r=1.75):
    """A 1:5 series on a strip of agar: pale agar with a thin
    rim; growth = spots that thin out along the series to single colonies; no growth = a faint film of the inoculum in the first two
    spots and only the pipette-tip mark after that."""
    import glyphs as GL
    sh = min(2 * r + 1.2, 6.2)
    ax.add_patch(FancyBboxPatch((x0, y - sh / 2), n * pitch + 0.6, sh, boxstyle=f"round,pad=0,rounding_size={sh / 2:.3f}", fc=AGAR_FC,
                                ec=GL.LINE, lw=0.5, zorder=1))
    for i in range(n):
        cx = x0 + 0.3 + pitch * (i + 0.5)
        if grows and i < n - 2:
            f = i / (n - 3)                                     # dense first spot to the last confluent one
            ax.add_patch(Circle((cx, y), r * (1 - 0.06 * f), fc=GL.mix(COLONY_FC, 0.55 * f, to=AGAR_FC), ec=GL.mix(COLONY_EC, 0.6 * f, to=AGAR_FC),
                                lw=0.35, zorder=2))
        elif grows:
            for qx, qy in COLONIES[i - (n - 8)]:
                ax.add_patch(Circle((cx + qx * r, y + qy * r), 0.19 * r, fc=COLONY_FC, ec=COLONY_EC, lw=0.25, zorder=2))
        else:
            if i < 2:
                ax.add_patch(Circle((cx, y), r, fc=GL.mix(COLONY_FC, 0.55 if i == 0 else 0.78, to=AGAR_FC), ec="none", zorder=2))
            ax.add_patch(Circle((cx, y), 0.2, fc=GL.mix(GL.LINE, 0.45, to=AGAR_FC), ec="none", zorder=3))


AGAR_FC, COLONY_FC, COLONY_EC = "#f1ebe0", "#d9c7a6", "#b09b78"      # pale agar; tan colonies (tints of the palette's dom_cupin)


def panel_a(ax, R):
    R.src("a", "(cartoon)", "assay design: experiments/ASSAY_PLAN.md section 1; strains.tsv; constructs.tsv; plate template",
          S + ":panel_a")
    import glyphs as GL
    W, Hh = _mm_canvas(ax)
    ys = [9.0, 16.5, 24.0]
    # the cell: chromosomal glnS1(ts) and pAM014 (araC, P_BAD -> test gene)
    cx0, cx1, cy, ctop, cbot = 1.0, 46.0, 16.5, 6.6, 26.6
    GL.capsule(ax, cx0, ctop, cx1, cbot)
    xs = np.linspace(5.0, 19.0, 80)
    yc = lambda x: cy - 1.0 + 0.8 * np.sin((x - 5.0) / 14.0 * 2.5 * np.pi)
    ax.plot(xs, yc(xs), color=GL.LINE, lw=0.8, zorder=2, solid_capstyle="round")
    _block_arrow(ax, 7.4, 16.4, yc(11.9), 3.0, ROUTE["GlnRS"], GL.LINE)
    ax.text(11.9, cy + 2.4, "$\\mathit{glnS1}$(ts)", fontsize=FS_TINY, ha="center", va="top", color=INK)
    px, py, pr = 31.5, cy + 0.7, 6.6
    ax.add_patch(Circle((px, py), pr, fc="white", ec=GL.LINE, lw=0.8, zorder=2))
    _arc_arrow(ax, px, py, pr, 66, -62, 1.5, PAL["metrsl"])            # test gene, clockwise from P_BAD
    _arc_arrow(ax, px, py, pr, 114, 198, 1.5, MID)                     # araC, divergent
    bx, by = _pt(px, py, pr, 86)                                       # P_BAD: bent arrow into the test gene
    ax.plot([bx, bx], [by, by - 1.7], color=INK, lw=0.6, zorder=4, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch((bx, by - 1.7), (bx + 2.3, by - 1.7), arrowstyle="-|>", mutation_scale=3.5, color=INK, lw=0.6,
                                 shrinkA=0, shrinkB=0, zorder=4))
    ax.text(px, py, "pAM014", fontsize=FS_TINY, ha="center", va="center", color=INK)
    ax.text(bx + 2.9, by - 1.7, "$P_{\\mathrm{BAD}}$", fontsize=FS_TINY, ha="left", va="center", color=INK)
    hx, hy = 17.0, 3.0                                                 # arabinose label outside the cell, arrow in to P_BAD
    ax.text(hx + 1.0, hy, "Arabinose", fontsize=FS_TINY, ha="right", va="center", color=INK)
    ax.add_patch(FancyArrowPatch((hx + 1.6, hy), (bx - 0.5, by - 2.0), arrowstyle="-|>", mutation_scale=4, color=GL.LINE, lw=0.6,
                                 connectionstyle="arc3,rad=-0.35", shrinkA=0.2, shrinkB=0.3, zorder=4))
    # who makes Gln-tRNA^Gln in each condition (the Fig 1A glyphs), and the spot read-out; the spot pitch takes up the rest of the width
    SC = 0.8
    labels = ["30 °C", "42 °C", "42 °C,\narabinose"]
    outcomes = ["Growth", "No growth", "Rescue?"]                       # the outcome under test
    xr = cx1 + 2.5 + max(text_mm(t, FS_SMALL) for l_ in labels for t in l_.split("\n"))
    GW = GL.TRNA_W * SC
    wp = max(GL.pill_w(t) for t in ("GlnRS(ts)", "MetRS-L"))
    a1, a2 = 3.6, 3.8                                                  # arrow run on each side of the pill; Gln-tRNA to strip
    xt = xr + 2.0 + GW / 2                                             # tRNA glyph
    xg = xt + GW / 2 + 0.6 + a1 + wp + a1 + 0.6 + GW / 2               # Gln-tRNA glyph
    xs0 = xg + GW / 2 + 0.6 + a2
    wo = max(text_mm(t, FS_SMALL) for t in outcomes)
    pitch = min(7.0, (W - 0.5 - wo - 1.8 - 0.6 - xs0) / NDIL)
    if pitch < 4.5:
        raise ValueError(f"panel a: spot pitch {pitch:.2f} mm < 4.5 mm in a {W:.1f} mm axes")
    r = 0.36 * pitch
    xo = xs0 + NDIL * pitch + 0.6 + 1.8
    C_30 = GL.mix(ROUTE["GlnRS"], 0.35, to=PAL["route_both"])          # as Fig 1A's direct route
    for i, (y, lab) in enumerate(zip(ys, labels)):
        off = i == 1
        col = PAL["metrsl"] if i == 2 else (MID if off else C_30)
        ax.text(xr, y, lab, fontsize=FS_SMALL, ha="right", va="center", multialignment="right", color=INK, linespacing=1.1)
        GL.trna(ax, xt, y, s=SC)
        GL.trna(ax, xg, y, s=SC, aa="Gln", faded=off)
        GL.grad_arrow(ax, xt + GW / 2 + 0.6, xg - GW / 2 - 0.6, y, col, dashed=off)
        if i == 2:
            GL.pill(ax, (xt + xg) / 2, y, "MetRS-L", METRSL_MID)
        else:
            GL.pill(ax, (xt + xg) / 2, y, "GlnRS(ts)", "white" if off else ROUTE["GlnRS"], ec=ROUTE_GENE if off else "none", dashed=off)
        GL.grad_arrow(ax, xg + GW / 2 + 0.6, xs0 - 0.6, y, col, dashed=off)
        _agar_strip(ax, xs0, y, grows=not off, pitch=pitch, r=r)
        ax.text(xo, y, outcomes[i], fontsize=FS_SMALL, ha="left", va="center", color=INK)
    for x_, t_ in ((xt, r"tRNA$^{\mathrm{Gln}}$"), (xg, r"Gln-tRNA$^{\mathrm{Gln}}$")):      # glyph names once, as column heads
        ax.text(x_, 1.2, t_, fontsize=FS_TINY, ha="center", va="center", color=INK)
    x_a, x_b = xs0 + 0.3 + 0.5 * pitch, xs0 + 0.3 + (NDIL - 0.5) * pitch
    ax.add_patch(Polygon([(x_a - 1.2, 2.9), (x_b + 1.2, 3.55), (x_a - 1.2, 4.2)], closed=True, fc=MID, ec="none"))
    ax.text((x_a + x_b) / 2, 1.2, "1:5 dilutions", fontsize=FS_TINY, ha="center", va="center", color=INK)


# ---------------------------------------------------------------- B: spot strips (one replicate)
def _strip_blocks(ax, blocks, strain, rep, lw_, x0=None, y0=10.0, bw=None, gaps=None, labels=True):
    """Draw 6 x 8 tile blocks (rows ROWS, columns 5^0..5^-7) side by side; returns (xs, bw, bh)."""
    w, h = ax_mm(ax)
    n = len(blocks)
    gaps = gaps or [0] + [1.6] * (n - 1)
    bw = bw or (w - lw_ - sum(gaps)) / n
    bh = bw * len(ROWS) / NDIL
    xs, x = [], lw_ if x0 is None else x0
    for g_ in gaps:
        x += g_; xs.append(x); x += bw
    if x > w + 1e-6 or y0 + bh > h + 1e-6:
        raise ValueError(f"blocks need {x:.1f} x {y0 + bh:.1f} mm, axes are {w:.1f} x {h:.1f} mm")
    for (c, t), x in zip(blocks, xs):
        ax.imshow(tile(strain, t, c, rep), extent=(x, x + bw, y0 + bh, y0), interpolation="lanczos", zorder=1)
        # white dividing lines: each tile is cut from its own place on the plate (constructs are columns on the plate, rows here)
        for j in range(1, NDIL):
            ax.plot([x + j * bw / NDIL] * 2, [y0, y0 + bh], color="white", lw=0.5, solid_capstyle="butt", zorder=2)
        for i in range(1, len(ROWS)):
            ax.plot([x, x + bw], [y0 + i * bh / len(ROWS)] * 2, color="white", lw=0.5, solid_capstyle="butt", zorder=2)
        ax.add_patch(Rectangle((x, y0), bw, bh, fc="none", ec=PAL["mid"], lw=0.3, zorder=3))
    if labels:
        for i, r in enumerate(ROWS):
            ax.text(lw_ - 1.2, y0 + (i + 0.5) * bh / len(ROWS), LABEL[r], fontsize=FS_TINY, ha="right", va="center", color=INK)
    return xs, bw, bh


def _wedge(ax, x, y, bw):
    c = bw / NDIL
    ax.add_patch(Polygon([(x + 0.3 * c, y), (x + (NDIL - 0.3) * c, y + 0.55), (x + 0.3 * c, y + 1.1)], closed=True, fc=PAL["mid"],
                         ec="none"))
    ax.text(x + 0.5 * c, y + 2.0, "5$^{0}$", fontsize=FS_TINY, ha="center", va="top", color=INK)
    ax.text(x + (NDIL - 0.5) * c, y + 2.0, "5$^{-7}$", fontsize=FS_TINY, ha="center", va="top", color=INK)


def panel_b(ax, R, lw_=31.0):
    d = spots()
    strain, rep = representative(d, R, "b")
    _mm_canvas(ax)
    y0 = 7.6
    xs, bw, bh = _strip_blocks(ax, B_CONDS, strain, rep, lw_, y0=y0, gaps=[0, 1.6, 1.6, 4.0])
    R.src("b", [f"{image_dir()}/tiles/{strain}_{t}_{c}_rep{rep}.png" for c, t in B_CONDS],
          f"tile blocks (rows {', '.join(ROWS)}; columns 5^0..5^-7), {strain} replicate {rep}", QUANT2 + " -> " + S + ":panel_b")
    R.src("b", f"{EXP}/{READ_H}h/spots.tsv", "rel_density, 42 C, V00-V13: the replicate closest to the median of the four",
          S + ":representative")
    ax.text((xs[0] + xs[2] + bw) / 2, 1.2, "42 °C", fontsize=FS_SMALL, ha="center", va="center", color=INK)
    ax.plot([xs[0], xs[2] + bw], [2.8, 2.8], color=INK, lw=0.5)
    ax.text(xs[3] + bw / 2, 1.2, "30 °C", fontsize=FS_SMALL, ha="center", va="center", color=INK)
    ax.plot([xs[3], xs[3] + bw], [2.8, 2.8], color=INK, lw=0.5)
    for x, (c, t) in zip(xs, B_CONDS):
        ax.text(x + bw / 2, 5.0, clabel(c), fontsize=FS_TINY, ha="center", va="center", color=INK)
    _wedge(ax, xs[0], y0 + bh + 1.0, bw)
    R.num("b", "shown", dict(strain=strain, replicate=rep, plates=[f"{strain}_{t}_{c}" for c, t in B_CONDS], read_h=int(READ_H),
                             spotted="2026-12-16"))


# ---------------------------------------------------------------- C, D: quantification across the four replicates
def _series(ax, x, ys_by_rep, k, ms=3.0):
    """Points per replicate and a line through their mean."""
    st = STY[k]
    mean = [np.mean(v) if len(v) else np.nan for v in ys_by_rep]
    ax.plot(x, mean, color=st["c"], lw=0.9, ls=st["ls"], zorder=3)
    for xi, v in zip(x, ys_by_rep):
        ax.plot([xi] * len(v), v, ls="", marker=st["m"], ms=ms, mfc=st["c"] if st["fill"] else "white", mec=st["c"], mew=0.7, zorder=4)
    return mean


def _key_handles(ref_label):
    hs = [Line2D([0], [0], color=PAL["mid"], lw=0.8, ls=(0, (1, 1.2)))]
    for k in NEG:
        st = STY[k]
        hs.append(Line2D([0], [0], color=st["c"], lw=0.9, ls=st["ls"], marker=st["m"], ms=3.0,
                         mfc=st["c"] if st["fill"] else "white", mec=st["c"], mew=0.7))
    return hs, [ref_label] + [LABEL[k] for k in NEG]


def _rel_axes(ax, top=1.25, bottom=-0.05):
    clean_ax(ax, grid_axis="y")
    ax.set_ylim(bottom, top); ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"])
    ax.axhline(1.0, color=PAL["mid"], lw=0.8, ls=(0, (1, 1.2)), zorder=2)
    ax.tick_params(labelsize=FS_TINY)


def _dil_ticks(ax):
    ax.set_xticks(range(NDIL))
    ax.set_xticklabels([f"5$^{{{-i}}}$" if i else "5$^{0}$" for i in range(NDIL)], fontsize=FS_TINY)
    ax.set_xlim(-0.4, NDIL - 0.6)


def _profile(ax, d, cond, temp="42C", ms=2.6):
    x = d[(d.temp == temp) & (d.condition == cond)]
    tab = {}
    for k in NEG:
        y = x[x.construct == k].set_index(["strain", "replicate", "dil_index"]).rel_density
        v = [[float(y[(s_, r_, i)]) for s_, r_ in REPS] for i in range(NDIL)]     # replicate order = REPS (as in D)
        _series(ax, range(NDIL), v, k, ms=ms)
        tab[k] = v
    return tab


def panel_c(ax, R):
    d = spots()
    R.src("c", f"{EXP}/{READ_H}h/spots.tsv", f"42 C, {C_COND}, all four replicates; rel_density per dilution", QUANT2 + " -> " + S + ":panel_c")
    x = d[(d.temp == "42C") & (d.condition == C_COND) & d.construct.isin(NEG)]
    # every point drawn (image audit 2026-12-21): the axis extends below the lowest background-level value
    _rel_axes(ax, top=max(1.25, float(x.rel_density.max()) + 0.08), bottom=min(-0.05, float(x.rel_density.min()) - 0.04))
    tab = _profile(ax, d, C_COND)
    for k, v in tab.items():
        R.num("c", k, {f"5^-{i}": [round(a, 3) for a in vi] for i, vi in enumerate(v)})
    _dil_ticks(ax)
    ax.set_xlabel("Dilution", fontsize=FS_SMALL, labelpad=1.5)
    ax.set_ylabel("Spot density relative to\n$\\mathit{E.\\ coli}$ GlnRS", fontsize=FS_SMALL, labelpad=2)
    panel_title(ax, f"42 °C, {CNAME[C_COND]}", dx_mm=9)
    m = x[x.construct.isin(METRSL)]
    c = x[x.construct.isin(CTRL)]
    rg = lambda y: [round(float(y.rel_density.min()), 2), round(float(y.rel_density.max()), 2)]
    R.num("c", "summary", dict(
        condition=C_COND, n_replicates=int(x.groupby(["strain", "replicate"]).ngroups), replicates=[f"{s_} rep{r_}" for s_, r_ in REPS],
        metrsl_5_0_to_5_1=rg(m[m.dil_index <= 1]), metrsl_5_2=rg(m[m.dil_index == 2]),
        metrsl_5_2_dense=int((m[m.dil_index == 2].rel_density >= DENSE).sum()), metrsl_5_2_n=int((m.dil_index == 2).sum()),
        metrsl_5_3_on_max=round(float(m[m.dil_index >= 3].rel_density.max()), 2),
        controls_5_0=[round(float(c[c.dil_index == 0].rel_density.min()), 2), round(float(c[c.dil_index == 0].rel_density.max()), 2)],
        controls_5_1_on_max=round(float(c[c.dil_index >= 1].rel_density.max()), 2)))


def dense_counts(d, thr=DENSE, temp="42C"):
    """Spots per (condition, construct, strain, replicate) with rel_density >= thr."""
    x = d[d.temp == temp]
    return (x.rel_density >= thr).groupby([x.condition, x.construct, x.strain, x.replicate]).sum()


def panel_d(ax, R):
    d = spots()
    R.src("d", f"{EXP}/{READ_H}h/spots.tsv", f"42 C; spots with rel_density >= {DENSE} per construct, condition and replicate",
          QUANT2 + " -> " + S + ":panel_d")
    cnt = dense_counts(d)
    clean_ax(ax, grid_axis="y")
    ax.set_ylim(0, NDIL + 1.0); ax.set_yticks([0, 2, 4, 6, 8])
    ax.axhline(NDIL, color=PAL["mid"], lw=0.8, ls=(0, (1, 1.2)), zorder=2)
    ax.text(len(CONDS) - 0.55, NDIL + 0.15, LABEL["V14"], fontsize=FS_TINY, ha="right", va="bottom", color=INK)   # direct label
    ax.tick_params(labelsize=FS_TINY)
    # grouped bars (mean of the four replicates) with the replicate values as dots; tied values sit side by side
    bw, step = 0.14, 0.16
    off = dict(zip(NEG, (np.arange(len(NEG)) - (len(NEG) - 1) / 2) * step))
    vals = {}
    for k in NEG:
        st = STY[k]
        vals[k] = {c: [int(cnt[(c, k, s_, r_)]) for s_, r_ in REPS] for c in CONDS}
        for gi, c in enumerate(CONDS):
            v = vals[k][c]
            xb = gi + off[k]
            ax.bar(xb, np.mean(v), width=bw, color=st["c"] if st["fill"] else "white", alpha=0.45 if st["fill"] else 1.0,
                   ec="none", zorder=3)
            ax.bar(xb, np.mean(v), width=bw, fc="none", ec=st["c"], lw=0.6, ls="-" if st["fill"] else (0, (1.6, 1.0)), zorder=3)
            for val in sorted(set(v)):
                n_ = v.count(val)
                for j in range(n_):
                    ax.plot(xb + (j - (n_ - 1) / 2) * 0.042, val, ls="", marker=st["m"], ms=2.4, mfc=st["c"] if st["fill"] else "white",
                            mec="white" if st["fill"] else st["c"], mew=0.3 if st["fill"] else 0.6, zorder=4, clip_on=False)
    ax.set_xticks(range(len(CONDS))); ax.set_xticklabels(CTICK, fontsize=FS_TINY)
    ax.set_xlim(-0.5, len(CONDS) - 0.5)
    ax.set_xlabel("Arabinose (%)", fontsize=FS_SMALL, labelpad=1.5)
    ax.set_ylabel("Dense spots (of 8)", fontsize=FS_SMALL, labelpad=2)
    panel_title(ax, "42 °C", dx_mm=4)
    hs, ls_ = [], []
    for k in NEG:
        st = STY[k]
        bar = Rectangle((0, 0), 1, 1, fc=st["c"] if st["fill"] else "white", alpha=0.45 if st["fill"] else 1.0, ec="none")
        edge = Rectangle((0, 0), 1, 1, fc="none", ec=st["c"], lw=0.6, ls="-" if st["fill"] else (0, (1.6, 1.0)))
        dot = Line2D([0], [0], ls="", marker=st["m"], ms=2.6, mfc=st["c"] if st["fill"] else "white",
                     mec="white" if st["fill"] else st["c"], mew=0.3 if st["fill"] else 0.6)
        hs.append((bar, edge, dot)); ls_.append(LABEL[k])
    ax.legend(hs, ls_, handler_map={tuple: HandlerTuple(ndivide=1)}, loc="upper left", bbox_to_anchor=(0.02, 0.84), ncol=2,
              frameon=False, fontsize=FS_TINY, handlelength=1.4, handleheight=1.0, handletextpad=0.6, borderaxespad=0,
              labelspacing=0.45, columnspacing=1.6)
    for k in NEG:
        R.num("d", k, {c: vals[k][c] for c in CONDS})
    v14 = {c: [int(cnt[(c, "V14", s, r)]) for s, r in REPS] for c in CONDS}
    R.num("d", "V14", v14)
    rob = {}
    for thr in (0.3, 0.7):
        ct = dense_counts(d, thr)
        rob[str(thr)] = {g: {c: sorted({int(ct[(c, k, s, r)]) for k in ks for s, r in REPS}) for c in CONDS}
                         for g, ks in (("metrsl", METRSL), ("controls", CTRL))}
        rob[str(thr)]["V14"] = sorted({int(ct[(c, "V14", s, r)]) for c in CONDS for s, r in REPS})
    on = lambda ks, cs: sorted({a for k in ks for c in cs for a in vals[k][c]})
    R.num("d", "summary", dict(
        threshold=DENSE, replicates=[f"{s} rep{r}" for s, r in REPS],
        metrsl_induced=on(METRSL, ["0.02pct_Ara", "0.2pct_Ara"]), metrsl_off=on(METRSL, ["0.2pct_Glc", "0pct_Ara", "0.002pct_Ara"]),
        controls_arabinose=on(CTRL, ARA), controls_glucose=on(CTRL, ["0.2pct_Glc"]), vector_all=on(["V00"], CONDS),
        v14_all=sorted({a for v in v14.values() for a in v}), robustness=rob, bar="mean of the four replicates", dots="replicates"))


def LAYOUT():
    """Fig 4 (2026-12-17): A cartoon (full width), B spot strips (full width), C dilution profile | D dense spots by condition + key.
    2026-12-21: the 171.9 mm letter text width (the spot blocks and the cartoon's spot pitch follow the width)."""
    H = 116.5                                    # 2.5 mm more space between A and B
    L = {"a": (0, 3.5, 171.9, 27.5), "b": (0, 35.5, 171.6, 38.5), "c": (20, 81.5, 56, 27), "d": (92, 81.5, 79.9, 27)}
    letters = {"a": (0, 1.5), "b": (0, 33), "c": (0, 74.5), "d": (82, 74.5)}
    funcs = {"a": panel_a, "b": lambda ax, R: panel_b(ax, R, lw_=35.0), "c": panel_c, "d": panel_d}
    return H, L, letters, funcs


# ---------------------------------------------------------------- ED (ED_SPOTS): replicate experiment, every plate
def _every_plate(ax, R, panel, temp, geom=(31.0, 25.0, 1.5, 3.4, 1.6)):
    """geom: (label column, block width, block gap, replicate-title band, gap between replicates), mm."""
    _mm_canvas(ax)
    lw_, bw, gx, rh, gy = geom
    blocks = [(c, temp) for c in CONDS]
    xs0 = [lw_ + i * (bw + gx) for i in range(5)]
    y = 6.0
    for x_, l in zip(xs0, CTICK):
        ax.text(x_ + bw / 2, y - 1.4, l, fontsize=FS_TINY, ha="center", va="bottom", color=INK)
    ax.text((xs0[1] + xs0[4] + bw) / 2, 0.9, "Arabinose (%)", fontsize=FS_TINY, ha="center", va="center", color=INK)
    ax.plot([xs0[1], xs0[4] + bw], [2.4, 2.4], color=INK, lw=0.4)
    ax.text(6.0, 2.0, f"{temp[:2]} °C", fontsize=FS_SMALL, ha="left", va="center", color=INK)
    used = []
    for s, r in REPS:
        ax.text(lw_, y + rh - 0.9, f"{s}, replicate {r}", fontsize=FS_TINY, ha="left", va="bottom", color=INK)
        xs, _, bh = _strip_blocks(ax, blocks, s, r, lw_, y0=y + rh, bw=bw, gaps=[0] + [gx] * 4)
        used += [f"{image_dir()}/tiles/{s}_{temp}_{c}_rep{r}.png" for c in CONDS]
        y += rh + bh + gy
    R.src(panel, used, f"tile blocks, {temp}, every plate and replicate (rows {', '.join(ROWS)}; columns 5^0..5^-7)",
          QUANT2 + " -> " + S + ":_every_plate")


ED_PLATE_GEOM = (35.0, 24.5, 3.0, 3.0, 1.2)        # 2026-12-21: 171.9 mm letter width, the longer V03 label


def ed_panel_a(ax, R):
    _every_plate(ax, R, "a", "42C", geom=ED_PLATE_GEOM)
    d = spots()
    meta = json.load(open(f"{EXP}/{READ_H}h/meta.json"))["plates"]
    R.src("a", f"{EXP}/{READ_H}h/meta.json", "per-plate grid fit (homography residual, V14 spots found, points fitted)", QUANT2)
    R.num("a", "grid_fit", dict(n_plates=len(meta), resid_px=[round(min(m["fit_resid_px"] for m in meta.values()), 2),
                                                                  round(max(m["fit_resid_px"] for m in meta.values()), 2)],
                                pitch_px=[round(float(d.pitch_px.min()), 1), round(float(d.pitch_px.max()), 1)]))
    R.num("a", "photos", dict(n_photos=21, n_plates=20, duplicate="2026-12-17 07.29.19.jpg (second photo of AB4135 42 C 0.002% arabinose)",
                              read_h=int(READ_H), spotted="2026-12-16 09:30", imaged="2026-12-17 07:17-07:29"))


def ed_panel_b(ax, R):
    _every_plate(ax, R, "b", "30C", geom=ED_PLATE_GEOM)


def ED_LAYOUT():
    H = 201
    L = {"a": (0, 4, 171.9, 96), "b": (0, 104, 171.9, 96)}
    letters = {"a": (0, 0), "b": (0, 100)}
    funcs = {"a": ed_panel_a, "b": ed_panel_b}
    return H, L, letters, funcs


# ---------------------------------------------------------------- ED (ED_SPOTS_Q): replicate experiment, quantification
def edq_panel_a(axs, R):
    """Dilution profiles at 42 C, one small axes per condition, all four replicates."""
    d = spots()
    R.src("a", f"{EXP}/{READ_H}h/spots.tsv", "42 C, every condition, all four replicates; rel_density per dilution", QUANT2 + " -> " + S + ":edq_panel_a")
    top = max(1.25, float(d[(d.temp == "42C") & d.construct.isin(NEG)].rel_density.max()) + 0.08)
    bot = min(-0.05, float(d[(d.temp == "42C") & d.construct.isin(NEG)].rel_density.min()) - 0.04)   # every point drawn
    for i, (ax, c) in enumerate(zip(axs, CONDS)):
        _rel_axes(ax, top=top, bottom=bot)
        _profile(ax, d, c, ms=2.2)
        ax.set_xticks(range(NDIL)); ax.set_xticklabels(["5$^{0}$"] + [""] * (NDIL - 2) + ["5$^{-7}$"], fontsize=FS_TINY)
        ax.set_xlim(-0.4, NDIL - 0.6)
        ax.set_title(clabel(c), fontsize=FS_SMALL, color=INK, pad=3)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Spot density relative to\n$\\mathit{E.\\ coli}$ GlnRS", fontsize=FS_SMALL, labelpad=2)
    hs, ls_ = _key_handles(LABEL["V14"] + " (= 1)")
    axs[-1].legend(hs, ls_, loc="upper left", bbox_to_anchor=(1.08, 1.02), frameon=False, fontsize=FS_TINY, handlelength=2.2,
                   handletextpad=0.6, borderaxespad=0, labelspacing=0.55)
    x = d[(d.temp == "42C") & d.construct.isin(NEG)]
    rng = lambda y: [round(float(y.rel_density.min()), 2), round(float(y.rel_density.max()), 2)]
    R.num("a", "spot_5_0_by_condition", {c: dict(metrsl=rng(x[(x.condition == c) & x.construct.isin(METRSL) & (x.dil_index == 0)]),
                                                  controls=rng(x[(x.condition == c) & x.construct.isin(CTRL) & (x.dil_index == 0)]))
                                         for c in CONDS})


def edq_panel_b(ax, R):
    """30 C: relative density of every spot, per construct (all conditions, replicates and dilutions)."""
    d = spots()
    R.src("b", f"{EXP}/{READ_H}h/spots.tsv", "30 C, every spot of V00-V03 and V13; rel_density", QUANT2 + " -> " + S + ":edq_panel_b")
    x = d[(d.temp == "30C") & d.construct.isin(NEG)]
    clean_ax(ax, grid_axis="y")
    data = [x[x.construct == k].rel_density.values for k in NEG]
    bp = ax.boxplot(data, positions=range(len(NEG)), widths=0.55, showfliers=True, patch_artist=True,
                    medianprops=dict(color=INK, lw=0.8), whiskerprops=dict(color=DARK, lw=0.6), capprops=dict(color=DARK, lw=0.6),
                    flierprops=dict(marker="o", ms=1.6, mfc=PAL["mid"], mec="none"))
    for patch in bp["boxes"]:
        patch.set(facecolor=PAL["light"], edgecolor=DARK, lw=0.6)
    ax.axhline(1.0, color=PAL["mid"], lw=0.8, ls=(0, (1, 1.2)), zorder=0)
    ax.set_xticks(range(len(NEG))); ax.set_xticklabels([LABEL[k] for k in NEG], rotation=35, ha="right", fontsize=FS_TINY)
    ax.tick_params(labelsize=FS_TINY)
    ax.set_ylabel("Spot density relative to\n$\\mathit{E.\\ coli}$ GlnRS", fontsize=FS_SMALL, labelpad=2)
    panel_title(ax, "30 °C, every spot", dx_mm=9)
    q = x.groupby("construct").rel_density.quantile([0.25, 0.5, 0.75]).unstack()
    R.num("b", "quartiles", {k: [round(float(q.loc[k, a]), 2) for a in (0.25, 0.5, 0.75)] for k in NEG})
    R.num("b", "range", [round(float(x.rel_density.min()), 2), round(float(x.rel_density.max()), 2)])
    R.num("b", "n_per_construct", int(len(x) / len(NEG)))


def edq_panel_c(ax, R):
    """The normaliser: E. coli GlnRS spot density, replicate 1 (first column) vs replicate 2 (centre column), every plate and dilution."""
    d = spots()
    R.src("c", f"{EXP}/{READ_H}h/spots.tsv", "V14 density, replicate 1 vs replicate 2, every plate and dilution", QUANT2 + " -> " + S + ":edq_panel_c")
    v = d[d.construct == "V14"].pivot_table(index=["plate", "temp", "dil_index"], columns="replicate", values="density").reset_index()
    clean_ax(ax)
    lim = (0, float(np.ceil(v[[1, 2]].values.max() / 10) * 10 + 5))
    ax.plot(lim, lim, color=PAL["mid"], lw=0.6, ls=(0, (1, 1.2)), zorder=1)
    for t, fc in (("30C", PAL["mid2"]), ("42C", PAL["dark"])):
        y = v[v.temp == t]
        ax.scatter(y[2], y[1], s=7, fc=fc, ec=PAL["dark"] if t == "30C" else "none", lw=0.3, zorder=2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.tick_params(labelsize=FS_TINY)
    ax.set_xlabel("Replicate 2", fontsize=FS_SMALL, labelpad=1.5)
    ax.set_ylabel("Replicate 1", fontsize=FS_SMALL, labelpad=1.5)
    panel_title(ax, "$\\mathit{E.\\ coli}$ GlnRS spot density", dx_mm=7)
    hs = [Line2D([0], [0], ls="", marker="o", ms=2.6, mfc=PAL["mid2"], mec=PAL["dark"], mew=0.3),
          Line2D([0], [0], ls="", marker="o", ms=2.6, mfc=PAL["dark"], mec="none")]
    ax.legend(hs, ["30 °C", "42 °C"], loc="lower right", frameon=False, fontsize=FS_TINY, handletextpad=0.3, borderaxespad=0.2)
    pl = d[d.construct == "V14"].groupby(["plate", "replicate"]).density.median().unstack()
    ratio = pl[1] / pl[2]
    R.num("c", "v14_rep1_over_rep2_median_per_plate", dict(range=[round(float(ratio.min()), 2), round(float(ratio.max()), 2)],
                                                          n_plates=int(len(ratio)), n_below_1=int((ratio < 1).sum())))
    oth = d[d.construct.isin(NEG) & (d.temp == "30C")].groupby(["plate", "replicate"]).density.median().unstack()   # 30 C: all grow
    r2 = oth[1] / oth[2]
    R.num("c", "other_constructs_rep1_over_rep2_median_per_plate_30C", dict(range=[round(float(r2.min()), 2), round(float(r2.max()), 2)],
                                                                            n_plates=int(len(r2))))


def edq_panel_d(ax, R):
    """Strain agreement: AB4143 vs AB4135, relative density of every matched spot of V00-V03 and V13 at 42 C."""
    d = spots()
    R.src("d", f"{EXP}/{READ_H}h/spots.tsv", "42 C, V00-V03 and V13; AB4143 vs AB4135 rel_density matched on condition, construct, "
          "replicate and dilution", QUANT2 + " -> " + S + ":edq_panel_d")
    x = d[(d.temp == "42C") & d.construct.isin(NEG)]
    p = x.pivot_table(index=["condition", "construct", "replicate", "dil_index"], columns="strain", values="rel_density").reset_index()
    clean_ax(ax)
    top = max(1.25, float(np.nanmax(p[STRAINS].values)) + 0.08)
    lo = min(-0.08, float(np.nanmin(p[STRAINS].values)) - 0.04)            # every point drawn (image audit 2026-12-21)
    ax.plot([lo, top], [lo, top], color=PAL["mid"], lw=0.6, ls=(0, (1, 1.2)), zorder=1)
    m = p.construct.isin(METRSL) & p.condition.isin(["0.02pct_Ara", "0.2pct_Ara"])
    ax.scatter(p.loc[~m, "AB4135"], p.loc[~m, "AB4143"], s=7, fc=PAL["mid2"], ec=PAL["dark"], lw=0.3, zorder=2)
    ax.scatter(p.loc[m, "AB4135"], p.loc[m, "AB4143"], s=8, fc=PAL["metrsl"], ec="none", zorder=3)
    ax.set_xlim(lo, top); ax.set_ylim(lo, top)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
    ax.tick_params(labelsize=FS_TINY)
    ax.set_xlabel("AB4135", fontsize=FS_SMALL, labelpad=1.5)
    ax.set_ylabel("AB4143", fontsize=FS_SMALL, labelpad=1.5)
    panel_title(ax, "Relative spot density, 42 °C", dx_mm=7)
    hs = [Line2D([0], [0], ls="", marker="o", ms=2.6, mfc=PAL["metrsl"], mec="none"),
          Line2D([0], [0], ls="", marker="o", ms=2.6, mfc=PAL["mid2"], mec=PAL["dark"], mew=0.3)]
    ax.legend(hs, ["MetRS-L,\n0.02 and 0.2% arabinose", "All other spots"], loc="upper left", bbox_to_anchor=(1.04, 1.0), frameon=False,
              fontsize=FS_TINY, handletextpad=0.3, borderaxespad=0, labelspacing=0.7)
    r = np.corrcoef(p.AB4143, p.AB4135)[0, 1]
    R.num("d", "pearson_r", round(float(r), 3))
    R.num("d", "n_points", int(len(p)))
    R.num("d", "median_abs_diff", round(float((p.AB4143 - p.AB4135).abs().median()), 3))


GLNRS_STY = dict(c=PAL["ink"], m="x", fill=True, ls=(0, (1, 1.2)))      # E. coli GlnRS as a series (normalization-free panel)


def edq_panel_e(axs, R):
    """2026-12-21 (external review): normalization-free check. Absolute spot density (not relative to E. coli GlnRS) at 42 C for E. coli
    GlnRS and the five other constructs at the two densest dilutions (5^0, 5^-1), one axes per medium; points, the four replicates;
    lines, their mean. Registers, per medium and replicate, whether both MetRS-L constructs (FLAG and untagged) are denser than all three
    negative controls (vector, catalytic mutant, canonical MetRS) at both dilutions (k of 4 replicates)."""
    d = spots()
    R.src("e", f"{EXP}/{READ_H}h/spots.tsv", "42 C, dil_index 0 and 1, all six constructs incl. E. coli GlnRS (V14), all four replicates; "
          "density (absolute spot density, not relative to GlnRS)", QUANT2 + " -> " + S + ":edq_panel_e")
    x = d[(d.temp == "42C") & d.dil_index.isin([0, 1])]
    if len(x) != len(CONDS) * 6 * len(REPS) * 2:
        raise ValueError(f"S8E: {len(x)} spots at 42 C, dilutions 5^0 and 5^-1; expected {len(CONDS) * 6 * len(REPS) * 2}")
    den = x.set_index(["condition", "construct", "strain", "replicate", "dil_index"]).density
    top = float(x.density.max()) * 1.08
    res = {}
    for i, (ax, c) in enumerate(zip(axs, CONDS)):
        clean_ax(ax, grid_axis="y")
        for k in ["V14"] + NEG:
            st = GLNRS_STY if k == "V14" else STY[k]
            v = [[float(den[(c, k, s_, r_, j)]) for s_, r_ in REPS] for j in (0, 1)]
            mean = [np.mean(vv) for vv in v]
            ax.plot([0, 1], mean, color=st["c"], lw=0.9, ls=st["ls"], zorder=3)
            for j, vv in enumerate(v):
                ax.plot([j] * len(vv), vv, ls="", marker=st["m"], ms=2.2, mfc=st["c"] if st["fill"] else "white", mec=st["c"], mew=0.7, zorder=4)
        byrep = {}
        for s_, r_ in REPS:
            ok = all(min(den[(c, m_, s_, r_, j)] for m_ in METRSL) > max(den[(c, n_, s_, r_, j)] for n_ in CTRL) for j in (0, 1))
            byrep[f"{s_} rep{r_}"] = bool(ok)
        res[c] = dict(k=int(sum(byrep.values())), n=len(byrep), by_replicate=byrep)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["5$^{0}$", "5$^{-1}$"], fontsize=FS_TINY); ax.set_xlim(-0.4, 1.4)
        ax.set_ylim(0, top); ax.tick_params(labelsize=FS_TINY)
        ax.set_title(clabel(c), fontsize=FS_SMALL, color=INK, pad=3)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Spot density\n(not normalized)", fontsize=FS_SMALL, labelpad=2)
    axs[-1].legend([Line2D([0], [0], color=GLNRS_STY["c"], lw=0.9, ls=GLNRS_STY["ls"], marker="x", ms=2.6, mew=0.7)],
                   [LABEL["V14"]], loc="upper left", bbox_to_anchor=(1.08, 1.02), frameon=False, fontsize=FS_TINY, handlelength=2.2,
                   handletextpad=0.6, borderaxespad=0)
    R.num("e", "metrsl_above_all_controls_5_0_and_5_1", res)
    R.num("e", "rule", "both MetRS-L constructs (V01, V02) denser than each of vector, catalytic mutant and canonical MetRS (V00, V03, V13) at "
          "5^0 and at 5^-1, 42 C, absolute density, per replicate")


def EDQ_LAYOUT():
    H = 149          # 2026-12-21: 171.9 mm letter width; restructure 2026-12-21: + E, the normalization-free absolute densities
    w, g = 20.0, 2.2
    L = {"a": [(19 + i * (w + g), 9, w, 30) for i in range(5)], "b": (21, 57, 32, 24), "c": (69, 57, 28, 28), "d": (113, 57, 28, 28),
         "e": [(19 + i * (w + g), 113, w, 28) for i in range(5)]}
    letters = {"a": (0, 0), "b": (0, 49), "c": (57, 49), "d": (102, 49), "e": (0, 104)}
    funcs = {"a": edq_panel_a, "b": edq_panel_b, "c": edq_panel_c, "d": edq_panel_d, "e": edq_panel_e}
    return H, L, letters, funcs


# ---------------------------------------------------------------- ED (ED_SPOTS_1): the first experiment (AB4143, 2026-12-11)
def first_spots():
    d = pd.read_csv(f"{SPOT1}/spots.tsv", sep="\t")
    if len(d) != 720:
        raise ValueError(f"spots.tsv: {len(d)} rows, expected 720 (10 plates x 72 spots)")
    return d


def first_affected(d, R=None, panel=None):
    """(condition, replicate) halves at 42 C where the five non-GlnRS constructs grow far down the series: median relative density
    of their 10^-2 to 10^-5 spots > 0.25 while the other replicate of the same plate is < 0.15. Must equal AFFECTED."""
    x = d[(d.temp == "42C") & d.construct.isin(NEG) & (d.dil_index >= 2) & ~d.excluded]
    med = x.groupby(["condition", "replicate"]).rel_density_vs_V14.median()
    flag = {(c, r) for (c, r), v in med.items() if v > 0.25 and med[(c, 3 - r)] < 0.15}
    if flag != AFFECTED:
        raise ValueError(f"affected replicate halves recomputed {sorted(flag)} != AFFECTED {sorted(AFFECTED)}; medians {med.round(3).to_dict()}")
    if R is not None:
        R.num(panel, "late_spot_median_rel_density_42C", {f"{c} rep{r}": round(float(v), 3) for (c, r), v in med.items()})
        R.num(panel, "affected_halves_42C", [f"{c} rep{r}" for c, r in sorted(flag)])
    return flag


def first_crop(plate, rep):
    return np.asarray(Image.open(f"{SPOT1}/crops/{plate}_rep{rep}.png").convert("RGB"))


def ed1_panel_a(ax, R, geom=(34.0, 27.0, 2.0, 3.0, 9.0), rot_group=False):
    """geom: (label column, block size, block gap, row gap, top), mm; rot_group: the '30 °C, replicate 1' group labels set vertically at
    the left edge (2026-12-21: the row labels need the label column's width)."""
    d = first_spots()
    flag = first_affected(d, R, "a")
    R.num("a", "experiment", dict(strain="AB4143", spotted="2026-12-11", series="10-fold, 10^0 to 10^-5", n_plates=10,
                                  replicates="two cultures, one per plate half"))
    w, h = _mm_canvas(ax)
    lw_, bs, gx, gy, y0 = geom
    xs = [lw_ + i * (bs + gx) for i in range(5)]
    if xs[-1] + bs > w + 1e-6:
        raise ValueError(f"ED first experiment A: blocks need {xs[-1] + bs:.1f} mm, axes are {w:.1f} mm")
    rows = [("30C", 1), ("30C", 2), ("42C", 1), ("42C", 2)]
    used = []
    for j, (t, rep) in enumerate(rows):
        y = y0 + j * (bs + gy) + (2.5 if t == "42C" else 0)
        for c, x in zip(CONDS, xs):
            plate = f"{PLATE1[c]}_{t}"
            ax.imshow(first_crop(plate, rep), extent=(x, x + bs, y + bs, y), interpolation="lanczos", zorder=1)
            ax.add_patch(Rectangle((x, y), bs, bs, fc="none", ec=PAL["mid"], lw=0.3, zorder=2))
            if t == "42C" and (c, rep) in flag:
                ax.add_patch(Rectangle((x - 0.6, y - 0.6), bs + 1.2, bs + 1.2, fc="none", ec=INK, lw=0.7, ls=(0, (2.0, 1.2)), zorder=3))
            used.append(f"{SPOT1}/crops/{plate}_rep{rep}.png")
        for i, r in enumerate(ROWS):
            ax.text(lw_ - 1.2, y + (i + 0.5) * bs / 6, LABEL[r], fontsize=FS_TINY, ha="right", va="center", color=INK)
        if rot_group:
            ax.text(1.0, y + bs / 2, f"{t[:2]} °C, replicate {rep}", fontsize=FS_SMALL, ha="left", va="center", rotation=90, color=INK)
        else:
            ax.text(1.0, y + bs / 2, f"{t[:2]} °C\nreplicate {rep}", fontsize=FS_SMALL, ha="left", va="center", linespacing=1.15, color=INK)
    for x, l in zip(xs, CTICK):
        ax.text(x + bs / 2, y0 - 1.6, l, fontsize=FS_TINY, ha="center", va="bottom", color=INK)
    ax.text((xs[1] + xs[4] + bs) / 2, 1.4, "Arabinose (%)", fontsize=FS_TINY, ha="center", va="center", color=INK)
    ax.plot([xs[1], xs[4] + bs], [3.0, 3.0], color=INK, lw=0.4)
    R.src("a", used, "aligned 6 x 6 blocks, every plate and replicate (rows V14, V00-V03, V13; columns 10^0..10^-5)", QUANT1 + " -> " + S + ":ed1_panel_a")
    R.src("a", f"{SPOT1}/spots.tsv", "excluded spot (crossed out on the plate) and the affected-half check", S + ":first_affected")
    # spot footprint by half
    fp = pd.read_csv(f"{SPOT1}/spot_size_by_half.tsv", sep="\t")
    R.src("a", f"{SPOT1}/spot_size_by_half.tsv", "E. coli GlnRS (V14) spot footprint: equivalent diameter / local spacing, median per plate half",
          f"{RELEASE}/experiments/src/spot_size_by_half.py -> " + S + ":ed1_panel_a")
    m = fp[fp.construct == "V14"].groupby(["plate", "replicate"]).eq_diam_rel.median().unstack()
    ratio = m[1] / m[2]
    aff_pl = [f"{PLATE1[c]}_42C" for c, _ in sorted(flag)]
    oth = ratio.drop(aff_pl)
    R.num("a", "v14_footprint_ratio_rep1_over_rep2", dict(affected={p_: round(float(ratio[p_]), 3) for p_ in aff_pl},
                                                         others=[round(float(oth.min()), 3), round(float(oth.max()), 3)],
                                                         n_plates=int(len(ratio)), n_rep1_smaller=int((ratio < 1).sum())))
    ex = d[d.excluded]
    R.num("a", "excluded_spots", [f"{r.temp[:2]} °C {CNAME[r.condition]} plate, replicate {r.replicate}, "
                                  f"{'FLAG–MetRS-L dead' if r.construct == 'V03' else LABEL[r.construct]}, 10^−{r.dil_index}"
                                  for r in ex.itertuples()])          # V03 as first registered (numbers_ed9 unchanged by the 2026-12-21 label)


def ed1_panel_b(ax, R, dil=1):
    """First experiment: density of the 10^-1 spot at 42 C on glucose and across the arabinose titration (unaffected halves)."""
    d = first_spots()
    flag = first_affected(d)
    x = d[(d.temp == "42C") & (d.dil_index == dil) & ~d.excluded]
    R.src("b", f"{SPOT1}/spots.tsv", f"42 C, 10^-{dil} spot, rel_density_vs_V14; replicate halves {sorted(flag)} left out", QUANT1 + " -> " + S + ":ed1_panel_b")
    _rel_axes(ax)
    vals = {}
    for k in NEG:
        v = []
        for c in CONDS:
            y = x[(x.construct == k) & (x.condition == c)]
            v.append([float(r.rel_density_vs_V14) for r in y.itertuples() if (c, r.replicate) not in flag])
        vals[k] = v
        _series(ax, range(len(CONDS)), v, k)
        R.num("b", k, {c: [round(a, 3) for a in vi] for c, vi in zip(CONDS, v)})
    ax.set_xticks(range(5)); ax.set_xticklabels(CTICK, fontsize=FS_TINY)
    ax.set_xlim(-0.4, 4.4)
    ax.set_xlabel("Arabinose (%)", fontsize=FS_SMALL, labelpad=1.5)
    ax.set_ylabel("Spot density relative to\n$\\mathit{E.\\ coli}$ GlnRS", fontsize=FS_SMALL, labelpad=2)
    panel_title(ax, f"42 °C, 10$^{{{-dil}}}$ spot", dx_mm=9)
    hs, ls_ = _key_handles(LABEL["V14"] + " (= 1)")
    ax.legend(hs, ls_, loc="upper left", bbox_to_anchor=(1.03, 1.02), frameon=False, fontsize=FS_TINY, handlelength=2.2,
              handletextpad=0.6, borderaxespad=0, labelspacing=0.55)
    on = lambda ks, cs: [a for k in ks for c in cs for a in vals[k][CONDS.index(c)]]
    rng = lambda a: [round(min(a), 2), round(max(a), 2)]
    R.num("b", "summary", dict(
        dilution=f"1e-{dil}",
        metrsl_arabinose=rng(on(METRSL, ARA)), controls_arabinose=rng(on(CTRL, ARA)), vector_arabinose=rng(on(["V00"], ARA)),
        dead_arabinose=rng(on(["V03"], ARA)), canonical_arabinose=rng(on(["V13"], ARA)),
        all_off=rng(on(NEG, ["0.2pct_Glc", "0pct_Ara"])), n_values=dict((c, len(vals["V01"][i])) for i, c in enumerate(CONDS))))
    x2 = d[(d.temp == "42C") & (d.dil_index == 2) & ~d.excluded]

    def rng2(ks):
        a = [float(r.rel_density_vs_V14) for r in x2.itertuples() if r.construct in ks and r.condition in ARA and (r.condition, r.replicate) not in flag]
        return [round(min(a), 2), round(max(a), 2)]
    R.num("b", "spot_1e-2_arabinose", dict(metrsl=rng2(METRSL), vector=rng2(["V00"]), dead_and_canonical=rng2(["V03", "V13"])))


def ed1_panel_c(ax, R):
    """First experiment: replicate 1 vs replicate 2, relative density of every spot of the five non-GlnRS constructs at 42 C."""
    d = first_spots()
    flag = first_affected(d)
    x = d[(d.temp == "42C") & d.construct.isin(NEG) & ~d.excluded]
    p = x.pivot_table(index=["condition", "construct", "dil_index"], columns="replicate", values="rel_density_vs_V14").reset_index()
    R.src("c", f"{SPOT1}/spots.tsv", "42 C, V00-V03 and V13, all dilutions; replicate 1 vs replicate 2 rel_density_vs_V14", QUANT1 + " -> " + S + ":ed1_panel_c")
    clean_ax(ax)
    ax.plot([-0.1, 1.4], [-0.1, 1.4], color=PAL["mid"], lw=0.6, ls=(0, (1, 1.2)), zorder=1)
    aff = p.condition.isin({c for c, _ in flag})
    ax.scatter(p.loc[~aff, 2], p.loc[~aff, 1], s=7, fc=PAL["mid2"], ec=PAL["dark"], lw=0.3, zorder=2)
    ax.scatter(p.loc[aff, 2], p.loc[aff, 1], s=7, fc=PAL["dark"], ec="none", zorder=3)
    top = max(1.15, float(np.nanmax(p[[1, 2]].values)) + 0.06)
    ax.set_xlim(-0.08, top); ax.set_ylim(-0.08, top)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
    ax.tick_params(labelsize=FS_TINY)
    ax.set_xlabel("Replicate 2", fontsize=FS_SMALL, labelpad=1.5)
    ax.set_ylabel("Replicate 1", fontsize=FS_SMALL, labelpad=1.5)
    hs = [Line2D([0], [0], ls="", marker="o", ms=2.6, mfc=PAL["dark"], mec="none"),
          Line2D([0], [0], ls="", marker="o", ms=2.6, mfc=PAL["mid2"], mec=PAL["dark"], mew=0.3)]
    ax.legend(hs, ["Glucose and 0.2%\narabinose plates", "0, 0.002 and 0.02%\narabinose plates"], loc="upper left",
              bbox_to_anchor=(1.04, 1.0), frameon=False, fontsize=FS_TINY, handletextpad=0.3, borderaxespad=0, labelspacing=0.7)
    panel_title(ax, "Relative spot density, 42 °C", dx_mm=7)
    late = p[p.dil_index >= 2]
    R.num("c", "late_spots_rep1_minus_rep2_median", {c: round(float((g[1] - g[2]).median()), 3) for c, g in late.groupby("condition")})
    R.num("c", "n_points", int(len(p)))


def ED1_LAYOUT():
    H = 174          # 2026-12-21: 171.9 mm letter width
    L = {"a": (0, 4, 171.9, 124), "b": (21, 138, 38, 28), "c": (113, 138, 28, 28)}
    letters = {"a": (0, 0), "b": (0, 130), "c": (99, 130)}
    funcs = {"a": lambda ax, R: ed1_panel_a(ax, R, geom=(38.5, 25.0, 2.0, 3.0, 9.0), rot_group=True), "b": ed1_panel_b, "c": ed1_panel_c}
    return H, L, letters, funcs
