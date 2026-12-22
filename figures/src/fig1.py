"""Figure 1. Both canonical routes to Gln-tRNA(Gln) have been lost many times, independently, across GTDB.
One function per panel: panel_X(ax, R) draws into the given axes (or list of axes) and records sources and the numbers
it computed in the Registry R. Every number shown is computed here from the source tables."""
import os, re, collections, glob, textwrap
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle, Wedge, FancyArrowPatch, Polygon
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from Bio import Phylo
from figstyle import *
import data as D
import treeplot as TP

S = "src/fig1.py"
TREE_CACHE = f"{CACHE}/gtdb_tree"


def _rl_census(bacteria=True):
    """Census and its HQ species representatives (bacteria only by default: the denominators of Figs 1-2)."""
    c = D.census()
    hq = c[c.hq & (c.domain == "d__Bacteria")].copy() if bacteria else c[c.hq].copy()
    hq["rl"] = hq.final == "routeless"
    return c, hq


def _spread(vals, gap):
    """Shift sorted 1-D positions apart so neighbours are >= gap (keeps the mean)."""
    v = np.array(vals, dtype=float)
    if len(v) < 2:
        return v
    o = np.argsort(v); x = v[o].copy()
    for _ in range(500):
        moved = False
        for i in range(1, len(x)):
            if x[i] - x[i - 1] < gap - 1e-9:
                d = (gap - (x[i] - x[i - 1])) / 2
                x[i - 1] -= d; x[i] += d; moved = True
        if not moved:
            break
    out = np.empty_like(x); out[o] = x
    return out


def _short_taxon(sp_or_genus):
    """'s__Olegusella massiliensis' -> 'Olegusella massiliensis' (genus spelled out: two different genera abbreviate to 'O.');
    placeholder species ('UBA1367 sp902801175') -> genus. GTDB genus suffixes (_A, _I) are kept."""
    s = sp_or_genus.replace("s__", "").replace("g__", "")
    p = s.split()
    if len(p) >= 2 and not p[1].startswith("sp"):
        return " ".join(p)
    return p[0]


# ============================================================================ a. schematic
def panel_a(ax, R):
    """One grid : equal row heights, row labels in one left column, the tRNA^Gln and Gln-tRNA^Gln boxes in the same
    columns in every row, Glu-tRNA^Gln centred in the indirect row; enzyme pills (regular weight, the Fig 1B ring colours) centred
    above the arrows, substrates centred below the boxes. The Chaliotis et al. 2017 quote is in the legend."""
    c, hq = _rl_census()
    n_rl = R.num("a", "n_routeless_HQ", int(hq.rl.sum()))
    R.src("a", D.PATHS["census"], "hq & final=='routeless' (count shown under the route-less row)", S + ":panel_a")
    R.src("a", "(schematic)", "quote verbatim from Chaliotis et al. 2017 NAR 45:1059 (analysis notes), in the legend",
          S + ":panel_a")
    # the quote as it stood on the panel until 2026-12-09 (git de854fa, fig1.panel_a), now read by make_legends.py from the registry
    R.num("a", "chaliotis_quote", dict(text="In all prokaryotes missing GlnRS, Gln incorporation is mediated via a transamidation pathway.",
                                       source="Chaliotis et al. 2017 NAR 45:1059"))
    W, Hh = ax_mm(ax)
    blank_ax(ax); ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
    # tRNA glyphs instead of text boxes, gradient arrows in each route's colour,
    # soft enzyme pills above the arrows and substrates below them (gap GA from the arrow line), glyph names under the glyphs, three
    # equal row bands, right-justified row labels.
    import glyphs as GL
    G = 0.8                                               # glyph-to-name gap (mm)
    GA = 1.4                                              # arrow-to-label gap, pills above and substrates below (mm; more space)
    ARR = GL.ARROW_LW * GL.PT / 2
    CAP = FS_TINY * GL.PT * 0.19                          # font ascent above the cap height (the visible top of a va='top' line)
    TH = FS_TINY * GL.PT * 1.17                           # one FS_TINY line as matplotlib lays it out
    SC = 1.0                                              # glyph scale
    up = max(ARR + GA + GL.PILL_H, GL.BALL_TOP * SC)      # band extent above the arrow line
    dn = max(GL.TRNA_BOT * SC + G, ARR + GA) - CAP + TH   # and below it (to the bottom of the glyph names or substrates)
    band_h = up + dn
    Hl = Hh - 1.2                                         # keep the last band's names >= 1.5 mm above B's Bdellovibrionota call-out
    pitch = (Hl - band_h) / 2
    if pitch - band_h < 2 * G:
        raise ValueError(f"Fig 1A: bands too close (gap {pitch - band_h:.2f} mm < {2 * G} mm); give panel A more height")
    ys = [up + i * pitch for i in range(3)]               # the arrow line of each band
    labels = ["Direct", "Indirect", "Route-less\n(this study)"]
    xr = max(text_mm(t, FS_SMALL) for l_ in labels for t in l_.split("\n"))
    nm = {"t": r"tRNA$^{\mathrm{Gln}}$", "e": r"Glu-tRNA$^{\mathrm{Gln}}$", "g": r"Gln-tRNA$^{\mathrm{Gln}}$"}
    wl = {k: text_mm(v, FS_TINY) for k, v in nm.items()}
    GW, ag = GL.TRNA_W * SC, 0.8                          # glyph width; glyph edge to arrow
    x1 = xr + 2.0 + max(GW, wl["t"]) / 2
    x3 = W - max(GW, wl["g"]) / 2 - 0.3
    sub = {"d": "+ Gln + ATP", "e1": "+ Glu + ATP", "e2": "+ Gln/NH$_3$ + ATP", "r": f"No GlnRS, GatCAB, or GatDE ({n_rl:,} species)"}
    need1 = max(GL.pill_w("ND-GluRS"), text_mm(sub["e1"], FS_TINY)) + 1.0
    need2 = max(GL.pill_w("GatCAB") + 0.6 + GL.pill_w("GatDE"), text_mm(sub["e2"], FS_TINY)) + 1.0
    slack = (x3 - x1) - 2 * GW - 4 * ag - need1 - need2
    if slack < 0:
        raise ValueError(f"Fig 1A: the indirect row needs {-slack:.1f} mm more width")
    a1 = need1 + slack / 2
    x2 = x1 + GW / 2 + ag + a1 + ag + GW / 2
    C_D = GL.mix(ROUTE["GlnRS"], 0.35, to=PAL["route_both"])     # direct: GlnRS blue, deepened for the arrow tip

    def name(x, y, k):
        ax.text(x, y + GL.TRNA_BOT * SC + G - CAP, nm[k], ha="center", va="top", fontsize=FS_TINY, color=INK)

    def below(xc, y, s_):
        ax.text(xc, y + ARR + GA - CAP, s_, ha="center", va="top", fontsize=FS_TINY, color=INK)

    def above(xc, y, items):                              # pills side by side, centred on xc, just above the arrow line
        ws = [GL.pill_w(s_) for s_, _ in items]
        x = xc - (sum(ws) + 0.6 * (len(ws) - 1)) / 2
        for (s_, fc), w in zip(items, ws):
            GL.pill(ax, x + w / 2, y - ARR - GA - GL.PILL_H / 2, s_, fc)
            x += w + 0.6

    for y, lab in zip(ys, labels):
        ax.text(xr, y, lab, fontsize=FS_SMALL, color=INK, ha="right", va="center", multialignment="right", linespacing=1.05)
        GL.trna(ax, x1, y, s=SC); name(x1, y, "t")
        GL.trna(ax, x3, y, s=SC, aa="Gln"); name(x3, y, "g")
    l0, gen_tab = x1 + GW / 2 + ag, x3 - GW / 2 - ag           # the long arrows (direct, route-less)
    y = ys[0]                                             # direct
    GL.grad_arrow(ax, l0, gen_tab, y, C_D); above((l0 + gen_tab) / 2, y, [("GlnRS", ROUTE["GlnRS"])]); below((l0 + gen_tab) / 2, y, sub["d"])
    y = ys[1]                                             # indirect (transamidation)
    GL.trna(ax, x2, y, s=SC, aa="Glu"); name(x2, y, "e")
    e0, e1 = x2 - GW / 2 - ag, x2 + GW / 2 + ag
    GL.grad_arrow(ax, l0, e0, y, DARK); above((l0 + e0) / 2, y, [("ND-GluRS", LIGHT)]); below((l0 + e0) / 2, y, sub["e1"])
    GL.grad_arrow(ax, e1, gen_tab, y, ROUTE["GatCAB"])
    above((e1 + gen_tab) / 2, y, [("GatCAB", GL.mix(ROUTE["GatCAB"], 0.45)), ("GatDE", GL.mix(ROUTE["GatDE"], 0.45))])
    below((e1 + gen_tab) / 2, y, sub["e2"])
    y = ys[2]                                             # route-less: dashed magenta, the '?' where the enzyme goes
    GL.grad_arrow(ax, l0, gen_tab, y, RL, dashed=True); above((l0 + gen_tab) / 2, y, [("?", PAL["routeless_light"])]); below((l0 + gen_tab) / 2, y, sub["r"])


# ============================================================================ b. GTDB tree
def panel_b(ax, R, n_label=8, u=24.0, cx=60.0, cy=42.5, leg_x=33.0, leg_y=79.5, leg_ncol=2, sb_at=None):
    """u: mm per tree unit; (cx, cy): tree centre in mm from the panel box's left/top; (leg_x, leg_y): top-left of the ring key (mm;
    2026-12-09: the key sits under the tree, right of the 1C column, so that 1C can take the full left-column width); leg_ncol: key
    columns (1 = a narrow key for a corner of the box, 2026-12-21); sb_at: (x, y) mm of the scale bar's left end (label above it,
    left-aligned); None = bottom right of the box."""
    seg = np.load(f"{TREE_CACHE}/segments.npz")
    tips = pd.read_csv(f"{TREE_CACHE}/tips.tsv.gz", sep="\t", low_memory=False)
    lc = D.loss_clades_audited()                       # cached clades + audited culture counts (tier = audited)
    runs = pd.read_csv(f"{TREE_CACHE}/phylum_runs.tsv", sep="\t")
    for k in ("segments.npz", "tips.tsv.gz", "loss_clades.tsv", "phylum_runs.tsv"):
        R.src("b", f"{TREE_CACHE}/{k}", "derived by src/prep_gtdb_tree.py (layout; Dollo loss-clade algorithm)", S + ":panel_b")
    R.src("b", D.PATHS["gtdb_tree"], "GTDB r226 bac120 species tree, all tips", "src/prep_gtdb_tree.py")
    R.src("b", D.PATHS["census"], "routes + final -> ring category; hq/final -> tip state; isolate; phylum/family", "src/prep_gtdb_tree.py")
    R.src("b", D.PATHS["isolate_audit"], "marker tier: cultured isolate = audit tier cultured_documented/cultured_inferred "
          "(raw flag ncbi_genome_category 'none' admits uncultured genomes)", S + ":panel_b")
    R.src("b", D.PATHS["isolate_audit_clades"], "cross-check: per-clade n_cultured, n_axenic_or_prey_indep", S + ":panel_b")
    N = len(tips)
    gap = np.deg2rad(7.0)
    a0 = np.pi / 2 - gap / 2
    theta_of = lambda t: a0 - np.asarray(t) * (2 * np.pi - gap)
    rs = 1.0 / float(seg["max_depth"])
    blank_ax(ax); ax.set_aspect("equal")
    TP.draw_circular(ax, seg["radial"], seg["arcs"], theta_of, rscale=rs, color=MID, lw=0.05, rasterized=True)
    r_in, r_w = 1.03, 0.07
    cols = {**ROUTE, "unknown": UNKNOWN}
    patches, pc = [], []
    for s, e, v in TP.ring_runs(list(tips.rcat.values)):
        if v == "none":
            continue
        patches.append(Wedge((0, 0), r_in + r_w, np.rad2deg(theta_of((e + 1) / N)), np.rad2deg(theta_of(s / N)), width=r_w))
        pc.append(cols[v])
    ax.add_collection(PatchCollection(patches, facecolors=pc, edgecolors="none", rasterized=True, zorder=3))
    rl = tips[tips.state == 1]
    th = theta_of(rl.t.values)
    r_t1 = r_in + r_w + 0.06
    ax.add_collection(LineCollection([[(r_in * np.cos(a), r_in * np.sin(a)), (r_t1 * np.cos(a), r_t1 * np.sin(a))] for a in th],
                                     colors=RL, linewidths=0.4, zorder=4))
    r_mk = r_t1 + 0.05             # no loss-clade markers (their counts are in 1D); arcs and call-outs keep their radii
    tot_rl = rl.groupby("phylum").size()
    pmax = runs.sort_values("n", ascending=False).drop_duplicates("phylum")
    pmax = pmax[(pmax.n >= 1500) | (pmax.phylum.map(tot_rl).fillna(0) >= 8)].sort_values("i0")
    r_arc = r_mk + 0.11
    pos0 = ax.get_position(original=True)               # the panel box (the active position follows the aspect)
    Wb, Hb = pos0.width * fig_mm(ax)[0], pos0.height * fig_mm(ax)[1]
    xl0, xl1, yl0, yl1 = -cx / u, (Wb - cx) / u, -(Hb - cy) / u, cy / u
    mm_per_unit = u
    labelled = []
    for i, p in enumerate(pmax.itertuples()):
        t0, t1 = p.i0 / N, (p.i1 + 1) / N
        a = np.linspace(theta_of(t0), theta_of(t1), 200)
        ax.plot(r_arc * np.cos(a), r_arc * np.sin(a), color=DARK if i % 2 == 0 else MID, lw=1.1, solid_capstyle="butt", zorder=2)
        nm = p.phylum.replace("p__", "")
        arc_mm = abs(theta_of(t1) - theta_of(t0)) * (r_arc + 0.075) * mm_per_unit
        name_mm = len(nm) * 0.55 * FS_TINY * 0.3528
        if arc_mm < 0.95 * name_mm:
            continue                                 # label does not fit its arc: left to the legend / family call-outs
        labelled.append(nm)
        am = float(theta_of(0.5 * (t0 + t1)))
        rot = ((np.rad2deg(am) - 90 + 90) % 180) - 90
        ax.text((r_arc + 0.075) * np.cos(am), (r_arc + 0.075) * np.sin(am), nm, rotation=rot,
                rotation_mode="anchor", ha="center", va="center", fontsize=FS_TINY, color=INK, zorder=7,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    fam = rl.groupby("family").agg(n=("acc", "size"), t=("t", lambda s: D.circmean_t(s.values)), phylum=("phylum", "first"))
    fam = fam.sort_values("n", ascending=False).head(n_label).reset_index()
    fam["a"] = theta_of(fam.t.values)
    r_lab = 1.62
    fam["side"] = np.where(np.cos(fam.a) >= 0, 1, -1)
    fam["ylab"] = r_lab * np.sin(fam.a)
    for sd in (1, -1):
        m = fam.side == sd
        fam.loc[m, "ylab"] = _spread(fam.loc[m, "ylab"].values, 0.15)
    for r in fam.itertuples():
        x0, y0 = (r_mk + 0.08) * np.cos(r.a), (r_mk + 0.08) * np.sin(r.a)
        x1, y1 = (r_arc + 0.17) * np.cos(r.a), (r_arc + 0.17) * np.sin(r.a)
        xl = r.side * max(abs(x1) + 0.08, np.sqrt(max(r_lab ** 2 - r.ylab ** 2, 0.0)))
        lab = f"{r.family.replace('f__', '')} ({int(r.n)})"
        if r.side > 0:                               # the panel box ends at the page edge: keep right-hand call-outs >= 1 mm inside
            xl = min(xl, xl1 - 0.025 - (text_mm(lab, FS_TINY) + 1.0) / u)
        ax.plot([x0, x1, xl], [y0, y1, r.ylab], color=RL, lw=0.4, zorder=1)
        ax.text(xl + 0.025 * r.side, r.ylab, lab, ha="left" if r.side > 0 else "right",
                va="center", fontsize=FS_TINY, color=INK)
        if r.phylum.replace("p__", "") not in labelled:          # phylum arc too short for its label: name it over the call-out
            ax.text(xl + 0.025 * r.side, r.ylab + 0.075, r.phylum.replace("p__", ""), ha="left" if r.side > 0 else "right",
                    va="bottom", fontsize=FS_TINY, color=INK)
    ax.set_xlim(xl0, xl1); ax.set_ylim(yl0, yl1)
    n_rl = R.num("b", "n_routeless_tips", int((tips.state == 1).sum()))
    R.num("b", "n_tips", N)
    tc = {k: int(v) for k, v in lc.tier.value_counts().items()}
    R.num("b", "loss_clades", int(len(lc))); R.num("b", "tier_counts", tc)
    R.num("b", "ring_counts", {k: int(v) for k, v in tips.rcat.value_counts().items()})
    R.num("b", "families_labelled", {r.family.replace("f__", ""): int(r.n) for r in fam.itertuples()})
    R.num("b", "phyla_with_arcs", [p.replace("p__", "") for p in pmax.phylum]); R.num("b", "phyla_labelled", labelled)
    gen_tab = D.tsv("loss_clades"); gen_tab_b = gen_tab[gen_tab.tree == "bac120"]
    R.check("b", "324 minimal Dollo losses (draft text)", "draft text; loss_clades_final.tsv", len(lc), len(lc) == len(gen_tab_b) == 324,
            f"recomputed on the tree {len(lc)}; table {len(gen_tab_b)}")
    R.check("b", "route-less tips inside loss clades", "loss_clades_final.tsv (sum n_known_routeless)", int(lc.n_routeless.sum()),
            int(lc.n_routeless.sum()) == int(gen_tab_b.n_known_routeless.sum()))
    ml = D.tsv("metrsl_loss_clades")
    tc_raw = {k: int(v) for k, v in lc.tier_raw.value_counts().items()}
    R.num("b", "tier_counts_raw_flag", tc_raw)
    R.check("b", "raw-flag tiers isolate/multi/single = 20/40/264 (metrsl_loss_clades reliab)", "census_gtdb/metrsl_loss_clades.tsv",
            tc_raw, tc_raw == {k: int(v) for k, v in ml.reliab.value_counts().items()})
    au = D.tsv("isolate_audit_clades"); mla = D.audit_l1_clades(ml)
    same = bool((mla.n_cultured.values == au.n_cultured.values).all() and (mla.n_axenic_or_prey_indep.values == au.n_axenic_or_prey_indep.values).all())
    R.check("b", "per-clade cultured / axenic-or-prey-independent isolate counts equal the clade audit", "profile/mless/isolate_audit_clades.tsv",
            f"{len(au)} clades; identical: {same}", same)
    n_ax = int((lc.n_axenic_or_prey_indep > 0).sum())
    R.num("b", "clades_with_axenic_or_prey_independent_isolate", n_ax)
    R.check("b", "loss clades with a cultured isolate 19 (was 20), 16 with an axenic or prey-independent culture (isolate audit)",
            "analysis notes", f"{tc.get('isolate', 0)}; {n_ax}", tc.get("isolate", 0) == 19 and n_ax == 16)
    hs = [Rectangle((0, 0), 1, 1, fc=cols[k], ec="none") for k in ("GatCAB", "GlnRS", "both", "GatDE")]
    hs += [Line2D([0], [0], color=RL, lw=1.0), Rectangle((0, 0), 1, 1, fc=UNKNOWN, ec="none")]
    rr_ = pd.read_csv(f"{GEN}/census_gtdb/routes_fig1b.tsv.gz", sep="\t", usecols=["acc", "domain", "ring_route"])
    R.src("b", f"{GEN}/census_gtdb/routes_fig1b.tsv.gz", "ring_route (GatB cross-hits dropped; bacterial GatDE-like pair labelled)", S + ":panel_b")
    cen = D.census().set_index("acc")
    gl = rr_[(rr_.domain == "d__Bacteria") & (rr_.ring_route == "GatDE-like(bact)")].acc
    n_gl, hq_gl, iso_gl = int(len(gl)), int(cen.loc[gl, "hq"].sum()), int(cen.loc[gl, "isolate"].sum())
    allpair = int((rr_.domain == "d__Bacteria").mul(rr_.ring_route.str.contains("GatDE-like", regex=False)).sum())
    R.num("b", "gatde_like", dict(only_call=n_gl, only_call_HQ=hq_gl, only_call_isolates=iso_gl, any_call=allpair, routeless_upper_bound=n_rl + hq_gl))
    labs = [ROUTE_LABEL[k] for k in ("GatCAB", "GlnRS", "both")] + ["GatDE-like pair only", f"Route-less ({n_rl})", "No call"]
    ax.legend(hs, labs, loc="upper left", bbox_to_anchor=(leg_x / Wb, 1 - leg_y / Hb), fontsize=FS_TINY, title="Route status (ring)",
              title_fontsize=FS_TINY, alignment="left", handlelength=1.0, borderaxespad=0.0, ncol=leg_ncol, columnspacing=1.0)
    # the GatDE-like footnote: R.num 'gatde_like' above
    sb = 0.5 * rs                                     # scale bar: 0.5 substitutions per site, bottom right
    if sb_at is None:
        ysb = yl0 + 2.5 / u
        ax.plot([xl1 - 0.05 - sb, xl1 - 0.05], [ysb] * 2, color=INK, lw=0.6)
        ax.text(xl1 - 0.05, ysb + 0.03, "0.5 substitutions per site", ha="right", va="bottom", fontsize=FS_TINY, color=INK)
    else:
        xsb, ysb = xl0 + sb_at[0] / u, yl1 - sb_at[1] / u
        ax.plot([xsb, xsb + sb], [ysb] * 2, color=INK, lw=0.6)
        ax.text(xsb, ysb + 0.03, "0.5 substitutions per site", ha="left", va="bottom", fontsize=FS_TINY, color=INK)
    ax.text(0, 0, f"GTDB r226\n{N:,} species", ha="center", va="center", fontsize=FS_SMALL, color=INK, zorder=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))


# ============================================================================ c. how common
def panel_c(ax, R, n_fam=12, lab_mm=24.0):
    """lab_mm: the phylum headers, the key and the 'more families' line start this far left of the axes (the family-label column)."""
    c, hqa = _rl_census(bacteria=False)                # all domains: only to reproduce the source table's tables
    for x_ in (hqa,):
        x_["rli_raw"] = x_.rl & x_.isolate
    ga = hqa.groupby(["phylum", "family"]).agg(HQ=("acc", "size"), RL=("rl", "sum"), RLIr=("rli_raw", "sum")).reset_index()
    pa = hqa.groupby("phylum").agg(HQ=("acc", "size"), RL=("rl", "sum"))
    bf = D.tsv("by_family")
    m = ga.merge(bf, on=["phylum", "family"], how="inner")
    ok = (len(m) == len(bf)) and (m.RL == m.routeless).all() and (m.HQ_x == m.HQ_y).all() and (m.RLIr == m.routeless_isolates).all()
    R.check("c", "per-family HQ / route-less / raw-flag isolate counts (all domains)", "by_family_final.tsv", f"{len(m)} of {len(bf)} families identical", ok)
    bp = D.tsv("by_phylum").set_index("phylum")
    okp = all(int(pa.loc[p, "RL"]) == int(bp.loc[p, "routeless"]) and int(pa.loc[p, "HQ"]) == int(bp.loc[p, "HQ"]) for p in bp.index)
    R.check("c", "per-phylum HQ / route-less counts (all domains)", "by_phylum_final.tsv", f"{len(bp)} phyla identical", okp)
    arc = hqa[hqa.domain != "d__Bacteria"]
    if int(arc.rl.sum()):
        raise ValueError("archaeal HQ genomes called route-less: the bacteria-only denominator would drop them")
    # bacteria only from here: the route systems in question are bacterial; archaea use GatDE
    hq = hqa[hqa.domain == "d__Bacteria"].copy()
    hq["rli"] = D.routeless_cultured(hq)               # audited cultured isolates (plotted)
    g = hq.groupby(["phylum", "family"]).agg(HQ=("acc", "size"), RL=("rl", "sum"), RLI=("rli", "sum"), RLIr=("rli_raw", "sum")).reset_index()
    ph = hq.groupby("phylum").agg(HQ=("acc", "size"), RL=("rl", "sum"), RLI=("rli", "sum"))
    R.num("c", "HQ_all_domains", int(len(hqa))); R.num("c", "HQ_archaea", int(len(arc)))
    R.num("c", "HQ_bacteria_by_route", {k: int(v) for k, v in hq.final.value_counts().items()})
    R.src("c", D.PATHS["census"], "hq==True and domain=='d__Bacteria'; route-less = final=='routeless'; grouped by GTDB phylum/family", S + ":panel_c")
    R.src("c", D.PATHS["isolate_audit"], "dark-grey bars: route-less isolates (census flag) that the audit tiers cultured_documented/cultured_inferred",
          S + ":panel_c")
    R.src("c", [D.PATHS["by_family"], D.PATHS["by_phylum"]], "cross-check only", S + ":panel_c")
    tot = R.num("c", "routeless_HQ", int(hq.rl.sum())); nhq = R.num("c", "HQ", int(len(hq)))
    R.num("c", "frac_routeless_HQ_pct", round(100 * tot / nhq, 2))
    R.num("c", "routeless_isolates", int(hq.rli.sum()))
    unc = sorted(hq[hq.rli_raw & ~hq.rli].acc)
    R.num("c", "routeless_isolates_raw_flag", int(hq.rli_raw.sum())); R.num("c", "routeless_flagged_uncultured", unc)
    # audit summary for the Methods-style legend note (all route-less genomes the audit covers: census 'isolates' + study set)
    au = D.isolate_audit(); cu_ = au[au.cultured]
    cen_ = D.census().set_index("acc")
    R.num("c", "isolate_audit", dict(
        genomes=int(len(au)), census=int(au.in_census38.sum()), study_set=int(au.in_study47.sum()), both=int((au.in_census38 & au.in_study47).sum()),
        tiers={k: int(v) for k, v in au.tier.value_counts().items()},
        culture_modes={k: int(v) for k, v in cu_.culture_mode.value_counts().items()},
        cultured_with_MetRSL=[int(cu_.metrsl_uniform.sum()), int(len(cu_))],
        strains_with_MetRSL=[int(cu_[cu_.metrsl_uniform].strain_cluster.nunique()), int(cu_.strain_cluster.nunique())],
        uncultured=[dict(acc=r.acc, gtdb_species=str(cen_.loc[r.acc, "species"]).replace("s__", "") if r.acc in cen_.index else None,
                         ncbi_organism=r.organism, isolation_source=r.isolation_source, host=r.host, evidence=r.evidence,
                         metrsl_uniform=bool(r.metrsl_uniform)) for r in au[~au.cultured].itertuples()]))
    R.num("c", "n_phyla_with_routeless", int((ph.RL > 0).sum())); R.num("c", "n_families_with_routeless", int((g.RL > 0).sum()))
    R.check("c", "546 of 91,415 HQ reps (0.60%), 38 isolates (draft text; all domains)", "draft text",
            f"{int(hqa.rl.sum())} of {len(hqa)} ({100 * hqa.rl.sum() / len(hqa):.2f}%); raw-flag isolates {int(hqa.rli_raw.sum())}",
            int(hqa.rl.sum()) == 546 and len(hqa) == 91415 and int(hqa.rli_raw.sum()) == 38)
    R.check("c", "bacteria only: 546/88,303 HQ species (0.62%) (figure audit 2026-12-08, S11)", "figure audit notes",
            f"{tot}/{nhq} ({100 * tot / nhq:.2f}%)", tot == 546 and nhq == 88303)
    R.check("c", "route-less census 'isolates': 37 cultured + 1 uncultured (Ca. Enterovibrio escacola GCF_002464935.1) (isolate audit)",
            "analysis notes", f"{int(hq.rli.sum())} cultured; uncultured {unc}", int(hq.rli.sum()) == 37 and unc == ["GCF_002464935.1"])
    top = g[g.RL > 0].sort_values("RL", ascending=False).head(n_fam).copy()
    porder = top.groupby("phylum").RL.sum().sort_values(ascending=False).index
    rest = g[(g.RL > 0) & ~g.family.isin(top.family)]
    R.num("c", "families_shown", {r.family.replace("f__", ""): [int(r.RL), int(r.HQ), int(r.RLI)] for r in top.itertuples()})
    R.num("c", "other_families", [int(len(rest)), int(rest.RL.sum()), int(rest.RLI.sum())])
    import matplotlib.transforms as mtr
    xh = -lab_mm / (ax.get_position().width * fig_mm(ax)[0])        # header x in axes fraction
    hdr = mtr.blended_transform_factory(ax.transAxes, ax.transData)
    y = 0; yt, yl = [], []
    for p in porder:
        pr = ph.loc[p]
        ax.text(xh, y, f"{p.replace('p__', '')}: {int(pr.RL)} of {int(pr.HQ):,} ({100 * pr.RL / pr.HQ:.1f}%)", ha="left",
                va="center", fontsize=FS_SMALL, color=INK, transform=hdr)
        y += 1
        for r in top[top.phylum == p].sort_values("RL", ascending=False).itertuples():
            ax.barh(y, r.RL, height=0.64, color=RL, lw=0, zorder=3)
            if r.RLI > 0:
                ax.barh(y, r.RLI, height=0.28, color=SOURCE["isolate"], lw=0, zorder=4)
            ax.text(r.RL + 1.5, y, f"{int(r.RL)}/{int(r.HQ):,}", va="center", fontsize=FS_TINY, color=INK)
            yt.append(y); yl.append(r.family.replace("f__", "")); y += 1
    ax.text(xh, y + 0.1, f"+ {len(rest)} more families: {int(rest.RL.sum())} route-less ({int(rest.RLI.sum())} cultured)",
            fontsize=FS_TINY, color=INK, va="center", transform=hdr)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=FS_TINY)
    ax.set_ylim(y + 0.7, -0.7)
    ax.set_xlabel("Route-less species")
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend([Rectangle((0, 0), 1, 1, fc=RL), Rectangle((0, 0), 1, 1, fc=SOURCE["isolate"])],
              ["Route-less (verified)", "Cultured isolates"], loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=FS_TINY,
              ncol=1, borderaxespad=0.6, handlelength=1.0)        # inside, lower right (2026-12-09: 1B's call-outs use the space above)
    ax.set_xticks([0, 50, 100])
    ax.set_xlim(0, top.RL.max() * 1.32)


# ============================================================================ d. losses by tier (ladder)
def _cp(k, n):
    from scipy.stats import binomtest
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return ci.low, ci.high


def _corrected_count():
    """Artifact-corrected loss count with the Fig 1d formula (audited reliable clades + single-MAG clades x (1 - pooled
    conspecific artifact rate of their MetRS-L class)); used by the Fig 1b key, asserted equal to Fig 1d's value."""
    ml = D.audit_l1_clades(D.tsv("metrsl_loss_clades"))
    rel = np.where(ml.n_cultured > 0, "isolate", np.where(ml.n_routeless >= 2, "multi", "single"))
    m = ml[rel == "single"].mL_routeless >= 0.5
    w = D.tsv("conspecific").set_index("set")
    a_no = w.loc["route-less MAGs without MetRS-L"]; a_ml = w.loc["route-less MAGs with MetRS-L"]
    return (int((rel != "single").sum()) + int(m.sum()) * (1 - int(a_ml.species_artifact) / int(a_ml.species))
            + int((~m).sum()) * (1 - int(a_no.species_artifact) / int(a_no.species)))


def _loss_counts(R):
    """Loss clades by evidence grade and the artefact-corrected count (Fig 1D): registers the sources, numbers and checks of
    panel d and returns what the drawings need."""
    lc = D.tsv("loss_clades"); lcs = D.tsv("loss_clades_strict"); ml = D.tsv("metrsl_loss_clades"); cs = D.tsv("conspecific")
    lc = lc[lc.tree == "bac120"]; lcs = lcs[lcs.tree == "bac120"]
    R.src("d", [D.PATHS["loss_clades"], D.PATHS["loss_clades_strict"]],
          "bac120 rows; tier: n_isolates>=1 isolate; else n_known_routeless>=2 multi; else single", S + ":panel_d")
    R.src("d", D.PATHS["metrsl_loss_clades"], "single-MAG = audited tier single (raw reliab + isolate audit); MetRS-L in the clade = mL_routeless>=0.5; example acc -> phylum, CheckM2", S + ":panel_d")
    R.src("d", D.PATHS["conspecific"], "pooled artifact rates (species_artifact/species) without vs with MetRS-L; Clopper-Pearson 95%", S + ":panel_d")
    vfiles = [f"{D.CEN}/ce_species/species_verdicts.tsv", f"{D.CEN}/ctl_species/species_verdicts.tsv"]
    R.src("d", vfiles, "per-species verdicts (artifact = verdict startswith 'artifact'); rep -> census phylum, checkm2_completeness "
          "(stratified sensitivity)", S + ":panel_d")

    R.src("d", D.PATHS["isolate_audit"], "tier 'isolate' = clade with >= 1 audited cultured isolate (cultured_documented/inferred); "
          "clades mapped to members via the recomputed tree clades (strict table: uncultured genomes located through 'example')", S + ":panel_d")

    def tiers(x, col):
        iso = int((x[col] >= 1).sum()); ge2 = int((x.n_known_routeless >= 2).sum())
        multi = int(((x[col] == 0) & (x.n_known_routeless >= 2)).sum())
        return dict(isolate=iso, multi=multi, single=len(x) - iso - multi, ge2=ge2, total=len(x))
    ta_raw, ts_raw = tiers(lc, "n_isolates"), tiers(lcs, "n_isolates")
    ta, ts = tiers(D.audit_l1_clades(lc), "n_cultured"), tiers(D.audit_strict_clades(lcs), "n_cultured")
    R.num("d", "all", ta); R.num("d", "strict", ts); R.num("d", "all_raw_flag", ta_raw); R.num("d", "strict_raw_flag", ts_raw)
    R.check("d", "324 losses; 52 with >=2 route-less genomes; 20 with an isolate (draft text; raw flag)", "draft text", ta_raw,
            ta_raw["total"] == 324 and ta_raw["ge2"] == 52 and ta_raw["isolate"] == 20)
    R.check("d", "strict subset: 285 losses, 20 with an isolate (analysis notes; raw flag)", "analysis notes", ts_raw,
            ts_raw["total"] == 285 and ts_raw["isolate"] == 20)
    R.check("d", "audited: 19 loss clades with a cultured isolate (was 20); reliable 59 (was 60) (isolate audit)",
            "analysis notes", f"{ta['isolate']} with a cultured isolate; reliable {ta['isolate'] + ta['multi']}; strict {ts['isolate']}",
            ta["isolate"] == 19 and ta["isolate"] + ta["multi"] == 59)
    ml = D.audit_l1_clades(ml)
    ml["reliab_audited"] = np.where(ml.n_cultured > 0, "isolate", np.where(ml.n_routeless >= 2, "multi", "single"))
    moved = ml[(ml.reliab != "single") & (ml.reliab_audited == "single")]
    R.num("d", "moved_to_single", [dict(example=r.example, family=r.family, mL_routeless=float(r.mL_routeless)) for r in moved.itertuples()])
    sg = ml[ml.reliab_audited == "single"].copy()
    if int((ml.reliab_audited != "single").sum()) != ta["isolate"] + ta["multi"]:
        raise ValueError("metrsl_loss_clades audited reliable count disagrees with loss_clades_final audited tiers")
    sg["mL"] = sg.mL_routeless >= 0.5
    w = cs.set_index("set")
    k_no, n_no = int(w.loc["route-less MAGs without MetRS-L", "species_artifact"]), int(w.loc["route-less MAGs without MetRS-L", "species"])
    k_ml, n_ml = int(w.loc["route-less MAGs with MetRS-L", "species_artifact"]), int(w.loc["route-less MAGs with MetRS-L", "species"])
    reliable = ta["isolate"] + ta["multi"]
    s_ml, s_no = int(sg.mL.sum()), int((~sg.mL).sum())
    est = reliable + s_ml * (1 - k_ml / n_ml) + s_no * (1 - k_no / n_no)
    (lo_ml, hi_ml), (lo_no, hi_no) = _cp(k_ml, n_ml), _cp(k_no, n_no)
    est_lo = reliable + s_ml * (1 - hi_ml) + s_no * (1 - hi_no); est_hi = reliable + s_ml * (1 - lo_ml) + s_no * (1 - lo_no)
    R.num("d", "single_with_MetRSL", s_ml); R.num("d", "single_without_MetRSL", s_no)
    R.num("d", "artifact_rate_without", [k_no, n_no, round(k_no / n_no, 3)]); R.num("d", "artifact_rate_with", [k_ml, n_ml, round(k_ml / n_ml, 3)])
    R.num("d", "corrected_total", dict(estimate=round(est, 1), lo=round(est_lo, 1), hi=round(est_hi, 1), ci="Clopper-Pearson"))
    if abs(_corrected_count() - est) > 1e-9:
        raise ValueError("Fig 1b key and Fig 1d disagree on the corrected count")
    R.check("d", "audited corrected count 162.9, Clopper-Pearson 145.2-184.7 (independent figure audit 2026-12-08)",
            "figure audit notes", f"{est:.1f} ({est_lo:.1f}-{est_hi:.1f})",
            round(est, 1) == 162.9 and round(est_lo, 1) == 145.2 and round(est_hi, 1) == 184.7)
    sr_ = ml[ml.reliab == "single"]; rel_raw = ta_raw["isolate"] + ta_raw["multi"]
    sr_ml, sr_no = int((sr_.mL_routeless >= 0.5).sum()), int((sr_.mL_routeless < 0.5).sum())
    est_raw = rel_raw + sr_ml * (1 - k_ml / n_ml) + sr_no * (1 - k_no / n_no)
    lo_raw = rel_raw + sr_ml * (1 - hi_ml) + sr_no * (1 - hi_no); hi_raw = rel_raw + sr_ml * (1 - lo_ml) + sr_no * (1 - lo_no)
    R.num("d", "corrected_total_raw_flag", dict(estimate=round(est_raw, 1), lo=round(lo_raw, 1), hi=round(hi_raw, 1)))
    R.check("d", "artifact-corrected 163.8, Clopper-Pearson range 146-185 (raw isolate flag)", "analysis notes",
            f"{est_raw:.1f} ({lo_raw:.0f}-{hi_raw:.0f})", abs(est_raw - 163.8) < 0.05 and round(lo_raw) == 146 and round(hi_raw) == 185)
    # stratified sensitivity: artifact rate per (MetRS-L status, stratum) from per-species verdicts; strata with < MIN_STRATUM species pooled
    MIN_STRATUM = 10
    R.num("d", "min_species_per_stratum", MIN_STRATUM)
    cen = D.census().set_index("acc")
    vv = []
    for fn, mlab in zip(vfiles, (False, True)):
        v = pd.read_csv(fn, sep="\t"); v["mL"] = mlab; v["art"] = v.verdict.str.startswith("artifact"); vv.append(v)
    vv = pd.concat(vv)
    if (int(vv[~vv.mL].art.sum()), int((~vv.mL).sum()), int(vv[vv.mL].art.sum()), int(vv.mL.sum())) != (k_no, n_no, k_ml, n_ml):
        raise ValueError("per-species verdicts do not reproduce the conspecific summary")
    vv["phylum"] = cen.reindex(vv.rep).phylum.values; vv["compl"] = cen.reindex(vv.rep).checkm2_completeness.values
    sg["phylum"] = cen.reindex(sg.example).phylum.values; sg["compl"] = cen.reindex(sg.example).checkm2_completeness.values
    if vv.phylum.isna().any() or sg.phylum.isna().any():
        raise ValueError("species reps or single-clade genomes missing from the census")
    cb2 = lambda x: "<90%" if x < 90 else ("90–95%" if x < 95 else "≥95%")          # bins (HQ genomes: <90 is empty)
    cb3 = lambda x: "<93%" if x < 93 else ("93–96%" if x < 96 else "≥96%")         # finer split of the HQ range

    def strat_est(fstr):
        vv["s"] = fstr(vv); sg["s"] = fstr(sg)
        rates = {(mlab, st): (int(x.art.sum()), int(len(x))) for (mlab, st), x in vv.groupby(["mL", "s"])}
        tot, used, own = reliable, {}, 0
        for r in sg.itertuples():
            k, n = rates.get((r.mL, r.s), (0, 0))
            if n < MIN_STRATUM:
                k, n = (k_ml, n_ml) if r.mL else (k_no, n_no)
                key = f"{'MetRS-L' if r.mL else 'no MetRS-L'} / {r.s} (pooled)"
            else:
                own += 1; key = f"{'MetRS-L' if r.mL else 'no MetRS-L'} / {r.s}"
            tot += 1 - k / n
            used[key] = f"{k}/{n}"
        return dict(estimate=round(tot, 1), rates=used, singletons_own_stratum=own, singletons_pooled=len(sg) - own,
                    strata_with_own_rate=sorted({f"{'MetRS-L' if m_ else 'no MetRS-L'} / {st}" for (m_, st), (k, n) in rates.items() if n >= MIN_STRATUM}))

    strat = {"phylum": strat_est(lambda d: d.phylum), "CheckM2 completeness": strat_est(lambda d: d.compl.map(cb2)),
             "CheckM2 completeness, finer bins": strat_est(lambda d: d.compl.map(cb3))}
    # leave-one-phylum-out: artifact rates re-estimated without one phylum's conspecific species (MetRS-L split kept), applied to all singletons
    lopo = {}
    for ph in sorted(vv.phylum.unique()):
        x = vv[vv.phylum != ph]
        k1, n1 = int(x[~x.mL].art.sum()), int((~x.mL).sum()); k2, n2 = int(x[x.mL].art.sum()), int(x.mL.sum())
        lopo[ph] = round(reliable + s_no * (1 - k1 / n1) + s_ml * (1 - k2 / n2), 1)
    strat["leave-one-phylum-out"] = dict(range=[min(lopo.values()), max(lopo.values())], per_phylum=lopo,
                                         min_at=min(lopo, key=lopo.get), max_at=max(lopo, key=lopo.get))
    # the assumption that matters: one pooled artifact rate instead of the MetRS-L split
    k_all, n_all = int(vv.art.sum()), len(vv)
    strat["no MetRS-L split"] = dict(estimate=round(reliable + len(sg) * (1 - k_all / n_all), 1), rate=f"{k_all}/{n_all}")
    sens_vals = [strat[k]["estimate"] for k in ("phylum", "CheckM2 completeness", "CheckM2 completeness, finer bins")] + strat["leave-one-phylum-out"]["range"]
    strat["sensitivity_range"] = [min(sens_vals), max(sens_vals)]
    R.num("d", "stratified", strat)
    # derived: the single-MAG clades the correction counts as real, as a count estimate (not assigned to clades)
    real = est - reliable
    R.num("d", "single_estimated_real", dict(estimate=round(real, 1), lo=round(est_lo - reliable, 1), hi=round(est_hi - reliable, 1),
                                            of=int(ta["single"]), squares=int(round(real)), artefact_squares=int(ta["single"]) - int(round(real))))
    return dict(ta=ta, ts=ts, est=est, est_lo=est_lo, est_hi=est_hi, strat=strat, reliable=reliable, real=real)


def panel_d(ax, R, lab_mm=19.0):
    """The 2026-12-08 ladder (kept until the 2026-12-09 redesign is picked). lab_mm: width of the row-label column."""
    q = _loss_counts(R)
    ta, ts, est, est_lo, est_hi, strat, reliable = q["ta"], q["ts"], q["est"], q["est_lo"], q["est_hi"], q["strat"], q["reliable"]
    rows = [("with a cultured\nisolate", [("isolate", ta["isolate"])], None), ("reliable", [("isolate", ta["isolate"]), ("multi", ta["multi"])], None),
            (f"corrected*\n(CP {est_lo:.0f}–{est_hi:.0f})", [("isolate", ta["isolate"]), ("multi", ta["multi"]), ("est", est - reliable)],
             (est_lo, est_hi)),
            ("all", [("isolate", ta["isolate"]), ("multi", ta["multi"]), ("single", ta["single"])], None),
            ("strict", [("isolate", ts["isolate"]), ("multi", ts["multi"]), ("single", ts["single"])], None)]
    # horizontal ladder (restyle 2026-12-08): one row per definition, tier segments left to right
    for i, (lab, segs, ci) in enumerate(rows):
        b = 0
        for k, v in segs:
            if k == "est":
                ax.barh(i, v, left=b, height=0.62, color="white", ec=MID, hatch="//////", lw=0.4, zorder=3)
            else:
                ax.barh(i, v, left=b, height=0.62, color=TIER[k], lw=0, zorder=3)
            b += v
        right = ci[1] if ci else b
        if ci:
            ax.errorbar(b, i, xerr=[[b - ci[0]], [ci[1] - b]], color=INK, lw=0.6, capsize=1.5, zorder=4)
            slo, shi = strat["sensitivity_range"]
            ys_ = i + 0.47
            ax.plot([slo, shi], [ys_, ys_], color=INK2, lw=1.6, solid_capstyle="butt", zorder=5)
            ax.plot([slo, slo], [ys_ - 0.1, ys_ + 0.1], color=INK2, lw=0.6, zorder=5); ax.plot([shi, shi], [ys_ - 0.1, ys_ + 0.1], color=INK2, lw=0.6, zorder=5)
        ax.text(right + 5, i, f"≈{b:.0f}" if ci else f"{b:.0f}", ha="left", va="center", fontsize=FS_TINY, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=FS_TINY, linespacing=1.0)
    ax.set_ylim(len(rows) - 0.45, -0.5)
    ax.set_xlabel("loss clades (maximal Dollo)")
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, ta["total"] * 1.12); ax.set_xticks([0, 100, 200, 300])
    wmm = ax.get_position().width * fig_mm(ax)[0]; hmm_ = ax.get_position().height * fig_mm(ax)[1]
    x0_ = -lab_mm / wmm                                  # keys and note start at the panel's left edge
    k1 = ax.legend([Rectangle((0, 0), 1, 1, fc=TIER[k], ec="none") for k in ("isolate", "multi", "single")],
                   ["cultured isolate", "≥2 route-less", "single MAG"], loc="lower left", bbox_to_anchor=(x0_, 1.0 + 9.6 / hmm_),
                   fontsize=FS_TINY, ncol=3, handlelength=0.9, columnspacing=0.8, borderaxespad=0.0)
    ax.add_artist(k1)
    hs = [Rectangle((0, 0), 1, 1, fc="white", ec=MID, hatch="//////", lw=0.4), Line2D([0], [0], color=INK2, lw=1.6)]
    ax.legend(hs, ["single MAG × (1 − artifact rate)", wrap_mm("sensitivity: rates by phylum or CheckM2; leave one phylum out", lab_mm + wmm - 5)],
              loc="lower left",
              fontsize=FS_TINY, bbox_to_anchor=(x0_, 1.0 + 0.6 / hmm_), handlelength=0.9, labelspacing=0.15, borderaxespad=0.0)
    ax.text(x0_, -9.5 / hmm_, wrap_mm("*artifact-corrected estimate (Clopper–Pearson range); assumes single-MAG clades share conspecific "
            f"artifact rates (untested); sensitivity {strat['sensitivity_range'][0]:.0f}–{strat['sensitivity_range'][1]:.0f}. "
            f"Clade-level trees: Fig. S{ED_NUM['trees']}", lab_mm + wmm + 2),
            transform=ax.transAxes, fontsize=FS_TINY, color=INK, va="top", linespacing=1.1)


def _grades(q):
    """The four evidence grades of the 324 loss clades (Fig 1D): counts and fills; the single-MAG split is a count estimate."""
    ta = q["ta"]; real = int(round(q["real"]))
    return [("isolate", "Cultured isolate", ta["isolate"], f"{ta['isolate']}", dict(fc=TIER["isolate"], ec="none")),
            ("multi", "≥2 route-less genomes", ta["multi"], f"{ta['multi']}", dict(fc=TIER["multi"], ec="none")),
            ("real", "Single MAG, estimated real", real, f"≈{real}", dict(fc=TIER["single"], ec="none")),
            ("artefact", "Single MAG, expected artifact", ta["single"] - real, f"≈{ta['single'] - real}",
             dict(fc="white", ec=PAL["tier_artifact_edge"]))]


def panel_d_waffle(ax, R, ncol=18, nrow=None, sq=1.45, gap=0.28, key_dx=4.0, key_dy=3.4, title_dx=0.0):
    """Fig 1D prototype (i), 324 loss clades as a waffle (nrow x ncol; square 18 x 18 by default; 12 x 27 in the
    2026-12-21 letter layout), filled column by column: cultured isolate, >= 2 route-less genomes, single-MAG clades estimated real,
    single-MAG clades expected to be artefacts (outline). The real/artefact split is a count estimate (conspecific artefact rates), not
    a call on specific clades (legend). key_dy: pitch of the key rows (the key block is centred on the waffle's height); title_dx: the
    title starts this far right of the axes (clear of the panel letter)."""
    nrow = ncol if nrow is None else nrow
    q = _loss_counts(R)
    g = _grades(q)
    tot = sum(n for _, _, n, _, _ in g)
    if tot != q["ta"]["total"] or tot != ncol * nrow:
        raise ValueError(f"waffle: {tot} squares for {q['ta']['total']} loss clades in a {nrow} x {ncol} grid")
    W, Hh = ax_mm(ax)
    blank_ax(ax); ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
    step = sq + gap
    top = 5.2
    k = 0
    for key, lab, n, txt, sty in g:
        for _ in range(n):
            c, r = divmod(k, nrow)
            ax.add_patch(Rectangle((c * step, top + r * step), sq, sq, lw=0.4 if sty["ec"] != "none" else 0, **sty, zorder=3))
            k += 1
    # bracket over the estimated total (columns holding the first round(est) squares)
    est = q["est"]; xe = est / nrow * step - gap
    yb = top - 1.0
    ax.plot([0, 0, xe, xe], [yb + 0.6, yb, yb, yb + 0.6], color=INK, lw=0.5, solid_capstyle="butt")
    # 'estimated independent losses'; left-aligned on the bracket (the text is wider than the bracket)
    ax.text(0, yb - 0.5, f"≈{est:.0f} estimated independent losses ({q['est_lo']:.0f}–{q['est_hi']:.0f})", ha="left", va="bottom",
            fontsize=FS_TINY, color=INK)
    x0 = ncol * step + key_dx
    yk = top + max(0.0, (nrow * step - gap - (3 * key_dy + 2.0)) / 2)
    for key, lab, n, txt, sty in g:
        ax.add_patch(Rectangle((x0, yk), 2.0, 2.0, lw=0.4 if sty["ec"] != "none" else 0, **sty))
        ax.text(x0 + 2.8, yk + 1.0, f"{lab} ({txt})", ha="left", va="center", fontsize=FS_TINY, color=INK)
        yk += key_dy
    panel_title(ax, f"{tot} loss clades", dx_mm=-title_dx, dy_mm=0.4)     # not 'one square each'


def panel_c_tiers(ax, R, bar_h=7.0):
    """Fig 1C: the loss clades as ONE horizontal stacked bar by evidence tier (cultured isolate,
    >= 2 route-less genomes, single MAG), counts in the segments, key underneath. The artefact-corrected estimate (real/artefact split
    of the single-MAG clades, ~163 independent losses) is the supplementary panel next to the conspecific test (panel_d_waffle)."""
    lc = D.loss_clades_audited()
    R.src("c", D.PATHS["tree_loss_clades"], "loss clades of the tree in B; tier (audited): isolate = >= 1 cultured isolate, multi = >= 2 "
          "route-less genomes, single = one route-less MAG (D.loss_clades_audited)", S + ":panel_c_tiers")
    tc = {k: int(v) for k, v in lc.tier.value_counts().items()}
    order = [("isolate", "Cultured isolate"), ("multi", "≥2 route-less genomes"), ("single", "Single MAG")]
    if set(tc) != {k for k, _ in order}:
        raise ValueError(f"Fig 1C: unexpected loss-clade tiers {tc}")
    tot = sum(tc.values())
    R.num("c", "tiers", dict(**{k: tc[k] for k, _ in order}, total=tot))
    W, Hh = ax_mm(ax)
    blank_ax(ax); ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
    x = 0.0
    for k, lab in order:
        w = W * tc[k] / tot
        ax.add_patch(Rectangle((x, 0), w, bar_h, fc=TIER[k], ec="white", lw=0.6, zorder=2))
        t_ = f"{tc[k]}"
        if w >= text_mm(t_, FS_SMALL) + 1.0:
            ax.text(x + w / 2, bar_h / 2, t_, ha="center", va="center", fontsize=FS_SMALL, color=INK, zorder=3)
        else:
            raise ValueError(f"Fig 1C: the count {t_} does not fit its {w:.1f} mm segment")
        x += w
    xk, yk = 0.0, bar_h + 2.6
    for k, lab in order:
        ax.add_patch(Rectangle((xk, yk - 0.9), 1.8, 1.8, fc=TIER[k], ec="none"))
        ax.text(xk + 2.4, yk, lab, ha="left", va="center", fontsize=FS_TINY, color=INK)
        xk += 2.4 + text_mm(lab, FS_TINY) + 3.0
    if xk - 3.0 > W + 0.5:
        raise ValueError(f"Fig 1C: the key ({xk - 3.0:.1f} mm) is wider than the panel ({W:.1f} mm)")
    panel_title(ax, f"{tot} loss clades by evidence", dx_mm=-4.0, dy_mm=0.8)


def panel_d_bar(ax, R):
    """Fig 1D prototype (ii), one stacked bar 0-324 with the same four segments and nested brackets: cultured isolate,
    reliable, estimated (with its Clopper-Pearson range), all."""
    q = _loss_counts(R)
    g = _grades(q)
    W, Hh = ax_mm(ax)
    ta = q["ta"]; tot = ta["total"]
    blank_ax(ax)
    xs = (W - 2.0) / tot                                   # mm per clade
    ax.set_xlim(-1.0, W - 1.0); ax.set_ylim(Hh, 0)
    yb, bh = Hh - 10.5, 4.2                                # bar top, height (mm)
    x = 0.0
    for key, lab, n, txt, sty in g:
        ax.add_patch(Rectangle((x * xs, yb), n * xs, bh, lw=0.4 if sty["ec"] != "none" else 0, **sty, zorder=3))
        x += n
    # nested brackets (lowest = innermost)
    br = [(ta["isolate"], f"{ta['isolate']} with a cultured isolate", None),
          (q["reliable"], f"{q['reliable']} reliable (≥2 genomes or isolate)", None),
          (q["est"], f"≈{q['est']:.0f} estimated ({q['est_lo']:.0f}–{q['est_hi']:.0f})", (q["est_lo"], q["est_hi"])),
          (tot, f"{tot} loss clades", None)]
    y = yb - 1.2
    for n, lab, ci in br:
        xe = n * xs
        ax.plot([0, 0, xe, xe], [y + 0.7, y, y, y + 0.7], color=INK, lw=0.5, solid_capstyle="butt")
        if ci:
            ax.plot([ci[0] * xs, ci[1] * xs], [y, y], color=INK, lw=1.2, solid_capstyle="butt")
        if n == tot:                                       # the outermost bracket spans the bar: its label sits above it
            ax.text(xe / 2, y - 0.4, lab, ha="center", va="bottom", fontsize=FS_TINY, color=INK)
        else:
            ax.text(xe + (1.0 if ci is None else (ci[1] - n) * xs + 1.0), y, lab, ha="left", va="center", fontsize=FS_TINY, color=INK)
        y -= 3.2
    # axis
    ya = yb + bh + 0.8
    ax.plot([0, tot * xs], [ya, ya], color=INK2, lw=0.5)
    for v in (0, 100, 200, 300):
        ax.plot([v * xs] * 2, [ya, ya + 0.8], color=INK2, lw=0.5)
        ax.text(v * xs, ya + 1.2, f"{v}", ha="center", va="top", fontsize=FS_TINY, color=INK)
    # key for the two single-MAG fills (the brackets name the rest)
    kx = 0.0
    for key, lab, n, txt, sty in g[2:]:
        ax.add_patch(Rectangle((kx, Hh - 2.3), 2.0, 2.0, lw=0.4 if sty["ec"] != "none" else 0, **sty))
        ax.text(kx + 2.8, Hh - 1.3, f"{lab} ({txt})", ha="left", va="center", fontsize=FS_TINY, color=INK)
        kx += 2.8 + text_mm(f"{lab} ({txt})", FS_TINY) + 3.0


# ============================================================================ e. Atopobiaceae zoom
def _root_A(tree, rc):
    out = [t for t in tree.get_terminals() if rc.loc[t.name, "group"] == "COR"]
    tree.root_with_outgroup(out)          # as losses.py; raises if the outgroup is not monophyletic
    return tree


def _loss_clades_tree(tree, state):
    al = {}
    for cl in tree.find_clades(order="postorder"):
        if cl.is_terminal():
            s = state[cl.name]; al[id(cl)] = (s != 0, s == 1)
        else:
            al[id(cl)] = (all(al[id(c)][0] for c in cl.clades), any(al[id(c)][1] for c in cl.clades))
    par = {}
    for cl in tree.find_clades(order="preorder"):
        for ch in cl.clades:
            par[id(ch)] = cl
    return [cl for cl in tree.find_clades(order="preorder")
            if al[id(cl)][0] and al[id(cl)][1] and (id(cl) not in par or not al[id(par[id(cl)])][0])]


def _gene_matrix(accs):
    rc = D.tsv("route_calls").set_index("acc"); rs = D.tsv("route_status").set_index("acc"); am = D.tsv("amido").set_index("acc")
    t = D.tc()
    M = pd.DataFrame(index=accs)
    M["GatA"] = rc.loc[accs, "GatA_best"].astype(float) >= 200
    M["GatB"] = rc.loc[accs, "GatB_best"].astype(float) >= 200
    M["GatC"] = rc.loc[accs, "GatC_best"].astype(float) >= t["TIGR00135.1"]
    M["GlnRS"] = (rs.loc[accs, "GlnRS_best"].astype(float) >= 250) | (rs.loc[accs, "n_synt1c_betabarrel"].astype(int) > 0)
    M["GluRS"] = rs.loc[accs, "GluRS_strong"].astype(int) == 1
    miss = [a for a in accs if a not in am.index]
    bad = [a for a in miss if rc.loc[a, "isolate"] == 1 or rc.loc[a, "hq"] == 1]
    if bad:
        raise ValueError(f"isolate/HQ genomes missing from amido_domains_per_genome.tsv: {bad[:5]}")
    # the amido table covers isolate/HQ genomes only: AsnA is 'not assessed' (NaN) for LQ MAGs
    M["AsnA"] = [(am.loc[a, "AsnA"] > 0) if a in am.index else np.nan for a in accs]
    return M


def panel_e(ax, R):
    rc = D.tsv("route_calls").set_index("acc")
    tree = Phylo.read(D.PATHS["A_tree"], "newick")
    _root_A(tree, rc)
    tree.ladderize(reverse=True)
    good = lambda a: rc.loc[a, "isolate"] == 1 or rc.loc[a, "hq"] == 1
    state = {t.name: (None if not good(t.name) else (1 if rc.loc[t.name, "routeless"] == 1 else 0)) for t in tree.get_terminals()}
    lcl = _loss_clades_tree(tree, state)
    lay = TP.layout(tree)
    accs = [t.name for t in lay["tips"]]; N = len(accs); pos = {a: i for i, a in enumerate(accs)}
    R.src("e", [D.PATHS["A_tree"], D.PATHS["A_tips"]], "species tree (losses.py), rooted on non-Atopobiaceae Coriobacteriia (as losses.py)",
          S + ":panel_e")
    R.src("e", D.PATHS["route_calls"], "routes/routeless/isolate/hq (LQ MAG = unknown); GatA,GatB_best>=200; GatC_best>=TC(47.1)", S + ":panel_e")
    R.src("e", D.PATHS["route_status"], "GlnRS_best>=250 or beta-barrel protein; GluRS_strong", S + ":panel_e")
    R.src("e", D.PATHS["amido"], "AsnA Pfam copies > 0 (table covers isolate/HQ genomes; LQ MAG cells left blank)", S + ":panel_e")
    R.src("e", D.PATHS["A_losses"], "cross-check of the recomputed loss clades", S + ":panel_e")
    info = []
    for cl in lcl:
        tn = [t.name for t in cl.get_terminals()]
        kn = [a for a in tn if state[a] == 1]
        iso = sum(rc.loc[a, "isolate"] == 1 for a in tn)
        spp = collections.Counter(rc.loc[a, "species"] for a in kn).most_common()
        gen = collections.Counter(rc.loc[a, "genus"] for a in kn).most_common(1)[0][0]
        name = _short_taxon(spp[0][0]) if spp[0][1] >= 0.8 * len(kn) else _short_taxon(gen)
        ys = [pos[a] for a in tn]
        info.append(dict(n_tips=len(tn), n_known=len(kn), n_iso=int(iso), name=name, y0=min(ys), y1=max(ys)))
    li = pd.DataFrame(info).sort_values("n_known", ascending=False)
    gen_tab = D.tsv("A_losses")
    ok = (len(li) == len(gen_tab)) and sorted(li.n_known) == sorted(gen_tab.n_known_routeless) and sorted(li.n_iso) == sorted(gen_tab.n_isolates)
    R.check("e", "13 loss clades; 8 with >=3 route-less genomes; 6 with isolates (analysis notes; draft text: 8 clades, 6 isolate-supported)",
            "analysis notes; draft text", f"{len(li)} clades; >=3: {(li.n_known >= 3).sum()}; with isolate: {(li.n_iso >= 1).sum()}",
            ok and (li.n_known >= 3).sum() == 8 and (li.n_iso >= 1).sum() == 6)
    R.num("e", "loss_clades", int(len(li))); R.num("e", "ge3", int((li.n_known >= 3).sum()))
    R.num("e", "with_isolate", int((li.n_iso >= 1).sum())); R.num("e", "n_tips", N)
    tipacc = [t_.name for t_ in tree.get_terminals()]
    rli_tree = [a_ for a_ in tipacc if rc.loc[a_, "routeless"] == 1 and rc.loc[a_, "isolate"] == 1]
    ncu = sum(a_ in D.cultured_accs() for a_ in rli_tree)
    R.check("e", "every route-less isolate in the Atopobiaceae tree is an audited cultured isolate (isolate audit)", "results/isolate_audit.tsv",
            f"{ncu}/{len(rli_tree)}", ncu == len(rli_tree))
    R.num("e", "clades", li[["name", "n_tips", "n_known", "n_iso"]].to_dict("records"))
    lan = li[li.name == "Lancefieldella"]
    lan_all = rc[rc.group.isin(["LAN", "EXC"])]
    n_rl_lan = int((lan_all.routeless == 1).sum()); n_iso_lan = int((lan_all.isolate == 1).sum())
    n_iso_rl = int(((lan_all.routeless == 1) & (lan_all.isolate == 1)).sum())
    R.num("e", "lancefieldella", dict(routeless=n_rl_lan, genomes=int(len(lan_all)), isolates=n_iso_lan, routeless_isolates=n_iso_rl))
    if len(lan):
        R.check("e", "C2: Lancefieldella 485/486 route-less incl. 13 of 14 isolates; the 14th is the misnamed GatCAB+ Marseille-QA0953",
                "draft text", f"{n_rl_lan}/{len(lan_all)} route-less; {n_iso_rl} of {n_iso_lan} isolates; clade isolates {int(lan.iloc[0].n_iso)}",
                n_rl_lan == 485 and len(lan_all) == 486 and n_iso_rl == 13 and n_iso_lan == 14)
    xt = 0.44
    xs = xt / lay["depth"].max()
    for r in li.itertuples():
        ax.add_patch(Rectangle((0, r.y0 - 0.5), xt + 0.01, r.y1 - r.y0 + 1, fc=RL, alpha=0.14 if r.n_known >= 3 else 0.10, lw=0, zorder=1))
    TP.draw_rect(ax, lay, x0=0.0, xscale=xs, color=INK2, lw=0.12, rasterized=True)
    M = _gene_matrix(accs)
    known = np.array([state[a] is not None for a in accs])
    stc = [UNKNOWN if state[a] is None else
           ROUTE[route_category(rc.loc[a, "routes"], "routeless" if rc.loc[a, "routeless"] == 1 else "bearing")] for a in accs]
    cols = [("Route status", stc), ("Non-MAG", [INK if rc.loc[a, "isolate"] == 1 else "white" for a in accs])]
    gcol = {"GatA": ROUTE["GatCAB"], "GatB": ROUTE["GatCAB"], "GatC": ROUTE["GatCAB"], "GlnRS": ROUTE["GlnRS"], "GluRS": INK2, "AsnA": INK2}
    for g_ in ("GatA", "GatB", "GatC", "GlnRS", "GluRS", "AsnA"):
        cols.append((g_, ["white" if (isinstance(v, float) and np.isnan(v)) else (gcol[g_] if v else FAINT) for v in M[g_].values]))
    x0, wcol = 0.46, 0.036
    img = np.ones((N, len(cols), 4))
    for j, (_, cl) in enumerate(cols):
        for i, cc in enumerate(cl):
            rgba = np.array(to_rgba(cc))
            if not known[i] and j >= 2:
                rgba[:3] = 1 - 0.4 * (1 - rgba[:3])
            img[i, j] = rgba
    ax.imshow(img, extent=(x0, x0 + wcol * len(cols), N - 0.5, -0.5), aspect="auto", interpolation="nearest", zorder=3, rasterized=True)
    for j, (nm, _) in enumerate(cols):
        ax.text(x0 + wcol * (j + 0.5), -6, nm, rotation=90, ha="center", va="bottom", fontsize=FS_TINY, color=INK)
    big = li[li.n_known >= 3].copy()
    big["yc"] = 0.5 * (big.y0 + big.y1)
    big["yl"] = _spread(big.yc.values, 26)
    xe = x0 + wcol * len(cols)
    for r in big.itertuples():
        ax.plot([xe + 0.005, xe + 0.025], [r.yc, r.yl], color=INK2, lw=0.3)
        ax.text(xe + 0.03, r.yl, f"{italic_taxa(r.name, require=True)} {r.n_known}/{r.n_iso}", va="center", ha="left", fontsize=FS_TINY,
                color=INK)
    ax.text(xe + 0.03, -6, "Route-less/\ncultured isolates", va="bottom", ha="left", fontsize=FS_TINY, color=INK)
    cor = [i for i, a in enumerate(accs) if rc.loc[a, "group"] == "COR"]
    ax.plot([-0.012, -0.012], [min(cor), max(cor)], color=INK2, lw=0.6)
    ax.text(-0.022, 0.5 * (min(cor) + max(cor)), "Other Coriobacteriia", rotation=90, ha="right", va="center", fontsize=FS_TINY, color=INK)
    atop = [i for i, a in enumerate(accs) if rc.loc[a, "group"] != "COR"]
    ax.plot([-0.012, -0.012], [min(atop), max(atop)], color=INK, lw=0.6)
    ax.text(-0.022, 0.5 * (min(atop) + max(atop)), "Atopobiaceae", rotation=90, ha="right", va="center", fontsize=FS_TINY, color=INK)
    ax.set_xlim(-0.05, 1.0); ax.set_ylim(N - 0.5, -0.5)
    blank_ax(ax)
    tips_ = pd.read_csv(D.PATHS["A_tips"], sep="\t")
    if set(tips_.acc) != set(accs):
        raise ValueError("A_atopobiaceae_tips.tsv does not match the tree tips")
    n_mark = int(tips_.n_markers.max())
    R.num("e", "markers", dict(max=n_mark, median=float(tips_.n_markers.median()), min=int(tips_.n_markers.min())))
    # 'N genomes, M markers; shaded = route-less clades; faded = LQ MAG' is in the legend (n_tips, markers, loss_clades)
    kh = [Rectangle((0, 0), 1, 1, fc=ROUTE[k], ec="none") for k in ("GatCAB", "GlnRS", "both", "none")] + \
         [Rectangle((0, 0), 1, 1, fc=UNKNOWN, ec="none"), Rectangle((0, 0), 1, 1, fc=INK, ec="none"),
          Rectangle((0, 0), 1, 1, fc=INK2, ec="none"), Rectangle((0, 0), 1, 1, fc=FAINT, ec="none"), Rectangle((0, 0), 1, 1, fc="white", ec=AXIS, lw=0.3)]
    ax.legend(kh, ["Route: GatCAB", "Route: GlnRS", "Route: both", "Route-less", "Route not assessed", "Non-MAG (raw isolate flag)",
                   "Gene present (Gat genes mid-blue, GlnRS light\nblue, GluRS and AsnA gray)", "Gene absent", "Not assessed (AsnA: low-quality MAG)"],
              loc="upper left", bbox_to_anchor=(0.0, -0.035), ncol=2, fontsize=FS_TINY, handlelength=0.8, handleheight=0.8, labelspacing=0.15,
              columnspacing=0.8, frameon=False)


# ============================================================================ f. Bacteriovoracia and Butyrivibrio
def panel_f(axes, R):
    axb, axc = axes
    rc = D.tsv("route_calls").set_index("acc")
    tax = {r.accession[3:]: dict(zip("dpcofgs", r.gtdb_taxonomy.split(";"))) for r in D.tsv("gtdb_subset").itertuples()}
    bo = D.tsv("bac_loss_order").set_index("acc")
    R.src("f", [D.PATHS["B_tree"], D.PATHS["gtdb_subset"]], "species tree (no Oligoflexia tips, so the outgroup rooting leaves it as it is); "
          "c__Bacteriovoracia, a clade of the unrooted tree, shown as the subtree rooted on their stem (as fig_bac_loss_order.py)",
          S + ":panel_f")
    R.src("f", D.PATHS["bac_loss_order"], "GlnRS, GatCAB, routeless, tRNAGln_N73 per tip; isolate_or_HQ==0 -> blank", S + ":panel_f")
    R.src("f", [D.PATHS["C_tree"], D.PATHS["route_calls"]], "Butyrivibrio species tree, midpoint-rooted, pruned to g__Butyrivibrio", S + ":panel_f")
    t = Phylo.read(D.PATHS["B_tree"], "newick")
    t.root_with_outgroup([x for x in t.get_terminals() if tax.get(x.name, {}).get("c") == "c__Oligoflexia"])
    keep = [x for x in t.get_terminals() if tax.get(x.name, {}).get("c") == "c__Bacteriovoracia"]
    st = Phylo.BaseTree.Tree(root=t.common_ancestor(keep), rooted=True)
    for x in [x for x in st.get_terminals() if tax.get(x.name, {}).get("c") != "c__Bacteriovoracia"]:
        st.prune(x)
    st.ladderize(reverse=True)
    lay = TP.layout(st); accs = [x.name for x in lay["tips"]]; N = len(accs)
    if set(accs) - set(bo.index):
        raise ValueError("Bacteriovoracia tips missing from bac_loss_order.tsv")
    TP.draw_rect(axb, lay, xscale=0.44 / lay["depth"].max(), color=INK2, lw=0.15, rasterized=True)
    good = bo.loc[accs, "isolate_or_HQ"].fillna(0).astype(int).values == 1
    tracks = [("GlnRS", lambda r: ROUTE["GlnRS"] if r.GlnRS == 1 else FAINT),
              ("GatCAB", lambda r: ROUTE["GatCAB"] if r.GatCAB == 1 else FAINT),
              ("Route-less", lambda r: RL if r.routeless == 1 else FAINT),
              ("tRNA-Gln A73", lambda r: INK if r.tRNAGln_N73 == "A" else FAINT)]
    img = np.ones((N, len(tracks), 4))
    for i, a in enumerate(accs):
        r = bo.loc[a]
        for j, (_, f) in enumerate(tracks):
            img[i, j] = to_rgba(f(r)) if good[i] else to_rgba("white")
    x0, w = 0.48, 0.07
    axb.imshow(img, extent=(x0, x0 + w * len(tracks), N - 0.5, -0.5), aspect="auto", interpolation="nearest", rasterized=True)
    for j, (nm, _) in enumerate(tracks):
        axb.text(x0 + w * (j + 0.5), -3, nm, rotation=90, ha="center", va="bottom", fontsize=FS_TINY)
    gen = [tax.get(a, {}).get("g", "") for a in accs]
    labs = []
    for gname in ("g__Bacteriovorax", "g__Peredibacter", "g__Halobacteriovorax_A", "g__Halobacteriovorax", "g__UBA845"):
        ii = [i for i, g in enumerate(gen) if g == gname]
        if ii:
            labs.append((np.median(ii), gname[3:] + (" (GTDB placeholder genus)" if gname.startswith("g__UBA") else "")))
    yl = _spread([a for a, _ in labs], 9)
    xe = x0 + w * len(tracks)
    for (yc, nm), y_ in zip(labs, yl):
        axb.plot([xe + 0.005, xe + 0.025], [yc, y_], color=INK2, lw=0.3)
        axb.text(xe + 0.03, y_, italic_taxa(nm, require=True), fontsize=FS_TINY, va="center")
    axb.set_xlim(-0.02, 1.0); axb.set_ylim(N - 0.5, -0.5); blank_ax(axb)
    kn = int(good.sum()); n_rl = int(((bo.loc[accs, "routeless"] == 1) & good).sum())
    n_gl = int(((bo.loc[accs, "GlnRS"] == 1) & good).sum()); n_gc = int(((bo.loc[accs, "GatCAB"] == 1) & good).sum())
    R.num("f", "bacteriovoracia", dict(tips=N, isolate_or_HQ=kn, routeless=n_rl, GlnRS=n_gl, GatCAB=n_gc,
                                       A73_routeless=int(((bo.loc[accs, "tRNAGln_N73"] == "A") & (bo.loc[accs, "routeless"] == 1) & good).sum())))
    axb.text(0.0, -3, f"Bacteriovoracia,\n{N} genomes", fontsize=FS_SMALL, va="bottom", color=INK, linespacing=1.05)
    # the route-call tally ('isolate/HQ N: GlnRS, GatCAB, route-less; blank = LQ MAG') is in the legend (R.num 'bacteriovoracia')
    kb = [Rectangle((0, 0), 1, 1, fc=c_, ec="none") for c_ in (ROUTE["GlnRS"], ROUTE["GatCAB"], RL, INK, FAINT)] + \
         [Rectangle((0, 0), 1, 1, fc="white", ec=AXIS, lw=0.3)]
    kb_labels = ["GlnRS present", "GatCAB present", "Route-less", "tRNA-Gln A73", "Absent / other base", "Low-quality MAG (not assessed)"]
    tc_ = Phylo.read(D.PATHS["C_tree"], "newick"); tc_.root_at_midpoint()
    keepb = [x for x in tc_.get_terminals() if rc.loc[x.name, "genus"] == "g__Butyrivibrio"]
    sub = Phylo.BaseTree.Tree(root=tc_.common_ancestor(keepb), rooted=True)
    for x in [x for x in sub.get_terminals() if rc.loc[x.name, "genus"] != "g__Butyrivibrio"]:
        sub.prune(x)
    sub.ladderize(reverse=True)
    lay2 = TP.layout(sub); acc2 = [x.name for x in lay2["tips"]]; N2 = len(acc2)
    TP.draw_rect(axc, lay2, xscale=0.44 / lay2["depth"].max(), color=INK2, lw=0.15, rasterized=True)
    good2 = np.array([rc.loc[a, "isolate"] == 1 or rc.loc[a, "hq"] == 1 for a in acc2])
    tr2 = [lambda a: ROUTE["GlnRS"] if "GlnRS" in rc.loc[a, "routes"] else FAINT,
           lambda a: ROUTE["GatCAB"] if "GatCAB" in rc.loc[a, "routes"] else FAINT,
           lambda a: RL if rc.loc[a, "routeless"] == 1 else FAINT]
    img2 = np.ones((N2, 3, 4))
    for i, a in enumerate(acc2):
        for j, f in enumerate(tr2):
            img2[i, j] = to_rgba(f(a)) if good2[i] else to_rgba("white")
    axc.imshow(img2, extent=(x0, x0 + w * 3, N2 - 0.5, -0.5), aspect="auto", interpolation="nearest", rasterized=True)
    fib = [i for i, a in enumerate(acc2) if rc.loc[a, "species"] == "s__Butyrivibrio fibrisolvens"]
    if fib:
        axc.plot([x0 + w * 3 + 0.005, x0 + w * 3 + 0.025], [np.mean(fib)] * 2, color=INK2, lw=0.3)
        axc.text(x0 + w * 3 + 0.03, np.mean(fib), "B. fibrisolvens", fontsize=FS_TINY, va="center", style="italic")
    axc.set_xlim(-0.02, 1.0); axc.set_ylim(N2 - 0.5, -0.5); blank_ax(axc)
    axc.legend(kb, kb_labels, loc="upper left", bbox_to_anchor=(0.0, -0.03), ncol=2, fontsize=FS_TINY, handlelength=0.8, handleheight=0.8,
               labelspacing=0.15, columnspacing=0.8, frameon=False, title="Both trees", title_fontsize=FS_TINY, alignment="left")
    n2rl = int(sum(rc.loc[a, "routeless"] == 1 and good2[i] for i, a in enumerate(acc2)))
    n2gl = int(sum("GlnRS" in rc.loc[a, "routes"] and good2[i] for i, a in enumerate(acc2)))
    R.num("f", "butyrivibrio", dict(tips=N2, isolate_or_HQ=int(good2.sum()), routeless=n2rl, GlnRS=n2gl))
    axc.text(0.0, -1, italic_taxa(f"Butyrivibrio, {N2} genomes (GlnRS {n2gl}, route-less {n2rl})", require=True), fontsize=FS_SMALL,
             va="bottom", color=INK)


# ============================================================================ g. not a threshold effect
def panel_g(ax, R):
    iso = D.tsv("iso_check"); rc = D.tsv("route_calls").set_index("acc"); rs = D.tsv("route_status")
    t = D.tc()
    iso = iso[iso.acc.map(rc.routeless) == 1].copy()
    R.src("g", D.PATHS["iso_check"], "route-less isolates (route_calls routeless==1): prot_*_best, sixframe_*_unexplained", S + ":panel_g")
    R.src("g", [D.PATHS["route_status"], D.PATHS["route_calls"]],
          "isolates of the study set carrying the route: GatCAB+ for Gat models, GlnRS+ for GlnRS; *_best bits", S + ":panel_g")
    R.src("g", D.PATHS["tc_models"], "trusted cutoffs: TIGR00132/00133/00135/00134/02153/00440", S + ":panel_g")
    rsi = rs[rs.acc.map(rc.isolate) == 1]
    cab = rsi[rsi.acc.map(rc.routes).str.contains("GatCAB")]
    gln = rsi[rsi.acc.map(rc.routes).str.contains("GlnRS")]
    R.num("g", "n_routeless_isolates", int(len(iso))); R.num("g", "n_GatCAB_isolates", int(len(cab))); R.num("g", "n_GlnRS_isolates", int(len(gln)))
    cult = D.cultured_accs(); ncult = int(iso.acc.isin(cult).sum())
    R.num("g", "n_routeless_isolates_audited_cultured", ncult)
    R.src("g", D.PATHS["isolate_audit"], "route-less isolates of the study set: all audited cultured (check)", S + ":panel_g")
    R.check("g", "every route-less isolate of the study set is an audited cultured isolate (isolate audit)", "results/isolate_audit.tsv",
            f"{ncult}/{len(iso)}", ncult == len(iso))
    models = [("GatA", "prot_GatA_best", "GatA_best", "sixframe_GatA_unexplained", "TIGR00132.1", cab),
              ("GatB", "prot_GatB_best", "GatB_best", "sixframe_GatB_unexplained", "TIGR00133.1", cab),
              ("GatC", "prot_GatC_best", "GatC_best", "sixframe_GatC_unexplained", "TIGR00135.1", cab),
              ("GatE", "prot_GatE_best", "GatE_best", "sixframe_GatE_unexplained", "TIGR00134.1", cab),
              ("GatD*", "prot_GatD_best", "GatD_best", "sixframe_GatD_unexplained", "TIGR02153.1", cab),
              ("GlnRS*", "prot_GlnRS_best", "GlnRS_best", "sixframe_GlnRS_unexplained", "TIGR00440.1", gln)]
    rng = np.random.default_rng(3)
    yl = lambda v: np.log10(np.asarray(v, dtype=float) + 1)
    mx = {}
    for i, (nm, pc, bc, sc, mdl, ref) in enumerate(models):
        b = ref[bc].astype(float).values
        ax.scatter(i - 0.22 + rng.uniform(-0.07, 0.07, len(b)), yl(b), s=1.4, c=BEARING, lw=0, zorder=2)
        p = iso[pc].astype(float).values
        ax.scatter(i + 0.04 + rng.uniform(-0.06, 0.06, len(p)), yl(p), s=1.8, c=RL, lw=0, zorder=3)
        s6 = iso[sc].astype(float).values
        ax.scatter(i + 0.27 + rng.uniform(-0.04, 0.04, len(s6)), yl(s6), s=2.4, marker="x", c=INK, lw=0.3, zorder=3)
        ax.plot([i - 0.38, i + 0.38], [yl(t[mdl])] * 2, color=INK, lw=0.8, zorder=4)
        mx[nm] = dict(routeless_prot_max=float(np.nanmax(p)), sixframe_unexplained_max=float(np.nanmax(s6)), TC=t[mdl],
                      route_bearing_min=float(np.nanmin(b)), route_bearing_median=float(np.nanmedian(b)), route_bearing_max=float(np.nanmax(b)))
    R.num("g", "bits", mx)
    bb = iso["sixframe_tRNA-synt_1c_C_unexplained"].astype(float)
    R.num("g", "beta_barrel_sixframe_unexplained_max", float(bb.max()))
    claim = dict(GatA=14.5, GatB=9.6, GatC=15.0)
    ok = all(abs(mx[k]["sixframe_unexplained_max"] - v) < 0.05 for k, v in claim.items()) and abs(bb.max() - 13.0) < 0.05
    R.check("g", "max unexplained six-frame bits per isolate: GatA 14.5, GatB 9.6, GatC 15.0, beta-barrel 13.0 (draft text)",
            "draft text", {k: mx[k]["sixframe_unexplained_max"] for k in claim} | {"beta_barrel": float(bb.max())}, ok)
    ax.set_xticks(range(len(models))); ax.set_xticklabels([m[0] for m in models], fontsize=FS_SMALL)
    ticks = [0, 10, 30, 100, 300, 1000]
    ax.set_yticks(yl(ticks)); ax.set_yticklabels([str(x) for x in ticks])
    ax.set_ylabel("Best HMM score (bits)")
    clean_ax(ax, "y")
    hs = [Line2D([0], [0], marker="o", ls="", ms=2.2, mfc=BEARING, mec="none"),
          Line2D([0], [0], marker="o", ls="", ms=2.2, mfc=RL, mec="none"),
          Line2D([0], [0], marker="x", ls="", ms=2.4, mec=INK, mew=0.5), Line2D([0], [0], color=INK, lw=0.8)]
    wmm = ax.get_position().width * fig_mm(ax)[0]; hmm_ = ax.get_position().height * fig_mm(ax)[1]
    ax.legend(hs, [f"Non-MAG genomes with the route\n({len(cab)} GatCAB+, {len(gln)} GlnRS+)", f"Route-less cultured isolates ({len(iso)}), proteins",
                   "Route-less, six-frame (unexplained)", "Trusted cutoff"], loc="lower left", fontsize=FS_TINY,
              bbox_to_anchor=(0.0, 1.0), ncol=1, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.3)   # above the axes (2026-12-09)
    ax.set_ylim(-0.06, yl(1500))
    frp = os.path.join(os.path.dirname(D.PATHS["bs_fs"]), "fsblast_regions.tsv")
    fr = pd.read_csv(frp, sep="\t")
    R.src("g", frp, "PGAP products of the route-less regions hit by the GatD and GlnRS references (verdict paralog_explained)", S + ":panel_g")
    fr = fr[fr.role == "routeless"]
    prod = fr.pgap_product.fillna("").str.lower()
    asn_ = (fr.fam == "GatD") & prod.str.contains("asparaginase")
    glu_ = (fr.fam == "GlnRS") & prod.str.contains("glutamate--trna ligase")
    gluq_ = (fr.fam == "GlnRS") & prod.str.contains("glutamyl-q|glutamyl-queuosine")
    nD, nG = int((fr.fam == "GatD").sum()), int((fr.fam == "GlnRS").sum())
    para = dict(GatD_asparaginase=[int(asn_.sum()), nD], GlnRS_GluRS=[int(glu_.sum()), nG], GlnRS_GluQRS=[int(gluq_.sum()), nG],
                other_route_gene_regions=int((~fr.fam.isin(["GatD", "GlnRS"])).sum()))
    R.num("g", "paralog_regions", para)
    # the '*paralog hits' footnote is in the legend ; its numbers are R.num 'paralog_regions'



def _fsblast(R, letter):
    """Frameshift-aware blastx: route-gene hits in route-less panel genomes; sister positive controls vs their route calls.
    Panel genomes and roles from panel_roles.tsv (acc, role, lineage, gc; 2026-12-21, D.PATHS['bs_roles'])."""
    fs = D.tsv("bs_fs"); pg_path = D.PATHS["bs_roles"]
    pg = pd.read_csv(pg_path, sep="\t"); rc = D.tsv("route_calls").set_index("acc")
    R.src(letter, pg_path, "panel genomes (role routeless / sister) scanned by the frameshift-aware blastx", S + ":_fsblast")
    R.src(letter, D.PATHS["route_calls"], "routes of the sister panel genomes (denominators for the positive controls)", S + ":_fsblast")
    n_rl = int((pg.role == "routeless").sum()); sis_acc = list(pg[pg.role == "sister"].acc)
    miss = [a for a in sis_acc if a not in rc.index]
    if miss:
        raise ValueError(f"sister panel genomes missing from route_calls: {miss}")
    routes = rc.loc[sis_acc, "routes"].astype(str)
    carriers = {g_: int(routes.str.contains("GatCAB").sum()) for g_ in ("GatA", "GatB", "GatC")}
    carriers["GlnRS"] = int(routes.str.contains("GlnRS").sum())
    rg = fs[fs.verdict == "route_gene"]
    rl_hits = int(rg[rg.role == "routeless"].n_regions.sum())
    found = {k: int(v) for k, v in rg[rg.role == "sister"].groupby("fam").n_genomes.max().items()}
    out = dict(n_routeless_genomes=n_rl, n_sister_genomes=len(sis_acc), routeless_route_gene_regions=rl_hits,
               sister_found={g_: [found.get(g_, 0), carriers[g_]] for g_ in ("GatA", "GatB", "GatC", "GlnRS")})
    rl_g = {k: int(v) for k, v in rg[rg.role == "routeless"].groupby("fam").n_genomes.max().items()}
    out["routeless_genomes_with_hit"] = {g_: [rl_g.get(g_, 0), n_rl] for g_ in ("GatA", "GatB", "GatC", "GlnRS")}
    txt = (f"frameshift-aware blastx: {rl_hits} Gat/GlnRS hits in {n_rl} route-less genomes; sister route genes found in "
           + ", ".join(f"{g_} {out['sister_found'][g_][0]}/{out['sister_found'][g_][1]}" for g_ in ("GatA", "GatB", "GatC", "GlnRS")) + " carriers")
    return out, txt   # one sentence; callers wrap it to their width

# ============================================================================ h. not an annotation blind spot
def panel_h(ax, R):
    """Supplementary absence figure A: the frameshift-aware DIAMOND blastx of the route
    genes over the 47 route-less panel genomes and 15 route-bearing sisters. Per route gene, the fraction of genomes with a route-gene
    region: sister carriers of that gene (positive controls, route-bearing marker) and route-less genomes (route-less marker), with k/n."""
    fs = D.tsv("bs_fs")
    R.src("h", D.PATHS["bs_fs"], "verdict=='route_gene' rows per role and family (n_genomes)", S + ":panel_h")
    fsb, fs_txt = _fsblast(R, "h")
    R.num("h", "frameshift_blastx", fsb)
    if fsb["routeless_route_gene_regions"] != sum(v[0] for v in fsb["routeless_genomes_with_hit"].values()):
        raise ValueError("S2A: route-less route-gene regions and per-family genomes with a hit disagree")
    fams = ("GatA", "GatB", "GatC", "GlnRS")
    for yy, g_ in enumerate(fams):
        for (k, n), col, dy in ((fsb["sister_found"][g_], BEARING, -0.17), (fsb["routeless_genomes_with_hit"][g_], RL, 0.17)):
            lo, hi = D.wilson(k, n)
            ax.plot([lo, hi], [yy + dy, yy + dy], color=INK2, lw=0.6, zorder=2)
            ax.scatter([k / n], [yy + dy], s=9, c=col, lw=0, zorder=3)
            ax.text(1.04, yy + dy, f"{k}/{n}", transform=ax.get_yaxis_transform(), va="center", fontsize=FS_TINY, color=INK)
    ax.set_yticks(range(len(fams))); ax.set_yticklabels(list(fams), fontsize=FS_TINY)
    ax.set_ylim(len(fams) - 0.45, -0.55)
    ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Genomes with a route-gene region", fontsize=FS_SMALL)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.legend([Line2D([0], [0], marker="o", ls="", ms=2.8, mfc=BEARING, mec="none"), Line2D([0], [0], marker="o", ls="", ms=2.8, mfc=RL, mec="none")],
              ["Route-bearing sisters (carriers)", "Route-less genomes"], loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1,
              fontsize=FS_TINY, borderaxespad=0.2, handletextpad=0.3, labelspacing=0.2)
    # the method (DIAMOND --frameshift, references, verdicts) and the k/n are in the legend; numbers: R.num 'frameshift_blastx'


# ============================================================================ i. structure level
def panel_i(ax, R):
    cal = D.tsv("foldlib_calib").set_index("member")
    mem = pd.read_csv(D.PATHS["foldlib_members"], sep="\t", header=None, names=["member", "uniprot", "name"])
    up2m = dict(zip(mem.uniprot, mem.member))
    h = pd.read_csv(D.PATHS["esm2_foldlib_hits"], sep="\t", header=None, usecols=[0, 1, 3], names=["query", "target", "bits"])
    h["member"] = h.target.str.split("-").str[1].map(up2m)
    if h.member.isna().any():
        raise ValueError("fold-library hits with unknown members")
    prot = set(pd.read_csv(D.PATHS["proteome_struct"], sep="\t").locus)      # the 1,358 RefSeq proteins (the hit table also holds the
    h = h[h["query"].isin(prot)]                                               # positive-control queries of the calibration)
    nmod = len([f for f in os.listdir(D.PATHS["esm2_metrics_dir"]) if f.endswith(".json")])
    if nmod != len(prot):
        raise ValueError(f"S2B: {nmod} model metrics vs {len(prot)} proteins in the RefSeq proteome table")
    R.src("i", D.PATHS["esm2_metrics_dir"], "one metrics JSON per ESMFold2 model of the NCBI RefSeq L. parvula proteome (GCF_000024225.1): "
          "the model count in the legend", S + ":panel_i")
    R.num("i", "n_models", nmod)
    R.src("i", D.PATHS["esm2_foldlib_hits"], "foldseek 3Di+AA hits (E<=10) of the L. parvula ESMFold2 proteome vs the fold library; max bits per member",
          S + ":panel_i")
    R.src("i", D.PATHS["foldlib_calib"], "pos_min_bits = weakest positive-control query; decoy_max_bits (ESMFold2 models of the 1,358 RefSeq "
          "L. parvula proteins) recorded as cross-check", S + ":panel_i")
    R.src("i", D.PATHS["foldlib_members"], "member -> UniProt", S + ":panel_i")
    show = [("gatA", "GatA"), ("gatB", "GatB"), ("gatC", "GatC"), ("gatE", "GatE"), ("yqeY", "YqeY"), ("glnS", "GlnRS (E. coli)"),
            ("glnS_Drad", "GlnRS (D. rad.)"), ("GLN4", "GlnRS (yeast)"), ("gatD", "GatD*"), ("gltX", "GluRS")]
    mx = h.groupby("member").bits.max()
    out = []
    XL_, S_DOT = (8, 8000), 7
    W_, H_ = ax_mm(ax)
    d_mm = S_DOT ** 0.5 * 25.4 / 72                                      # marker diameter (mm)
    offset = []
    for i, (m, lab) in enumerate(show):
        pos = float(cal.loc[m, "pos_min_bits"]); dec = float(mx.get(m, 0.0))
        out.append(dict(member=m, pos_min=pos, lpar_esm2_max=dec, decoy_max=float(cal.loc[m, "decoy_max_bits"])))
        if dec != float(cal.loc[m, "decoy_max_bits"]):
            raise ValueError(f"S2B {m}: proteome maximum {dec} differs from the calibration's decoy maximum {cal.loc[m, 'decoy_max_bits']}")
        # where the two dots of a row would overlap, offset them vertically (L. parvula above), x unchanged
        y_pos = y_dec = i
        if abs(np.log10(pos) - np.log10(max(dec, 1))) * W_ / np.log10(XL_[1] / XL_[0]) < d_mm + 0.3:
            dy_ = (d_mm + 0.3) / 2 * len(show) / H_
            y_dec, y_pos = i - dy_, i + dy_
            offset.append(lab)
        else:
            ax.plot([max(dec, 1), pos], [i, i], color=AXIS, lw=0.8, zorder=1)
        ax.scatter([pos], [y_pos], s=S_DOT, c=DARK, zorder=3, lw=0)
        ax.scatter([max(dec, 1)], [y_dec], s=S_DOT, c=RL, zorder=3, lw=0)
    R.num("i", "rows", out)
    R.num("i", "dots_offset_vertically", offset)                          # display only: rows whose two dots would overlap (legend)
    sep = all(o["lpar_esm2_max"] < o["pos_min"] for o in out if o["member"] in ("gatA", "gatB", "gatC", "gatE", "yqeY"))
    R.check("i", "complete separation for GatA/B/C/E and YqeY folds (fold library)", "analysis notes",
            {o["member"]: (o["lpar_esm2_max"], o["pos_min"]) for o in out[:5]}, sep,
            "ESMFold2 maxima over the 1,358 RefSeq L. parvula proteins (the fold-library decoys)")
    ax.set_xscale("log"); ax.set_xlim(*XL_)
    ax.set_yticks(range(len(show))); ax.set_yticklabels([italic_taxa(s[1]) for s in show], fontsize=FS_TINY)
    ax.set_ylim(len(show) - 0.5, -0.5)
    ax.set_xlabel("Foldseek score (bits)", fontsize=FS_SMALL)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.legend([Line2D([0], [0], marker="o", ls="", ms=2.4, mfc=DARK, mec="none"), Line2D([0], [0], marker="o", ls="", ms=2.4, mfc=RL, mec="none")],
              ["Positive control (weakest)", italic_taxa(f"Best of {nmod:,} L. parvula ESMFold2 models")], loc="lower left", fontsize=FS_TINY,
              bbox_to_anchor=(-20.0 / (ax.get_position().width * fig_mm(ax)[0]), 1.0), ncol=1, borderaxespad=0.3)
    gd = h[h.member == "gatD"].sort_values("bits", ascending=False).iloc[0]
    ps = pd.read_csv(D.PATHS["proteome_struct"], sep="\t").set_index("locus")
    R.src("i", D.PATHS["proteome_struct"], "RefSeq locus_tag, product and best fold-library member of the L. parvula proteins behind the top "
          "hit of each row (locus = protein_id = foldseek query)", S + ":panel_i")
    gdp = ps.loc[gd.query]
    R.num("i", "gatD_top_hit", dict(locus=str(gdp.locus_tag), protein_id=gd.query, bits=float(gd.bits), product=str(gdp["product"]),
                                    best_member=str(gdp.foldlib_member)))
    top = {}
    for m, lab in show:                      # the L. parvula protein behind each row's best score (paralogs; GluRS = presence control)
        x = h[h.member == m].sort_values("bits", ascending=False)
        if len(x):
            q = x.iloc[0]
            if q.query not in ps.index:
                raise ValueError(f"S2B {m}: top-hit protein {q.query} not in the RefSeq proteome table")
            top[lab] = dict(locus=str(ps.loc[q.query, "locus_tag"]), protein_id=q.query, bits=float(q.bits), product=str(ps.loc[q.query, "product"]))
    R.num("i", "top_hits", top)
    gl_ = [top[k] for k in ("GlnRS (E. coli)", "GlnRS (D. rad.)", "GlnRS (yeast)") if k in top]
    same_gl = len({x["locus"] for x in gl_}) == 1
    R.num("i", "gln_rows_same_locus", bool(same_gl))
    # the '*GatD-fold hit = ...' footnote is in the legend ; numbers: gatD_top_hit, top_hits, gln_rows_same_locus


# ============================================================================ j. clean deletions
def _draw_genes(ax, y, g, off, scale, colors, h=0.30):
    for r in g.itertuples():
        xa, xb = (r.start - off) * scale, (r.end - off) * scale
        head = min((xb - xa) * 0.35, 0.03)
        c = colors.get(r.pid, MID2)
        if r.strand == 1:
            poly = [(xa, y - h / 2), (xb - head, y - h / 2), (xb, y), (xb - head, y + h / 2), (xa, y + h / 2)]
        else:
            poly = [(xb, y - h / 2), (xa + head, y - h / 2), (xa, y), (xa + head, y + h / 2), (xb, y + h / 2)]
        ax.add_patch(Polygon(poly, closed=True, fc=c, ec="white", lw=0.25, zorder=3))


def panel_j(ax, R):
    R.src("j", D.PATHS["locus"], "DIAMOND homologs of the +-8 flanking genes; 'SYNTENIC slot' note (anchors, genes between)", S + ":panel_j")
    R.src("j", [f"{D.PATHS['genes_dir']}/{a}.tsv.gz" for a in ("GCF_000468815.1", "GCF_001552785.1", "GCF_023206215.1", "GCF_037113525.1")],
          "pyrodigal gene coordinates (start, end, strand)", S + ":panel_j")
    pairs = [("ATO_gat_Aminutum_vs_Adeltae", "A. minutum", "A. deltae", {"GatA", "GatB", "GatC"}, ROUTE["GatCAB"], "gatBAC"),
             ("BUT_glnS_Bfib_C_vs_Bfib_D1", "B. fibrisolvens_C", "B. fibrisolvens D1", {"GlnRS"}, ROUTE["GlnRS"], "glnS")]
    # ax: one axes (the pairs stacked) or a list of one axes per pair (side by side, 2026-12-21). Both pairs share one bp scale (the
    # longer locus spans the axes width), so the one 2 kb bar holds for both (until 2026-12-21 each pair had its own scale and the bar
    # matched the lower pair only).
    axs = list(ax) if isinstance(ax, (list, tuple)) else [ax] * len(pairs)
    if len(axs) != len(pairs):
        raise ValueError(f"panel_j: {len(axs)} axes for {len(pairs)} pairs")
    for a_ in set(axs):
        blank_ax(a_)
    stacked = len(set(axs)) == 1
    lt = D.tsv("locus")
    out, loci = [], []
    for label, refname, qname, roles, col, gname in pairs:
        x = lt[(lt.label == label) & lt.ref_pid.notna()].copy()
        note = lt[(lt.label == label) & lt.ref_pid.isna()].note.iloc[0]
        ref, qry = x.ref.iloc[0], x["query"].iloc[0]
        gr = D.genes(ref).set_index("pid"); gq = D.genes(qry).set_index("pid")
        rg = gr.loc[x.ref_pid].reset_index()
        x["ref_role"] = x.ref_role.fillna("")
        route_pids = list(x[x.ref_role.isin(roles)].ref_pid)
        anchors = note.split("anchors ")[1].split(" on ")[0].split("..")
        ctg = note.split(" on ")[1].split(";")[0]
        ai = [int(a.split("__")[1]) for a in anchors]
        hits = x[x.query_hit.notna()].copy()
        hits["qi"] = hits.query_idx.astype(int)
        near = hits[(hits.query_contig == ctg) & (hits.qi.between(min(ai) - 12, max(ai) + 12))]
        qpids = [f"{qry}__{i:05d}" for i in range(near.qi.min(), near.qi.max() + 1)]
        qg = gq.loc[[p for p in qpids if p in gq.index]].reset_index()
        ra = rg[rg.pid == x[x.query_hit == anchors[0]].ref_pid.iloc[0]].iloc[0]
        qa = qg[qg.pid == anchors[0]].iloc[0]
        flip_q = (qa.strand != ra.strand)
        if flip_q:                                  # orient the query like the reference
            L_ = qg.end.max()
            qg = qg.assign(start=L_ - qg.end, end=L_ - qg.start, strand=-qg.strand)
            qa = qg[qg.pid == anchors[0]].iloc[0]
        roff = rg.start.min(); qoff = qa.start - (ra.start - roff)
        span = max(rg.end.max() - roff, qg.end.max() - qoff) - min(0, qg.start.min() - qoff)
        loci.append(dict(rg=rg, qg=qg, near=near, route_pids=route_pids, roff=roff, qoff=qoff, span=span))
        ngap = int(note.split("; ")[1].split(" genes")[0])    # no '0 genes in slot' marker (the synteny shows it; legend)
        out.append(dict(pair=label, slot_genes=ngap, n_flank_hits=int(len(near)), query_flipped=bool(flip_q)))
    scale = 1.0 / max(l_["span"] for l_ in loci)
    yb = 0.0
    for a_, l_, (label, refname, qname, roles, col, gname) in zip(axs, loci, pairs):
        rg, qg, near, roff, qoff = l_["rg"], l_["qg"], l_["near"], l_["roff"], l_["qoff"]
        x0 = -min(0, qg.start.min() - qoff) * scale            # a query that starts left of the reference
        _draw_genes(a_, yb + 1.0, rg, roff - x0 / scale, scale, {p: col for p in l_["route_pids"]})
        _draw_genes(a_, yb, qg, qoff - x0 / scale, scale, {})
        rr = rg[rg.pid.isin(l_["route_pids"])]
        a_.text(x0 + ((rr.start.min() + rr.end.max()) / 2 - roff) * scale, yb + 1.22, gname, ha="center", va="bottom", fontsize=FS_TINY,
                style="italic", color=INK)
        for r in near.itertuples():
            a = rg[rg.pid == r.ref_pid].iloc[0]; b = qg[qg.pid == r.query_hit]
            if not len(b):
                continue
            b = b.iloc[0]
            a_.add_patch(Polygon([(x0 + (a.start - roff) * scale, yb + 0.85), (x0 + (a.end - roff) * scale, yb + 0.85),
                                  (x0 + (b.end - qoff) * scale, yb + 0.15), (x0 + (b.start - qoff) * scale, yb + 0.15)], closed=True,
                                 fc=LIGHT, ec="none", zorder=1))
        a_.text(-0.02, yb + 1.0, italic_taxa(refname, require=True), ha="right", va="center", fontsize=FS_TINY, color=INK)
        a_.text(-0.02, yb, italic_taxa(qname, require=True), ha="right", va="center", fontsize=FS_TINY, color=INK)
        if stacked:
            yb -= 2.05
    R.num("j", "loci", out)
    R.check("j", "clean deletions: 0 genes in the gatCAB slot (A. deltae) and the glnS slot (B. fibrisolvens D1) (draft text)", "draft text",
            out, all(o["slot_genes"] == 0 for o in out))
    sb = 2000 * scale
    if stacked:
        axs[0].set_xlim(-0.02, 1.02); axs[0].set_ylim(yb + 1.35, 1.5)
        axs[0].plot([1.0 - sb, 1.0], [yb + 1.42, yb + 1.42], color=INK, lw=0.6)
        axs[0].text(1.0 - sb / 2, yb + 1.38, "2 kb", ha="center", va="top", fontsize=FS_TINY)
    else:                                                       # side by side: the bar under the last pair's query row, right
        for a_ in axs:
            a_.set_xlim(-0.02, 1.02); a_.set_ylim(-0.62, 1.5)
        axs[-1].plot([1.0 - sb, 1.0], [-0.42, -0.42], color=INK, lw=0.6)
        axs[-1].text(1.0 - sb - 0.01, -0.42, "2 kb", ha="right", va="center", fontsize=FS_TINY)


# ============================================================================ k. Gln codons still read as Gln
CODON_ORDER = [("LAN", "Lancefieldella", 1), ("FAN", "Fannyhessea", 1), ("ADE", "A. deltae", 1), ("OMA", "O. massiliensis", 1),
               ("OLI", "Olsenella_I", 1), ("RUG", "RUG721", 1), ("BUTl", "B. fibrisolvens", 1), ("BACl", "Bacteriovoracaceae", 1),
               ("ATOp", "Atopobiaceae", 0), ("CORp", "Coriobacteriia", 0), ("BUTp", "Butyrivibrio", 0),
               ("BACp", "Bacteriovoracaceae", 0), ("BDEp", "Bdellovibrionota", 0)]


def _qinv_ranges():
    """Fraction of Gln codons (CAA/CAG) at Gln-invariant alignment columns per lineage (codon test): min-max over the
    route-less and over the route-bearing lineages of CODON_ORDER."""
    raw = D.tsv("codon_raw")
    g = raw.groupby("lineage").agg(Qinv_Q=("Q_invariant_Qcodon", "sum"), Qinv_n=("Q_invariant_n", "sum"))
    miss = [k for k, _, _ in CODON_ORDER if k not in g.index]
    if miss:
        raise ValueError(f"codon lineages missing from codon_test_lineages.tsv: {miss}")
    f = {k: g.loc[k, "Qinv_Q"] / g.loc[k, "Qinv_n"] for k, _, _ in CODON_ORDER}
    rl = [f[k] for k, _, l in CODON_ORDER if l]; rb = [f[k] for k, _, l in CODON_ORDER if not l]
    return dict(routeless=[round(min(rl), 3), round(max(rl), 3)], bearing=[round(min(rb), 3), round(max(rb), 3)],
                n_routeless=len(rl), n_bearing=len(rb))


def panel_k(axes, R):
    ax1, ax2 = axes
    raw = D.tsv("codon_raw")
    g = raw.groupby("lineage").agg(genomes=("acc", "count"), Qinv_Q=("Q_invariant_Qcodon", "sum"), Qinv_n=("Q_invariant_n", "sum"),
                                    Einv_Q=("E_invariant_Qcodon", "sum"), Einv_n=("E_invariant_n", "sum"))
    gen_tab = D.tsv("codon").set_index("lineage")
    R.src("k", D.PATHS["codon"], "cross-check only: the per-lineage codon summary of the same run (codon panel from GTDB Prodigal proteins)",
          S + ":panel_k")
    ok = all((g.loc[k, ["Qinv_Q", "Qinv_n", "Einv_Q", "Einv_n"]].values == gen_tab.loc[k, ["Qinv_Q", "Qinv_n", "Einv_Q", "Einv_n"]].values).all()
             for k in gen_tab.index)
    R.check("k", "per-lineage codon counts equal codon_test_by_lineage.tsv", D.PATHS["codon"], f"{len(gen_tab)} lineages", ok)
    R.src("k", D.PATHS["codon_raw"], "per lineage: sum of Q_invariant_Qcodon/Q_invariant_n and E_invariant_Qcodon/E_invariant_n; Wilson 95% CI",
          S + ":panel_k")
    panel_dir = D.PATHS["codon_panel"]
    n_panel = len(glob.glob(f"{panel_dir}/*.faa"))
    if n_panel == 0:
        raise FileNotFoundError(f"no codon-test panel files in {panel_dir}")
    R.src("k", panel_dir, "component panel from GTDB r226 Prodigal proteins (one .faa per component; count = number of components)",
          S + ":panel_k")
    R.num("k", "n_panel_genes", n_panel)
    order = CODON_ORDER
    nrl_ = sum(l for _, _, l in order)
    if any(l for _, _, l in order[nrl_:]):
        raise ValueError("ED3A: the route-less lineages must come first in CODON_ORDER (the gap follows them)")
    ys = [i + (0.0 if less else 0.5) for i, (_, _, less) in enumerate(order)]    # no separator rule: half a row of space
    out = {}
    XL = {id(ax1): (0.88, 1.0), id(ax2): (0.0, 0.02)}
    clipped = []
    for i, (k, lab, less) in enumerate(order):
        r = g.loc[k]
        c = RL if less else BEARING
        for ax, kk, nn in ((ax1, "Qinv_Q", "Qinv_n"), (ax2, "Einv_Q", "Einv_n")):
            f = r[kk] / r[nn]; lo, hi = D.wilson(int(r[kk]), int(r[nn]))
            x0_, x1_ = XL[id(ax)]
            ax.plot([max(lo, x0_), min(hi, x1_)], [ys[i], ys[i]], color=c, lw=0.6)
            ax.scatter([f], [ys[i]], s=5, c=c, lw=0, zorder=3)
            if hi > x1_ or lo < x0_:            # interval runs past the axis: arrowhead at the clipped end (audit N11)
                ax.plot([x1_ if hi > x1_ else x0_], [ys[i]], marker=">" if hi > x1_ else "<", ms=2.2, color=c, clip_on=False, zorder=4)
                clipped.append(f"{lab}, {'Gln-invariant' if kk.startswith('Q') else 'Glu-invariant'}")
        out[k] = dict(Qinv=f"{int(r.Qinv_Q)}/{int(r.Qinv_n)}", Einv=f"{int(r.Einv_Q)}/{int(r.Einv_n)}", genomes=int(r.genomes))
    R.num("k", "lineages", out); R.num("k", "clipped_intervals", clipped)
    rl_rng = [g.loc[k, "Qinv_Q"] / g.loc[k, "Qinv_n"] for k, _, l in order if l]
    rb_rng = [g.loc[k, "Qinv_Q"] / g.loc[k, "Qinv_n"] for k, _, l in order if not l]
    R.num("k", "Qinv_range_routeless", [round(min(rl_rng), 3), round(max(rl_rng), 3)])
    R.num("k", "Qinv_range_bearing", [round(min(rb_rng), 3), round(max(rb_rng), 3)])
    R.check("k", "CAA/CAG at Q-invariant columns 0.942-0.975 route-less vs 0.951-0.997 route-bearing (codon panel recomputed from GTDB Prodigal proteins)",
            "recomputed codon panel", f"route-less {min(rl_rng):.3f}-{max(rl_rng):.3f}; route-bearing {min(rb_rng):.3f}-{max(rb_rng):.3f}",
            round(min(rl_rng), 3) == 0.942 and round(max(rl_rng), 3) == 0.975 and round(min(rb_rng), 3) == 0.951 and round(max(rb_rng), 3) == 0.997)
    ax1.set_yticks(ys); ax1.set_yticklabels([f"{italic_taxa(lab)} ({out[k]['genomes']})" for k, lab, _ in order], fontsize=FS_TINY)
    ax2.set_yticks(ys); ax2.set_yticklabels([])
    for ax in (ax1, ax2):
        ax.set_ylim(ys[-1] + 0.5, -0.5); clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ax1.set_xlim(0.88, 1.0); ax1.set_xticks([0.9, 1.0]); ax1.set_xlabel("Gln codons,\nGln-invariant", fontsize=FS_SMALL, linespacing=1.05)
    ax2.set_xlim(0, 0.02); ax2.set_xticks([0, 0.02]); ax2.set_xticklabels(["0", "0.02"])
    ax2.set_xlabel("Gln codons,\nGlu-invariant", fontsize=FS_SMALL, linespacing=1.05)
    ax2.legend([Line2D([0], [0], marker="o", ls="", ms=2.2, mfc=RL, mec="none"), Line2D([0], [0], marker="o", ls="", ms=2.2, mfc=BEARING, mec="none")],
               ["Route-less", "Route-bearing"], loc="lower right", fontsize=FS_TINY, bbox_to_anchor=(1.05, 1.0), ncol=2)


# ============================================================================ g. Gln codons are decoded as Gln in vivo (proteomics)
OMR = f"{DATA}/omics_results"
PROT_LABEL = {"final": "final_lt2kDa_2ppm", "pilot": "pilot_rep1_fiber_lt2kDa_2ppm"}
PROT_SENS = {"controls without E. hallii": "final_lt2kDa_2ppm_sensNoEhal", "E. hallii with the study's EH1-only DB": "final_lt2kDa_2ppm_sensEhalEH1"}
PROT_NAME = {"bfib": "B. fibrisolvens DSM 3071", "mels": "M. elsdenii DSM 20460", "prum": "P. ruminicola ATCC 19189",
             "ehalU": "E. hallii DSM 3353", "ehal": "E. hallii (EH1 DB)"}
PROT_SHORT = {"bfib": "B. fib", "mels": "M. els", "prum": "P. rum", "ehalU": "E. hal", "ehal": "E. hal (EH1)"}
PROT_ORDER = ["bfib", "mels", "prum", "ehalU", "ehal"]
PROT_ROUTELESS = "bfib"
CMP_REQ = {"search", "view", "residue", "codon", "routeless", "control", "sites_routeless", "obs_routeless", "sites_control", "obs_control",
           "frac0984_routeless", "frac0984_control", "diff", "diff_ci95", "min_detectable_excess", "frac0036_routeless", "frac0036_control"}
CMP_K = {"diff0036", "diff0036_ci95", "min_detectable_excess_0036"}          # K-form contrast columns (final runs only)
SAMP_REQ = {"tag", "search", "view", "residue", "codon", "sample", "n_obs", "plus0984", "plus0036"}
SUMM_REQ = {"tag", "search", "view", "residue", "codon", "n_obs", "frac_plus0984", "frac_plus0036"}


def _ci(s_):
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)\s*$", str(s_))
    if not m:
        raise ValueError(f"cannot parse CI {s_!r}")
    return float(m.group(1)), float(m.group(2))


def _need(df, cols, what):
    miss = sorted(set(cols) - set(df.columns))
    if miss:
        raise ValueError(f"{what}: schema mismatch, missing columns {miss}")


def _rule(d, lo, hi, X, dec=4):
    """pre-registered decision rule (analysis notes, 2026-11-25 22:00): upper 95% bound < X (the MDE) -> excess above X
    excluded; lower bound > 0 -> excess, to be examined. 'tie' = upper bound equals X at the table's precision (dec decimals), so the
    strict inequality cannot be decided from the rounded table."""
    if lo > 0:
        return "excess"
    if round(hi, dec) == round(X, dec):
        return "tie"
    if hi < X:
        return "excluded"
    return "not met"


def _dec(ci_str):
    return max(len(x.split(".")[1]) if "." in x else 0 for x in re.findall(r"\d+(?:\.\d+)?", str(ci_str)))


def _prot_stage():
    """Final tables when the final compare table exists, else the pilot (labelled). Fails loudly on schema mismatch."""
    stage = "final" if os.path.exists(f"{OMR}/prot_qsite_{PROT_LABEL['final']}_compare.tsv") else "pilot"
    base = f"{OMR}/prot_qsite_{PROT_LABEL[stage]}"
    cmp_ = pd.read_csv(base + "_compare.tsv", sep="\t"); samp = pd.read_csv(base + "_samples.tsv", sep="\t")
    summ = pd.read_csv(base + "_summary.tsv", sep="\t")
    _need(cmp_, CMP_REQ | (CMP_K if stage == "final" else set()), base + "_compare.tsv")
    _need(samp, SAMP_REQ, base + "_samples.tsv"); _need(summ, SUMM_REQ, base + "_summary.tsv")
    return stage, base, cmp_, samp, summ


VERD_REQ = {"search", "view", "residue", "codon", "routeless", "control", "E_diff", "E_ci95_lo", "E_ci95_hi", "E_MDE", "E_exclusion_met",
            "E_excess_flag", "K_diff", "K_ci95_lo", "K_ci95_hi", "K_MDE", "K_exclusion_met", "K_excess_flag"}


def _verdict_rows(fn, ctrl):
    """prot_qsite_rule_verdict.py output: unrounded contrasts with explicit pre-registered verdict columns (formal verdict)."""
    v = pd.read_csv(fn, sep="\t"); _need(v, VERD_REQ, fn)
    v = v[(v.search == "search2") & (v.view == "all") & (v.residue == "Q") & (v.control == ctrl)].set_index("codon")
    out = {}
    for cod in ("any", "CAG", "CAA"):
        if cod not in v.index:
            raise ValueError(f"{fn}: no search2/all/Q/{cod}/{ctrl} row")
        r = v.loc[cod]
        for f_, key in (("E", f"Q_{cod}"), ("K", f"K_{cod}")):
            ex, xs = bool(r[f"{f_}_exclusion_met"]), bool(r[f"{f_}_excess_flag"])
            out[key] = dict(diff=float(r[f"{f_}_diff"]), ci=[float(r[f"{f_}_ci95_lo"]), float(r[f"{f_}_ci95_hi"])], mde=float(r[f"{f_}_MDE"]),
                            verdict="excess" if xs else ("excluded" if ex else "not met"), unrounded=True)
    return out


def panel_prot(axes, R, lab_mm=31.0):
    """axes: forest plot, Q->K plot, text column (right of the plots), note block (below the plots); lab_mm: organism-label column."""
    axf, axk, axt, axm = axes
    stage, base, cmp_, samp, summ = _prot_stage()
    lab = PROT_LABEL[stage]
    R.src("g", [base + "_samples.tsv", base + "_summary.tsv"], f"Gln-codon test ({lab}): per organism, Search 2, 'all' PSMs (1% FDR, "
          "+/-2 ppm, < 2 kDa): residues with +0.984 Da (and +0.036 Da) at CAA/CAG (Gln) and AAC/AAT (Asn); Wilson 95% over observations",
          S + ":panel_prot")
    R.src("g", base + "_compare.tsv", "route-less minus controls: diff, site-bootstrap diff_ci95, min_detectable_excess (row search2/all/Q/any/"
          + ("controls_pooled" if stage == "final" else "single pilot control") + "); pre-registered rule", S + ":panel_prot")
    sm = samp[(samp.search == "search2") & (samp.view == "all")]
    tags = list(dict.fromkeys(sm.tag))
    unk = [t for t in tags if t not in PROT_NAME]
    if unk:
        raise ValueError(f"unknown proteomics organism tags {unk}: add them to PROT_NAME")
    if PROT_ROUTELESS not in tags:
        raise ValueError(f"route-less tag {PROT_ROUTELESS} missing from {base}_samples.tsv")
    tags = sorted(tags, key=PROT_ORDER.index)
    cnt = sm.groupby(["tag", "residue", "codon"])[["n_obs", "plus0984", "plus0036"]].sum()
    # cross-check exact sample sums against the summary fractions
    s2 = summ[(summ.search == "search2") & (summ.view == "all")].set_index(["tag", "residue", "codon"])
    bad = [k for k in cnt.index if k in s2.index and abs(round(cnt.loc[k, "plus0984"] / cnt.loc[k, "n_obs"], 4) - float(s2.loc[k, "frac_plus0984"])) > 1e-4]
    R.check("g", "per-organism +0.984 fractions from the per-sample counts equal the summary table", f"{base}_summary.tsv",
            f"{len(cnt)} organism x codon cells; mismatches {bad}", not bad)
    CODS = [("Q", "CAA", "o", True), ("Q", "CAG", "o", False), ("N", "AAC", "s", True), ("N", "AAT", "s", False)]
    out = {}
    lo_all, hi_all = 1.0, 0.0
    for i, t in enumerate(tags):
        col = RL if t == PROT_ROUTELESS else BEARING
        o = {}
        for res_, cod, mk, hollow in CODS:
            if (t, res_, cod) not in cnt.index:
                raise ValueError(f"{t} {res_} {cod} missing from {base}_samples.tsv")
            n = int(cnt.loc[(t, res_, cod), "n_obs"]); k = int(cnt.loc[(t, res_, cod), "plus0984"])
            lo, hi = D.wilson(k, n); f = k / n
            o[f"{res_}_{cod}"] = dict(k=k, n=n, frac=round(f, 5), ci=[round(lo, 5), round(hi, 5)])
            y = i + (-0.17 if hollow else 0.17)
            axf.plot([max(lo, 1e-4), hi], [y, y], color=col, lw=0.7, zorder=2, solid_capstyle="butt")
            axf.scatter([max(f, 1e-4)], [y], s=9, marker=mk, facecolors="white" if hollow else col, edgecolors=col, lw=0.6, zorder=3)
            lo_all, hi_all = min(lo_all, max(lo, 1e-4)), max(hi_all, hi)
        for res_ in ("Q", "N"):
            x = cnt.loc[t].loc[res_]
            o[f"{res_}_any"] = dict(k=int(x.plus0984.sum()), n=int(x.n_obs.sum()), frac=round(float(x.plus0984.sum() / x.n_obs.sum()), 5))
        o["Q_over_N"] = round(o["Q_any"]["frac"] / o["N_any"]["frac"], 3)
        for cod, hollow in (("CAA", True), ("CAG", False)):
            n = int(cnt.loc[(t, "Q", cod), "n_obs"]); k = int(cnt.loc[(t, "Q", cod), "plus0036"])
            lo, hi = D.wilson(k, n); f = k / n
            o[f"K_{cod}"] = dict(k=k, n=n, frac=round(f, 5), ci=[round(lo, 5), round(hi, 5)])
            y = i + (-0.17 if hollow else 0.17)
            axk.plot([max(lo, 1e-4), max(hi, 1e-4)], [y, y], color=col, lw=0.7, zorder=2, solid_capstyle="butt")
            axk.scatter([max(f, 1e-4)], [y], s=9, marker="o", facecolors="white" if hollow else col, edgecolors=col, lw=0.6, zorder=3)
        out[t] = o
    R.num("g", "stage", stage); R.num("g", "label", lab); R.num("g", "per_organism", out)
    ratios = [out[t]["Q_over_N"] for t in tags]
    R.num("g", "Q_over_N_range", [min(ratios), max(ratios)])
    R.check("g", "+0.984 on Gln is chemical deamidation at 0.051-0.061 of the Asn rate per strain, about a twentieth ("
            "supersedes the pilot wording 'about a tenth')", "analysis notes",
            {t: out[t]["Q_over_N"] for t in tags}, round(min(ratios), 3) == 0.051 and round(max(ratios), 3) == 0.061,
            "Q(any)/N(any) +0.984 fraction per organism")
    for ax in (axf, axk):
        ax.set_xscale("log"); ax.set_yticks(range(len(tags))); ax.set_ylim(len(tags) - 0.5, -0.5)
        clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    from matplotlib.ticker import FixedLocator, NullLocator, NullFormatter
    tk = [x for x in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3) if lo_all * 0.6 <= x <= hi_all * 1.6] or [0.01, 0.1]
    axf.set_xlim(lo_all * 0.6, hi_all * 1.6)
    axf.xaxis.set_major_locator(FixedLocator(tk)); axf.xaxis.set_minor_locator(NullLocator()); axf.xaxis.set_minor_formatter(NullFormatter())
    axf.set_xticklabels([f"{100 * x:g}%" for x in tk], fontsize=FS_TINY)
    axf.set_yticklabels([PROT_NAME[t] for t in tags], fontsize=FS_TINY, style="italic")
    for tl, t in zip(axf.get_yticklabels(), tags):
        tl.set_color(RL if t == PROT_ROUTELESS else INK)
    axf.set_xlabel("residues with +0.984 Da\n(Glu-form / deamidated)", fontsize=FS_SMALL, linespacing=1.05)
    klo = min(max(o_[f"K_{c_}"]["ci"][0], 1e-4) for o_ in out.values() for c_ in ("CAA", "CAG"))
    khi = max(o_[f"K_{c_}"]["ci"][1] for o_ in out.values() for c_ in ("CAA", "CAG"))
    axk.set_xlim(klo * 0.6, khi * 1.6)
    kx = [x for x in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1) if klo * 0.6 <= x <= khi * 1.6] or [0.001, 0.01]
    axk.xaxis.set_major_locator(FixedLocator(kx)); axk.xaxis.set_minor_locator(NullLocator()); axk.xaxis.set_minor_formatter(NullFormatter())
    axk.set_xticklabels([f"{100 * x:g}%" for x in kx], fontsize=FS_TINY); axk.set_yticklabels([])
    axk.set_xlabel("Gln with\n+0.036 Da (Q→K,\nprecursor only)", fontsize=FS_TINY, linespacing=1.05)
    hs = [Line2D([0], [0], marker=m_, ls="", ms=2.6, mfc="white" if h_ else INK2, mec=INK2, mew=0.6) for _, _, m_, h_ in CODS]
    fw_ = axf.get_position().width * fig_mm(axf)[0]; fh_ = axf.get_position().height * fig_mm(axf)[1]
    axf.legend(hs, [f"{'Gln' if r_ == 'Q' else 'Asn'} {c_}" for r_, c_, _, _ in CODS], loc="lower left", bbox_to_anchor=(-lab_mm / fw_, 1.0),
               ncol=4, fontsize=FS_TINY, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.3)
    _ct = [t for t in tags if t != PROT_ROUTELESS]
    ctl_rng_pre = {"Q_CAG": [min(out[t]["Q_CAG"]["frac"] for t in _ct), max(out[t]["Q_CAG"]["frac"] for t in _ct)]} if _ct else {"Q_CAG": [np.nan, np.nan]}
    # pre-registered readout (route-less minus pooled controls; pilot: the single control)
    c2 = cmp_[(cmp_.search == "search2") & (cmp_.view == "all") & (cmp_.routeless == PROT_ROUTELESS)]
    if stage == "final":
        ctrl = "controls_pooled"
        if ctrl not in set(c2.control):
            raise ValueError(f"{base}_compare.tsv has no controls_pooled rows")
    else:
        cs_ = sorted(set(c2.control))
        if len(cs_) != 1:
            raise ValueError(f"pilot compare table should have exactly one control, found {cs_}")
        ctrl = cs_[0]
    rd = {}
    for res_, cod in (("Q", "any"), ("Q", "CAG"), ("Q", "CAA"), ("N", "any")):
        r = c2[(c2.residue == res_) & (c2.codon == cod) & (c2.control == ctrl)]
        if len(r) != 1:
            raise ValueError(f"{base}_compare.tsv: expected one row search2/all/{res_}/{cod}/{ctrl}, found {len(r)}")
        r = r.iloc[0]; lo, hi = _ci(r.diff_ci95)
        rd[f"{res_}_{cod}"] = dict(diff=float(r["diff"]), ci=[lo, hi], mde=float(r.min_detectable_excess),
                                   verdict=_rule(float(r["diff"]), lo, hi, float(r.min_detectable_excess), _dec(r.diff_ci95)),
                                   sites=[int(r.sites_routeless), int(r.sites_control)])
        if {"diff0036", "diff0036_ci95", "min_detectable_excess_0036"} <= set(r.index) and pd.notna(r.get("diff0036")) and res_ == "Q":
            klo, khi = _ci(r.diff0036_ci95)
            rd[f"K_{cod}"] = dict(diff=float(r.diff0036), ci=[klo, khi], mde=float(r.min_detectable_excess_0036),
                                  verdict=_rule(float(r.diff0036), klo, khi, float(r.min_detectable_excess_0036), _dec(r.diff0036_ci95)))
    vfn = base + "_verdict.tsv"
    if os.path.exists(vfn):
        vr = _verdict_rows(vfn, ctrl)
        # consistency with the rounded compare table (the script asserts this too)
        bad = [k for k in vr if k in rd and abs(round(vr[k]["ci"][1], 4 if k.startswith("Q") else 5) - rd[k]["ci"][1]) > 1e-9]
        R.check("g", "unrounded verdict table reproduces the rounded compare table (upper 95% bounds)", vfn, f"mismatches {bad}", not bad)
        rd.update(vr)
        R.src("g", vfn, "FORMAL pre-registered verdicts, unrounded (prot_qsite_rule_verdict.py): E_/K_ exclusion_met, excess_flag",
              S + ":panel_prot")
    R.num("g", "verdict_source", "unrounded verdict table" if os.path.exists(vfn) else "rounded compare table")
    mfn = base + "_verdict_mc.tsv"; mc = None
    if os.path.exists(mfn):
        m_ = pd.read_csv(mfn, sep="\t"); _need(m_, {"codon", "outcome", "seed", "B", "exclusion_met", "excess_flag", "margin"}, mfn)
        mc = {f"{o}_{c}": dict(n=int(len(x)), met=int(x.exclusion_met.astype(bool).sum()), excess=int(x.excess_flag.astype(bool).sum()),
                               B=int(x.B.iloc[0]), margin=[float(x.margin.min()), float(x.margin.max())])
              for (o, c), x in m_.groupby(["outcome", "codon"])}
        R.src("g", mfn, "Monte Carlo stability of the decisive rows (further seeds x B; supplementary to the formal verdict)", S + ":panel_prot")
    R.num("g", "verdict_mc", mc)
    crf = base + "_control_range.tsv"; crl = None
    if os.path.exists(crf):
        c_ = pd.read_csv(crf, sep="\t"); _need(c_, {"residue", "codon", "outcome", "variant", "control_min", "control_max", "position"}, crf)
        x = c_[(c_.residue == "Q") & (c_.outcome == "E_form_plus0.984") & (c_.variant == "all_sites")].set_index("codon")
        crl = {k: dict(min=float(x.loc[k, "control_min"]), max=float(x.loc[k, "control_max"]), position=str(x.loc[k, "position"]),
                       routeless=float(x.loc[k, "routeless_frac"]) if "routeless_frac" in x.columns else None) for k in x.index}
        R.src("g", crf, "control-range view (per-organism site-bootstrap CIs; where the route-less strain falls)", S + ":panel_prot")
    R.num("g", "control_range_L1", crl)
    if crl and "CAG" in crl:
        R.check("g", "control range at CAG recomputed from per-sample counts equals control_range.tsv", crf,
                f"mine {ctl_rng_pre['Q_CAG']} vs {[crl['CAG']['min'], crl['CAG']['max']]}",
                abs(ctl_rng_pre["Q_CAG"][0] - crl["CAG"]["min"]) < 1e-4 and abs(ctl_rng_pre["Q_CAG"][1] - crl["CAG"]["max"]) < 1e-4)
    # six pre-registered variants: three control sets x {all PSMs, single-site peptides}, unrounded verdict tables
    variants = {}
    if stage == "final":
        for vname, vl in [("primary", lab)] + [(nm, lb) for nm, lb in PROT_SENS.items()]:
            vf = f"{OMR}/prot_qsite_{vl}_verdict.tsv"
            if not os.path.exists(vf):
                continue
            vv = pd.read_csv(vf, sep="\t"); _need(vv, VERD_REQ, vf)
            for view in ("all", "single_site"):
                x = vv[(vv.search == "search2") & (vv.view == view) & (vv.residue == "Q") & (vv.control == "controls_pooled")].set_index("codon")
                if not {"any", "CAG"} <= set(x.index):
                    raise ValueError(f"{vf}: missing search2/{view}/Q any or CAG controls_pooled rows")
                variants[f"{vname} | {view}"] = {c_: dict(hi=float(x.loc[c_, "E_ci95_hi"]), mde=float(x.loc[c_, "E_MDE"]),
                                                          met=bool(x.loc[c_, "E_exclusion_met"])) for c_ in ("any", "CAG")}
            R.src("g", vf, "variant upper bounds and exclusion_met (search2, views all and single_site, controls_pooled)", S + ":panel_prot")
    R.num("g", "variants", variants)
    # CAA Q->K follow-up: site concentration, genome codons, MS1 evidence, natural Q/K variants, post hoc residual
    kf = None
    sfn, pfn, ufn, dfn = (f"{OMR}/prot_qk_caa_{PROT_ROUTELESS}_sites.tsv", f"{OMR}/prot_qk_caa_{PROT_ROUTELESS}_psms.tsv",
                          f"{OMR}/prot_qk_caa_{PROT_ROUTELESS}_peptide_uniprot.tsv", base + "_posthoc_Kdrop.tsv")
    if stage == "final" and all(os.path.exists(f_) for f_ in (sfn, pfn, ufn, dfn)):
        st_ = pd.read_csv(sfn, sep="\t"); _need(st_, {"protein", "pos", "n_obs", "K_events", "K_frac", "high_Kfrac_n_ge2", "GCF_900129945.1_aligned_codon",
                                                     "D1_GCF_037113525.1_aligned_codon"}, sfn)
        ps_ = pd.read_csv(pfn, sep="\t"); _need(ps_, {"state", "other_mods", "ms1_ident_mono_int", "ms1_ident_mono_ppm"}, pfn)
        up_ = pd.read_csv(ufn, sep="\t"); _need(up_, {"peptide", "kind", "organisms_top"}, ufn)
        kd_ = pd.read_csv(dfn, sep="\t"); _need(kd_, {"codon", "rule", "routeless_sites_dropped", "routeless_K_events_dropped", "K_diff", "K_ci95"}, dfn)
        hi_ = st_[st_.high_Kfrac_n_ge2.astype(bool)]
        gcols = ["GCF_900129945.1_aligned_codon", "D1_GCF_037113525.1_aligned_codon"]
        aligned = st_[gcols].notna().all(axis=1); caa = (st_[gcols] == "CAA").all(axis=1)
        kps = ps_[ps_.state == "plus0.036"]
        nat = up_[up_.kind.isin(["K_at_site_only", "full_variant"]) & up_.organisms_top.fillna("").str.contains(r"Butyrivibrio fibrisolvens(?! DSM 3071)", regex=True)]
        kr = kd_[(kd_.codon == "CAA") & (kd_.rule == "drop_Kfrac_ge0.5_n_ge2")]
        if len(kr) != 1:
            raise ValueError(f"{dfn}: expected one CAA drop_Kfrac_ge0.5_n_ge2 row")
        kr = kr.iloc[0]
        kf = dict(n_sites=int(len(st_)), high_sites=int(len(hi_)), high_events=int(hi_.K_events.sum()), events=int(st_.K_events.sum()),
                  aligned=int(aligned.sum()), aligned_CAA=int((aligned & caa).sum()), unaligned=int((~aligned).sum()),
                  K_psms=int(len(kps)), K_psms_ms1_mono=int((kps.ms1_ident_mono_int > 0).sum()),
                  K_psms_median_abs_ppm=float(kps.ms1_ident_mono_ppm.abs().median()), K_psms_other_mods=int(kps.other_mods.notna().sum()),
                  natural_QK_peptides=list(nat.peptide), posthoc_diff=float(kr.K_diff), posthoc_ci=list(_ci(kr.K_ci95)))
        R.check("g", "CAA K-form: high-fraction sites and events in the site table equal the post hoc drop table", dfn,
                f"sites {kf['high_sites']} vs {int(kr.routeless_sites_dropped)}; events {kf['high_events']} vs {int(kr.routeless_K_events_dropped)}",
                kf["high_sites"] == int(kr.routeless_sites_dropped) and kf["high_events"] == int(kr.routeless_K_events_dropped))
        R.check("g", "every alignable CAA K-site is CAA in both B. fibrisolvens genomes", sfn, f"{kf['aligned_CAA']}/{kf['aligned']} aligned",
                kf["aligned_CAA"] == kf["aligned"])
        for f_, d_ in ((sfn, "per-site K-form events, K-fraction, genome-aligned codons (GCF_900129945.1, D1 GCF_037113525.1)"),
                       (pfn, "K-form PSMs: MS1 monoisotopic evidence, other modifications"), (ufn, "UniProt matches of the K-version peptides"),
                       (dfn, "POST HOC: K-form contrast after dropping sites with K-fraction >= 0.5 and n >= 2")):
            R.src("g", f_, d_, S + ":panel_prot")
    R.num("g", "K_CAA_followup", kf)
    R.num("g", "readout", dict(control=ctrl, **rd))
    sens = {}
    if stage == "final":
        for nm, lb in PROT_SENS.items():
            fn = f"{OMR}/prot_qsite_{lb}_compare.tsv"
            if not os.path.exists(fn):
                sens[nm] = None; continue
            R.src("g", fn, f"sensitivity ({nm}): same rule on the controls_pooled row", S + ":panel_prot")
            cs = pd.read_csv(fn, sep="\t"); _need(cs, CMP_REQ, fn)
            r = cs[(cs.search == "search2") & (cs.view == "all") & (cs.residue == "Q") & (cs.codon == "any") & (cs.control == "controls_pooled")]
            if len(r) != 1:
                raise ValueError(f"{fn}: expected one controls_pooled row for search2/all/Q/any")
            r = r.iloc[0]; lo, hi = _ci(r.diff_ci95)
            sens[nm] = dict(diff=float(r["diff"]), ci=[lo, hi], mde=float(r.min_detectable_excess),
                            verdict=_rule(float(r["diff"]), lo, hi, float(r.min_detectable_excess), _dec(r.diff_ci95)))
            svf = f"{OMR}/prot_qsite_{lb}_verdict.tsv"
            if os.path.exists(svf):
                sens[nm] = _verdict_rows(svf, "controls_pooled")["Q_any"]
                R.src("g", svf, f"sensitivity ({nm}): unrounded verdict", S + ":panel_prot")
    R.num("g", "sensitivity", sens)
    glm = None; gfn = base + "_glmer.tsv"
    if os.path.exists(gfn):
        gl = pd.read_csv(gfn, sep="\t"); _need(gl, {"search", "view", "residue", "outcome", "codon", "re_design", "model", "OR", "OR_95CI"}, gfn)
        r = gl[(gl.search == "search2") & (gl.view == "all") & (gl.residue == "Q") & (gl.outcome == "E_form_plus0.984") & (gl.codon == "all")
               & (gl.re_design == "site_AGQ10") & (gl.model == "routeless")]
        R.src("g", gfn, "lme4 glmer, site-intercept AGQ-10 (declared adjusted check): E-form, all Q, route-less vs pooled controls", S + ":panel_prot")
        if len(r) > 1:
            raise ValueError(f"{gfn}: {len(r)} site_AGQ10 routeless E-form all-Q rows")
        if len(r) == 0:
            # the prot_qsite_glmer.R appends one row per finished fit, so the table is partial while its job runs
            print(f"WARNING: {gfn} has {len(gl)} rows but no site_AGQ10 E-form all-Q row yet (partial table); GLMM shown as pending", flush=True)
            R.check("g", "GLMM adjusted check (site AGQ-10, E-form all Q) present in the glmer table", gfn, f"{len(gl)} fits written so far", False,
                    "partial table while the upstream step runs; re-run make_all.sh when it finishes")
        else:
            r = r.iloc[0]; glm = dict(OR=float(r.OR), ci=list(_ci(r.OR_95CI)))
            rs = gl[(gl.search == "search2") & (gl.view == "all") & (gl.residue == "Q") & (gl.outcome == "E_form_plus0.984") & (gl.codon == "all")
                    & (gl.re_design == "rep+slice") & (gl.model == "routeless")]
            if len(rs) == 1:
                glm["rep_slice"] = [float(rs.iloc[0].OR), *_ci(rs.iloc[0].OR_95CI)]
            # descriptive: a site-level OR interval spanning more than 5-fold carries little information
            glm["uninformative"] = glm["ci"][1] / glm["ci"][0] > 5
            glm["partial"] = not gl.outcome.astype(str).str.startswith("deamidation").any()   # Asn fits are written last
            # every route-less vs pooled-controls fit, by design (search2, all view)
            OUTN = {"E_form_plus0.984": "E", "K_form_plus0.036": "K", "deamidation_plus0.984": "N"}
            tab = {}
            for rr_ in gl[(gl.search == "search2") & (gl.view == "all") & (gl.model == "routeless")].itertuples():
                key = f"{OUTN.get(rr_.outcome, rr_.outcome)}_{rr_.codon}"
                lo_, hi_ = _ci(rr_.OR_95CI)
                tab.setdefault(key, {})[rr_.re_design] = dict(OR=float(rr_.OR), ci=[lo_, hi_], fold=hi_ / lo_ if lo_ > 0 else float("inf"),
                                                              uninformative=(hi_ / lo_ > 5) if lo_ > 0 else True,
                                                              singular=bool(getattr(rr_, "singular", False)))
            glm["table"] = tab
    R.num("g", "glmer_site_AGQ10", glm)
    # Gln-specific excess relative to each strain's own Asn deamidation (ratio of ORs). Site-bootstrap rows are primary
    # (the GLMM replicate + slice rows ignore site clustering and are kept as secondary).
    qfn = base + "_glmer_QxN.tsv"; qxn = None
    if os.path.exists(qfn):
        qx = pd.read_csv(qfn, sep="\t")
        _need(qx, {"comparison", "design", "context_covariates", "interaction_ratio_of_ORs", "interaction_95CI", "interaction_CI_excludes_1",
                   "implied_Gln_specific_excess_pp", "implied_excess_pp_95CI"}, qfn)
        cmpn = {"all Gln (CAA+CAG) vs Asn (AAC+AAT)": "all", "CAG vs Asn (AAC+AAT)": "CAG", "CAA vs Asn (AAC+AAT)": "CAA"}
        qxn = {"site_bootstrap": {}, "glmm_rep_slice": {}, "glmm_site": {}}
        for r_ in qx.itertuples():
            if r_.comparison not in cmpn:
                raise ValueError(f"{qfn}: unknown comparison {r_.comparison!r}")
            ctx = "crude" if str(r_.context_covariates).startswith(("crude", "none")) else "context"
            lo_, hi_ = _ci(r_.interaction_95CI)
            m_ = re.match(r"^\s*(-?[\d.]+)\s+to\s+(-?[\d.]+)\s*$", str(r_.implied_excess_pp_95CI))
            if not m_:
                raise ValueError(f"{qfn}: cannot parse implied_excess_pp_95CI {r_.implied_excess_pp_95CI!r}")
            # "replicate + slice + site" rows are site-intercept GLMMs; test for "+ site" before the replicate + slice substring
            d_ = str(r_.design)
            kind = ("site_bootstrap" if d_.startswith("site bootstrap") else "glmm_site" if "+ site" in d_
                    else "glmm_rep_slice" if "replicate + slice" in d_ else None)
            if kind is None:
                raise ValueError(f"{qfn}: unknown design {r_.design!r}")
            Bm = re.search(r"B = (\d+)", str(r_.design))
            qxn[kind][f"{cmpn[r_.comparison]}_{ctx}"] = dict(ratio=float(r_.interaction_ratio_of_ORs), ci=[lo_, hi_],
                                                              sig=bool(r_.interaction_CI_excludes_1), excess_pp=float(r_.implied_Gln_specific_excess_pp),
                                                              excess_ci=[float(m_.group(1)), float(m_.group(2))], B=int(Bm.group(1)) if Bm else None,
                                                              fold=hi_ / lo_ if lo_ > 0 else float("inf"),
                                                              uninformative=(hi_ / lo_ > 5) if lo_ > 0 else True,
                                                              singular=str(getattr(r_, "singular", "")) == "True")
        R.src("g", qfn, "ratio of ORs (Gln-specific +0.984 excess relative to Asn deamidation): site-bootstrap rows primary, GLMM replicate + slice "
              "secondary, site-intercept GLMM rows reported as a check; crude and n+1 G/S context-standardised", S + ":panel_prot")
        for k_ in ("all_crude", "all_context", "CAG_context", "CAA_context"):
            if k_ not in qxn["site_bootstrap"]:
                raise ValueError(f"{qfn}: missing site-bootstrap row {k_}")
    R.num("g", "QxN", qxn)
    qi = _qinv_ranges(); R.num("g", "genome_Qinv", qi)
    R.src("g", D.PATHS["codon_raw"], "genome agreement line: Gln codons at Gln-invariant columns, min-max over route-less / route-bearing lineages",
          S + ":panel_prot")
    # text block (wrapped to the text axes width)
    blank_ax(axt)
    pq = rd["Q_any"]
    mi = lambda t_: t_.replace("-", "−")
    pp = lambda v: mi(f"{100 * v:+.2f}")
    wt = axt.get_position().width * fig_mm(axt)[0]; wm = axm.get_position().width * fig_mm(axm)[0]
    head = (f"{PROT_SHORT[PROT_ROUTELESS]} − pooled controls" if stage == "final" else f"{PROT_SHORT[PROT_ROUTELESS]} − {PROT_SHORT.get(ctrl, ctrl)}")
    ctl_tags = [t for t in tags if t != PROT_ROUTELESS]
    ctl_rng = {k_: [min(out[t][k_]["frac"] for t in ctl_tags), max(out[t][k_]["frac"] for t in ctl_tags)] for k_ in ("Q_CAG", "Q_any", "Q_CAA")}
    bg = [min(out[t]["Q_any"]["frac"] for t in tags), max(out[t]["Q_any"]["frac"] for t in tags)]
    bound = {"all": pq["ci"][1], "CAG": rd["Q_CAG"]["ci"][1]}
    R.num("g", "control_range", ctl_rng); R.num("g", "background_Q_any_all_strains", bg); R.num("g", "upper_bounds", bound)
    if ctl_tags:
        axf.axvspan(ctl_rng["Q_CAG"][0], ctl_rng["Q_CAG"][1], color=FAINT, lw=0, zorder=0)
    hfn = base + "_site_heterogeneity.tsv"
    kconc = None
    if os.path.exists(hfn):
        ht = pd.read_csv(hfn, sep="\t"); _need(ht, {"tag", "search", "view", "residue", "codon", "outcome", "sites_eventfrac_ge0p5", "share_events_at_those",
                                                     "events", "sites"}, hfn)
        R.src("g", hfn, "site concentration of events: sites with event fraction >= 0.5 and their share of events (prot_site_heterogeneity.py)",
              S + ":panel_prot")
        hh_ = ht[(ht.search == "search2") & (ht.view == "all") & (ht.residue == "Q") & (ht.codon == "CAA") & (ht.outcome == "K_form_plus0.036")].set_index("tag")
        if PROT_ROUTELESS in hh_.index:
            kconc = {t: dict(sites=int(hh_.loc[t, "sites_eventfrac_ge0p5"]), share=float(hh_.loc[t, "share_events_at_those"]),
                             events=int(hh_.loc[t, "events"])) for t in hh_.index}
    R.num("g", "K_CAA_site_concentration", kconc)

    def vtxt(v, what="excess Glu at Gln codons"):
        return {"excluded": f"{what} > {100 * v['mde']:.2f}% excluded (95%)",
                "excess": f"EXCESS: lower 95% bound {pp(v['ci'][0])} pp > 0; to be examined",
                "tie": f"exclusion undecided: upper 95% bound = MDE = {100 * v['mde']:.2f}% at table precision",
                "not met": f"exclusion not met: upper 95% bound {100 * v['ci'][1]:.2f}% > MDE {100 * v['mde']:.2f}%"}[v["verdict"]]
    verdict = (f"Primary analysis: excess Glu at Gln codons ≤ {ceil_pp(bound['all'])} pp (all Gln) and ≤ {ceil_pp(bound['CAG'])} pp (CAG), upper 95% bounds, "
               f"vs a {100 * bg[0]:.2f}–{100 * bg[1]:.2f}% deamidation background")
    top = wrap_mm(f"{head} (all Gln sites; site bootstrap): Δ {pp(pq['diff'])} pp (95% CI {pp(pq['ci'][0])} to "
                  f"{pp(pq['ci'][1])})", wt - 2.0)                    # 2 mm inside the right margin
    short = {"excluded": "excluded", "excess": "EXCESS", "tie": "borderline", "not met": "not met"}
    def mcs(key):
        x = (mc or {}).get(key)
        return f"; {x['met']}/{x['n']} MC seeds" if x else ""

    def cr(v, mkey=None):
        marg = v["mde"] - v["ci"][1]
        # 'borderline' (descriptive): the margin between MDE and the upper bound is < 5% of the MDE
        return {"tie": f"borderline (upper {100 * v['ci'][1]:.2f} = MDE {100 * v['mde']:.2f}%)",
                "not met": f"not met ({100 * v['ci'][1]:.2f} > {100 * v['mde']:.2f}%{mcs(mkey) if mkey else ''})",
                "excluded": (f"met, borderline (margin {100 * marg:.3f} pp{mcs(mkey) if mkey else ''})" if marg < 0.05 * v["mde"]
                             else f"met (> {100 * v['mde']:.2f}% excluded)"),
                "excess": "EXCESS (lower bound > 0)"}[v["verdict"]]
    unr = " (unrounded)" if os.path.exists(base + "_verdict.tsv") else ""
    def crs(v):     # short criterion status for the panel (details with margins and MC seeds are in the legend)
        marg = v["mde"] - v["ci"][1]
        return {"excluded": "met, borderline" + (f" (margin {100 * marg:.3f} pp)" if marg < 0.05 * v["mde"] else "") if marg < 0.05 * v["mde"] else "met",
                "not met": "not met", "tie": "borderline (upper = MDE)", "excess": "EXCESS"}[v["verdict"]]
    more = [f"Pre-registered criterion{unr}: all Gln {crs(pq)}; CAG {crs(rd['Q_CAG'])}; CAA {crs(rd['Q_CAA'])}"]
    if ctl_tags:
        pos_ = ""
        if crl and "CAG" in crl and "any" in crl:
            pos_ = (f"; B. fib {100 * out[PROT_ROUTELESS]['Q_CAG']['frac']:.2f}% {crl['CAG']['position'].replace(' control range', '')} it, "
                    f"{crl['any']['position'].replace(' control range', '')} it for all Gln")
        more.append(f"Controls alone span {100 * ctl_rng['Q_CAG'][0]:.2f}–{100 * ctl_rng['Q_CAG'][1]:.2f}% at CAG (grey band){pos_}")
    kq = []
    if "K_any" in rd:
        kq.append(f"all Gln {crs(rd['K_any'])}")
    if "K_CAA" in rd:
        kq.append(f"CAA {crs(rd['K_CAA'])}†")
        kb = out[PROT_ROUTELESS]["K_CAA"]
        axk.text(kb["ci"][1] * 1.08, tags.index(PROT_ROUTELESS) - 0.17, "†", ha="left", va="center", fontsize=FS_TINY, color=RL)
    if kq:
        more.append("Q→K: " + "; ".join(kq))
    tb_ = (glm or {}).get("table", {})
    if glm is not None and not glm.get("partial") and tb_:
        def orr(k_, d_="rep+slice"):
            x = tb_.get(k_, {}).get(d_)
            return f"{x['OR']:.2f} ({x['ci'][0]:.2f}–{x['ci'][1]:.2f})" if x else "n/a"
        site_uninf = all(v[d_]["uninformative"] for k_, v in tb_.items() if k_.startswith(("E_", "K_")) for d_ in ("site_AGQ10", "site+rep+slice")
                         if d_ in v)
        more.append(f"GLMM rep+slice OR: E-form all {orr('E_all')}, CAG {orr('E_CAG')}; Q→K all {orr('K_all')}, CAA {orr('K_CAA')}†"
                    + ("; site-level models uninformative" if site_uninf else ""))
    elif glm is not None:
        more.append(f"GLMM (partial): rep+slice OR {glm['rep_slice'][0]:.2f} ({glm['rep_slice'][1]:.2f}–{glm['rep_slice'][2]:.2f})"
                    if glm.get("rep_slice") else f"GLMM OR {glm['OR']:.2f} ({glm['ci'][0]:.2f}–{glm['ci'][1]:.2f})")
    elif stage == "final":
        more.append("GLMM pending")
    if "K_CAA" in rd:
        kc = kconc.get(PROT_ROUTELESS) if kconc else None
        if kf:
            more.append(f"† Q→K at CAA: confined to {kf['high_sites']} sites ({kf['high_events']}/{kf['events']} events); genomes encode CAA there "
                        f"({kf['aligned_CAA']}/{kf['n_sites']} alignable): sequence or assignment differences, not decoding"
                        + ("; the rep+slice OR is driven by these sites" if tb_ else ""))
        else:
            more.append("† Q→K at CAA: " + (f"site-concentrated ({kc['sites']} sites hold {100 * kc['share']:.0f}% of events), " if kc else "")
                        + "under check")
    blank_ax(axm)
    y_ = 1.0
    if stage == "pilot":
        rep = re.search(r"rep(\d+)", lab); carb = "fiber" if "fiber" in lab else ""
        badge = f"PILOT: rep {rep.group(1) if rep else '?'}{(' ' + carb) if carb else ''}, " + " vs ".join(PROT_SHORT[t] for t in tags) + " only"
        axt.text(0.0, 1.0, badge, transform=axt.transAxes, ha="left", va="top", fontsize=FS_TINY, color=RL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RL, lw=0.6))
        R.num("g", "badge", badge); y_ = 1.0 - 4.0 / (axt.get_position().height * fig_mm(axt)[1])
    t1 = axt.text(0.0, y_, wrap_mm(verdict, wt - 2.0, FS_TINY, "bold"), transform=axt.transAxes, va="top", ha="left", fontsize=FS_TINY, color=INK,
                  fontweight="bold", linespacing=1.1)
    axt.annotate(top, xy=(0, 0), xycoords=t1, xytext=(0, -3.0), textcoords="offset points", va="top", ha="left", fontsize=FS_TINY, color=INK,
                 linespacing=1.1)
    axm.text(0.0, 1.0, "\n".join(wrap_mm(m_, wm) for m_ in more), transform=axm.transAxes, va="top", ha="left", fontsize=FS_TINY,
             color=INK, linespacing=1.1)
    # headline = the bound itself: largest upper 95% bound over the pre-registered variants and both readouts (all Gln, CAG)
    if variants:
        rb_ = max(max(v["any"]["hi"], v["CAG"]["hi"]) for v in variants.values()); rb_what = f"across all {len(variants)} variants"
    else:
        rb_ = max(bound["all"], bound["CAG"]); rb_what = "primary analysis"
    title_ = f"Excess Glu at Gln codons in vivo ≤ {ceil_pp(rb_)} pp\n(upper 95% bound {rb_what}, all Gln and CAG)"
    R.num("g", "title", title_.replace("\n", " ")); R.num("g", "robust_bound", dict(value=rb_, over=rb_what))
    l1_, l2_ = title_.split("\n")
    tt_ = axf.text(-lab_mm / fw_, 1.0 + 4.6 / fh_, l2_, transform=axf.transAxes, ha="left", va="bottom", fontsize=FS_TINY, color=INK)
    axf.annotate(l1_, xy=(0, 1), xycoords=tt_, xytext=(0, 0.8), textcoords="offset points", ha="left", va="bottom", fontsize=FS_TITLE,
                 fontweight="bold", color=INK)
    R.num("g", "decision", f"row search2/all/Q/any/{ctrl}: Δ {pq['diff']:.4f} ({pq['ci'][0]:.4f}..{pq['ci'][1]:.4f}), MDE {pq['mde']:.4f} -> {pq['verdict']}")
    sc_fn = f"{OMR}/prot_strain_check_ehal.tsv"
    if stage == "final":
        scx = pd.read_csv(sc_fn, sep="\t"); _need(scx, {"category", "psms", "frac_psms"}, sc_fn)
        scx = scx.set_index("category")
        R.num("g", "ehal_strain_check", {k: [int(scx.loc[k, "psms"]), float(scx.loc[k, "frac_psms"])] for k in scx.index})
        R.src("g", sc_fn, "competitive Search 1 of E. hallii spectra vs study EH1 DB + DSM 3353 proteins: PSMs per category (legend)", S + ":panel_prot")
    for k_, fnm in (("poscontrols", base + "_poscontrols.tsv"), ("psm_counts", base + "_psm_counts.tsv")):
        if os.path.exists(fnm):
            x = pd.read_csv(fnm, sep="\t"); x = x[x.search == "search2"] if "search" in x.columns else x
            R.num("g", k_, x.set_index("tag").to_dict(orient="index")); R.src("g", fnm, f"{k_} (legend)", S + ":panel_prot")


def _reg(R):
    """The Registry behind R (R may be a Remap proxy) and the letter panel 'g' is recorded under."""
    return (R.R, R.m.get("g", "g")) if isinstance(R, Remap) else (R, "g")


def panel_prot2(axes, R, lab_mm=29.0, title_inline=False):
    """Fig 1F: does route-less B. fibrisolvens read Gln codons as Glu? Per organism, the share of Gln sites
    carrying +0.984 Da (Glu form) with Wilson 95% CIs, CAA open and CAG filled, linear axis; the route-less strain is marked by its
    marker colour. Right: the excess (B. fibrisolvens minus pooled controls) with its site-bootstrap 95% CI for the six pre-registered
    variants (three control sets x all PSMs / single-site peptides; all Gln and CAG), 0 and the largest upper bound marked.
    Every number, source and check of the 2026-12-08 panel is computed by panel_prot on a scratch page (its drawing is discarded);
    the Asn deamidation markers, the Q->K readout, the criterion and the GLMM results go to the legend / Extended Data."""
    import matplotlib.pyplot as plt
    axf, axe = axes
    scratch = new_figure(244, FIG_W_OLD)          # the 2026-12-08 page, for panel_prot's scratch axes (drawing discarded)
    panel_prot([mm_axes(scratch, *b) for b in ((93, 189, 34, 21), (130, 189, 13, 21), (147, 177, 36, 42), (62, 223, 121, 17))], R)
    plt.close(scratch)
    reg, gk = _reg(R)
    nums = reg.numbers[gk]
    if nums["stage"] != "final":
        raise ValueError("Fig 1F redesign needs the final proteomics tables")
    po = nums["per_organism"]
    tags = [t for t in PROT_ORDER if t in po]
    for i, t in enumerate(tags):
        col = RL if t == PROT_ROUTELESS else BEARING
        for cod, hollow, dy in (("CAA", True, -0.16), ("CAG", False, 0.16)):
            o = po[t][f"Q_{cod}"]
            axf.plot([100 * o["ci"][0], 100 * o["ci"][1]], [i + dy, i + dy], color=col, lw=0.8, zorder=2, solid_capstyle="butt")
            axf.scatter([100 * o["frac"]], [i + dy], s=12, marker="o", facecolors="white" if hollow else col, edgecolors=col, lw=0.7, zorder=3)
    hi_ = max(100 * po[t][f"Q_{c}"]["ci"][1] for t in tags for c in ("CAA", "CAG"))
    axf.set_xlim(0, np.ceil(hi_ * 2) / 2 + 0.05)
    axf.set_yticks(range(len(tags))); axf.set_ylim(len(tags) - 0.5, -0.5)
    axf.set_yticklabels([italic_species(PROT_NAME[t]) for t in tags], fontsize=FS_TINY)
    for tl in axf.get_yticklabels():
        tl.set_math_fontfamily("custom")
    axf.set_xlabel("Gln observations with +0.984 Da shift (%)", fontsize=FS_SMALL)     # deamidation or Glu, not Glu alone
    clean_ax(axf, "x"); axf.tick_params(axis="y", length=0)
    fw_, fh_ = ax_mm(axf)
    hs = [Line2D([0], [0], marker="o", ls="", ms=3.0, mfc=RL, mec=RL), Line2D([0], [0], marker="o", ls="", ms=3.0, mfc=BEARING, mec=BEARING),
          Line2D([0], [0], marker="o", ls="", ms=3.0, mfc="white", mec=INK2, mew=0.7), Line2D([0], [0], marker="o", ls="", ms=3.0, mfc=INK2, mec=INK2)]
    lg_ = axf.legend(hs, ["Route-less", "Route-bearing", "CAA", "CAG"], loc="lower left", bbox_to_anchor=(-lab_mm / fw_, 1.0), ncol=4,
                     fontsize=FS_TINY, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.3)
    # right: the primary analysis only -- B. fibrisolvens minus pooled controls, Search 2, all PSMs -- for all Gln, CAA and CAG,
    # site-bootstrap 95% CIs, zero as the only reference line. The six pre-registered variants are in Fig. S4F (panel_prot_variants).
    rdo = nums["readout"]
    if rdo["control"] != "controls_pooled":
        raise ValueError(f"Fig 1E needs the pooled-controls readout, found {rdo['control']!r}")
    vf = f"{OMR}/prot_qsite_{PROT_LABEL['final']}_verdict.tsv"
    vv = pd.read_csv(vf, sep="\t"); _need(vv, VERD_REQ, vf)
    x = vv[(vv.search == "search2") & (vv.view == "all") & (vv.residue == "Q") & (vv.control == "controls_pooled")].set_index("codon")
    ROWS = (("any", "All Gln"), ("CAA", "CAA"), ("CAG", "CAG"))
    prim, bad = {}, []
    for j, (cod, lab) in enumerate(ROWS):
        r_ = rdo[f"Q_{cod}"]
        # the registry readout must be the verdict table's primary row (the row behind the earlier black points)
        if cod not in x.index or any(abs(a - b) > 1e-12 for a, b in ((float(x.loc[cod, "E_diff"]), r_["diff"]),
                                                                       (float(x.loc[cod, "E_ci95_lo"]), r_["ci"][0]),
                                                                       (float(x.loc[cod, "E_ci95_hi"]), r_["ci"][1]))):
            bad.append(cod)
        axe.plot([100 * r_["ci"][0], 100 * r_["ci"][1]], [j, j], color=RL, lw=0.9, zorder=3, solid_capstyle="butt")
        axe.scatter([100 * r_["diff"]], [j], s=12, c=[RL], lw=0, zorder=4)
        prim[lab] = dict(diff=r_["diff"], ci=list(r_["ci"]), mde=r_["mde"], verdict=r_["verdict"])
    R.check("g", "Fig 1E right: the registry readout (Q_any, Q_CAA, Q_CAG) equals the primary verdict row search2/all/Q/controls_pooled", vf,
            f"mismatches {bad}", not bad)
    if bad:
        raise ValueError(f"{vf}: registry readout differs from the primary verdict rows {bad}")
    R.src("g", vf, "right plot: E_diff, E_ci95_lo/hi (search2, view all, Q, controls_pooled; codon any, CAA, CAG)", S + ":panel_prot2")
    R.num("g", "excess_primary", prim)
    axe.axvline(0, color=INK, lw=0.5, zorder=2)
    axe.set_yticks(range(len(ROWS))); axe.set_yticklabels([l_ for _, l_ in ROWS], fontsize=FS_TINY)
    axe.set_ylim(len(ROWS) - 0.5, -0.5)
    lo_ = min(100 * v["ci"][0] for v in prim.values()); hi_ = max(100 * v["ci"][1] for v in prim.values())
    pad_ = 0.06 * (hi_ - lo_)
    axe.set_xlim(lo_ - pad_, hi_ + pad_)
    ew_, eh_ = ax_mm(axe)
    axe.set_xlabel(wrap_mm("Excess over controls (percentage points)", ew_ + 10, FS_SMALL), fontsize=FS_SMALL)
    clean_ax(axe, "x"); axe.tick_params(axis="y", length=0)
    reg.numbers[gk].pop("title", None)          # the old in-figure heading (≤ 0.37 pp) is no longer drawn
    if title_inline:                             # key on the header line, flush with the organism labels
        lg_.set_bbox_to_anchor((-lab_mm / fw_, 1.0), transform=axf.transAxes)


def panel_prot_variants(axes, R, lab_mm=40.0):
    """Fig. S4F : the six pre-registered variants of the Fig 1E excess -- three control sets (pooled controls; the two
    controls without E. hallii; E. hallii searched with the study's EH1-only database) x two views (all PSMs; single-site peptides) --
    for all Gln, CAA and CAG, each with its site-bootstrap 95% CI (unrounded verdict tables; nothing recomputed). One axes per
    codon group, own x range; zero is the only reference line; the primary analysis (pooled controls, all PSMs) in magenta.
    panel_prot runs on a scratch page with a scratch registry so that the registered variant upper bounds can be cross-checked."""
    import matplotlib.pyplot as plt
    tmp = Registry("_prot_scratch_variants")
    scratch = new_figure(244, FIG_W_OLD)
    panel_prot([mm_axes(scratch, *b) for b in ((93, 189, 34, 21), (130, 189, 13, 21), (147, 177, 36, 42), (62, 223, 121, 17))], tmp)
    plt.close(scratch)
    tn = tmp.numbers["g"]
    if tn["stage"] != "final":
        raise ValueError("Fig. S4F needs the final proteomics tables")
    V = [("primary", PROT_LABEL["final"], "Pooled controls"), ("controls without E. hallii", PROT_SENS["controls without E. hallii"],
          "Without E. hallii"), ("E. hallii with the study's EH1-only DB", PROT_SENS["E. hallii with the study's EH1-only DB"],
          "E. hallii, EH1-only DB")]
    VIEWS = (("all", "all PSMs"), ("single_site", "single-site"))
    CODS = (("any", "All Gln"), ("CAA", "CAA"), ("CAG", "CAG"))
    rows, src, bad = [], [], []
    for vname, vl, vlab in V:
        vf = f"{OMR}/prot_qsite_{vl}_verdict.tsv"
        vv = pd.read_csv(vf, sep="\t"); _need(vv, VERD_REQ, vf); src.append(vf)
        for view, wlab in VIEWS:
            x = vv[(vv.search == "search2") & (vv.view == view) & (vv.residue == "Q") & (vv.control == "controls_pooled")]
            if x.codon.duplicated().any():
                raise ValueError(f"{vf}: duplicated search2/{view}/Q/controls_pooled rows")
            x = x.set_index("codon")
            row = dict(variant=vname, view=view, label=f"{vlab}, {wlab}" + (" (primary)" if (vname == "primary" and view == "all") else ""))
            for cod, _ in CODS:
                if cod not in x.index:
                    raise ValueError(f"{vf}: no search2/{view}/Q/{cod}/controls_pooled row")
                r_ = x.loc[cod]
                row[cod] = dict(diff=float(r_.E_diff), ci=[float(r_.E_ci95_lo), float(r_.E_ci95_hi)], mde=float(r_.E_MDE),
                                exclusion_met=bool(r_.E_exclusion_met), excess=bool(r_.E_excess_flag))
                if cod in ("any", "CAG"):
                    reg_ = tn["variants"][f"{vname} | {view}"][cod]
                    if abs(reg_["hi"] - row[cod]["ci"][1]) > 1e-12 or reg_["met"] != row[cod]["exclusion_met"]:
                        bad.append(f"{vname} | {view} | {cod}")
            rows.append(row)
    pq = tn["readout"]
    for cod, _ in CODS:          # the primary row equals Fig 1E's readout
        if any(abs(a - b) > 1e-12 for a, b in ((rows[0][cod]["diff"], pq[f"Q_{cod}"]["diff"]), (rows[0][cod]["ci"][0], pq[f"Q_{cod}"]["ci"][0]),
                                               (rows[0][cod]["ci"][1], pq[f"Q_{cod}"]["ci"][1]))):
            bad.append(f"primary readout {cod}")
    R.check("g", "variant rows (verdict tables) equal panel_prot's registered variant bounds and exclusion flags, and the primary row equals "
            "the Fig 1E readout", src, f"mismatches {bad}", not bad)
    if bad:
        raise ValueError(f"Fig. S4F: verdict-table rows differ from the registered values {bad}")
    R.src("g", src, "E_diff, E_ci95_lo/hi, E_MDE, E_exclusion_met, E_excess_flag (search2, Q, controls_pooled; views all and single_site; "
          "codons any, CAA, CAG)", S + ":panel_prot_variants")
    R.num("g", "variants_drawn", rows)
    R.num("g", "max_upper_bound", {lab: max(r_[cod]["ci"][1] for r_ in rows) for cod, lab in CODS})
    n = len(rows)
    for k, (ax, (cod, clab)) in enumerate(zip(axes, CODS)):
        for i, r_ in enumerate(rows):
            prim = i == 0
            col = RL if prim else MID
            v = r_[cod]
            ax.plot([100 * v["ci"][0], 100 * v["ci"][1]], [i, i], color=col, lw=0.9 if prim else 0.7, zorder=3, solid_capstyle="butt")
            ax.scatter([100 * v["diff"]], [i], s=12 if prim else 8, c=[col], lw=0, zorder=4)
        ax.axvline(0, color=INK, lw=0.5, zorder=2)
        lo_ = min(100 * r_[cod]["ci"][0] for r_ in rows); hi_ = max(100 * r_[cod]["ci"][1] for r_ in rows)
        pad_ = 0.06 * (hi_ - lo_)
        ax.set_xlim(lo_ - pad_, hi_ + pad_)
        ax.set_yticks(range(n)); ax.set_ylim(n - 0.5, -0.5)
        clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
        ax.set_title(clab, fontsize=FS_SMALL, color=INK, pad=2.0, loc="center")
        if k == 0:
            ax.set_yticklabels([italic_taxa(r_["label"]) for r_ in rows], fontsize=FS_TINY)
            for tl in ax.get_yticklabels():
                tl.set_math_fontfamily("custom")
        else:
            ax.set_yticklabels([])
        if k == 1:
            ax.set_xlabel("Excess over controls (percentage points)", fontsize=FS_SMALL)


def panel_prot_ed(axes, R, lab_mm=29.0):
    """Extended Data (Gln decoding) panel, the proteomics detail moved out of Fig 1F. Left: Asn sites observed as Asp
    (+0.984 Da; chemical deamidation, the positive control of the readout) at AAC (open) and AAT (filled). Right: Gln sites observed as
    Lys (+0.036 Da, precursor mass only) at CAA (open) and CAG (filled). Per organism, Wilson 95% CIs, route-less strain by marker colour.
    The values come from panel_prot, run on a scratch page with a scratch registry (its drawing and registry are discarded); this panel
    registers the values it draws, the K follow-up behind the legend's dagger note, and the sources panel_prot read."""
    import matplotlib.pyplot as plt
    axn, axk = axes
    tmp = Registry("_prot_scratch")
    scratch = new_figure(244, FIG_W_OLD)          # the 2026-12-08 page, for panel_prot's scratch axes (drawing discarded)
    panel_prot([mm_axes(scratch, *b) for b in ((93, 189, 34, 21), (130, 189, 13, 21), (147, 177, 36, 42), (62, 223, 121, 17))], tmp)
    plt.close(scratch)
    nums = tmp.numbers["g"]
    if nums["stage"] != "final":
        raise ValueError("the proteomics detail panel needs the final proteomics tables")
    for s_ in tmp.sources:
        R.src("g", s_["source"], s_["columns_filter"], s_["script"])
    po = nums["per_organism"]
    tags = [t for t in PROT_ORDER if t in po]
    drawn = {}
    for ax, res, cods, xl in ((axn, "N", ("AAC", "AAT"), "Asn sites observed as Asp (+0.984 Da, %)"),
                              (axk, "K", ("CAA", "CAG"), "Gln sites observed as Lys (+0.036 Da, precursor only, %)")):
        hi_ = 0.0
        for i, t in enumerate(tags):
            col = RL if t == PROT_ROUTELESS else BEARING
            for cod, hollow, dy in ((cods[0], True, -0.16), (cods[1], False, 0.16)):
                o = po[t][f"{res}_{cod}"]
                if "ci" not in o:
                    raise ValueError(f"per_organism[{t}][{res}_{cod}] has no CI")
                ax.plot([100 * o["ci"][0], 100 * o["ci"][1]], [i + dy, i + dy], color=col, lw=0.8, zorder=2, solid_capstyle="butt")
                ax.scatter([100 * o["frac"]], [i + dy], s=12, marker="o", facecolors="white" if hollow else col, edgecolors=col, lw=0.7,
                           zorder=3)
                drawn.setdefault(t, {})[f"{res}_{cod}"] = o
                hi_ = max(hi_, 100 * o["ci"][1])
        ax.set_xlim(0, np.ceil(hi_ * 1.1 * 2) / 2)
        ax.set_yticks(range(len(tags))); ax.set_ylim(len(tags) - 0.5, -0.5)
        w_, h_ = ax_mm(ax)
        ax.set_xlabel(wrap_mm(xl, w_ + 2.5, FS_SMALL), fontsize=FS_SMALL, linespacing=1.05)   # wrapped to the axes: the two labels sat end to end
        clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
        hs = [Line2D([0], [0], marker="o", ls="", ms=3.0, mfc="white", mec=INK2, mew=0.7), Line2D([0], [0], marker="o", ls="", ms=3.0, mfc=INK2, mec=INK2)]
        ax.legend(hs, list(cods), loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FS_TINY, handletextpad=0.2, columnspacing=0.9,
                  borderaxespad=0.3)
    axn.set_yticklabels([italic_species(PROT_NAME[t]) for t in tags], fontsize=FS_TINY)
    for tl in axn.get_yticklabels():
        tl.set_math_fontfamily("custom")
    axk.set_yticklabels([])
    fw_, fh_ = ax_mm(axn)
    hs = [Line2D([0], [0], marker="o", ls="", ms=3.0, mfc=RL, mec=RL), Line2D([0], [0], marker="o", ls="", ms=3.0, mfc=BEARING, mec=BEARING)]
    k_ = axn.legend(hs, ["Route-less", "Route-bearing"], loc="lower left", bbox_to_anchor=(-lab_mm / fw_, 1.0 + 3.4 / fh_), ncol=2,
                    fontsize=FS_TINY, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.3)
    axn.add_artist(k_)
    hs = [Line2D([0], [0], marker="o", ls="", ms=3.0, mfc="white", mec=INK2, mew=0.7), Line2D([0], [0], marker="o", ls="", ms=3.0, mfc=INK2, mec=INK2)]
    axn.legend(hs, ["AAC", "AAT"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FS_TINY, handletextpad=0.2, columnspacing=0.9,
               borderaxespad=0.3)
    R.num("g", "per_organism_drawn", drawn)
    for k in ("K_CAA_followup", "K_CAA_site_concentration", "Q_over_N_range", "label"):
        R.num("g", k, nums[k])
