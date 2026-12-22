"""Figure 2. Comparative genomics points to one gene, a MetRS-like class I paralog (MetRS-L), on which losses of either route converge, and maps its distribution and genomic context.
One function per panel; every number shown is computed here from the source tables."""
import os, glob, json, re, collections
import numpy as np, pandas as pd
from scipy.stats import binomtest, fisher_exact
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba, LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import matplotlib.text
from figstyle import *
import data as D
import incompleteness as INC
import treeplot as TP
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection

S = "src/fig2.py"
SCAN = f"{GEN}/scan"
MV = METRSL["present"]
SEQ = LinearSegmentedColormap.from_list("seqblue", ["white"] + SEQ_BLUE)


def LAYOUT():
    """rows A | B | C; D | E (Coriobacteriia family tree, replaces old 2F); F (R. albus 7
    operon and expression, old 3H) full width; G (MetRS-L neighbourhood, old 3F) | H (T-box specifier codons, old 3I left).
    2026-12-18: new F (convergence) full width; the operon, neighbourhood and T-box panels become G, H, I. Old 2E
    (counterexamples) -> Extended Data absence figure E; the pointer strip to the null screens -> legend.
    2026-12-21 (letter page, 171.9 mm at true size, packed): the same rows re-sized to the 171.9 mm width; the two 2x2s of C
    stacked at the right of row 1."""
    import fig3 as F3
    # E = the conspecific-genome validation (from Fig S2E) next to D; G = the pRUMAL02 co-transcription only (the TPM scatter -> Fig
    # S5H); H = the T-box specifiers (old I), enlarged. Old E (Coriobacteriia cladogram) -> Fig S1D; old H (neighbourhood) -> Fig S5I
    H = 187          # packing: row 1 A | B | C (the two 2x2s stacked); row 2 D (wide) | E (two upright bars)
    L = {
        "a": (1, 4, 46, 52),
        "b": (61, 5, 67, 42),
        "c": [(146, 7, 13, 13), (146, 37, 13, 13)],
        "d": (26, 72, 70, 30),
        "e": (150, 74, 17, 28),
        "f": [(16, 116, 118, 21.5), (147.5, 124, 23.5, 9)],
        "g": [(14, 150.5, 82, 20)],
        "h": (121, 152, 39, 23),
    }
    letters = {"a": (0, 0), "b": (49, 0), "c": (130, 0), "d": (0, 64), "e": (137, 64), "f": (0, 112), "g": (0, 140.5),
               "h": (100, 140.5)}
    funcs = {"a": lambda ax, R: panel_a(ax, R, ylo=17.0), "b": lambda ax, R: panel_b(ax, R, leg_ncol=2), "c": panel_c,
             "d": panel_d, "e": panel_e, "f": lambda axs, R: panel_conv(axs, R, key_dx_mm=-2.5),
             "g": lambda axs, R: F3.panel_h_expr(axs, Remap(R, {"h": "g"}), parts=("operon",)),
             "h": lambda ax, R: F3.panel_i([ax], Remap(R, {"i": "h"}), parts=("spec",))}
    return H, L, letters, funcs


def strip_nulls(ax, R):
    """One-line pointer to the null screens in Extended Data (no numbers here; they are in the ED figure ED_NUM['nulls'])."""
    blank_ax(ax)
    wmm = ax.get_position().width * fig_mm(ax)[0]
    ax.text(0.0, 0.5, wrap_mm(f"No other candidate (Fig. S3): no other clade-specific gain shared across the losses, no shared "
            "enabler, no core gene faster on every loss stem, no amidation-enzyme moonlighting signal, no hidden Gat/GlnRS/YqeY-like coding sequence or "
            "fold, and no predicted candidate–GluRS or candidate–tRNA interface (ESMFold2 + ipSAE scores at decoy level).", wmm, FS_SMALL),
            transform=ax.transAxes, fontsize=FS_SMALL, color=INK, va="center", ha="left", linespacing=1.1)
    R.src("strip", "(text)", f"pointer to Fig. S3 (six null screens + interaction screen)", S + ":strip_nulls")


def _clade_calls():
    """the per-clade MetRS-L calls with the audited reliable tier (reliab; raw-flag tier kept as reliab_raw)."""
    ml = D.audit_l1_clades(D.tsv("metrsl_loss_clades"))
    ml["reliab_raw"] = ml.reliab
    ml["reliab"] = np.where(ml.n_cultured > 0, "isolate", np.where(ml.n_routeless >= 2, "multi", "single"))
    ml["a"] = ml.mL_routeless >= 0.5
    ml["s"] = ml.mL_sister >= 0.5              # NaN (no route-bearing sister found) -> False, as in metrsl_tree_test.py
    return ml


def _two_by_two(x):
    return dict(pm=int((x.a & ~x.s).sum()), pp=int((x.a & x.s).sum()), mp=int((~x.a & x.s).sum()), mm=int((~x.a & ~x.s).sum()))


# ============================================================================ a. design schematic
def panel_a(ax, R, ylo=0.0):
    ml = _clade_calls()
    nrel = int((ml.reliab != "single").sum()); nsing = int((ml.reliab == "single").sum())
    R.num("a", "reliable_clades", nrel); R.num("a", "single_clades", nsing)
    R.src("a", D.PATHS["metrsl_loss_clades"], "audited reliab != 'single' (counts in the caption of the schematic)", S + ":panel_a")
    R.src("a", D.PATHS["isolate_audit"], "reliable = >= 1 audited cultured isolate or >= 2 route-less HQ genomes", S + ":panel_a")
    R.num("a", "reliable_clades_raw_flag", int((ml.reliab_raw != "single").sum()))
    blank_ax(ax); ax.set_xlim(0, 100); ax.set_ylim(ylo, 100)      # ylo: crop the empty bottom of the 0-100 drawing (2026-12-21)
    # mini tree
    def tip(x, y, c):
        ax.scatter([x], [y], s=10, c=c, lw=0, zorder=3)
    ax.plot([6, 12], [74, 74], color=INK2, lw=0.7)
    ax.plot([12, 12], [64, 84], color=INK2, lw=0.7)
    for yy, col, lab in ((84, RL, "Loss clade\n(route-less)"), (64, BEARING, "Sister clade\n(route-bearing)")):
        ax.plot([12, 20], [yy, yy], color=INK2, lw=0.7)
        ax.plot([20, 20], [yy - 4, yy + 4], color=INK2, lw=0.7)
        for dy in (-4, 0, 4):
            ax.plot([20, 27], [yy + dy, yy + dy], color=INK2, lw=0.7); tip(27.5, yy + dy, col)
        ax.text(31, yy, lab, va="center", fontsize=FS_TINY, color=INK)
    ax.text(0, 95, "For each gene family and each loss clade:", fontsize=FS_SMALL, color=INK, va="center")
    ax.text(0, 52, "Present in ≥50% of the genomes?", fontsize=FS_TINY, color=INK, va="center")
    # 2x2 logic, laid out as the 2x2s of panel c: columns = sister + | sister −, rows = clade + (top) | clade − (bottom)
    x0, y0, w, h = 22, 22, 22, 14
    cells = [((0, 1), "Clade +\nsister +", FAINT, INK), ((1, 1), "Clade +\nsister −", METRSL_CELL, INK),
             ((0, 0), "Clade −\nsister +", ROUTE_GENE_TINT, INK), ((1, 0), "Clade −\nsister −", FAINT, INK)]
    for (i, j), lab, fc, tc in cells:
        ax.add_patch(Rectangle((x0 + i * w, y0 + j * h), w - 1, h - 1, fc=fc, ec="none"))
        ax.text(x0 + i * w + (w - 1) / 2, y0 + j * h + (h - 1) / 2, lab, ha="center", va="center", fontsize=FS_TINY, color=tc)
    ax.text(x0 + 2 * w + 2, y0 + 1.5 * h, "Gained with\nthe loss", va="center", ha="left", fontsize=FS_TINY, color=INK)    # beside clade+/sister−
    ax.text(x0 - 3, y0 + 0.5 * h, "Lost with\nthe route", va="center", ha="right", fontsize=FS_TINY, color=INK)         # beside clade−/sister+
    # the sign-test definition and the clade counts are in the legend


# ============================================================================ b. genome-wide scan
def _placeholder_b(ax, why):
    placeholder(ax, "Genome-wide unbiased sign-test scan (every protein family, reliable loss clades)", why,
                "genomics_tables/genomewide_sign_test.tsv + data/genomics/scan/genomewide_sign_test.tsv")


def panel_b(ax, R, leg_ncol=4, show_clustered=False):
    """the genome-wide scan, re-run over the audited reliable clades (src/prep_scan_audit.py: the families and
    procedure; the raw-flag run is first reproduced exactly)."""
    SA = D.PATHS["scan_audit"]
    full = f"{SA}/test_rel30_audited.tsv.gz"; small = D.PATHS["genomewide_scan"]; ctl = f"{SA}/controls_audited.tsv"
    uni = f"{SA}/metrsl_union_audited.tsv"; sjs = f"{SA}/summary.json"
    if not os.path.exists(small):
        _placeholder_b(ax, "scan not finished")
        R.num("b", "status", "PENDING")
        return
    for f_ in (full, ctl, uni, sjs):
        if not os.path.exists(f_):
            raise FileNotFoundError(f"{f_}: run src/prep_scan_audit.py (make_all.sh does)")
    summ = json.load(open(sjs))
    bad = [k for k, v in summ["validation"].items() if not v]
    if bad:
        raise ValueError(f"audited scan: replication of failed for {bad}")
    R.check("b", "scan re-run on the audited tiers: the raw-flag tests reproduced exactly first (all families x thresholds; controls; unions)",
            "scan/test_{rel30,rel50,all30_single}.tsv, controls_rel30.tsv, metrsl_*.txt", f"{len(summ['validation'])} replications identical", True)
    R.num("b", "reliable_clades", summ["reliable_audited"]); R.num("b", "reliable_clades_raw_flag", summ["reliable_raw"])
    R.num("b", "dropped_clades", summ["dropped"])
    need = {"fam", "n10_t50", "n01_t50", "p_t50", "q_t50"}
    g = pd.read_csv(full, sep="\t", usecols=lambda c: c in need)
    if set(g.columns) != need:
        raise ValueError(f"unexpected scan schema: {list(g.columns)}")
    sm = pd.read_csv(small, sep="\t"); ct = pd.read_csv(ctl, sep="\t")
    R.src("b", full, f"audited re-run ({summ['reliable_audited']} reliable clades; rel30 families): n10_t50 (clade+/sister−), n01_t50 "
          "(clade−/sister+), p_t50 (two-sided sign test), q_t50; tested = n10+n01 >= 1", "src/prep_scan_audit.py")
    R.src("b", [f"{SCAN}/genomewide_sign_test.tsv", f"{SCAN}/mm/rel30_clu.tsv", f"{SCAN}/clade_members.tsv", f"{SCAN}/clades.tsv"],
          f"inputs of the re-run; the {summ['reliable_raw']}-clade table reproduced exactly", "src/prep_scan_audit.py")
    R.src("b", small, "annotation: n_metrsl, control_label, pfam/uniref50 of top families (family ids unchanged)", S + ":panel_b")
    R.src("b", ctl, "HMM-defined unions over families (scope 'all clades'), audited re-run: MetRS-L (label), GatA, GatB, GatC, GlnRS, AsnA",
          "src/prep_scan_audit.py")
    t = g[(g.n10_t50 + g.n01_t50) >= 1].copy()
    t["net"] = t.n10_t50 - t.n01_t50
    t["ml"] = -np.log10(t.p_t50)
    R.num("b", "n_families_total", int(len(g))); R.num("b", "n_tested", int(len(t)))
    rng = np.random.default_rng(1)
    ax.scatter(t.net + rng.uniform(-0.25, 0.25, len(t)), t.ml + rng.uniform(-0.03, 0.03, len(t)), s=1.2, c=MID2, lw=0,
               rasterized=True, zorder=1)
    mfam = set(sm[sm.n_metrsl > 0].fam)
    ctrl = {r.fam: r.control_label for r in sm.itertuples() if isinstance(r.control_label, str)}
    sub = t[t.fam.isin(mfam)]                # MetRS-L subfamilies as clustered: not drawn ; ranks in the legend
    lost_fam, lost_id = {}, {}
    for lab in ("GatA", "GatB", "GlnRS"):
        x = t[t.fam.isin([f for f, l in ctrl.items() if l == lab])]
        x = x.sort_values("ml", ascending=False).head(1)
        lost_fam[lab] = [int(x.n10_t50.iloc[0]), int(x.n01_t50.iloc[0])]; lost_id[lab] = int(x.fam.iloc[0])
        ax.scatter(x.net, x.ml, s=10, c=ROUTE_GENE, lw=0.3, edgecolors="white", zorder=6)
        for r in x.itertuples():
            if lab == "GlnRS":       # sits next to the GatC union: label below right, with a leader line
                ax.annotate(lab, xy=(r.net, r.ml), xytext=(r.net + 4.0, r.ml - 1.4), fontsize=FS_TINY, va="center", ha="left", color=INK,
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0, shrinkB=1.5))
            else:
                ax.text(r.net + 0.8, r.ml, lab, fontsize=FS_TINY, va="center", color=INK)
    cu = ct[ct.scope == "all clades"].set_index("set")
    for lab, col, txt, sz in (("MetRS-L (label)", MV, "MetRS-L, merged" if show_clustered else "MetRS-L", 18), ("GatC", ROUTE_GENE, "GatC", 10),
                              ("AsnA", INK, "AsnA", 10)):
        r = cu.loc[lab]
        ax.scatter([r.n10 - r.n01], [-np.log10(r.p)], s=sz, c=col, lw=0.3, edgecolors="white", zorder=5)
        right = (r.n10 >= r.n01) and (r.n10 - r.n01) < 20
        if txt == "GatC":            # sits next to the GlnRS family: label above left, with a leader line
            ax.annotate(txt, xy=(r.n10 - r.n01, -np.log10(r.p)), xytext=(r.n10 - r.n01 - 6.0, -np.log10(r.p) - 1.6),
                        fontsize=FS_TINY, va="center", ha="center", color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0, shrinkB=2))
            continue
        ax.text(r.n10 - r.n01 + (1.0 if right else -1.0), -np.log10(r.p) + (0.55 if txt.startswith("MetRS-L") else 0.0),
                txt, fontsize=FS_TINY, va="center", ha="left" if right else "right", color=INK)
    gained = t[t.net > 0].sort_values("p_t50")
    best_other = gained[~gained.fam.isin(mfam)].iloc[0]
    ann = sm.set_index("fam")
    bo_name = "AlkD-like DNA alkylation repair" if (best_other.fam in ann.index and "DNA_alkylation" in str(ann.loc[best_other.fam, "pfam"])) \
        else f"family {best_other.fam}"
    mu = cu.loc["MetRS-L (label)"]
    n_better = int(((t.net > 0) & ~t.fam.isin(mfam) & (t.p_t50 <= mu.p)).sum())
    # as-clustered ranks among gained families (ties broken by p only) and q
    gr = t[t.net > 0].sort_values("p_t50").reset_index(drop=True)
    sub_rank = {int(f_): int(gr.index[gr.fam == f_][0]) + 1 for f_ in sub[sub.net > 0].fam}
    sens = pd.read_csv(f"{D.GTAB}/genomewide_sign_test_sensitivity.tsv", sep="\t").set_index("run")      # raw-flag run (claim check only)
    U = pd.read_csv(uni, sep="\t")
    R.src("b", uni, "MetRS-L union over MetRS-L families per clustering/tier/threshold (audited re-run): n10/n01, p, non-MetRS-L gained "
          "families with smaller p, rank of the largest MetRS-L family", "src/prep_scan_audit.py")
    tl = {"rel30": "30%", "rel50": "50%", "all30_single": "single-MAG tier"}
    sensr = {f"{tl[r.tier]} {r.variant}": dict(n10=int(r.n10), n01=int(r.n01), p=float(r.p), better=int(r.better_non_metrsl), n_clades=int(r.n_clades))
             for r in U.itertuples()}
    for tg in ("rel30", "rel50"):
        sensr[f"{tl[tg]} n_MetRS-L_families"] = int(U[U.tier == tg].n_metrsl_families.iloc[0])
    big30 = int(sm.loc[sm.n_metrsl.idxmax(), "fam"])
    sensr["as-clustered 30%"] = dict(q=float(g.set_index("fam").loc[big30, "q_t50"]), rank_gained=int(sub_rank[big30]))
    r50 = U[(U.tier == "rel50") & (U.variant == "t50")].iloc[0]
    g50 = pd.read_csv(f"{SA}/test_rel50_audited.tsv.gz", sep="\t", usecols=["fam", "n10_t50", "n01_t50"]).set_index("fam")
    sensr["as-clustered 50%"] = dict(rank_gained=int(r50.largest_metrsl_family_rank_gained), n10=int(g50.loc[int(r50.largest_metrsl_family), "n10_t50"]),
                                     n01=int(g50.loc[int(r50.largest_metrsl_family), "n01_t50"]))
    # clades collapsed to GTDB families: the raw-tier run, carried over only if the audit removes whole family units that carry
    # MetRS-L on neither side, and if no family could overtake the union by losing one discordant unit
    ctxt = open(f"{SCAN}/collapse_rel30.txt").read()
    cm = re.search(r"MetRS-L union: \+(\d+) / -(\d+) units, p ([\d.e+-]+), q [\d.e+-]+; rank among gained (\d+)", ctxt)
    nu = re.search(r"(\d+) reliable clades in (\d+) GTDB families", ctxt)
    ca = pd.read_csv(f"{SA}/clades_audited.tsv", sep="\t")
    rr_, ra_ = ca[ca.reliab != "single"], ca[ca.reliab_audited != "single"]
    if (len(rr_), rr_.family.nunique()) != (int(nu.group(1)), int(nu.group(2))):
        raise ValueError("collapse: family units of the raw-flag reliable clades do not match the collapse run")
    dr = rr_[~rr_.clade_id.isin(ra_.clade_id)]
    whole = set(dr.family).isdisjoint(set(ra_.family)) and bool((dr.mL_routeless < 0.5).all() and (dr.mL_sister.fillna(0) < 0.5).all())
    up = float(cm.group(3)); k_min = next(k for k in range(1, 200) if binomtest(k, k, 0.5).pvalue <= up)
    p_bound = binomtest(k_min, k_min + 1, 0.5).pvalue
    gl_ = [ln for ln in ctxt.splitlines() if ln.startswith("top non-MetRS-L gained families")]
    if len(gl_) != 1:
        raise ValueError("collapse_rel30.txt: expected one 'top non-MetRS-L gained families' line")
    tops = [float(x) for x in re.findall(r"fam \d+ \+\d+/-\d+ p ([\d.e+-]+)", gl_[0])]
    safe = bool(tops) and min(tops) > p_bound
    if not (whole and safe):
        raise ValueError("collapse: the audit changes a MetRS-L-carrying unit or could change the rank; rerun the scan_collapse.py")
    sensr["collapsed to GTDB families"] = dict(plus=int(cm.group(1)), minus=int(cm.group(2)), p=up, rank_gained=int(cm.group(4)),
                                               units=int(ra_.family.nunique()), units_raw=int(nu.group(2)), carried_over=True)
    R.check("b", "collapsed-family sensitivity carried over from the raw-tier run: the demoted clade is a whole family unit without MetRS-L "
            "(clade or sister), and no non-MetRS-L family can overtake the union by losing one unit", "scan/collapse_rel30.txt",
            f"units {nu.group(2)} -> {ra_.family.nunique()}; union +{cm.group(1)}/-{cm.group(2)}; best other p {min(tops):.3g} > bound {p_bound:.3g}", True)
    allone = bool((U.better_non_metrsl == 0).all()) and sensr["collapsed to GTDB families"]["rank_gained"] == 1
    cg_ = lambda k_: (int(cu.loc[k_, "n10"]), int(cu.loc[k_, "n01"]))
    R.check("b", "audited scan: 66,942 tested; unions MetRS-L 29:0, GatC 0:27, GlnRS 0:27, AsnA 13:4; KASSS family q 0.0638 (independent figure "
            "audit 2026-12-08)", "figure audit notes",
            f"{len(t):,} tested; MetRS-L {cg_('MetRS-L (label)')}, GatC {cg_('GatC')}, GlnRS {cg_('GlnRS')}, AsnA {cg_('AsnA')}; "
            f"q {sensr['as-clustered 30%']['q']:.4f}",
            len(t) == 66942 and cg_("MetRS-L (label)") == (29, 0) and cg_("GatC") == (0, 27) and cg_("GlnRS") == (0, 27)
            and cg_("AsnA") == (13, 4) and round(sensr["as-clustered 30%"]["q"], 4) == 0.0638)
    R.num("b", "union_rank1_all_variants", allone)
    ref_g = pd.read_csv(f"{SCAN}/genomewide_sign_test.tsv", sep="\t", usecols=["fam", "n10_t50", "n01_t50"]).set_index("fam")
    R.num("b", "lost_control_families_raw_flag", {k: [int(ref_g.loc[v, "n10_t50"]), int(ref_g.loc[v, "n01_t50"])] for k, v in lost_id.items()})
    R.num("b", "n_tested_raw_flag", int(((ref_g.n10_t50 + ref_g.n01_t50) > 0).sum()))
    R.num("b", "controls_raw_flag", {r.set: dict(n10=int(r.n10_raw), n01=int(r.n01_raw)) for r in ct[ct.scope == "all clades"].itertuples()})
    R.num("b", "sensitivity", sensr); R.num("b", "subfamily_rank_gained", sub_rank); R.num("b", "lost_control_families", lost_fam)
    R.check("b", "as clustered at 30%: KASSS 19:0 #1 gained (q 0.065), KMSKS 11:0 #3 (draft text)", "draft text",
            f"ranks {sub_rank}; q {sens.loc['rel30', 'metrsl_q']:.3f}", sorted(sub_rank.values()) == [1, 3] and abs(sens.loc["rel30", "metrsl_q"] - 0.065) < 0.001)
    R.num("b", "metrsl_union", dict(n10=int(mu.n10), n11=int(mu.n11), n01=int(mu.n01), n00=int(mu.n00), p=float(mu.p)))
    R.num("b", "metrsl_subfamilies", {int(r.fam): [int(r.n10_t50), int(r.n01_t50), float(r.p_t50)] for r in sub.itertuples()})
    # old 2B labelled the two gained subfamilies 'KASSS 19:0 (#1 gained)' / 'KMSKS 11:0 (#3 gained)'; KASSS-type = the subfamily with the
    # most MetRS-L genes (big30, the rule of the old panel). Legend only.
    if len(sub_rank) != 2 or big30 not in sub_rank:
        raise ValueError(f"Fig 2B: expected two gained MetRS-L subfamilies, one of them the largest ({big30}); got {sub_rank}")
    sg_ = sub.set_index("fam")
    R.num("b", "subfamily_split", {("KASSS" if f_ == big30 else "KMSKS"): dict(fam=f_, n10=int(sg_.loc[f_, "n10_t50"]),
                                                                              n01=int(sg_.loc[f_, "n01_t50"]), rank_gained=rk_)
                                   for f_, rk_ in sorted(sub_rank.items(), key=lambda x: x[1])})
    R.num("b", "non_metrsl_gained_with_p_le_metrsl", n_better)
    R.num("b", "best_other_gained", dict(fam=int(best_other.fam), n10=int(best_other.n10_t50), n01=int(best_other.n01_t50), p=float(best_other.p_t50),
                                         name=bo_name))           # in the legend only
    R.num("b", "controls", {k: dict(n10=int(v.n10), n01=int(v.n01), p=float(v.p)) for k, v in cu.iterrows()})
    R.check("b", "MetRS-L union 29:0 (p 3.7e-9) is #1 in the gained direction genome-wide; 0 non-MetRS-L families with smaller p "
            "(analysis notes)", "analysis notes", f"{int(mu.n10)}:{int(mu.n01)} p={mu.p:.2g}; non-MetRS-L with p<=: {n_better}",
            int(mu.n10) == 29 and int(mu.n01) == 0 and n_better == 0)
    ax.axvline(0, color=AXIS, lw=0.5, zorder=0)
    if show_clustered:       # 2026-12-21 (external review): the clustered MetRS-L families as drawn points, joined to the merged union
        mx_, my_ = float(mu.n10 - mu.n01), float(-np.log10(mu.p))
        for f_, rk_ in sorted(sub_rank.items(), key=lambda x: x[1]):
            r_ = t[t.fam == f_].iloc[0]
            ax.plot([r_.net, mx_], [r_.ml, my_], color=INK2, lw=0.5, ls=(0, (1.5, 1.2)), zorder=4)
            ax.scatter([r_.net], [r_.ml], s=14, c=METRSL_MID, lw=0.4, edgecolors="white", zorder=6)
            lab_ = "KASSS-type" if f_ == big30 else "KMSKS-type"
            ax.text(r_.net + 1.0, r_.ml + 0.05, lab_, fontsize=FS_TINY, va="center", ha="left", color=INK, zorder=7,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    wmm, hmm_ = ax_mm(ax)
    ax.set_xlabel("Loss clades gained − lost", fontsize=FS_SMALL)
    ax.set_ylabel("−log$_{10}$ p (sign test)")
    ax.set_xlim(-40, 38); ax.set_ylim(0, 11.5)
    clean_ax(ax, "y")
    ax.text(37.5, 11.4, "Gained with the loss →", fontsize=FS_TINY, color=INK, ha="right", va="top")
    ax.text(-39, 0.4, "← Lost with the route", fontsize=FS_TINY, color=INK, ha="left", va="bottom")
    hs = [Line2D([0], [0], marker="o", ls="", ms=3.2, mfc=MV, mec="none"), Line2D([0], [0], marker="o", ls="", ms=2.6, mfc=ROUTE_GENE, mec="none"),
          Line2D([0], [0], marker="o", ls="", ms=2.6, mfc=INK, mec="none"), Line2D([0], [0], marker="o", ls="", ms=1.6, mfc=MID2, mec="none")]
    labs_ = ["MetRS-L", "Route genes", "AsnA (gain control)", "Other families"]
    if show_clustered:
        hs.insert(1, Line2D([0], [0], marker="o", ls="", ms=2.8, mfc=METRSL_MID, mec="none"))
        labs_ = ["MetRS-L, merged", "MetRS-L families, as clustered"] + labs_[1:]
    ax.legend(hs, labs_, loc="upper left", fontsize=FS_TINY,
              bbox_to_anchor=(-9.0 / wmm, -9.6 / hmm_), ncol=leg_ncol, labelspacing=0.2, columnspacing=0.9, borderaxespad=0.0,
              handletextpad=0.3)


# ============================================================================ c. MetRS-L 2x2 + sign test
def panel_c(axes, R):
    ml = _clade_calls()
    R.src("c", D.PATHS["metrsl_loss_clades"], "a = mL_routeless>=0.5, s = mL_sister>=0.5 (NaN -> absent); reliable = audited reliab != 'single'",
          S + ":panel_c")
    R.src("c", D.PATHS["mless_clades"], "per-clade verdicts for reliable clades without MetRS-L (ARTEFACT* = assembly artefact)", S + ":panel_c")
    out = {}
    for ax, (lab, x) in zip(axes, (("reliable loss clades", ml[ml.reliab != "single"]), ("single-MAG clades", ml[ml.reliab == "single"]))):
        title = {"reliable loss clades": "Reliable loss clades", "single-MAG clades": "Single-MAG clades"}[lab]
        t = _two_by_two(x)
        nd = t["pm"] + t["mp"]
        p = binomtest(t["pm"], nd, 0.5).pvalue if nd else 1.0
        out[lab] = dict(**t, n=len(x), sign_p=p)
        vmax = max(t.values())
        # x: sister + (0) | sister − (1); y: clade − (0) | clade + (1). Discordant cells: pm (clade+/sister−) top right, mp bottom left
        cells_ = (((1, 1), "pm", METRSL_CELL), ((0, 1), "pp", None), ((0, 0), "mp", ROUTE_GENE_TINT), ((1, 0), "mm", None))   # light tints, ink text
        xt, yt = ["+", "−"], ["−", "+"]                     # tick labels below (sister) and at left (clade)
        sign = {"p": "+", "m": "−"}
        if any(yt[j] != sign[k[0]] or xt[i] != sign[k[1]] for (i, j), k, _ in cells_):
            raise ValueError("2x2 cell placement disagrees with the axis tick labels")
        for (i, j), k, hi in cells_:
            v = t[k]
            fc = hi if hi else FAINT
            ax.add_patch(Rectangle((i + 0.03, j + 0.03), 0.94, 0.94, fc=fc, ec="none", alpha=1.0 if hi else 1.0))
            ax.text(i + 0.5, j + 0.5, f"{v}", ha="center", va="center", fontsize=FS + 1, color=INK)
        ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect("equal")
        ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(xt, fontsize=FS_SMALL)
        ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(yt, fontsize=FS_SMALL)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_xlabel("MetRS-L in sister", fontsize=FS_SMALL, labelpad=1.0); ax.set_ylabel("MetRS-L\nin clade", fontsize=FS_SMALL, linespacing=1.0)
        ax.set_title(f"{title} (n = {len(x)})", fontsize=FS_TITLE, pad=2.0)
        ax.text(1.0, -0.95, f"{t['pm']} gained, {t['mp']} lost; {fmt_p(p)}", ha="center", va="top", fontsize=FS_TINY, color=INK,
                transform=ax.transData)
    R.num("c", "two_by_two", out)
    rel = out["reliable loss clades"]
    rr = _two_by_two(ml[ml.reliab_raw != "single"]); R.num("c", "two_by_two_raw_flag", rr)
    R.check("c", "reliable 29/27/0/4; sign test 29:0, p = 3.7e-9 (draft text; raw isolate flag)", "draft text",
            f"{rr['pm']}/{rr['pp']}/{rr['mp']}/{rr['mm']}", (rr["pm"], rr["pp"], rr["mp"], rr["mm"]) == (29, 27, 0, 4))
    # the verdicts on the reliable clades without MetRS-L: drop those judged assembly artefacts (verdict 'ARTEFACT:' / 'ARTEFACT for')
    mc = D.tsv("mless_clades")
    lca = D.loss_clades_audited()
    acc2c = {x: r.clade_id for r in lca.itertuples() for x in r.routeless_accs.split(";")}
    c2row = {acc2c[r.example.split(";")[0]]: r.example for r in ml.itertuples()}
    mc["clade"] = [{acc2c[x] for x in str(g_).split(";") if x in acc2c} for g_ in mc.routeless_genomes]   # non-HQ members are not in clades
    if any(len(x) != 1 for x in mc.clade):
        raise ValueError("mless_clades: a row's HQ route-less genomes do not map to exactly one loss clade")
    mc["example"] = [c2row[next(iter(x))] for x in mc.clade]
    mc["artefact"] = mc.verdict.str.match(r"^ARTEFACT(:| for)")
    relx = ml[ml.reliab != "single"].set_index("example")
    miss_ml = relx[~relx.a]
    if not set(miss_ml.index) <= set(mc.example):
        raise ValueError("a reliable clade without MetRS-L has no per-clade verdict")
    art = mc[mc.example.isin(miss_ml.index) & mc.artefact]
    n_carry = int(relx.a.sum())
    def cname(ex):       # one naming rule everywhere: family (its genus if the clade has one genus, else its phylum)
        r_ = relx.loc[ex]; gen = str(r_.genera).split(";")
        return f"{r_.family.replace('f__', '')} ({gen[0] if len(gen) == 1 else r_.phylum.replace('p__', '')})"
    R.num("c", "reliable_without_MetRSL", [dict(family=r.family, name=cname(r.example), verdict=r.verdict.split(":")[0].split(" (")[0],
                                                artefact=bool(r.artefact)) for r in mc[mc.example.isin(miss_ml.index)].itertuples()])
    R.num("c", "carry_excluding_artefacts", [n_carry, int(len(relx) - len(art))])
    R.check("c", "audited: MetRS-L in 56/59 reliable clades; 56/57 also dropping the Colicola/WOR-3 artefacts (mless_clades)",
            "analysis notes", f"{n_carry}/{len(relx)}; {n_carry}/{len(relx) - len(art)} without "
            f"{sorted(art.family.str.replace('f__', ''))}", n_carry == 56 and len(relx) == 59 and len(relx) - len(art) == 57)
    sg_ = out["single-MAG clades"]
    R.check("c", "audited 2x2: reliable 29/27/0/3, sign test p 3.7e-9; single-MAG 32/49/3/181, p 4.2e-7 (independent figure audit 2026-12-08)",
            "figure audit notes", f"{rel['pm']}/{rel['pp']}/{rel['mp']}/{rel['mm']} p={rel['sign_p']:.2g}; "
            f"{sg_['pm']}/{sg_['pp']}/{sg_['mp']}/{sg_['mm']} p={sg_['sign_p']:.2g}",
            (rel["pm"], rel["pp"], rel["mp"], rel["mm"]) == (29, 27, 0, 3) and f"{rel['sign_p']:.2g}" == "3.7e-09"
            and (sg_["pm"], sg_["pp"], sg_["mp"], sg_["mm"]) == (32, 49, 3, 181) and f"{sg_['sign_p']:.2g}" == "4.2e-07")
    sr = _two_by_two(ml[ml.reliab_raw == "single"]); R.num("c", "two_by_two_single_raw_flag", sr)
    R.check("c", "single-MAG loss clades carrying MetRS-L 81/264 (analysis notes; raw isolate flag)", "analysis notes",
            f"{sr['pm'] + sr['pp']}/{sum(sr.values())} (audited: {out['single-MAG clades']['pm'] + out['single-MAG clades']['pp']}/{out['single-MAG clades']['n']})",
            sr["pm"] + sr["pp"] == 81 and sum(sr.values()) == 264)
    R.check("c", "draft text 'Loss clades: 56/60 reliable carry it' (raw isolate flag)", "draft text", f"{rr['pm'] + rr['pp']}/{sum(rr.values())}",
            rr["pm"] + rr["pp"] == 56 and sum(rr.values()) == 60)


# ============================================================================ d. presence: route-less vs route-bearing
def panel_d(ax, R):
    d = D.metrsl_pg()
    R.src("d", D.PATHS["metrsl_per_genome"], "hq; final=='routeless' vs final in {bearing, bearing_rescued}; metrsl (relaxed call); "
          "isolate; family", S + ":panel_d")
    R.src("d", D.PATHS["metrsl_by_family"], "cross-check of per-family counts", S + ":panel_d")
    # route-less = final 'routeless'; route-bearing = a verified route call (final 'bearing' or 'bearing_rescued'); HQ genomes whose
    # route call is unresolved (positive control failed / not verified) are in neither group. Bacteria only .
    ha = d[d.hq & d.final.isin(["routeless", "bearing", "bearing_rescued"])].copy()       # all domains: claim check only
    ha["rl"] = ha.final == "routeless"
    R.check("d", "343/546 route-less vs 1,623/90,754 route-bearing; 37/38 isolates (draft text; all domains; raw flag = non-MAG)", "draft text",
            f"{int((ha.rl & ha.metrsl).sum())}/{int(ha.rl.sum())} vs {int((~ha.rl & ha.metrsl).sum())}/{int((~ha.rl).sum())}",
            (int((ha.rl & ha.metrsl).sum()), int(ha.rl.sum()), int((~ha.rl & ha.metrsl).sum()), int((~ha.rl).sum())) == (343, 546, 1623, 90754))
    hq = ha[ha.domain == "d__Bacteria"].copy()
    unres = d[d.hq & (d.domain == "d__Bacteria") & ~d.final.isin(["routeless", "bearing", "bearing_rescued"])]
    R.num("d", "unresolved_HQ_bacteria", {k: int(v) for k, v in unres.final.value_counts().items()})
    R.num("d", "HQ_bacteria", int((d.hq & (d.domain == "d__Bacteria")).sum()))
    a, b = int((hq.rl & hq.metrsl).sum()), int(hq.rl.sum())
    c_, d_ = int((~hq.rl & hq.metrsl).sum()), int((~hq.rl).sum())
    orr, pf = fisher_exact([[a, b - a], [c_, d_ - c_]])
    ia, ib = int((hq.rl & hq.isolate & hq.metrsl).sum()), int((hq.rl & hq.isolate).sum())
    ic, idd = int((~hq.rl & hq.isolate & hq.metrsl).sum()), int((~hq.rl & hq.isolate).sum())
    if b + d_ + len(unres) != int((d.hq & (d.domain == "d__Bacteria")).sum()):
        raise ValueError("route-less + route-bearing + unresolved != HQ bacteria")
    R.num("d", "all", dict(routeless=[a, b], bearing=[c_, d_], OR=round(orr, 1), fisher_p=pf))
    R.num("d", "isolates", dict(routeless=[ia, ib], bearing=[ic, idd]))
    R.check("d", "bacteria only: route-bearing 1,623/87,654, OR 89.6 (figure audit 2026-12-08, S11)", "figure audit notes",
            f"{a}/{b} vs {c_}/{d_}, OR {orr:.1f}", (a, b, c_, d_) == (343, 546, 1623, 87654) and round(orr, 1) == 89.6)
    # audited cultured isolates: route-less only (route-bearing genomes are not audited, so no route-bearing comparison)
    hq["cult"] = D.routeless_cultured(hq)
    ca, cb = int((hq.cult & hq.metrsl).sum()), int(hq.cult.sum())
    au = D.isolate_audit(); cu_ = au[au.cultured]
    uni = dict(census=[ca, cb], genomes=[int(cu_.metrsl_uniform.astype(bool).sum()), int(len(cu_))],
               strains=[int(cu_[cu_.metrsl_uniform.astype(bool)].strain_cluster.nunique()), int(cu_.strain_cluster.nunique())],
               study_set=int(au.in_study47.sum()))
    R.num("d", "cultured_routeless", uni)
    R.src("d", D.PATHS["isolate_audit"], "cultured route-less (audit tiers cultured_*): census MetRS-L call; with the study set: metrsl_uniform "
          "(uniform re-search), strain_cluster", S + ":panel_d")
    R.check("d", "MetRS-L in 37/37 cultured census route-less isolates; with the study set 61/61 cultured genomes = 54/54 strains (audit)",
            "analysis notes", f"{ca}/{cb}; {uni['genomes'][0]}/{uni['genomes'][1]} genomes; {uni['strains'][0]}/{uni['strains'][1]} strains",
            (ca, cb) == (37, 37) and uni["genomes"] == [61, 61] and uni["strains"] == [54, 54])
    # families shown: >= MIN_RL route-less HQ species AND more route-less species than expected if route loss were an
    # artefact of MAG incompleteness (incompleteness.py; per-family comparison in Extended Data Fig. 2G); most route-less first
    MIN_RL = INC.FIG2D_MIN_RL
    nrl = hq[hq.rl].groupby("family").size()
    inc = INC.families().set_index("family")
    big = sorted(nrl[nrl >= MIN_RL].index, key=lambda f_: (-int(nrl[f_]), f_))
    off = {f_: (int(nrl[f_]), int(inc.loc[f_[3:], "routeless"])) for f_ in big if int(nrl[f_]) != int(inc.loc[f_[3:], "routeless"])}
    if off:
        raise ValueError(f"Fig 2D: route-less counts differ between metrsl_per_genome and the incompleteness model: {off}")
    fams = [f_ for f_ in big if int(nrl[f_]) > float(inc.loc[f_[3:], "expected"])]
    kept_, drop_ = INC.fig2d_rule()
    if [f_[3:] for f_ in fams] != kept_.family.tolist() or len(big) != len(kept_) + len(drop_):
        raise ValueError(f"Fig 2D: families differ from incompleteness.fig2d_rule: {fams} vs {kept_.family.tolist()}")
    R.num("d", "family_rule", dict(min_routeless_HQ=MIN_RL, observed_gt_expected=True, n_families_ge_min=len(big), n_families=len(fams)))
    R.num("d", "incompleteness", {r.family: dict(routeless=int(r.routeless), routeless_metrsl=int(r.routeless_metrsl), expected=float(r.expected),
                                                 obs_over_exp=float(r.obs_over_exp), shown=bool(r.routeless > r.expected))
                                  for r in pd.concat([kept_, drop_]).itertuples()})
    R.num("d", "dropped_families", [dict(family=r.family, routeless=int(r.routeless), routeless_metrsl=int(r.routeless_metrsl),
                                         expected=float(r.expected), obs_over_exp=float(r.obs_over_exp)) for r in drop_.itertuples()])
    R.src("d", D.PATHS["census"], "family filter (incompleteness.py): hq; domain d__Bacteria; final; routes; ncbi_genome_category; "
          "checkm2_completeness; family", S + ":panel_d")
    R.src("d", [D.PATHS["incompleteness_ref"], D.PATHS["incompleteness_ref_summary"]], "reference for the incompleteness model "
          "(expected, obs_over_exp, fig2d_rule): must agree", S + ":panel_d")
    bad_ = INC.reference_mismatches()
    js_ = json.load(open(D.PATHS["incompleteness_ref_summary"]))["fig2d_rule"]
    R.check("d", f"families with >= {js_['min_routeless']} route-less HQ species and observed > expected: kept {', '.join(js_['kept'])}; dropped "
            f"{', '.join(js_['dropped'])} (routeless_vs_incompleteness_summary.json)", D.PATHS["incompleteness_ref_summary"],
            f"kept {', '.join(kept_.family)}; dropped {', '.join(drop_.family)}; {len(bad_)} differences from the reference TSV/JSON",
            not bad_ and kept_.family.tolist() == js_["kept"] and drop_.family.tolist() == js_["dropped"])
    if bad_:
        raise ValueError("Fig 2D: the incompleteness model differs from the reference: " + "; ".join(bad_[:10]))
    rows = [("All bacteria", a, b, c_, d_), ("Non-MAG genomes", ia, ib, ic, idd), ("Cultured (audited)", ca, cb, None, None)]
    fr = {}
    for f_ in fams:
        x = hq[hq.family == f_]
        r1, r0 = x[x.rl], x[~x.rl]
        rows.append((f_.replace("f__", ""), int(r1.metrsl.sum()), len(r1), int(r0.metrsl.sum()), len(r0)))
        fr[f_] = [int(r1.metrsl.sum()), len(r1), int(r0.metrsl.sum()), len(r0)]
    R.num("d", "families", fr)
    bf = D.tsv("metrsl_by_family").set_index("family")
    okf = all([bf.loc[f_, "routeless_metrsl"], bf.loc[f_, "routeless_n"], bf.loc[f_, "bearing_metrsl"], bf.loc[f_, "bearing_n"]] == fr[f_] for f_ in fams)
    R.check("d", "per-family MetRS-L counts equal metrsl_gtdb_by_family.tsv", "genomics_tables/metrsl_gtdb_by_family.tsv",
            f"{len(fams)} families", okf)
    claim = {"f__Ruminococcaceae": [88, 97, 152, 645], "f__Erysipelotrichaceae": [21, 22, 0, 233], "f__Bacteriovoracaceae": [66, 71, 2, 31]}
    R.check("d", "Ruminococcaceae 88/97 vs 152/645; Erysipelotrichaceae 21/22 vs 0/233; Bacteriovoracaceae 66/71 vs 2/31 (draft text)",
            "draft text", {k.replace("f__", ""): fr[k] for k in claim}, all(fr[k] == v for k, v in claim.items()),
            "route-bearing denominators are HQ route-bearing members of the family")
    # no separator rule; half a row of space between the three summary rows
    # and the families. Where the two dots of a row would overlap, they are offset vertically (route-less above), x values unchanged.
    NSUM, GAP, S_DOT = 3, 0.5, 9
    ys = [i + (GAP if i >= NSUM else 0.0) for i in range(len(rows))]
    ax.set_ylim(ys[-1] + 0.5, -0.5); ax.set_xlim(-0.02, 1.02)
    W_, H_ = ax_mm(ax)
    d_mm = S_DOT ** 0.5 * 25.4 / 72                                       # marker diameter (mm)
    dy_ = (d_mm + 0.3) / 2 * (ys[-1] + 1.0) / H_                          # half the centre distance (0.3 mm between the dots), data units
    offset = []
    for i, (lab, k1, n1, k0, n0) in enumerate(rows):
        y = ys[i]
        f1 = k1 / n1 if n1 else np.nan
        y1 = y
        if n0 is not None:
            f0 = k0 / n0 if n0 else np.nan
            y0 = y
            if abs(f1 - f0) * W_ / 1.04 < d_mm + 0.3:
                y1, y0 = y - dy_, y + dy_
                offset.append(lab)
            else:
                ax.plot([f0, f1], [y, y], color=AXIS, lw=0.8, zorder=1)
            ax.scatter([f0], [y0], s=S_DOT, c=BEARING, lw=0, zorder=3)
        ax.scatter([f1], [y1], s=S_DOT, c=RL, lw=0, zorder=3)
        txt = f"{k1}/{n1}  vs  {k0:,}/{n0:,}" if n0 is not None else f"{k1}/{n1}  vs  not audited"
        ax.text(1.03, y, txt + (f"  (OR {orr:.0f})" if i == 0 else ""), transform=ax.get_yaxis_transform(),
                va="center", fontsize=FS_TINY, color=INK)
    R.num("d", "dots_offset_vertically", offset)                          # display only: rows whose two dots would overlap (legend)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=FS_TINY)
    ax.set_xlabel(wrap_mm("Fraction of species with MetRS-L", 44, FS_SMALL), fontsize=FS_SMALL, linespacing=1.05)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.text(1.03, -1.1, "Route-less vs route-bearing", transform=ax.get_yaxis_transform(), fontsize=FS_TINY, color=INK, va="center")
    wmm = ax.get_position().width * fig_mm(ax)[0]
    ax.legend([Line2D([0], [0], marker="o", ls="", ms=2.6, mfc=RL, mec="none"), Line2D([0], [0], marker="o", ls="", ms=2.6, mfc=BEARING, mec="none")],
              ["Route-less", "Route-bearing"], loc="lower left", bbox_to_anchor=(-21.0 / wmm, 1.0), ncol=2, fontsize=FS_TINY, borderaxespad=0.2)


# ============================================================================ ED2G. route loss vs MAG incompleteness, per family
def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


# ED2G family labels: anchor offset from the point in mm (dx, dy) and horizontal alignment; leaders are drawn for offsets > 2.2 mm.
# Tuned for the ED2 G box; _check_labels() stops the build if a label leaves the axes or touches another label or marker.
ED2G_LABELS = {
    "Ruminococcaceae": (1.3, 0.0, "left"), "UBA1242": (1.3, 0.0, "left"), "Bacteriovoracaceae": (-1.3, 0.0, "right"),
    "Atopobiaceae": (-1.3, -1.9, "right"), "Erysipelotrichaceae": (-1.3, 0.0, "right"), "RGIG8002": (1.3, 0.0, "left"),
    "Lachnospiraceae": (1.2, 0.0, "left"), "Oscillospiraceae": (2.1, 1.6, "left"), "UBA660": (1.2, -0.7, "left"),
    "Acutalibacteraceae": (5.8, -4.6, "left"), "Muribaculaceae": (5.6, -6.2, "left"), "CAG-272": (8.3, -8.2, "left"),
}   # (dx, dy) mm from the point; a family whose marker coincides with an earlier label's (Muribaculaceae under Acutalibacteraceae)
    # joins that label (its own entry is then unused)


def _check_labels(ax, texts, marks, pad=0.25):
    """texts: [(Text, own marker indices)]; marks: [(x, y, r_mm)] in data coordinates. Raises on a label outside the axes, within pad mm
    of another label or of any marker other than its own, or whose leader runs through another label (positions in mm from the axes'
    lower-left corner)."""
    ax.figure.canvas.draw()
    r = ax.figure.canvas.get_renderer()
    W, H = ax_mm(ax)
    inv = ax.transAxes.inverted()
    T = ax.transData + inv
    boxes = []
    for t, own in texts:
        b = matplotlib.text.Text.get_window_extent(t, r).transformed(inv)        # the text only (an Annotation's own extent includes its leader)
        boxes.append((t.get_text(), set(own), (b.x0 * W - pad, b.y0 * H - pad, b.x1 * W + pad, b.y1 * H + pad), t))
    mk = [(*(T.transform((x, y)) * (W, H)), rr) for x, y, rr in marks]
    bad = []
    for k, (s, own, b, t) in enumerate(boxes):
        if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
            bad.append(f"{s!r} leaves the axes")
        bad += [f"{s!r} touches the label {s2!r}" for s2, _, b2, _ in boxes[k + 1:] if _overlap(b, b2)]
        bad += [f"{s!r} touches the marker at {marks[j][:2]}" for j, (mx, my, mr) in enumerate(mk)
                if j not in own and _overlap(b, (mx - mr, my - mr, mx + mr, my + mr))]
        if getattr(t, "arrow_patch", None) is not None:                         # leader: from the label's anchored end to its point
            relx = {"left": 0.0, "right": 1.0}.get(t.get_ha(), 0.5)
            p0 = np.array([b[0] + pad + relx * (b[2] - b[0] - 2 * pad), (b[1] + b[3]) / 2])
            p1 = np.array(T.transform(t.xy)) * (W, H)
            L_ = np.hypot(*(p1 - p0))
            for u in np.linspace(0.0, max(0.0, 1.0 - 1.0 / max(L_, 1e-9)), 60):    # the last mm (at the point) is not tested
                q = p0 + u * (p1 - p0)
                hit = [s2 for s2, _, b2, _ in boxes if s2 != s and b2[0] + pad < q[0] < b2[2] - pad and b2[1] + pad < q[1] < b2[3] - pad]
                if hit:
                    bad.append(f"the leader of {s!r} runs through the label {hit[0]!r}")
                    break
    if bad:
        raise ValueError("ED2G labels: " + "; ".join(bad) + " (adjust ED2G_LABELS in fig2.py)")


def panel_incompleteness(ax, R):
    """Extended Data Fig. 2G (registered under 'inc'; edfigs maps it to 'g'): observed vs expected route-less HQ species per family,
    expected = route loss as an artefact of MAG incompleteness (incompleteness.py, the model, reproduced exactly)."""
    P_ = "inc"
    t = INC.families()
    R.src(P_, D.PATHS["census"], "hq; domain d__Bacteria; final in {routeless, bearing, bearing_rescued}; routes (k = '+' count + 1); "
          "ncbi_genome_category (MAG = metagenome or single cell); checkm2_completeness; family; phylum", S + ":panel_incompleteness")
    R.src(P_, D.PATHS["metrsl_per_genome"], "acc; metrsl (relaxed call) -> route-less species with MetRS-L", S + ":panel_incompleteness")
    R.src(P_, [D.PATHS["incompleteness_ref"], D.PATHS["incompleteness_ref_summary"]], "reference (expected, obs_over_exp, "
          "poisson_p, bh_q for all families with a route-less species; summary values): must agree", S + ":panel_incompleteness")
    bad = INC.reference_mismatches(t)
    x = t[t.routeless > 0].copy()
    R.check(P_, f"model: {len(x)} families with a route-less HQ species; expected, obs_over_exp, poisson_p, bh_q per family "
            "(routeless_vs_incompleteness.tsv) and every summary value (_summary.json)", D.PATHS["incompleteness_ref"],
            f"{len(x)} families recomputed; {len(bad)} differences (float columns compared at the TSV's 6 significant digits)", not bad)
    if bad:
        raise ValueError("ED2G: the incompleteness model differs from the reference: " + "; ".join(bad[:10]))
    x["cls"] = np.where(x.frac_metrsl > 0.5, "most", np.where(x.routeless_metrsl > 0, "some", "none"))
    x["sig"] = x.bh_q < INC.Q_SIG
    kept, drop = INC.fig2d_rule(t)
    sig = x[x.sig].sort_values("poisson_p")
    nom = x[x.cls == "none"]
    f0, f1 = t[t.hq_species_metrsl == 0], t[t.hq_species_metrsl > 0]
    nom_ge3_up = nom[(nom.routeless >= 3) & (nom.routeless > nom.expected)].sort_values("family")
    best_nom = nom.sort_values("poisson_p").iloc[0]
    below_ml = drop[drop.routeless_metrsl > 0]
    sp = INC.species()
    resc = sp[sp.final == "bearing_rescued"]
    R.num(P_, "model", dict(mag_categories=list(INC.MAG), finals=list(INC.FINALS), k="number of routes ('+' count + 1); route-less and NONE: 1",
                            isolates_P=0.0, test="one-sided Poisson P(X >= observed | expected)", bh_over="families with an HQ bacterial species",
                            q_threshold=INC.Q_SIG, families_hq=len(t), families_with_routeless=len(x), hq_species=len(sp),
                            hq_mag_species=int(sp.mag.sum()), rescued=len(resc), rescued_k1=int((resc.k == 1).sum()),
                            routeless_total=int(t.routeless.sum()), expected_total=float(t.expected.sum())))
    R.num(P_, "classes", {k: int((x.cls == k).sum()) for k in ("most", "some", "none")})
    R.num(P_, "families", {r.family: dict(routeless=int(r.routeless), routeless_metrsl=int(r.routeless_metrsl), hq_species=int(r.hq_species),
                                          expected=float(r.expected), obs_over_exp=float(r.obs_over_exp), poisson_p=float(r.poisson_p),
                                          bh_q=float(r.bh_q)) for r in x.sort_values(["routeless", "family"], ascending=[False, True]).itertuples()})
    R.num(P_, "significant", [dict(family=r.family, routeless=int(r.routeless), routeless_metrsl=int(r.routeless_metrsl), expected=float(r.expected),
                                   poisson_p=float(r.poisson_p), q=float(r.bh_q)) for r in sig.itertuples()])
    R.num(P_, "significant_frac_metrsl", dict(min=float(sig.frac_metrsl.min()), max=float(sig.frac_metrsl.max()),
                                              min_family=sig.loc[sig.frac_metrsl.idxmin(), "family"], max_q=float(sig.bh_q.max())))
    up_le2 = nom[(nom.routeless > nom.expected) & (nom.routeless <= 2)]
    R.num(P_, "no_metrsl_routeless", dict(n=len(nom), above_line=int((nom.routeless > nom.expected).sum()),
                                          above_line_routeless_le2=len(up_le2), above_line_routeless_le2_max_expected=float(up_le2.expected.max()),
                                          min_p=dict(family=best_nom.family, routeless=int(best_nom.routeless), expected=float(best_nom.expected),
                                                     p=float(best_nom.poisson_p), q=float(best_nom.bh_q)),
                                          ge3_above=[dict(family=r.family, routeless=int(r.routeless), expected=float(r.expected),
                                                          p=float(r.poisson_p)) for r in nom_ge3_up.itertuples()]))
    R.num(P_, "families_without_metrsl", dict(n=len(f0), routeless=int(f0.routeless.sum()), expected=float(f0.expected.sum()),
                                              ratio=float(f0.routeless.sum() / f0.expected.sum())))
    R.num(P_, "families_with_metrsl", dict(n=len(f1), routeless=int(f1.routeless.sum()), expected=float(f1.expected.sum()),
                                           ratio=float(f1.routeless.sum() / f1.expected.sum())))
    R.num(P_, "metrsl_below_line", [dict(family=r.family, routeless=int(r.routeless), routeless_metrsl=int(r.routeless_metrsl),
                                         expected=float(r.expected), obs_over_exp=float(r.obs_over_exp)) for r in below_ml.itertuples()])
    R.num(P_, "fig2d_dropped", drop.family.tolist())
    R.num(P_, "summary_as_reference", INC.summary(t))
    # ---- drawing
    X0, X1, Y0, Y1 = 0.02, 1000.0, 0.7, 150.0           # room right of the largest expectations for the Fig 2D labels
    if x.expected.min() <= X0 or x.expected.max() >= X1 or x.routeless.max() >= Y1:
        raise ValueError(f"ED2G: points outside the axes ({x.expected.min():.3g}-{x.expected.max():.3g} expected, max {x.routeless.max()} observed)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
    ax.plot([Y0, Y1], [Y0, Y1], ls=(0, (3, 2)), color=INK2, lw=0.6, zorder=1)
    S_SMALL, S_BIG = 7.0, 20.0
    st = {"none": dict(c=MID, alpha=0.75, lw=0), "some": dict(facecolors="none", edgecolors=MV, lw=0.6, alpha=0.9),
          "most": dict(c=MV, alpha=0.8, lw=0)}
    for k in ("none", "some", "most"):
        z = x[(x.cls == k) & ~x.sig]
        ax.scatter(z.expected, z.routeless, s=S_SMALL, zorder=3 if k != "none" else 2.6, **st[k])
    z = x[x.sig]
    ax.scatter(z.expected, z.routeless, s=S_BIG, c=MV, edgecolors="white", lw=0.4, zorder=4)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10", "100"]))
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax.yaxis.set_major_formatter(FixedFormatter(["1", "10", "100"]))
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_minor_locator(NullLocator())
    clean_ax(ax)
    ax.set_xlabel("Expected route-less species (MAG incompleteness)", fontsize=FS_SMALL)
    ax.set_ylabel("Observed route-less\nspecies", fontsize=FS_SMALL, linespacing=1.05)
    # key: two rows above the axes, aligned with its left edge
    W, H = ax_mm(ax)
    x0_ = 0.0
    ms_ = S_SMALL ** 0.5
    kw_ = dict(frameon=False, fontsize=FS_TINY, handletextpad=0.3, handlelength=1.0, columnspacing=1.0, borderaxespad=0.0, borderpad=0.0)
    ttl = "MetRS-L in route-less species:"
    ax.text(x0_, 1 + 5.0 / H, ttl, transform=ax.transAxes, fontsize=FS_TINY, color=INK, ha="left", va="center")
    k1 = ax.legend([Line2D([0], [0], marker="o", ls="", ms=ms_, mfc=MV, mec="none", alpha=0.8),
                    Line2D([0], [0], marker="o", ls="", ms=ms_, mfc="none", mec=MV, mew=0.6),
                    Line2D([0], [0], marker="o", ls="", ms=ms_, mfc=MID, mec="none")],
                   ["> half", "some, ≤ half", "none"], ncol=3, loc="center left",
                   bbox_to_anchor=(x0_ + (text_mm(ttl, FS_TINY) + 1.5) / W, 1 + 5.0 / H), **kw_)
    for t_ in k1.get_texts():
        t_.set_gid(CONT)                    # the entries continue 'MetRS-L in route-less species:'
    ax.add_artist(k1)
    ax.legend([Line2D([0], [0], marker="o", ls="", ms=S_BIG ** 0.5, mfc=MV, mec="white", mew=0.4),
               Line2D([0], [0], ls=(0, (3, 2)), color=INK2, lw=0.6)],
              [f"q < {INC.Q_SIG:g}", "Observed = expected"], ncol=2, loc="center left", bbox_to_anchor=(x0_, 1 + 2.1 / H), **kw_)
    # labels: the significant families and the families dropped from Fig 2D
    marks = [(r.expected, r.routeless, (0.79 if r.sig else 0.47)) for r in x.itertuples()]
    idx = {f_: i for i, f_ in enumerate(x.family)}
    lab = list(sig.sort_values("routeless", ascending=False).family) + list(drop.family)
    miss = [f_ for f_ in lab if f_ not in ED2G_LABELS]
    if miss:
        raise ValueError(f"ED2G: no label position for {miss} (add them to ED2G_LABELS in fig2.py)")
    T = ax.transData + ax.transAxes.inverted()
    mm_ = lambda f_: np.array(T.transform((x.iloc[idx[f_]].expected, x.iloc[idx[f_]].routeless))) * (W, H)
    groups = []                                          # labelled families whose markers coincide (< 0.8 mm apart) share one label
    for f_ in lab:
        g_ = next((g_ for g_ in groups if np.hypot(*(mm_(g_[0]) - mm_(f_))) < 0.8), None)
        (g_.append(f_) if g_ is not None else groups.append([f_]))
    R.num(P_, "coincident_labels", [[dict(family=f_, routeless=int(x.iloc[idx[f_]].routeless), expected=float(x.iloc[idx[f_]].expected),
                                          cls=str(x.iloc[idx[f_]].cls)) for f_ in g_] for g_ in groups if len(g_) > 1])
    texts = []
    for g_ in groups:
        r = x.iloc[idx[g_[0]]]                           # the leader goes to the first family's point (drawn on top)
        dx, dy, ha = ED2G_LABELS[g_[0]]
        fx, fy = T.transform((r.expected, r.routeless))
        lead = (dx * dx + dy * dy) ** 0.5 > 2.2
        t_ = ax.annotate(",\n".join(g_), xy=(r.expected, r.routeless), xytext=(fx + dx / W, fy + dy / H), textcoords="axes fraction", ha=ha,
                         va="center", fontsize=FS_TINY, color=INK, zorder=5, linespacing=1.05,
                         arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0.6, shrinkB=1.6, zorder=2.5,
                                         relpos=({"left": 0.0, "right": 1.0}[ha], 0.5)) if lead else None)
        texts.append((t_, {idx[f_] for f_ in g_}))
    _check_labels(ax, texts, marks)


# ============================================================================ e. counterexamples are mostly artifacts
def panel_e(ax, R):
    cs = D.tsv("conspecific").set_index("set"); ce = D.tsv("counterexamples")
    R.src("e", D.PATHS["conspecific"], "species / species_artifact / conspecific genomes with a route, per set", S + ":panel_e")
    R.src("e", D.PATHS["counterexamples"], "HQ route-less genomes without a relaxed MetRS-L call; metrsl_check; isolate", S + ":panel_e")
    w, m = cs.loc["route-less MAGs without MetRS-L"], cs.loc["route-less MAGs with MetRS-L"]
    sp = fisher_exact([[int(w.species_artifact), int(w.species - w.species_artifact)], [int(m.species_artifact), int(m.species - m.species_artifact)]])
    gp = fisher_exact([[int(w.conspecific_with_route), int(w.conspecific_genomes - w.conspecific_with_route)],
                       [int(m.conspecific_with_route), int(m.conspecific_genomes - m.conspecific_with_route)]])
    R.num("e", "species", dict(without=[int(w.species_artifact), int(w.species)], with_=[int(m.species_artifact), int(m.species)],
                               OR=sp[0], p=sp[1]))
    R.num("e", "genomes", dict(without=[int(w.conspecific_with_route), int(w.conspecific_genomes)],
                               with_=[int(m.conspecific_with_route), int(m.conspecific_genomes)], p=gp[1]))
    R.check("e", "59/69 vs 6/129 species (Fisher p = 1.2e-32); genome level 128/165 vs 8/304 (p = 9.5e-70) (analysis notes; draft text)",
            "analysis notes; draft text", f"{int(w.species_artifact)}/{int(w.species)} vs {int(m.species_artifact)}/{int(m.species)} "
            f"p={sp[1]:.2g}; genomes p={gp[1]:.2g}",
            (int(w.species_artifact), int(w.species), int(m.species_artifact), int(m.species)) == (59, 69, 6, 129)
            and abs(sp[1] - 1.2e-32) / 1.2e-32 < 0.05 and abs(gp[1] - 9.5e-70) / 9.5e-70 < 0.05)
    vals = [(int(w.species_artifact), int(w.species)), (int(m.species_artifact), int(m.species))]
    wa, ha_ = ax_mm(ax)
    if wa > 1.5 * ha_:          # horizontal bars (Extended Data absence figure since 2026-12-09: a short strip under the HMM panel)
        for i, (k, n) in enumerate(vals):
            f = k / n; lo, hi = D.wilson(k, n)
            ax.barh(i, f, height=0.62, color=[METRSL["absent"], MV][i], ec=INK2 if i == 0 else "none", lw=0.4, zorder=3)
            ax.errorbar(f, i, xerr=[[f - lo], [hi - f]], color=INK, lw=0.6, capsize=1.5, zorder=4)
            ax.text(hi + 0.03, i, f"{k}/{n}", ha="left", va="center", fontsize=FS_TINY)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["No MetRS-L", "MetRS-L"], fontsize=FS_TINY)
        ax.set_ylim(1.55, -0.55); ax.set_xlim(0, 1.2); ax.set_xticks([0, 0.5, 1.0])
        ax.set_xlabel("Species with a route-bearing conspecific genome", fontsize=FS_SMALL)
        clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
        ax.text(1.0, 1.0 + 0.8 / ha_, f"Fisher {fmt_p(sp[1])}", ha="right", va="bottom", fontsize=FS_TINY, transform=ax.transAxes)
    else:
        for i, (k, n) in enumerate(vals):
            f = k / n; lo, hi = D.wilson(k, n)
            ax.bar(i, f, width=0.62, color=[METRSL["absent"], MV][i], ec=INK2 if i == 0 else "none", lw=0.4, zorder=3)
            ax.errorbar(i, f, yerr=[[f - lo], [hi - f]], color=INK, lw=0.6, capsize=1.5, zorder=4)
            ax.text(i, hi + 0.03, f"{k}/{n}", ha="center", va="bottom", fontsize=FS_TINY)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["No\nMetRS-L", "MetRS-L"], fontsize=FS_TINY)
        ax.set_ylim(0, 1.27); ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylabel("Species with a route-bearing\nconspecific genome", fontsize=FS_SMALL, linespacing=1.05)
        clean_ax(ax, "y")
        ax.text(0.5, 1.27, f"Fisher {fmt_p(sp[1])}", ha="center", va="bottom", fontsize=FS_TINY, transform=ax.transData)
    chk = ce.metrsl_check.value_counts().to_dict()
    none = ce[ce.metrsl_check.str.startswith("no MetRS-L")]
    flagged = list(none[none.isolate.astype(str).str.lower().eq("true")].acc)
    au = D.isolate_audit().set_index("acc")
    if set(flagged) - set(au.index):
        raise ValueError(f"counterexample genomes with the isolate flag missing from the audit: {sorted(set(flagged) - set(au.index))}")
    unc = [a_ for a_ in flagged if not au.loc[a_, "cultured"]]
    cult_ = [a_ for a_ in flagged if au.loc[a_, "cultured"]]
    # glnS status across the species' independent assemblies: the genome-level check (profile/mless; ENA re-deposits collapsed),
    # which supersedes the ce_species conspecific count for this species (that count included re-deposits of the same assemblies)
    MLS = f"{D.P}/mless"
    loc = pd.read_csv(f"{MLS}/escacola_locus.tsv", sep="\t")
    mash = pd.read_csv(f"{MLS}/escacola_mash.tsv", sep="\t", header=None, names=["a", "b", "dist"])
    R.src("e", [D.PATHS["isolate_audit"], D.PATHS["mless_clades"], f"{MLS}/escacola_locus.tsv", f"{MLS}/escacola_mash.tsv"],
          "flagged ('isolate') counterexamples: audit tier, organism, isolation source; glnS +/- per independent assembly of the species "
          "(escacola_locus, sister rows excluded); Mash nearest assembly of each glnS- assembly (escacola_mash)", S + ":panel_e")

    def _assemblies(a_):
        st = loc[loc.glnS != "sister"].groupby("acc").glnS.agg(lambda x: set(x))
        if a_ not in st.index:
            return None
        if any(len(v) != 1 for v in st):
            raise ValueError("escacola_locus.tsv: an assembly has inconsistent glnS calls")
        st = st.map(lambda v: next(iter(v)))
        if set(mash.a) != set(st.index) or set(mash.b) != set(st.index):
            raise ValueError("escacola_mash.tsv does not cover the same assemblies as escacola_locus.tsv")
        mm = mash[mash.a != mash.b]
        nn = mm.loc[mm.groupby("a").dist.idxmin()].set_index("a")
        neg = sorted(st[st == "-"].index)
        return dict(n=int(len(st)), glnS_intact=int((st == "+").sum()), glnS_absent=len(neg), absent=neg,
                    absent_nearest_is_glnS_plus=int(sum(st[nn.loc[x, "b"]] == "+" for x in neg)),
                    nearest={x: [nn.loc[x, "b"], float(nn.loc[x, "dist"])] for x in neg})
    info = {a_: dict(organism=au.loc[a_, "organism"], tier=au.loc[a_, "tier"], isolation_source=str(au.loc[a_, "isolation_source"]),
                     host=str(au.loc[a_, "host"]), assemblies=_assemblies(a_)) for a_ in flagged}
    R.num("e", "counterexample_genomes", dict(total=int(len(ce)), by_check=chk, non_MAG_without_MetRSL=len(flagged),
                                              cultured_without_MetRSL=len(cult_), flagged=info))
    R.check("e", "GCF_002464935.1 (Ca. Enterovibrio escacola) is the only 'isolate'-flagged route-less genome without MetRS-L, and it is uncultured "
            "(isolate audit)", "analysis notes", f"flagged {flagged}; uncultured {unc}",
            flagged == ["GCF_002464935.1"] and unc == flagged)
    u0 = info[unc[0]] if unc else None
    l2 = f"{chk.get('MetRS-L fragment/short gene present', 0)} carry a fragment, {chk.get('weak MetRS-L-like (L>M, 100-300)', 0)} a weak hit, {len(none)} none; "
    if cult_:
        l34 = f"{len(cult_)} cultured isolate(s) among them"
    elif u0 and len(unc) == 1:
        asm = u0["assemblies"]
        l34 = (f"none is a\ncultured isolate (non-MAG {unc[0]} is an\nuncultured symbiont" +
               (f"; glnS intact in {asm['glnS_intact']}/{asm['n']} assemblies)" if asm else ")"))
    else:
        l34 = "none is a\ncultured isolate"
    # the counterexample sentence ('N route-less genomes lack a full-length MetRS-L: ...') is in the legend ; numbers above
    R.num("e", "counterexample_sentence", (f"{len(ce)} route-less high-quality genomes lack a full-length MetRS-L: " + l2 + l34).replace("\n", " "))


# ============================================================================ f. pre-existence in Coriobacteriia
def panel_f(ax, R):
    d = D.metrsl_pg()
    R.src("f", D.PATHS["metrsl_per_genome"], "hq; class; family; final; metrsl (relaxed call)", S + ":panel_f")
    hq = d[d.hq & d.final.isin(["routeless", "bearing", "bearing_rescued"])].copy()
    hq["rl"] = hq.final == "routeless"
    cor = hq[hq["class"] == "c__Coriobacteriia"]
    fams = cor.groupby("family").size().sort_values(ascending=False)
    fams = [f for f in fams.index if fams[f] >= 5]
    rows = []
    for f_ in fams:
        x = cor[cor.family == f_]
        r0, r1 = x[~x.rl], x[x.rl]
        rows.append((f_.replace("f__", ""), int(r0.metrsl.sum()), len(r0), int(r1.metrsl.sum()), len(r1)))
    act = hq[(hq.phylum == "p__Actinomycetota") & (hq["class"] != "c__Coriobacteriia") & ~hq.rl]
    bac = hq[(hq.phylum == "p__Bacillota") & ~hq.rl]
    rows.append(("other Actinomycetota", int(act.metrsl.sum()), len(act), None, None))
    rows.append(("Bacillota (all families)", int(bac.metrsl.sum()), len(bac), None, None))
    R.num("f", "rows", [dict(group=r[0], bearing=[r[1], r[2]], routeless=[r[3], r[4]]) for r in rows])
    atop = [r for r in rows if r[0] == "Atopobiaceae"][0]
    R.check("f", "MetRS-L in ~96-100% of route-bearing Atopobiaceae (draft text 'to verify'; 96% study set, 100% GTDB)", "draft text",
            f"route-bearing HQ Atopobiaceae {atop[1]}/{atop[2]} = {atop[1] / atop[2]:.3f}", atop[1] / atop[2] >= 0.96)
    for i, (lab, k0, n0, k1, n1) in enumerate(rows):
        ax.barh(i, k0 / n0, height=0.6, color=MV, lw=0, zorder=3)
        txt = f"{k0:,}/{n0:,}" + (f";  route-less {k1}/{n1}" if n1 else "")
        ax.text(k0 / n0 + 0.02, i, txt, va="center", fontsize=FS_TINY, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=FS_TINY)
    ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_xlim(0, 2.8); ax.set_xticks([0, 0.5, 1.0])
    ax.axhline(len(fams) - 0.5, color=AXIS, lw=0.4)
    xl_ = ax.set_xlabel("route-bearing HQ species with MetRS-L", fontsize=FS_SMALL)
    wmm = ax.get_position().width * fig_mm(ax)[0]; hmm_ = ax.get_position().height * fig_mm(ax)[1]
    xl_.set_horizontalalignment("left"); ax.xaxis.set_label_coords(-22.0 / wmm, -4.0 / hmm_)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.text(-22.0 / wmm, 1.0 + 1.0 / hmm_, "Coriobacteriia families (≥5 HQ species)", transform=ax.transAxes, fontsize=FS_TITLE, ha="left", va="bottom")


# ============================================================================ e (2026-12-09). MetRS-L on the Coriobacteriia family tree
COR = f"{CACHE}/cor_tree"
COR_COLLAPSE = {"o__Anaerosomatales": "Anaerosomatales", "o__WRKU01": "WRKU01"}    # the two other Coriobacteriia orders: one leaf each
COR_SUPPORT = 95                                                                    # filled node circle: GTDB tree support >= this


def _cor_tree(fam):
    """Family-level cladogram of Coriobacteriia (src/prep_cor_tree.py, GTDB r226 bac120 tree) with the orders other than
    Coriobacteriales collapsed to one leaf each and the outgroup leaf kept. Returns the root as nested dicts
    {name, kind (family | order | outgroup | node), fams, support, children}."""
    import io
    from Bio import Phylo
    t = Phylo.read(io.StringIO(open(f"{COR}/family_tree.nwk").read().strip()), "newick")
    order_of = dict(zip(fam.family, fam.order))

    def build(c):
        tips = [x.name for x in c.get_terminals()]
        ords = {order_of.get(n) for n in tips}
        if len(ords) == 1 and next(iter(ords)) in COR_COLLAPSE:
            o = next(iter(ords))
            return dict(name=COR_COLLAPSE[o], kind="order", order=o, fams=tips, support=None, children=[])
        if c.is_terminal():
            if c.name == "OUTGROUP":
                return dict(name="Other Actinomycetota", kind="outgroup", fams=[], support=None, children=[])
            if c.name not in order_of:
                raise ValueError(f"family leaf {c.name!r} is not in families.tsv")
            return dict(name=c.name, kind="family", fams=[c.name], support=None, children=[])
        return dict(name=None, kind="node", fams=tips, support=c.confidence, children=[build(ch) for ch in c.clades])
    return build(t.root)


def panel_e_tree(ax, R, tw=15.0):
    """family-level cladogram of Coriobacteriia from the GTDB r226 bac120 tree, other
    Actinomycetota as the outgroup, the two other Coriobacteriia orders collapsed. Columns: fraction of route-bearing species with
    MetRS-L (bar, k/n) and the number of route-less species. Counts are recomputed here from the per-genome table (as old 2F) and
    checked against the prep's families.tsv; the tree supplies topology and support only. Bacillota (498/15,423) is in the legend."""
    from matplotlib.patches import Polygon
    R.src("e", D.PATHS["metrsl_per_genome"], "hq; final in routeless/bearing/bearing_rescued; phylum; class; order; family; metrsl (relaxed call)",
          S + ":panel_e_tree")
    for f_ in ("family_tree.nwk", "families.tsv", "summary.json"):
        R.src("e", f"{COR}/{f_}", "derived by src/prep_cor_tree.py (GTDB r226 bac120 tree, census taxonomy; family MRCAs, monophyly, support)",
              S + ":panel_e_tree")
    fam = pd.read_csv(f"{COR}/families.tsv", sep="\t")
    summ = json.load(open(f"{COR}/summary.json"))
    if not (summ["class_monophyletic"] and summ["families_monophyletic"]):
        raise ValueError("Coriobacteriia or one of its families is not monophyletic on the tree; the family cladogram does not apply")
    d = D.metrsl_pg()
    hq = d[d.hq & d.final.isin(["routeless", "bearing", "bearing_rescued"])].copy()
    hq["rl"] = hq.final == "routeless"

    def counts(x):
        b, r = x[~x.rl], x[x.rl]
        return int(b.metrsl.sum()), len(b), int(r.metrsl.sum()), len(r)

    bad = []
    for _, row in fam.iterrows():
        got = counts(hq[hq.family == "f__" + row.family])
        want = tuple(int(v) for v in (row.bearing_metrsl, row.bearing, row.routeless_metrsl, row.routeless))
        if want != got:
            bad.append((row.family, got, want))
    R.check("e", "per-family counts recomputed from the per-genome table equal the prep's families.tsv", "src/prep_cor_tree.py",
            f"{len(fam)} families, mismatches {bad}", not bad)
    root = _cor_tree(fam)
    leaves, nodes = [], []

    def walk(n):
        if n["children"]:
            for ch in n["children"]:
                walk(ch)
            n["height"] = 1 + max(ch["height"] for ch in n["children"])
            nodes.append(n)
        else:
            n["height"] = 0
            n["row"] = len(leaves)
            leaves.append(n)
    walk(root)
    act = hq[(hq.phylum == "p__Actinomycetota") & (hq["class"] != "c__Coriobacteriia")]
    for n in leaves:
        n["c"] = counts(act if n["kind"] == "outgroup" else hq[hq.order == n["order"]] if n["kind"] == "order"
                        else hq[hq.family == "f__" + n["name"]])
    bac = counts(hq[hq.phylum == "p__Bacillota"])
    rows = [dict(group=n["name"], kind=n["kind"], bearing=[n["c"][0], n["c"][1]], routeless=[n["c"][2], n["c"][3]],
                 families=len(n["fams"]) if n["kind"] == "order" else None) for n in leaves]
    rows.append(dict(group="Bacillota (all families)", kind="legend", bearing=[bac[0], bac[1]], routeless=[bac[2], bac[3]], families=None))
    R.num("e", "rows", rows)
    # per-family counts inside the collapsed orders (old 2F drew the families with >=5 HQ species as rows): legend only
    R.num("e", "order_families", {n["name"]: [dict(family=f_, bearing=list(counts(hq[hq.family == "f__" + f_])[:2]),
                                                   routeless=list(counts(hq[hq.family == "f__" + f_])[2:])) for f_ in n["fams"]]
                                  for n in leaves if n["kind"] == "order"})
    cor_o = hq[hq.order == "o__Coriobacteriales"]
    oth_o = hq[(hq["class"] == "c__Coriobacteriia") & (hq.order != "o__Coriobacteriales")]
    pooled = dict(coriobacteriales=counts(cor_o), other_orders=counts(oth_o), other_actinomycetota=counts(act),
                  coriobacteriales_small_families=counts(cor_o[~cor_o.family.isin(["f__" + f for f in summ["metrsl_families"]])]))
    R.num("e", "pooled", {k: dict(bearing=list(v[:2]), routeless=list(v[2:])) for k, v in pooled.items()})
    R.num("e", "clade", dict(metrsl_families=summ["metrsl_families"], mrca=summ["node_names"]["clade_mrca"],
                             mrca_species=summ["metrsl_families_mrca"]["tips"], exclusive=summ["metrsl_families_mrca"]["exclusive"],
                             other_families=summ["metrsl_families_mrca"]["other_families"], support=summ["metrsl_families_mrca"]["support"],
                             outgroup_species=summ["outgroup"]["tips"], outgroup_classes=len(summ["outgroup"]["classes"]),
                             outgroup_support=summ["outgroup"]["support_of_joint_node"], class_species=summ["class_tips"],
                             families=summ["families"]))
    R.check("e", "the MetRS-L families' MRCA is the order Coriobacteriales node (so the five are not one exclusive clade)",
            "prep_cor_tree summary.json", f"MRCA {summ['node_names']['clade_mrca']}, exclusive {summ['metrsl_families_mrca']['exclusive']}",
            summ["node_names"]["clade_mrca"].endswith("o__Coriobacteriales"))
    atop = [r for r in rows if r["group"] == "Atopobiaceae"][0]["bearing"]
    R.check("e", "MetRS-L in ~96-100% of route-bearing Atopobiaceae (draft text 'to verify'; 96% study set, 100% GTDB)", "draft text",
            f"route-bearing HQ Atopobiaceae {atop[0]}/{atop[1]} = {atop[0] / atop[1]:.3f}", atop[0] / atop[1] >= 0.96)

    W, Hh = ax_mm(ax)
    blank_ax(ax); ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
    top = 6.6                                                       # header band (mm)
    rh = (Hh - top) / len(leaves)                                   # row height
    lab_x = tw + 1.2                                                # tw: tree width (mm); tip-label x
    # collapsed orders are tagged "(order)"; their family counts (rows[].families) go to the legend (the counts made the tips 31 mm wide)
    labs = [n["name"] + (" (order)" if n["kind"] == "order" else "") for n in leaves]
    xb0, bw = lab_x + max(text_mm(s, FS_TINY) for s in labs) + 1.5, 12.0    # MetRS-L bar track
    xk = xb0 + bw + 1.0                                             # k/n label
    hd1, hd2 = "Route-bearing species\nwith MetRS-L", "Route-less\nspecies"
    wl = lambda s: max(text_mm(l_, FS_TINY) for l_ in s.split("\n"))
    kn = [f"{n['c'][0]:,}/{n['c'][1]:,}" if n["c"][1] else "–" for n in leaves]
    rl_ = [f"{n['c'][3]:,}" if (n["c"][1] or n["c"][3]) else "–" for n in leaves]
    # route-less count column (right edge xr): clear of the headers and of each row's k/n label (+ the route-less dot when non-zero)
    xr = max([xb0 + wl(hd1) + 1.2 + wl(hd2)] + [xk + text_mm(k_, FS_TINY) + 1.2 + text_mm(r_, FS_TINY) + (1.8 if n["c"][3] else 0.0)
                                               for n, k_, r_ in zip(leaves, kn, rl_)])
    xbr = xr + 2.0                                                  # clade brackets
    if xbr + 3.2 + 3.4 > W:
        raise ValueError(f"Fig 2E tree: columns need {xbr + 6.6:.1f} mm, the panel is {W:.1f} mm wide")
    H0 = root["height"]

    def X(n):
        return tw * (H0 - n["height"]) / H0

    def ypos(n):
        n["y"] = top + rh * (n["row"] + 0.5) if "row" in n else 0.5 * (ypos(n["children"][0]) + ypos(n["children"][-1]))
        return n["y"]
    ypos(root)
    lw = 0.6
    for n in nodes:
        ys = [c["y"] for c in n["children"]]
        ax.plot([X(n), X(n)], [min(ys), max(ys)], color=INK2, lw=lw, solid_capstyle="butt")
        for c in n["children"]:
            ax.plot([X(n), X(c)], [c["y"], c["y"]], color=INK2, lw=lw, solid_capstyle="butt")
        if n is not root and (n["support"] or 0) >= COR_SUPPORT:
            ax.plot(X(n), n["y"], "o", ms=2.4, mfc=INK, mec="none", zorder=4)
    ax.plot([X(root) - 1.0, X(root)], [root["y"]] * 2, color=INK2, lw=lw)
    for n, lab in zip(leaves, labs):
        y = n["y"]
        if n["kind"] in ("order", "outgroup"):                      # collapsed clade: a small wedge at the tip
            ax.add_patch(Polygon([(tw - 1.8, y), (tw, y - rh * 0.34), (tw, y + rh * 0.34)], closed=True, fc=MID2, ec=INK2, lw=0.4))
        ax.text(lab_x, y, lab, ha="left", va="center", fontsize=FS_TINY, color=INK)
        kb, nb, kr, nr = n["c"]
        ax.add_patch(Rectangle((xb0, y - rh * 0.3), bw, rh * 0.6, fc=FAINT, ec="none"))
        if nb:
            ax.add_patch(Rectangle((xb0, y - rh * 0.3), bw * kb / nb, rh * 0.6, fc=MV, ec="none"))
        ax.text(xk, y, kn[n["row"]], ha="left", va="center", fontsize=FS_TINY, color=INK)
        ax.text(xr, y, rl_[n["row"]], ha="right", va="center", fontsize=FS_TINY, color=INK)
        if nr:
            ax.plot(xr - text_mm(rl_[n["row"]], FS_TINY) - 1.3, y, "o", ms=2.4, mfc=RL, mec="none")
    ax.text(xb0, top - 0.9, hd1, ha="left", va="bottom", fontsize=FS_TINY, color=INK, linespacing=1.05)
    ax.text(xr, top - 0.9, hd2, ha="right", va="bottom", fontsize=FS_TINY, color=INK, linespacing=1.05)
    ax.plot(0.8, top - 1.9, "o", ms=2.4, mfc=INK, mec="none")
    ax.text(1.8, top - 1.9, f"Support ≥ {COR_SUPPORT}", ha="left", va="center", fontsize=FS_TINY, color=INK)
    R.num("e", "support_threshold", COR_SUPPORT)                 # read by the legend
    # the title states what the bars show; the interpretation (present before the losses) is in the legend
    panel_title(ax, "MetRS-L is common in route-bearing Coriobacteriales", dy_mm=0.6)
    cor_rows = [n["row"] for n in leaves if n["kind"] == "family"]
    cls_rows = [n["row"] for n in leaves if n["kind"] != "outgroup"]
    for i, (rws, lab) in enumerate([(cor_rows, "Coriobacteriales"), (cls_rows, "Coriobacteriia")]):
        xx = xbr + 3.4 * i
        y0_, y1_ = top + rh * min(rws) + 0.35, top + rh * (max(rws) + 1) - 0.35
        ax.plot([xx - 0.6, xx, xx, xx - 0.6], [y0_, y0_, y1_, y1_], color=INK2, lw=0.5)
        ax.text(xx + 0.5, 0.5 * (y0_ + y1_), lab, rotation=90, ha="left", va="center", fontsize=FS_TINY, color=INK)


# ============================================================================ g. no other candidate (six nulls, each with a control)
def _g1(ax, R):
    sf = D.tsv("strict_fams"); asn = pd.read_csv(f"{D.GTAB}/asn_gln_nitrogen_by_lineage.tsv", sep="\t").set_index("lineage")
    R.src("g", D.PATHS["strict_fams"], "strict Lancefieldella families with 0 strong homologs in route-bearing Atopobiaceae (ATOp_strong 0/n); "
          "strong-homolog fractions per lineage", S + ":_g1")
    R.src("g", f"{D.GTAB}/asn_gln_nitrogen_by_lineage.tsv", "AsnA fraction per lineage (positive control)", S + ":_g1")
    frac = lambda v: (int(v.split("/")[0]) / int(v.split("/")[1])) if isinstance(v, str) and "/" in v else np.nan
    keep = sf[sf.ATOp_strong.map(lambda v: frac(v) == 0)]
    # all 7 route-less Atopobiaceae lineages (MGB has no column in the family table: shown as not assessed) + B. fibrisolvens + Bacteriovoracaceae
    lins = ["LAN", "FAN", "ADE", "OMA", "OLI", "RUG", "MGB", "BUTl", "BACl"]
    cols = {"LAN": "LAN_present_prot", "FAN": "FAN_strong", "ADE": "ADE_strong", "OMA": "OMA_strong", "OLI": "OLI_strong", "RUG": "RUG_strong",
            "BUTl": "BUTl_strong", "BACl": "BACl_strong"}
    M = np.array([[frac(r[cols[l]]) if l in cols else np.nan for l in lins] for _, r in keep.iterrows()]
                 + [[float(asn.loc[l, "AsnA"]) for l in lins]])
    cm_ = LinearSegmentedColormap.from_list("seqblue0", [LIGHT] + SEQ_BLUE)    # 0 = light grey, distinct from the white background
    cm_.set_bad("white")                                                           # not assessed
    im_ = ax.imshow(np.ma.masked_invalid(M), cmap=cm_, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    cax_ = ax.inset_axes([1.05, 0.0, 0.07, 0.4])
    cb_ = ax.figure.colorbar(im_, cax=cax_, ticks=[0, 1])
    cb_.ax.tick_params(labelsize=FS_TINY, length=1, pad=1); cb_.outline.set_visible(False)
    cb_.set_label("Fraction of\ngenomes", fontsize=FS_TINY, labelpad=1, linespacing=1.0)
    xl_ = dict(zip(lins, ["Lancefieldella", "Fannyhessea", "A. deltae", "O. massiliensis", "Olsenella_I", "RUG721", "MGBC105563",
                          "B. fibrisolvens", "Bacteriovoracaceae"]))
    ax.set_xticks(range(len(lins))); ax.set_xticklabels([italic_taxa(xl_[l]) for l in lins], rotation=90, fontsize=FS_TINY)
    R.num("g", "g1_columns", dict(lineages=lins, not_in_family_table=[xl_[l] for l in lins if l not in cols]))
    ax.set_yticks([len(keep) / 2 - 0.5, len(keep)]); ax.set_yticklabels([italic_taxa(f"{len(keep)} Lancefieldella-\nonly families"), "AsnA (control)"],
                                                                         fontsize=FS_TINY)
    ax.axhline(len(keep) - 0.5, color="white", lw=1.0)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    other = M[:len(keep), 1:]
    rl7 = ["LAN", "FAN", "ADE", "OMA", "OLI", "RUG", "MGB"]
    miss_ = [l for l in rl7 if l not in asn.index]
    if miss_:
        raise ValueError(f"route-less Atopobiaceae lineages missing from asn_gln_nitrogen_by_lineage.tsv: {miss_}")
    asn_gain = int(sum(float(asn.loc[l, "AsnA"]) >= 0.9 for l in rl7))
    R.num("g", "g1", dict(strict_families=int(len(keep)), max_strong_fraction_other_routeless=float(np.nanmax(other)),
                          AsnA_gain_lineages=f"{asn_gain}/{len(rl7)}", AsnA_routebearing_Atopobiaceae=float(asn.loc["ATOp", "AsnA"])))
    R.check("g", "AsnA gain recovered in 5/7 Atopobiaceae losses; 8 Lancefieldella-only families (draft text)", "draft text",
            f"AsnA >=0.9 in {asn_gain}/7; {len(keep)} families; max strong fraction elsewhere {np.nanmax(other):.2f}",
            asn_gain == 5 and len(keep) == 8)
    panel_title(ax, "Clade-specific gains", dx_mm=26.0)


def _g2(ax, R):
    eg = D.tsv("enabler"); ex = D.tsv("enabler_cross")
    R.src("g", [D.PATHS["enabler"], D.PATHS["enabler_cross"]], "families >=95% in a loss-prone clade and <=10% of its sister; cross-clade homologs",
          S + ":_g2")
    c = eg.groupby("lineage").size()
    labs = {"ATOall": "Atopo-\nbiaceae", "BACall": "Bacterio-\nvoracaceae", "BUTall": "$\\mathit{Butyri}$-\n$\\mathit{vibrio}$"}
    ks = ["ATOall", "BACall", "BUTall"]
    ax.bar(range(3), [c.get(k, 0) for k in ks], width=0.6, color=INK2, lw=0, zorder=3)
    for i, k in enumerate(ks):
        ax.text(i, c.get(k, 0) + 3, str(int(c.get(k, 0))), ha="center", fontsize=FS_TINY)
    ax.set_xticks(range(3)); ax.set_xticklabels([labs[k] for k in ks], fontsize=FS_TINY)
    ax.set_ylabel("Enabler families", fontsize=FS_SMALL); clean_ax(ax, "y")
    grp = ex.groups.map(lambda s: {k.split("-")[0] for k in eval(s).keys()} if isinstance(s, str) else set())
    span = grp.map(lambda st: len(st & {"ATO", "BAC", "BUT"}))
    R.num("g", "g2", dict(per_clade={k: int(c.get(k, 0)) for k in ks}, cross_clade_families=int(len(ex)),
                          cross_annot=list(ex.pfam.fillna("unannotated"))))
    short = {"Fe_dep_repress": "DtxR", "HTH_DeoR": "DeoR", "Peptidase_M23": "M23", "SH3_3": "SH3"}
    names = []
    for pf in ex.pfam:
        if not isinstance(pf, str):
            continue
        doms = pf.split("+")
        nm = next((short[d_] for d_ in doms if d_ in short), doms[0])
        names.append(nm)
    cnt = collections.Counter(names); n_un = int(ex.pfam.isna().sum())
    lab_ = ", ".join(f"{k} ×{v}" if v > 1 else k for k, v in cnt.items()) + (f", {n_un} unannotated" if n_un else "")
    route_like = ex.pfam.fillna("").str.contains(r"tRNA-synt|GATase|Amidase|GatB|GAD|Glu-tRNAGln|Asparaginase", regex=True)
    R.num("g", "g2_cross_route_like_pfam", int(route_like.sum())); R.num("g", "g2_cross_label", lab_)
    # the cross-clade homolog sentence is in the legend (g2, g2_cross_label, g2_cross_route_like_pfam)
    ax.set_ylim(0, max(c.values) * 1.25); ax.set_yticks([0, 50, 100])
    panel_title(ax, "Enablers (loss-prone clades)", dx_mm=10.0)


def _g3(ax, R):
    rer = D.tsv("core_rer"); cs = D.tsv("core_convsub")
    R.src("g", [D.PATHS["core_rer"], D.PATHS["core_convsub"]], "fraction of route-less stems with positive RER residual; p_emp of convergent "
          "substitutions", S + ":_g3")
    rer["f"] = rer.stems_with_positive_residual / rer.n_stems
    cnt_, _, _ = ax.hist(rer.f.dropna(), bins=np.linspace(0, 1, 11), color=MID2, ec="white", lw=0.6, zorder=3)
    ax.set_ylim(0, cnt_.max() * 1.3)
    allpos = int(((rer.stems_with_positive_residual == rer.n_stems) & (rer.n_stems >= 5)).sum())
    nconv = int((cs.p_emp < 0.05).sum())
    ax.axvline(1.0, color=RL, lw=0.6)
    ax.set_xlabel("Fraction of loss stems faster", fontsize=FS_SMALL); ax.set_ylabel("Core genes", fontsize=FS_SMALL)
    ax.set_xticks([0, 0.5, 1.0])
    clean_ax(ax, "y")
    # the convergent-substitution count goes to the legend (g3.convergent_p05); only the every-stem count labels the line
    ax.text(0.97, cnt_.max() * 1.27, f"Every stem:\n{allpos}/{len(rer)}", ha="right", va="top", fontsize=FS_TINY, color=INK, linespacing=1.05)
    R.num("g", "g3", dict(n_genes=int(len(rer)), all_stems_faster=allpos, convergent_p05=nconv, median_frac=float(rer.f.median())))
    R.check("g", "core convergent scan: 0/363 faster on every stem; 0 with excess convergent substitutions (draft text)", "draft text",
            f"{allpos}/{len(rer)}; {nconv}/{len(cs)}", allpos == 0 and nconv == 0 and len(rer) == 363)
    panel_title(ax, "Core convergent evolution", dx_mm=9.0)


def _g4(ax, R):
    mo = D.tsv("moon")
    R.src("g", D.PATHS["moon"], "stems_positive/n_stems per amidation-family gene; p_emp convergent substitutions", S + ":_g4")
    mo = mo.sort_values("gene")
    f = mo.stems_positive / mo.n_stems
    y = np.arange(len(mo))
    ax.scatter(f, y, s=6, c=INK2, lw=0, zorder=3)
    ax.axvline(1.0, color=RL, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([g.replace("GATase_3_GatDlike", "GATase_3") for g in mo.gene], fontsize=FS_TINY)
    ax.set_ylim(len(mo) - 0.5, -0.5); ax.set_xlim(-0.02, 1.05)
    ax.set_xlabel("Fraction of loss stems faster", fontsize=FS_SMALL)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    R.num("g", "g4", dict(n_genes=int(len(mo)), max_frac=float(f.max()), min_p_emp=float(mo.p_emp.min())))
    # the minimum convergent-substitution p (g4.min_p_emp) is in the legend
    panel_title(ax, "Amidation-enzyme moonlighting", dx_mm=18.0)


ORF_GATGLN = {"TIGR00440.1", "NF011291.0", "TIGR00132.1", "TIGR00133.1", "TIGR00135.1", "TIGR00134.1", "TIGR02153.1",
              "tRNA-synt_1c_C", "Amidase", "GatB_N", "GatB_Yqey", "YqeY", "GatC"}


def _g5(ax, R):
    """Supplementary no-candidate figure E (2026-12-21, replaces the per-Mb unannotated coding DNA): six-frame ORFs of the 47 route-less
    and 15 sister panel genomes outside annotated CDSs and RNA genes, searched with the route HMMs (E <= 10). Rows: discovery ORFs with a
    Gat/GlnRS-specific model hit (route-less, sister) and the positive controls recovered by their own family model (>= 25 bits): the
    hidden GatA/GatB/GatC/GlnRS genes, the hidden GluRS genes and the in-frame lesion fragments (premature stop or 1-nt deletion)."""
    sm = json.load(open(D.PATHS["orf_summary"])); ct = pd.read_csv(D.PATHS["orf_controls"], sep="\t").set_index("set")
    co = pd.read_csv(os.path.join(os.path.dirname(D.PATHS["orf_controls"]), "s3e_controls_orfs.tsv"), sep="\t")
    orfs = pd.read_csv(os.path.join(os.path.dirname(D.PATHS["orf_hmm"]), "orfs.tsv"), sep="\t", usecols=["role", "set", "seq_md5"])
    hm = pd.read_csv(D.PATHS["orf_hmm"], sep="\t")
    for f_, w_ in ((D.PATHS["orf_summary"], "n_orfs_discovery, n_routeless, n_sister, gatgln_ge20 (cross-check)"),
                   (D.PATHS["orf_controls"], "hidden-gene controls: n, recovered (own-family model >= 25 bits)"),
                   (os.path.join(os.path.dirname(D.PATHS["orf_controls"]), "s3e_controls_orfs.tsv"), "lesion fragments: in_frame, recovered"),
                   (os.path.join(os.path.dirname(D.PATHS["orf_hmm"]), "orfs.tsv"), "discovery ORFs (set D_*) by role, seq_md5"),
                   (D.PATHS["orf_hmm"], "route-model hits (E <= 10) per unique ORF protein (target = seq_md5); Gat/GlnRS-specific = mkey in ORF_GATGLN")):
        R.src("g", f_, w_, S + ":_g5")
    disc = orfs[orfs.set.str.startswith("D")]
    gg = set(hm[hm.mkey.isin(ORF_GATGLN)].target)
    by = {r_: [int((disc[disc.role == r_].seq_md5.isin(gg)).sum()), int((disc.role == r_).sum())] for r_ in ("routeless", "sister")}
    if [by["routeless"][1], by["sister"][1]] != [sm["n_routeless"], sm["n_sister"]] or sum(v[1] for v in by.values()) != sm["n_orfs_discovery"]:
        raise ValueError(f"S3E: discovery ORF counts {by} disagree with s3e_summary.json")
    if sum(v[0] for v in by.values()) != 0 or sm["gatgln_ge20"] != 0:
        raise ValueError(f"S3E: discovery ORFs with a Gat/GlnRS model hit {by}; the panel and legend state none")
    hid = [int(ct.loc[f"H_{g_}", "recovered"]) for g_ in ("GatA", "GatB", "GatC", "GlnRS")], [int(ct.loc[f"H_{g_}", "n"]) for g_ in ("GatA", "GatB", "GatC", "GlnRS")]
    les = co[co.set.str.startswith("L_")]
    inf = les[les.in_frame == 1]; outf = les[les.in_frame != 1]
    rows = [("Unannotated ORFs, route-less genomes", *by["routeless"], RL), ("Unannotated ORFs, sister genomes", *by["sister"], BEARING),
            ("Hidden GatA, GatB, GatC, GlnRS", sum(hid[0]), sum(hid[1]), DARK),
            ("Hidden GluRS", int(ct.loc["H_GluRS", "recovered"]), int(ct.loc["H_GluRS", "n"]), DARK),
            ("Lesion fragments, in frame", int(inf.recovered.astype(str).eq("True").sum()), int(len(inf)), DARK)]
    for yy, (lab, k, n, col) in enumerate(rows):
        lo, hi = D.wilson(k, n)
        ax.plot([lo, hi], [yy, yy], color=INK2, lw=0.6, zorder=2)
        ax.scatter([k / n], [yy], s=9, c=col, lw=0, zorder=3)
        ax.text(1.04, yy, f"{k:,}/{n:,}", transform=ax.get_yaxis_transform(), va="center", fontsize=FS_TINY, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=FS_TINY)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Route-gene HMM hit", fontsize=FS_SMALL)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    R.num("g", "g5", dict(discovery_with_gatgln_hit=by, n_discovery=int(len(disc)), n_unique_proteins=int(sm["n_unique_sequences_all"]),
                          hidden_route=[sum(hid[0]), sum(hid[1])], hidden_GluRS=[int(ct.loc["H_GluRS", "recovered"]), int(ct.loc["H_GluRS", "n"])],
                          hidden_min_own_bits={g_: float(ct.loc[f"H_{g_}", "min_own_bits"]) for g_ in ("GatA", "GatB", "GatC", "GlnRS", "GluRS")},
                          lesion_in_frame=[int(inf.recovered.astype(str).eq("True").sum()), int(len(inf))],
                          lesion_in_frame_min_own_bits=float(inf.own_family_best.min()),
                          lesion_out_of_frame=[int(outf.recovered.astype(str).eq("True").sum()), int(len(outf))],
                          orfs_per_Mb_median=dict(routeless=float(sm["D_per_Mb_median_routeless"]), sister=float(sm["D_per_Mb_median_sister"]),
                                                  mannwhitney_p=float(sm["mannwhitney_p"]))))
    panel_title(ax, "Unannotated ORFs, HMM screen", dx_mm=max(text_mm(r_[0], FS_TINY) for r_ in rows) + 2.0)     # over the label column


def _g6(ax, R):
    """Unannotated ORFs vs route-gene positives on a per-member scale: best Gat/GlnRS/YqeY fold score divided by the decoy maximum of
    the same fold-library member (figure audit M5). ORFs with no Gat/GlnRS/YqeY hit sit in the 'no hit' column."""
    fp = D.PATHS["orf_foldlib"]
    fb = pd.read_csv(fp, sep="\t")
    R.src("g", fp, "folded ORFs: gatgln_member, gatgln_bits, gatgln_decoy_max (decoy maximum of that member: best score of any ESMFold2 model "
          "of the RefSeq L. parvula proteome), gatgln_prob, gatgln_above_decoy_max, afdb_swissprot_best_theader; discovery sets D_* vs hidden "
          "route genes (H_*) and lesion fragments (L_*)", S + ":_g6")
    fn_ = json.load(open(D.PATHS["orf_fold_numbers"]))
    R.src("g", D.PATHS["orf_fold_numbers"], "cross-check: discovery maximum ratio, ORFs above the decoy maximum, positives without a fold hit", S + ":_g6")
    fb = fb[fb.folded.astype(str) == "True"].copy()
    for k in ("gatgln_bits", "gatgln_decoy_max", "gatgln_prob"):
        fb[k] = pd.to_numeric(fb[k], errors="coerce")
    fb["ratio"] = fb.gatgln_bits / fb.gatgln_decoy_max
    disc = fb[fb.set.str.startswith("D_")]; pos_all = fb[fb.set.str.match(r"^(H|L)_(Gat|GlnRS)")]
    if pos_all[pos_all.set.str.startswith("H_")].ratio.isna().any():
        raise ValueError("a hidden route gene has no Gat/GlnRS fold hit or no member decoy maximum")
    pos = pos_all[pos_all.ratio.notna()]; pos_nohit = int(pos_all.ratio.isna().sum())     # lesion fragments without a fold hit: counted
    if pos_nohit != fn_["positive_no_gatgln_hit"] or len(pos_all) != fn_["n_positive"]:
        raise ValueError(f"S3F: positives {len(pos_all)} ({pos_nohit} without a fold hit) disagree with s3f_numbers.json")
    nohit = disc[disc.ratio.isna()]; hit = disc[disc.ratio.notna()]
    ab = hit[hit.gatgln_above_decoy_max.astype(str) == "True"]
    if not ((ab.ratio > 1).all() and int((hit.ratio > 1).sum()) == len(ab)):
        raise ValueError("gatgln_above_decoy_max disagrees with bits > member decoy maximum")
    x0 = np.log10(0.01)                                       # 'no hit' column
    lx = lambda r: np.log10(r.clip(lower=0.02))
    rng = np.random.default_rng(2)
    ax.scatter(np.full(len(nohit), x0) + rng.uniform(-0.12, 0.12, len(nohit)), rng.uniform(-0.3, 0.3, len(nohit)), s=1.2, c=MID2, lw=0,
               rasterized=True)
    ax.scatter(lx(hit.ratio), rng.uniform(-0.3, 0.3, len(hit)), s=1.2, c=MID, lw=0, rasterized=True)
    ax.scatter(lx(ab.ratio), np.zeros(len(ab)) + rng.uniform(-0.3, 0.3, len(ab)), s=4, facecolors="none", edgecolors=RL, lw=0.5, zorder=4)
    ax.scatter(lx(pos.ratio), 1 + rng.uniform(-0.3, 0.3, len(pos)), s=1.2, c=DARK, lw=0, rasterized=True)
    ax.axvline(0, color=INK2, lw=0.5, ls=(0, (2, 1.5)), zorder=0)
    ticks = [0.1, 1, 10]
    ax.set_xticks([x0] + list(np.log10(ticks))); ax.set_xticklabels(["No\nhit"] + [str(t) for t in ticks])
    ax.set_xlim(x0 - 0.25, np.log10(max(12, float(pos.ratio.max()) * 1.2)))
    top = hit.sort_values("gatgln_bits", ascending=False).head(2)
    par = []
    # the two best raw hits (2026-12-21: no longer labelled in the panel; neither is a route gene or a route paralog; legend only)
    for r in top.itertuples():
        nm = str(r.afdb_swissprot_best_theader).split(" ", 1)[1] if isinstance(r.afdb_swissprot_best_theader, str) else "no Swiss-Prot match"
        par.append(dict(seg_id=r.seg_id, set=r.set.replace("D_", ""), member=r.gatgln_member, bits=float(r.gatgln_bits),
                        decoy_max=float(r.gatgln_decoy_max), ratio=round(float(r.ratio), 3), best_swissprot=nm))
    ax.set_yticks([0, 1]); ax.set_yticklabels([f"Unannotated ORFs\n(n = {len(disc):,})", f"Hidden route genes and\nlesion fragments (n = {len(pos_all)})"],
                                              fontsize=FS_TINY)
    xl_ = ax.set_xlabel("Best Gat/GlnRS/YqeY fold score /\ndecoy maximum of the same member", fontsize=FS_SMALL, linespacing=1.05)
    ax.set_ylim(-0.6, 1.5); clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    mx = float(disc.gatgln_bits.max()); mn = float(pos.gatgln_bits.min())
    hpos = pos[pos.set.str.startswith("H_")]; lpos = pos_all[pos_all.set.str.startswith("L_")]
    if round(float(hit.ratio.max()), 3) != fn_["discovery_max_ratio"] or int(len(ab)) != fn_["discovery_above_decoy_max"]:
        raise ValueError("S3F: discovery maximum ratio or the count above the decoy maximum disagrees with s3f_numbers.json")
    R.num("g", "g6", dict(n_discovery=int(len(disc)), n_discovery_by_set={k.replace("D_", "").replace("routeless", "route-less"): int(v) for k, v in disc.set.value_counts().items()},
                          n_discovery_not_folded=int(fn_["n_discovery_not_folded_ambiguous"]),
                          n_no_hit=int(len(nohit)), n_positive=int(len(pos_all)), positive_no_gatgln_hit=pos_nohit,
                          hidden=dict(n=int(len(hpos)), min_ratio=round(float(hpos.ratio.min()), 3), min_bits=float(hpos.gatgln_bits.min())),
                          lesion=dict(n=int(len(lpos)), above_decoy_max=int((lpos.ratio > 1).sum()),
                                      min_ratio_above=round(float(lpos[lpos.ratio > 1].ratio.min()), 3),
                                      min_bits_above=float(lpos[lpos.ratio > 1].gatgln_bits.min())),
                          discovery_max_bits=mx, positive_min_bits=mn,
                          discovery_max_ratio=round(float(hit.ratio.max()), 3), positive_min_ratio=round(float(pos.ratio.min()), 3),
                          discovery_above_decoy_max=int(len(ab)), discovery_equal_decoy_max=int((hit.ratio == 1).sum()),
                          above_decoy=dict(bits=[float(ab.gatgln_bits.min()), float(ab.gatgln_bits.max())], prob_max=float(ab.gatgln_prob.max()),
                                           members={k: int(v) for k, v in ab.gatgln_member.value_counts().items()},
                                           sets={k.replace("D_", "").replace("routeless", "route-less"): int(v) for k, v in ab.set.value_counts().items()}),
                          top_raw_hits=par))
    panel_title(ax, "Unannotated ORFs, fold screen", dx_mm=25.0)


def panel_g(axes, R):
    for f, ax in zip((_g1, _g2, _g3, _g4, _g5, _g6), axes):
        f(ax, R)


# ============================================================================ h. interaction screen
def panel_h(ax, R):
    files = sorted(glob.glob(f"{D.PATHS['complexes_dir']}/*.json"))
    R.src("h", D.PATHS["complexes_dir"], "ESMFold2 multi-chain + ipSAE (interaction sets A-C); id prefix -> category", S + ":panel_h")
    rows = [json.load(open(f)) for f in files]
    df = pd.DataFrame([dict(id=r["id"], ipsae=r["ipsae"]) for r in rows])

    def cat(i):
        if i.startswith("B_pos_"):
            return "Gat subunit pairs\n(positive)"
        if i.startswith("A_") and "+tRNAGln" in i:
            return "GluRS × tRNA-Gln\n(positive)"
        if i.startswith("B_cand_"):
            return "strict candidates × " + ("GluRS" if i.endswith("GluRS") else "tRNA-Gln")
        if i.startswith("C_moon_"):
            return "amidation enzymes × " + ("GluRS" if i.endswith("GluRS") else "tRNA-Gln")
        if i.startswith("B_decoy_"):
            return "decoys × " + ("GluRS" if i.endswith("GluRS") else "tRNA-Gln")
        return None
    df["cat"] = df.id.map(cat)
    df = df[df.cat.notna()]
    order = ["Gat subunit pairs\n(positive)", "GluRS × tRNA-Gln\n(positive)", "strict candidates × GluRS", "strict candidates × tRNA-Gln",
             "amidation enzymes × GluRS", "amidation enzymes × tRNA-Gln", "decoys × GluRS", "decoys × tRNA-Gln"]
    rng = np.random.default_rng(4)
    npos = sum("positive" in o_ for o_ in order)
    if any("positive" in o_ for o_ in order[npos:]):
        raise ValueError("ED4G: the positive controls must be the first rows (the gap follows them)")
    ys = [i + (0.5 if i >= npos else 0.0) for i in range(len(order))]    # no separator rule: half a row of space
    out = {}
    for i, c in enumerate(order):
        v = df[df.cat == c].ipsae.astype(float).values
        col = DARK if "positive" in c else (RL if ("candidates" in c or "amidation" in c) else MID)
        ax.scatter(v, ys[i] + rng.uniform(-0.18, 0.18, len(v)), s=4, c=col, lw=0, zorder=3)
        out[c.replace("\n", " ")] = dict(n=int(len(v)), max=float(v.max()), median=float(np.median(v)))
    R.num("h", "ipsae", out)
    pos = df[df.cat.str.contains("Gat subunit")].ipsae.max()
    R.check("h", "positive control GatA×GatB ipSAE 0.91; strict candidates <= 0.013; moonlighting <= 0.05 (analysis notes)", "analysis notes",
            {k: v["max"] for k, v in out.items()}, abs(pos - 0.91) < 0.01 and out["strict candidates × GluRS"]["max"] <= 0.013
            and out["strict candidates × tRNA-Gln"]["max"] <= 0.013)
    ax.set_yticks(ys); ax.set_yticklabels([cap1(o_.replace("\n", " ")) for o_ in order], fontsize=FS_TINY)
    ax.set_ylim(ys[-1] + 0.5, -0.5); ax.set_xlim(-0.03, 1.0)
    ax.set_xlabel("Interface score (ipSAE, ESMFold2)", fontsize=FS_SMALL)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)


# ============================================================================ f. convergence (after the Coriobacteriia panel, before the genomic context)
CONV_FAMILY = "f__UBA1242"
CONV_GENERA = ("g__Caccovivens", "g__Onthoplasma")          # genera bracketed under the tree (losses from both routes inside each)
CONV_TRACK = {"GatCAB": ROUTE["GatCAB"], "GlnRS": ROUTE["GlnRS"], "both": ROUTE["both"], "route-less": RL, "other": LIGHT}
CONV_PATTERN = [("clade+/sister+", METRSL_LIGHT, "MetRS-L in sister"), ("clade+/sister-", METRSL_CELL, "Gained with the loss"),
                ("clade-/sister-", FAINT, "In neither")]


def _reliable_clades():
    """The 59 reliable loss clades of Fig 2C (scan clades, audited tiers) with the sister's route and the MetRS-L pattern."""
    import json
    cp = pd.read_csv(D.PATHS["conv_clades"], sep="\t")
    rel = cp[cp.tier.isin(["isolate", "multi"]) & (cp.clade_id != "C001")].copy()   # C001: raw isolate flag, uncultured (audit)
    summ = json.load(open(D.PATHS["conv_summary"]))["reliable"]
    if len(rel) != summ["n"]:
        raise ValueError(f"reliable clades: {len(rel)} rows vs {summ['n']} in the convergence summary")
    return rel, summ


def panel_conv(axes, R, lab_mm=17.0, key_dx_mm=0.0):
    """Fig 2F (2026-12-18): the route is plastic and its loss convergent. Left: the UBA1242 species tree (GTDB r226 bac120, pruned to
    the family's HQ species representatives, ladderized, tips along x) with the route of each species, MetRS-L presence, the reliable
    loss clades (triangles coloured by the route of their nearest route-bearing sister, i.e. the route that was lost) and two genera in
    which losses started from both routes. Right: all reliable loss clades by the sister's route, split by where MetRS-L is."""
    import json
    from Bio import Phylo
    axt, axs = axes
    fam = CONV_FAMILY
    nwk, tipf = f"{D.PATHS['family_trees']}/{fam}.nwk", f"{D.PATHS['family_trees']}/{fam}_tips.tsv"
    tree = Phylo.read(nwk, "newick"); tree.ladderize(reverse=True)
    tips = pd.read_csv(tipf, sep="\t").set_index("acc")
    R.src("f", nwk, f"{fam} species tree: GTDB r226 bac120 subtree at the family's node, pruned to HQ species representatives "
          "(prep_family_tree.py)", S + ":panel_conv")
    R.src("f", tipf, "acc, genus, route (GatCAB / GlnRS / both / route-less / other), metrsl (per-genome call of Fig 2D)", S + ":panel_conv")
    lay = TP.layout(tree)
    names = [n.name for n in lay["tips"]]
    if set(names) != set(tips.index):
        raise ValueError(f"{fam}: tree tips and tip table differ")
    N = len(names)
    tt = tips.loc[names]
    # census cross-check: the tip table's route classes and MetRS-L calls equal the census / per-genome table for this family
    c = D.census(); hqf = c[c.hq & (c.family == fam)]
    m = D.metrsl_pg().set_index("acc")
    R.check("f", f"{fam}: tree tips = the family's HQ species representatives in the census", "census", [N, len(hqf)],
            set(names) == set(hqf.acc))
    ml_ok = bool((tt.metrsl.astype(bool) == m.loc[names, "metrsl"].astype(bool).values).all())
    R.check("f", f"{fam}: MetRS-L track = per-genome MetRS-L calls (Fig 2D table)", "metrsl_per_genome", int(tt.metrsl.sum()), ml_ok)
    rt = {k: [int((tt.route == k).sum()), int(((tt.route == k) & tt.metrsl.astype(bool)).sum())]
          for k in ("GlnRS", "GatCAB", "both", "route-less", "other")}
    if sum(v[0] for v in rt.values()) != N:
        raise ValueError(f"{fam}: unknown route class in {tipf}")
    R.num("f", "family", dict(name=fam.replace("f__", ""), n_species=N, route_metrsl=rt,
                              n_loss_clades=int(tt.loss_clade.dropna().nunique())))
    # reliable loss clades (all families) and those in this family, placed by their route-less members
    rel, summ = _reliable_clades()
    R.src("f", D.PATHS["conv_clades"], "reliable loss clades (tier isolate/multi minus C001): sister_route, metrsl_pattern, family, genera",
          S + ":panel_conv")
    mem = pd.read_csv(D.PATHS["clade_members"], sep="\t")
    R.src("f", D.PATHS["clade_members"], "clade_id, acc, side (clade): the route-less members placed on the tree", S + ":panel_conv")
    pos = {a: k for k, a in enumerate(names)}
    here = []
    for _, r_ in rel[rel.family == fam.replace("f__", "")].iterrows():
        ks = [pos[a] for a in mem[(mem.clade_id == r_.clade_id) & (mem.side == "clade")].acc]
        if not ks or any(a not in pos for a in mem[(mem.clade_id == r_.clade_id) & (mem.side == "clade")].acc):
            raise ValueError(f"{r_.clade_id}: route-less members missing from the {fam} tree")
        if max(ks) - min(ks) + 1 != len(ks) or not (tt.iloc[min(ks):max(ks) + 1].route == "route-less").all():
            raise ValueError(f"{r_.clade_id}: members are not one contiguous route-less run on the ladderized tree")
        here.append(dict(clade=r_.clade_id, genus=r_.genera, sister_route=r_.sister_route, pattern=r_.metrsl_pattern,
                         first=min(ks), last=max(ks)))
    R.num("f", "reliable_in_family", here)
    # --- tree (x = tip index, y = mm from the top of the axes)
    tw, th = ax_mm(axt)
    xs = tw / N                                         # mm per tip
    y_tip, tr_h, gap = 12.0, 1.7, 0.45
    y_r0 = y_tip + 0.5; y_m0 = y_r0 + tr_h + gap; y_t0 = y_m0 + tr_h + 0.7
    d = lay["depth"]; ys = y_tip / d.max()
    segs = []
    for j in range(len(lay["nodes"])):
        i = lay["par"][j]
        if i >= 0:
            segs.append([(lay["tpos"][j], d[i] * ys), (lay["tpos"][j], d[j] * ys)])
    for n in lay["nodes"]:
        if not n.is_terminal():
            i = lay["idx"][id(n)]
            segs.append([(lay["tmin"][i], d[i] * ys), (lay["tmax"][i], d[i] * ys)])
    axt.add_collection(LineCollection(segs, colors=DARK, linewidths=0.25, capstyle="butt", zorder=2))

    def runs(vals):
        out, s = [], 0
        for k in range(1, len(vals) + 1):
            if k == len(vals) or vals[k] != vals[s]:
                out.append((vals[s], s, k - 1)); s = k
        return out
    for v, a, b in runs(list(tt.route)):
        axt.add_patch(Rectangle((a - 0.5, y_r0), b - a + 1, tr_h, fc=CONV_TRACK[v], ec="none", zorder=2))
    for v, a, b in runs(list(tt.metrsl.astype(bool))):
        axt.add_patch(Rectangle((a - 0.5, y_m0), b - a + 1, tr_h, fc=PAL["metrsl"] if v else FAINT, ec="none", zorder=2))
    tri_h, tri_w = 1.5, 1.7 / xs
    for h in here:
        xc = 0.5 * (h["first"] + h["last"])
        axt.add_patch(Polygon([(xc, y_t0), (xc - tri_w / 2, y_t0 + tri_h), (xc + tri_w / 2, y_t0 + tri_h)], closed=True,
                              fc=ROUTE[h["sister_route"]], ec=INK2, lw=0.3, zorder=3))
    # genus brackets
    y_g = y_t0 + tri_h + 0.9
    gb = {}
    for g in CONV_GENERA:
        ks = [k for k, x in enumerate(tt.genus) if x == g]
        if not ks or max(ks) - min(ks) + 1 != len(ks):
            raise ValueError(f"{g}: not one contiguous run of tips on the ladderized {fam} tree")
        a, b = min(ks), max(ks)
        axt.plot([a - 0.4, a - 0.4, b + 0.4, b + 0.4], [y_g - 0.5, y_g, y_g, y_g - 0.5], color=INK2, lw=0.4, zorder=2,
                 solid_capstyle="butt")
        axt.text(0.5 * (a + b), y_g + 0.5, g.replace("g__", ""), style="italic", ha="center", va="top", fontsize=FS_TINY, color=INK)
        hg = [h for h in here if h["first"] >= a and h["last"] <= b]
        gb[g.replace("g__", "")] = dict(n_species=len(ks), reliable_by_sister_route=dict(collections.Counter(h["sister_route"] for h in hg)))
    R.num("f", "genera_bracketed", gb)
    if not all(len(v["reliable_by_sister_route"]) >= 2 for v in gb.values()):
        raise ValueError("a bracketed genus does not hold reliable losses from two routes")
    # track labels, left of the tips
    xl = -0.5 - 1.2 / xs
    for y, s in ((y_r0 + tr_h / 2, "Route"), (y_m0 + tr_h / 2, "MetRS-L"), (y_t0 + tri_h / 2, "Loss clades")):
        axt.text(xl, y, s, ha="right", va="center", fontsize=FS_TINY, color=INK)
    axt.text(xl, y_tip * 0.35, f"{fam.replace('f__', '')}\n{N} species", ha="right", va="center", fontsize=FS_TINY, color=INK)
    axt.set_xlim(-0.5, N - 0.5); axt.set_ylim(th, 0); axt.axis("off")
    # key in the empty space over the left of the tree (route colours as in b): two rows, checked against every tree segment
    kx, ky, ks_, kr = 0.4, 0.2, 1.5, 2.1                # mm: left offset, top of row 1, swatch size, row pitch
    rows_ = [[("GatCAB", ROUTE["GatCAB"]), ("GlnRS", ROUTE["GlnRS"]), ("GlnRS + GatCAB", ROUTE["both"])],
             [("Route-less", RL), ("MetRS-L", PAL["metrsl"])]]
    for ri, items in enumerate(rows_):
        x_, y_ = kx, ky + ri * kr
        for s_, col in items:
            axt.add_patch(Rectangle((x_ / xs - 0.5, y_), ks_ / xs, ks_, fc=col, ec="none", zorder=3))
            axt.text((x_ + ks_ + 0.6) / xs - 0.5, y_ + ks_ / 2, s_, ha="left", va="center", fontsize=FS_TINY, color=INK)
            x_ += ks_ + 0.6 + text_mm(s_, FS_TINY) + 2.2
        x1 = (x_ - 2.2) / xs - 0.5
        for (xa, ya), (xb, yb) in segs:                 # a segment inside the row's box would collide with the key
            if min(xa, xb) <= x1 and max(xa, xb) >= kx / xs - 0.5 and min(ya, yb) <= y_ + ks_ + 0.15 and max(ya, yb) >= y_ - 0.15:
                raise ValueError(f"Fig 2F key row {ri + 1} overlaps the tree (segment at x {xa:.0f}-{xb:.0f}, y {ya:.1f}-{yb:.1f} mm)")
    # --- right: the reliable loss clades by the sister's route, split by the MetRS-L pattern
    cnt = rel.groupby(["sister_route", "metrsl_pattern"]).size()
    routes = ["GatCAB", "GlnRS", "both"]
    tab = {r_: {p: int(cnt.get((r_, p), 0)) for p, _, _ in CONV_PATTERN} for r_ in routes}
    if sum(sum(v.values()) for v in tab.values()) != len(rel) or set(rel.sister_route) - set(routes):
        raise ValueError("reliable clades: sister routes outside GatCAB / GlnRS / both, or patterns outside the three drawn")
    R.num("f", "reliable_by_route_pattern", tab)
    R.num("f", "reliable_n", int(len(rel)))
    R.num("f", "reliable_phyla_families", [int(summ["phyla"]), int(summ["families"])])
    ml = _clade_calls(); f2 = _two_by_two(ml[ml.reliab != "single"]); f2["n"] = int((ml.reliab != "single").sum())
    tot = {p: sum(tab[r_][p] for r_ in routes) for p, _, _ in CONV_PATTERN}
    R.check("f", "reliable clades by MetRS-L pattern = panel c (pp, pm, mm; mp = 0)", "fig2._clade_calls (panel c)",
            [tot["clade+/sister+"], tot["clade+/sister-"], tot["clade-/sister-"]],
            [tot["clade+/sister+"], tot["clade+/sister-"], tot["clade-/sister-"], 0, len(rel)] == [f2["pp"], f2["pm"], f2["mm"], f2["mp"], f2["n"]])
    bh = 0.62
    for i, r_ in enumerate(routes):
        x0 = 0.0
        for p, col, _ in CONV_PATTERN:
            v = tab[r_][p]
            if v == 0:
                continue
            axs.add_patch(Rectangle((x0, i - bh / 2), v, bh, fc=col, ec="white", lw=0.6, zorder=2))
            if col == FAINT:                            # the near-white segment gets the key's outline
                axs.add_patch(Rectangle((x0 + 0.15, i - bh / 2 + 0.04), v - 0.3, bh - 0.08, fc="none", ec=MID, lw=0.4, zorder=3))
            x0 += v
        # counts: inside the segment when it fits, else right of the bar
        x0 = 0.0
        sw, sh = ax_mm(axs)
        xmax = 34.0
        segs_ = [(p, tab[r_][p]) for p, _, _ in CONV_PATTERN if tab[r_][p]]
        out = []
        for p, v in segs_:
            if v * sw / xmax >= text_mm(str(v), FS_TINY) + 0.8:
                axs.text(x0 + v / 2, i, str(v), ha="center", va="center", fontsize=FS_TINY, color=INK, zorder=3)
            else:
                out.append(str(v))
            x0 += v
        if out:
            axs.text(x0 + 0.6, i, " + ".join(out) if len(out) > 1 else out[0], ha="left", va="center", fontsize=FS_TINY, color=INK)
    axs.set_xlim(0, xmax); axs.set_ylim(len(routes) - 0.5, -0.5)
    axs.set_yticks(range(len(routes))); axs.set_yticklabels(["GatCAB", "GlnRS", "Both"], fontsize=FS_TINY)
    axs.tick_params(axis="y", length=0)
    axs.set_xticks([0, 10, 20, 30]); axs.tick_params(axis="x", labelsize=FS_TINY)
    axs.set_xlabel("Reliable loss clades", fontsize=FS_SMALL, labelpad=1.5)
    clean_ax(axs, "x")
    axs.set_ylabel("Route lost", fontsize=FS_TINY, labelpad=1.5)
    hs = [Rectangle((0, 0), 1, 1, fc=col, ec=MID if col == FAINT else "none", lw=0.4) for _, col, _ in CONV_PATTERN]
    axs.legend(hs, [s for _, _, s in CONV_PATTERN], loc="lower left", bbox_to_anchor=(key_dx_mm / sw, 1.0), fontsize=FS_TINY, ncol=1,
               handlelength=1.0, handleheight=0.9, handletextpad=0.4, labelspacing=0.15, borderaxespad=0.2)
    # numbers for the legend: exclusivity within taxa, route mixing, MetRS-L gene tree vs hosts
    ex = json.load(open(D.PATHS["metrsl_excl"])); mx = json.load(open(D.PATHS["route_mixing"])); ho = json.load(open(D.PATHS["conv_hosts"]))
    R.src("f", D.PATHS["metrsl_excl"], "MetRS-L by route class; family/genus-stratified MH OR, CMH, per-stratum sign tests; AsnRS "
          "(metrsl_route_exclusivity.py)", S + ":panel_conv")
    R.src("f", D.PATHS["route_mixing"], "families/genera holding GatCAB-only and GlnRS-only species (route_mixing.py)", S + ":panel_conv")
    R.src("f", D.PATHS["conv_hosts"], "MetRS-L gene tree: nearest MetRS-L outside each clade, host family/phylum "
          "(convergence_metrsl_hosts.py)", S + ":panel_conv")
    R.num("f", "exclusivity", ex); R.num("f", "route_mixing", mx); R.num("f", "gene_tree_hosts", ho)
    R.num("f", "sister_route_agreement", dict(median=summ["sister_route_agree_median"], below_1=summ["sister_route_agree_lt1"]))
    R.num("f", "subtype", summ["subtype"])
