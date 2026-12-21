"""Extended Data panels (draft) planned for ED: Gln-tRNA context (ED2 d-f) and MetRS-L context (ED4 b-e).
a proteome; b LysRS inventory (5.11); c GluRS tRNA-contact substitutions (3.2); d tRNA-Gln discriminator (3.3);
e glutamate synthase co-loss (3.5); f RNA-seq (5.13, pending); g in-vivo Gln-codon decoding (5.14, pending).
Every number shown is computed here from the source tables."""
import os, re
import numpy as np, pandas as pd
from scipy.stats import binomtest
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from figstyle import *
import data as D

S = "src/ed1.py"
OM = f"{DATA}/omics_results"


def panel_a(ax, R):
    a = pd.read_csv(f"{OM}/bfib_proteome_aars.tsv", sep="\t"); sm = pd.read_csv(f"{OM}/bfib_proteome_summary.tsv", sep="\t")
    R.src("a", [f"{OM}/bfib_proteome_aars.tsv", f"{OM}/bfib_proteome_summary.tsv"], "B. fibrisolvens DSM 3071 pure-culture MaxLFQ (Morais et al. 2026 "
          "Nat Microbiol, Suppl. Table 6): log2LFQ of aaRS per condition; MetRS-L = SHI39295.1", S + ":panel_a")
    conds = list(sm.condition)
    rng = np.random.default_rng(5)
    for i, c in enumerate(conds):
        x = a[a.condition == c]
        o = x[~x.role.isin(["MetRS-L", "MetRS"])]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(o)), o.log2LFQ, s=4, c=MID, lw=0, zorder=2)
        for role, col, mk in (("MetRS", CANON, "s"), ("MetRS-L", MV_(), "D")):
            y = x[x.role == role]
            if len(y):
                ax.scatter([i + 0.25], y.log2LFQ, s=12, c=col, marker=mk, lw=0, zorder=3)
        r = sm[sm.condition == c].iloc[0]
        ax.text(i, 17.2, "ND" if r.MetRSL_detected == 0 else f"{r.MetRSL_rank_among_aaRS}", ha="center", fontsize=FS_TINY, color=INK)
    # condition codes of the study (Morais et al. 2026): carbon F = wheat-straw fiber, O = fructose; fraction P = cell pellet, S = supernatant
    CODE = {"F": "Fiber", "O": "Fructose"}; FRAC = {"P": "pellet", "S": "supernatant"}
    cl_ = {c: (CODE[c.replace("Bfib_SC_", "")[0]], FRAC[c.replace("Bfib_SC_", "")[1]]) for c in conds}
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([f"{a_}\n{b_.replace('supernatant', 'supern.')}" for a_, b_ in cl_.values()], fontsize=FS_TINY)
    rp = pd.read_csv(f"{OM}/bfib_metrsl_replicates.tsv", sep="\t")
    R.src("a", f"{OM}/bfib_metrsl_replicates.tsv", "per replicate: MetRS-L unique peptides (detected = > 0) per carbon source x fraction", S + ":panel_a")
    rp["det"] = pd.to_numeric(rp.unique_peptides, errors="coerce").fillna(0) > 0
    R.num("a", "replicates", {f"{r.carbon} {r.fraction}": [int(x_.det.sum()), int(len(x_))] for r, x_ in
                              ((x_.iloc[0], x_) for _, x_ in rp.groupby(["carbon", "fraction"], sort=False))})
    pel = rp[rp.fraction == "pellet"]
    R.num("a", "pellet_replicates_detected", [int(pel.det.sum()), int(len(pel))])
    R.num("a", "unique_peptides_pellets", [int(pd.to_numeric(pel.unique_peptides).min()), int(pd.to_numeric(pel.unique_peptides).max())])
    R.num("a", "condition_names", {c: f"{a_.lower()} {b_}" for c, (a_, b_) in cl_.items()})     # registry text unchanged (display capitalised)
    ax.set_ylabel("log$_2$ LFQ", fontsize=FS_SMALL); ax.set_ylim(16.5, 29)
    clean_ax(ax, "y")
    det = int(sm.MetRSL_detected.sum())
    R.num("a", "detected", f"{det}/{len(sm)}")
    R.num("a", "per_condition", {r.condition: dict(rank=r.MetRSL_rank_among_aaRS, minus_median=r.MetRSL_minus_aaRS_median) for r in sm.itertuples()})
    R.check("a", "MetRS-L detected in 3 of 4 conditions, within the aaRS range", "analysis notes",
            f"{det}/{len(sm)}", det == 3)
    ax.legend([Line2D([0], [0], marker="o", ls="", ms=2.2, mfc=MID, mec="none"), Line2D([0], [0], marker="s", ls="", ms=2.6, mfc=CANON, mec="none"),
               Line2D([0], [0], marker="D", ls="", ms=2.6, mfc=MV_(), mec="none")], ["Other aaRS", "Canonical MetRS", "MetRS-L"],
              loc="upper right", fontsize=FS_TINY, ncol=3, bbox_to_anchor=(1.02, 1.12))
    # 'numbers: rank of MetRS-L among quantified aaRS (ND, not detected)' is in the legend


def MV_():
    return METRSL["present"]


def panel_b(ax, R):
    """LysRS in MetRS-L carriers vs route-bearing genomes, bacteria only , recomputed from the per-genome LysRS calls
    (pipeline/lysrs_inventory.py grouping; its all-domain table is reproduced first). Dot plot with Wilson 95% intervals (S33)."""
    lp = f"{D.CEN}/lysrs_per_genome.tsv.gz"
    pg = pd.read_csv(lp, sep="\t", usecols=["acc", "hq", "isolate", "domain", "final", "metrsl", "LysRS_any", "LysRS_any_relaxed"], low_memory=False)
    for col in ("hq", "isolate", "metrsl", "LysRS_any", "LysRS_any_relaxed"):
        pg[col] = pg[col].astype(str) == "True"
    R.src("b", lp, "per-genome LysRS calls (lysrs_inventory.py): LysRS_any (strict), LysRS_any_relaxed; hq, isolate (raw flag), domain, "
          "final, metrsl; route-bearing = final bearing or bearing_rescued; bacteria only", S + ":panel_b")
    R.src("b", f"{D.GTAB}/lysrs_inventory.tsv", "cross-check: the all-domain table reproduced from the per-genome calls", S + ":panel_b")
    hq = pg[pg.hq].copy()
    hq["route"] = hq.final.replace({"bearing_rescued": "bearing"})

    def group(h, rt, car, sub):
        x = h[(h.route == rt) & (h.metrsl == car)]
        x = x[x.isolate] if sub == "isolate" else x
        return dict(n=int(len(x)), no_strict=int((~x.LysRS_any).sum()), no_relaxed=int((~x.LysRS_any_relaxed).sum()))
    rows = [("routeless", True, "isolate"), ("routeless", True, "all"), ("bearing", True, "isolate"), ("bearing", True, "all"),
            ("bearing", False, "isolate"), ("bearing", False, "all")]
    t = pd.read_csv(f"{D.GTAB}/lysrs_inventory.tsv", sep="\t")
    same = all(group(hq, rt, car, sub) == dict(n=int(r.n_genomes), no_strict=int(r.no_LysRS_strict), no_relaxed=int(r.no_LysRS_relaxed))
               for rt, car, sub in rows for r in [t[(t.route == rt) & (t.metrsl_carrier == car) & (t.subset == sub)].iloc[0]])
    R.check("b", "lysrs_inventory.tsv (all domains) reproduced from lysrs_per_genome.tsv.gz", "lysrs_inventory.tsv",
            "6 groups identical" if same else "differs", same)
    if not same:
        raise ValueError("ED4b: per-genome LysRS calls do not reproduce the source table's lysrs_inventory.tsv")
    hb = hq[hq.domain == "d__Bacteria"]
    labs, out = [], {}
    for i, (rt, car, sub) in enumerate(rows):
        gr = group(hb, rt, car, sub)
        k, n = gr["n"] - gr["no_strict"], gr["n"]; kr = gr["n"] - gr["no_relaxed"]
        lo, hi = D.wilson(k, n)
        col = MV_() if car else BEARING
        ax.plot([lo, hi], [i, i], color=INK2, lw=0.6, zorder=2)
        ax.scatter([k / n], [i], s=12, c=col, lw=0, zorder=3)
        ax.scatter([kr / n], [i], s=12, facecolors="none", edgecolors=col, lw=0.6, zorder=3)
        ax.text(1.04, i, f"{k:,}/{n:,}", transform=ax.get_yaxis_transform(), va="center", fontsize=FS_TINY, color=INK)
        labs.append(f"{'route-less' if rt == 'routeless' else 'route-bearing'}, {'MetRS-L+' if car else 'MetRS-L−'}, {'non-MAG' if sub == 'isolate' else sub}")
        out[labs[-1]] = gr | dict(wilson=[round(lo, 4), round(hi, 4)])
    iso = [out[l] for l in labs if l.endswith("MetRS-L+, non-MAG")]
    n_iso = sum(o["n"] for o in iso); strict_ok = n_iso - sum(o["no_strict"] for o in iso); relaxed_ok = n_iso - sum(o["no_relaxed"] for o in iso)
    R.num("b", "groups", out); R.num("b", "carrier_isolates_with_LysRS", dict(strict=f"{strict_ok}/{n_iso}", relaxed=f"{relaxed_ok}/{n_iso}"))
    R.num("b", "domain", "bacteria only")
    rlc = out["route-less, MetRS-L+, non-MAG"]["n"]
    c_ = D.census(); cc = int(D.routeless_cultured(c_).sum())
    R.num("b", "routeless_carrier_non_MAG_vs_cultured", dict(non_MAG_MetRSL=rlc, cultured=cc))
    R.check("b", "the route-less MetRS-L+ non-MAG row holds the same number of genomes as the audited cultured route-less isolates "
            "(the one uncultured flagged genome lacks MetRS-L)", "lysrs_inventory.tsv; isolate audit", f"{rlc} vs {cc}", rlc == cc)
    R.check("b", "every MetRS-L carrier isolate has a canonical LysRS (383/383)", "draft text",
            f"strict {strict_ok}/{n_iso}; relaxed {relaxed_ok}/{n_iso}", relaxed_ok == n_iso == 383 and strict_ok == 383,
            "383/383 only under the relaxed LysRS call")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([cap1(l) for l in labs], fontsize=FS_TINY)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    lo_all = min(o["wilson"][0] for o in out.values())
    ax.set_xlim(np.floor((lo_all - 0.01) * 50) / 50, 1.0)
    ax.set_xlabel("Fraction of genomes with a LysRS", fontsize=FS_SMALL)     # the dot / open / bar key is in the legend
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)


def panel_c(ax, R):
    cs = pd.read_csv(f"{D.GTAB}/glurs_contact_substitutions_pairs.tsv", sep="\t")
    R.src("c", f"{D.GTAB}/glurs_contact_substitutions_pairs.tsv", "n_subst and n_subst_at_tRNA_contacts (T. thermophilus GluRS tRNA-contact residues) per pair", S + ":panel_c")
    y = np.arange(len(cs))
    ax.barh(y, cs.n_subst, height=0.6, color=MID2, lw=0, zorder=2)
    ax.barh(y, cs.n_subst_at_tRNA_contacts, height=0.6, color=RL, lw=0, zorder=3)
    for yy, a_, b_ in zip(y, cs.n_subst, cs.n_subst_at_tRNA_contacts):
        ax.text(a_ + 3, yy, f"{b_}/{a_}", va="center", fontsize=FS_TINY, color=INK)
    # lineage codes of glurs_contacts.py spelled out (its docstring and the tRNA identity table); route status in brackets
    NAME = {"Bfib": "B. fibrisolvens D1", "Bfib_C": "B. fibrisolvens_C", "Bprot": "B. proteoclasticus", "Hvib": "H. vibrionivorans BALOs_7",
            "Hmar": "H. marinus SJ", "Bstol": "B. stolpii", "Lpar": "L. parvula", "Parafanny": "Parafannyhessea", "Adel": "A. deltae",
            "Amin": "A. minutum", "Omas": "O. massiliensis", "Olegusella_sp": "Olegusella sp.", "OlsI": "Olsenella_I", "Fvag": "F. vaginae"}
    def nm_(x):
        k = x.split("(")[0]
        if k not in NAME:
            raise ValueError(f"no name for GluRS pair member {x!r}")
        return NAME[k] + (f" ({x.split('(')[1].rstrip(')')})" if "(" in x and "routeless" not in x else "")
    ax.set_yticks(y); ax.set_yticklabels([italic_taxa(f"{nm_(a)}\nvs {nm_(b)}", require=True) for a, b in zip(cs.routeless, cs.relative)], fontsize=FS_TINY,
                                         linespacing=1.0)
    # draft text counts D1 vs B. fibrisolvens_C from a separate comparison; recount here in the alignment (the panel's source)
    aln_p = f"{GEN}/profile/glurs_dnd.aln"
    sq, cur = {}, None
    for l_ in open(aln_p):
        l_ = l_.strip()
        if l_.startswith(">"):
            cur = l_[1:]; sq[cur] = ""
        elif cur:
            sq[cur] += l_
    a_, b_ = sq["Bfib(routeless)"], sq["Bfib_C(GlnRS)"]
    al_ = sum(x != "-" and y != "-" for x, y in zip(a_, b_)); su_ = sum(x != "-" and y != "-" and x != y for x, y in zip(a_, b_))
    R.src("c", aln_p, "MAFFT L-INS-i GluRS alignment: D1 vs B. fibrisolvens_C aligned positions and substitutions", S + ":panel_c")
    R.num("c", "D1_vs_Bfib_C", dict(aligned=al_, substitutions=su_, identity=round(1 - su_ / al_, 4)))
    R.check("c", "draft text: D1 vs B. fibrisolvens_C 96.3% identity, 17 substitutions, 0 at tRNA-contact columns", "draft text",
            f"{su_} substitutions over {al_} aligned positions ({100 * (1 - su_ / al_):.1f}%) in the glurs_dnd.aln; contacts "
            f"{int(cs.iloc[0].n_subst_at_tRNA_contacts)}", su_ == 17,
            "identity agrees; the count differs by one: 3.G4 comes from a separate comparison (glurs_discrimination); the panel uses the alignment")
    ax.set_ylim(len(cs) - 0.5, -0.5); ax.set_xlabel("GluRS substitutions\n(magenta: at tRNA-contact residues)", fontsize=FS_SMALL, linespacing=1.05)
    ax.set_xticks([x_ for x_ in (0, 50, 100, 150, 200) if x_ <= ax.get_xlim()[1]])
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    r = cs[(cs.routeless.str.startswith("Bfib")) & (cs.relative.str.startswith("Bfib_C"))].iloc[0]
    R.num("c", "Bfib_vs_BfibC", [int(r.n_subst_at_tRNA_contacts), int(r.n_subst)])
    R.check("c", "B. fibrisolvens vs B. fibrisolvens_C: 18 substitutions, 0 at tRNA contacts (draft text)", "draft text",
            f"{int(r.n_subst_at_tRNA_contacts)}/{int(r.n_subst)}", int(r.n_subst) == 18 and int(r.n_subst_at_tRNA_contacts) == 0)


def _lineage_label(lab):
    """Compact lineage label for ED2e/f: ', route-less' -> ' (RL)', ', route-bearing' -> ' (RB)' (defined in the panels and the legend)."""
    lab = lab.replace("other route-less Atopobiaceae", "other Atopobiaceae, route-less").replace("other route-less Butyrivibrio",
                                                                                                    "other Butyrivibrio, route-less")
    return cap1(lab.replace(" (sister sp.)", "").replace(", route-less", " (RL)").replace(", route-bearing", " (RB)"))


def panel_d(ax, R):
    t = pd.read_csv(f"{D.GTAB}/trna_gln_identity_by_lineage.tsv", sep="\t")
    R.src("d", f"{D.GTAB}/trna_gln_identity_by_lineage.tsv", "fraction of tRNA-Gln loci with G73 / A73 per lineage", S + ":panel_d")
    t = t[~t.lineage.isin(["EXC"])].copy()
    # 2026-12-21: no R. albus 7 row. A73 is also the majority tRNA-Gln discriminator in the route-bearing
    # Ruminococcaceae sisters (13 of 14 loss clades), so a lone route-less A73 row would suggest a loss-associated shift that is not there
    t["other"] = (1 - t.G73 - t.A73).clip(lower=0)
    y = np.arange(len(t))
    ax.barh(y, t.G73, height=0.6, color=MID, lw=0, zorder=3)
    ax.barh(y, t.A73, left=t.G73, height=0.6, color=DARK, lw=0, zorder=3)
    ax.barh(y, t.other, left=t.G73 + t.A73, height=0.6, color=LIGHT, lw=0, zorder=3)
    for yy, r in zip(y, t.itertuples()):
        ax.text(1.02, yy, f"n = {r.n_loci}", va="center", fontsize=FS_TINY, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([italic_taxa(_lineage_label(l_)) for l_ in t.label], fontsize=FS_TINY)
    R.num("d", "other_bases", {r.label: round(float(r.other), 3) for r in t.itertuples() if r.other > 0.005})
    ax.set_ylim(len(t) - 0.5, -0.5); ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1])
    hd = status_dots(ax, y, t.routeless == 1)
    ax.set_xlabel("tRNA-Gln discriminator (loci)", fontsize=FS_SMALL)
    ax.legend([Rectangle((0, 0), 1, 1, fc=MID), Rectangle((0, 0), 1, 1, fc=DARK), Rectangle((0, 0), 1, 1, fc=LIGHT), hd],
              ["G73", "A73", "Other / none", "Route-less lineage"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=FS_TINY,
              columnspacing=0.6)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    b = t[t.lineage == "BACl"].iloc[0]; bp = t[t.lineage == "BACp"].iloc[0]
    R.num("d", "BAC_A73", dict(routeless=float(b.A73), bearing=float(bp.A73)))
    # 'RL / RB = route-less / route-bearing' is in the legend ; route-less lineages carry a dot (status_dots)


def panel_e(ax, R):
    t = pd.read_csv(f"{D.GTAB}/asn_gln_nitrogen_by_lineage.tsv", sep="\t")
    R.src("e", f"{D.GTAB}/asn_gln_nitrogen_by_lineage.tsv", "glutamate_synthase (GltB central domain) fraction of genomes per lineage", S + ":panel_e")
    less = {"LAN", "FAN", "ADE", "OMA", "OLI", "RUG", "MGB", "BUTl", "BACl"}
    y = np.arange(len(t))
    ax.barh(y, t.glutamate_synthase, height=0.6, color=[RL if l in less else BEARING for l in t.lineage], lw=0, zorder=3)
    for yy, r in zip(y, t.itertuples()):
        ax.text(r.glutamate_synthase + 0.02, yy, f"{r.glutamate_synthase:.2f} (n = {r.n})", va="center", fontsize=FS_TINY, color=INK)
    lab_ = dict(zip(*[pd.read_csv(f"{D.GTAB}/trna_gln_identity_by_lineage.tsv", sep="\t")[c_] for c_ in ("lineage", "label")]))
    lab_.update({"BUTl": "Butyrivibrio, route-less", "BUTp": "Butyrivibrio etc., route-bearing"})   # the GOGAT table pools these lineages
    lab_ = {k: _lineage_label(v) for k, v in lab_.items()}
    R.src("e", f"{D.GTAB}/trna_gln_identity_by_lineage.tsv", "lineage code -> label (as in panel e)", S + ":panel_e")
    miss_ = [l for l in t.lineage if l not in lab_]
    if miss_:
        raise ValueError(f"no label for lineage codes {miss_}")
    ax.set_yticks(y); ax.set_yticklabels([italic_taxa(lab_[l]) for l in t.lineage], fontsize=FS_TINY)
    ax.set_ylim(len(t) - 0.5, -0.5); ax.set_xlim(0, 1.45); ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("Genomes with glutamate synthase", fontsize=FS_SMALL)
    ax.legend([Rectangle((0, 0), 1, 1, fc=RL), Rectangle((0, 0), 1, 1, fc=BEARING)], ["Route-less", "Route-bearing"], loc="lower left",
              bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FS_TINY, columnspacing=0.8)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ato = ["LAN", "FAN", "ADE", "OMA", "OLI", "RUG", "MGB"]
    lost = int(sum(t.set_index("lineage").loc[l, "glutamate_synthase"] < 0.5 for l in ato))
    R.num("e", "Atopobiaceae_lineages_without_GOGAT", f"{lost}/{len(ato)}")
    R.check("e", "GOGAT co-lost in 6/7 route-less Atopobiaceae lineages", "draft text", f"{lost}/{len(ato)}",
            lost == 6 and len(ato) == 7)


def panel_f(ax, R):
    fn = f"{OM}/rnaseq_summary.tsv"
    if not os.path.exists(fn):
        placeholder(ax, "MetRS-L expression vs the aaRS module (public RNA-seq)", "draft text", "omics/results/rnaseq_summary.tsv")
        R.src("f", "(pending)", "draft text", S + ":panel_f"); return
    t = pd.read_csv(fn, sep="\t")
    R.src("f", fn, "MetRSL_over_aaRS_median_median, MetRSL_TPM_min/max over aaRS median, n_runs, rho_MetRSL_aaRS_module, route_status "
          "(first 8 M spots per run, bowtie2, featureCounts, TPM)", S + ":panel_f")
    t = t.sort_values(["route_status", "MetRSL_over_aaRS_median_median"], ascending=[False, False]).reset_index(drop=True)
    for i, r in t.iterrows():
        col = RL if r.route_status == "route-less" else BEARING
        lo, hi = r.MetRSL_TPM_min / r.aaRS_median_TPM_median, r.MetRSL_TPM_max / r.aaRS_median_TPM_median
        ax.plot([lo, hi], [i, i], color=col, lw=0.6)
        ax.scatter([r.MetRSL_over_aaRS_median_median], [i], s=8, c=col, lw=0, zorder=3)
        rho = "" if pd.isna(r.rho_MetRSL_aaRS_module) else f", ρ(aaRS) {r.rho_MetRSL_aaRS_module:.2f}".replace("-", "−")
        ax.text(8.5, i, f"n = {int(r.n_runs)}{rho}", va="center", fontsize=FS_TINY, color=INK)
    ax.axvline(1, color=AXIS, lw=0.5)
    ax.set_xscale("log"); ax.set_xlim(0.01, 8)
    ax.set_yticks(range(len(t))); ax.set_yticklabels([italic_binomial(s_.split(" (")[0]) for s_ in t.species], fontsize=FS_TINY)
    for tl in ax.get_yticklabels():            # binomial italic, strain designation roman
        tl.set_math_fontfamily("custom")
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlabel("MetRS-L TPM / median aaRS TPM", fontsize=FS_TINY)
    ax.legend([Line2D([0], [0], marker="o", ls="", ms=2.4, mfc=RL, mec="none"), Line2D([0], [0], marker="o", ls="", ms=2.4, mfc=BEARING, mec="none")],
              ["Route-less", "Route-bearing"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=FS_TINY, columnspacing=0.8)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ra = t[t.species.str.startswith("Ruminococcus albus")].iloc[0]
    R.num("f", "rnaseq", {r.species: dict(ratio=float(r.MetRSL_over_aaRS_median_median), n_runs=int(r.n_runs), rho_aaRS=None if pd.isna(r.rho_MetRSL_aaRS_module)
                                         else float(r.rho_MetRSL_aaRS_module), route=r.route_status) for r in t.itertuples()})
    R.check("f", "R. albus 7: MetRS-L TPM 0.59 x aaRS median; rho with aaRS module 0.80 (analysis notes)", "analysis notes",
            f"{ra.MetRSL_over_aaRS_median_median}; rho {ra.rho_MetRSL_aaRS_module}", abs(ra.MetRSL_over_aaRS_median_median - 0.59) < 0.005)


def panel_rs18740(ax, R):
    t = pd.read_csv(f"{D.GTAB}/rs18740_partner.tsv", sep="\t")
    R.src("e", f"{D.GTAB}/rs18740_partner.tsv", "RS18740 homolog: colocation within +-3 genes of MetRS-L by route|subtype; presence in HQ genomes by "
          "route|MetRS-L; loss-clade presence", S + ":panel_rs18740")
    # presence in HQ genomes: bacteria only , recomputed from the per-genome table after reproducing its all-domain rows
    pgp = f"{GEN}/profile/rs18740/rs18740_per_genome.tsv.gz"
    pg = pd.read_csv(pgp, sep="\t", usecols=["acc", "hq", "final", "metrsl", "rs_any"], low_memory=False)
    for col in ("hq", "metrsl", "rs_any"):
        pg[col] = pg[col].astype(str) == "True"
    pg = pg.merge(D.census()[["acc", "domain"]], on="acc", how="left")
    if pg[pg.hq].domain.isna().any():               # (3,813 census rows have no GTDB domain; all are not HQ)
        raise ValueError("rs18740_per_genome.tsv.gz: HQ genomes without a census domain")
    R.src("e", [pgp, D.PATHS["census"]], "presence rows: HQ genomes with a route call (final routeless | bearing | bearing_rescued) x MetRS-L; rs_any; "
          "bacteria only (census domain); the all-domain presence rows reproduced first", S + ":panel_rs18740")
    hq_ = pg[pg.hq & pg.final.isin(["routeless", "bearing", "bearing_rescued"])].copy()
    hq_["route"] = hq_.final.replace({"bearing_rescued": "bearing"})
    pres = lambda h, rt, m_: (int((h[(h.route == rt) & (h.metrsl == m_)].rs_any).sum()), int(((h.route == rt) & (h.metrsl == m_)).sum()))
    l1p = t[t.section == "presence_HQ"]
    same = all(pres(hq_, r.group.split("|")[0], r.group.split("|")[1] == "MetRS-L=True") == (int(r.k), int(r.n)) for r in l1p.itertuples())
    R.check("e", "rs18740_partner.tsv presence rows (all domains) reproduced from rs18740_per_genome.tsv.gz", "rs18740_partner.tsv",
            "4 rows identical" if same else "differs", same)
    if not same:
        raise ValueError("ED4e: per-genome table does not reproduce the source table's presence rows")
    n_arc_carriers = int((hq_.metrsl & (hq_.domain != "d__Bacteria")).sum())
    R.num("e", "archaeal_HQ_MetRSL_carriers", n_arc_carriers)
    if n_arc_carriers:
        raise ValueError("archaeal MetRS-L carriers: the colocation rows (all domains) would need a bacteria-only recount")
    hb_ = hq_[hq_.domain == "d__Bacteria"]
    rows = []
    for r in t.itertuples():
        if r.section == "presence_HQ":
            grp = r.group.split("|"); m_ = grp[1] == "MetRS-L=True"
            k_, n_ = pres(hb_, grp[0], m_)
            rows.append((f"present: {'route-less' if grp[0] == 'routeless' else 'route-bearing'}, {'MetRS-L+' if m_ else 'MetRS-L−'}", k_, n_))
            continue
        if r.section in ("colocation_pm3", "presence_HQ"):
            grp = r.group.split("|")
            st = {"RL": "route-less", "RB": "route-bearing", "routeless": "route-less", "bearing": "route-bearing"}
            if grp[0] not in st:
                raise ValueError(f"unexpected RS18740 group {r.group!r}")
            rest = grp[1].replace("MetRS-L=True", "MetRS-L+").replace("MetRS-L=False", "MetRS-L−")
            lab = ("next to MetRS-L: " if r.section == "colocation_pm3" else "present: ") + f"{st[grp[0]]}, {rest}"
            rows.append((lab, int(r.k), int(r.n)))
    for i, (lab, k, n) in enumerate(rows):
        ax.barh(i, k / n if n else 0, height=0.6, color=METRSL["present"] if "next" in lab else BEARING, lw=0, zorder=3)
        ax.text(0.0005 + (k / n if n else 0), i, f"{k}/{n:,}", va="center", fontsize=FS_TINY, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([cap1(r[0]) for r in rows], fontsize=FS_TINY)
    ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_xlim(0, 0.02); ax.set_xticks([0, 0.01, 0.02]); ax.set_xticklabels(["0", "0.01", "0.02"])
    ax.set_xlabel("Fraction with an RUMAL_RS18740 homolog", fontsize=FS_SMALL)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    R.num("e", "rs18740", {r[0]: [r[1], r[2]] for r in rows})
    lt_path = f"{GEN}/profile/rs18740/loss_clade_test.tsv"
    lt = pd.read_csv(lt_path, sep="\t").set_index("set")
    R.src("e", lt_path, "loss-clade sign test for the RS18740 homolog (clade+/sister− vs clade−/sister+; rs18740_partner.py)", S + ":panel_rs18740")
    chk = t[t.section == "loss_clades"].set_index("group")
    for k_ in lt.index:
        if int(chk.loc[k_, "k"]) != int(lt.loc[k_, "clade_pos_sister_neg"]) or abs(float(chk.loc[k_, "frac"]) - float(lt.loc[k_, "sign_test_p"])) > 1e-9:
            raise ValueError(f"rs18740_partner.tsv loss_clades row {k_!r} does not match loss_clade_test.tsv")
    # re-run the sign test (rs18740_partner.py) on its per-clade table with the audited reliable tier; the raw tier must reproduce the source table
    lcp = f"{GEN}/profile/rs18740/loss_clades.tsv"
    R.src("e", [lcp, D.PATHS["isolate_audit"]], "per-clade RS18740 presence (rs_routeless, rs_sister >= 0.5); reliable = audited tier "
          "(cultured isolate or >= 2 route-less genomes)", S + ":panel_rs18740")
    cl = D.audit_l1_clades(pd.read_csv(lcp, sep="\t"))
    cl["reliab_audited"] = np.where(cl.n_cultured > 0, "isolate", np.where(cl.n_routeless >= 2, "multi", "single"))

    def _st(x):
        a, s_ = x.rs_routeless >= 0.5, x.rs_sister >= 0.5
        n10, n01 = int((a & ~s_).sum()), int((~a & s_).sum())
        return dict(n=int(len(x)), n10=n10, n01=n01, p=float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else float("nan"))
    names = {"reliable": [k_ for k_ in lt.index if k_.startswith("reliable")][0], "single": [k_ for k_ in lt.index if k_.startswith("single")][0]}
    raw = {k_: _st(cl[(cl.reliab != "single") == (k_ == "reliable")]) for k_ in names}
    same = all(raw[k_]["n"] == int(lt.loc[v, "n"]) and raw[k_]["n10"] == int(lt.loc[v, "clade_pos_sister_neg"])
               and raw[k_]["n01"] == int(lt.loc[v, "clade_neg_sister_pos"]) for k_, v in names.items())
    R.check("e", "RS18740 loss-clade sign test re-run on the per-clade table reproduces the source table (raw isolate flag)", lt_path,
            {k_: f"{v['n10']}:{v['n01']} n={v['n']}" for k_, v in raw.items()}, same)
    if not same:
        raise ValueError("RS18740 loss-clade test: re-run on loss_clades.tsv does not reproduce loss_clade_test.tsv")
    lc = {("reliable (cultured isolate or ≥2 route-less genomes)" if k_ == "reliable" else "single MAG"): _st(cl[(cl.reliab_audited != "single") == (k_ == "reliable")])
          for k_ in names}
    R.num("e", "loss_clade_test", lc); R.num("e", "loss_clade_test_raw_flag", raw)
    rel = [k_ for k_ in lc if k_.startswith("reliable")][0]; sgl = [k_ for k_ in lc if k_.startswith("single")][0]
    # the loss-clade sign-test sentence is in the legend ; numbers: R.num 'loss_clade_test'


# ============================================================================ F. vaginae MetRS-L in vivo (vaginal metatranscriptomes)
_AA3 = {"alanine": "Ala", "arginine": "Arg", "asparagine": "Asn", "aspartate": "Asp", "cysteine": "Cys", "glutamine": "Gln", "glutamate": "Glu",
        "glycine": "Gly", "histidine": "His", "isoleucine": "Ile", "leucine": "Leu", "lysine": "Lys", "methionine": "Met", "phenylalanine": "Phe",
        "proline": "Pro", "serine": "Ser", "threonine": "Thr", "tryptophan": "Trp", "tyrosine": "Tyr", "valine": "Val"}


def panel_fvag(ax, R):
    """F. vaginae MetRS-L next to every canonical aaRS in 342 VMRC vaginal metatranscriptomes (PRJNA797778): per-gene TPM / aaRS median
    across the runs with >= min_reads F. vaginae CDS reads, recomputed from the featureCounts tables exactly as metatx_fvag_analysis.py."""
    O = f"{GEN}/omics"
    per = pd.read_csv(f"{OM}/metatx_fvag_per_run.tsv", sep="\t"); sm = pd.read_csv(f"{OM}/metatx_fvag_summary.tsv", sep="\t").iloc[0]
    rs = pd.read_csv(f"{OM}/rnaseq_summary.tsv", sep="\t")
    fv = rs[rs.species.str.startswith("Fannyhessea vaginae")].iloc[0]
    mlt, ref = fv.MetRSL_locus, fv.ref_acc
    gpath = f"{O}/refs/{ref}/genes.tsv"; cdir = f"{O}/metatx/vag/counts"
    R.src("d", [f"{OM}/metatx_fvag_per_run.tsv", f"{OM}/metatx_fvag_summary.tsv"], "per-run and summary statistics (342 VMRC runs, PRJNA797778)",
          S + ":panel_fvag")
    R.src("d", [gpath, cdir], "featureCounts per run (F. vaginae CDS, competitive mapping to the 20-genome vaginal panel, MAPQ >= 10); per-gene TPM "
          "over non-pseudo CDS recomputed for the runs passing the read threshold", S + ":panel_fvag")
    R.src("d", f"{OM}/rnaseq_summary.tsv", "MetRS-L locus and reference assembly of F. vaginae DSM 15829", S + ":panel_fvag")
    g = pd.read_csv(gpath, sep="\t", dtype={"locus_tag": str}); g = g[g.pseudo == 0]
    pat = re.compile(r"^([a-z]+)--tRNA(?:\(([A-Za-z]+)\))? ligase(?: subunit (alpha|beta))?")
    names = {}
    for r in g.itertuples():
        m = pat.match(str(r.product))
        if m and r.locus_tag != mlt:
            names[r.locus_tag] = f"{_AA3[m.group(1)]}RS" + (f"({m.group(2)})" if m.group(2) else "") + \
                                 ({"alpha": " α", "beta": " β"}[m.group(3)] if m.group(3) else "")
    aars = list(names)
    minr = int(sm.min_reads)
    ok = per[per.fvag_cds_reads >= minr].run.tolist()
    if len(ok) != int(sm.n_runs_passing):
        raise ValueError(f"{len(ok)} runs pass {minr} reads, summary says {sm.n_runs_passing}")
    ratios = {}
    for run in ok:
        fc = pd.read_csv(f"{cdir}/{run}.fc.txt", sep="\t", comment="#")
        fc.columns = ["Geneid", "Chr", "Start", "End", "Strand", "Length", "count"]
        fc = fc.set_index("Geneid"); fc = fc[fc.index.isin(set(g.locus_tag))]
        rpk = fc["count"] / (fc["Length"] / 1000.0); tpm = rpk / rpk.sum() * 1e6
        med = tpm.reindex(aars).median()
        ratios[run] = tpm.reindex(aars + [mlt]) / med
    M = pd.DataFrame(ratios)                                   # genes x runs, TPM / aaRS median
    rec = M.loc[mlt].round(3); tab = per.set_index("run").loc[ok, "MetRSL_over_aaRS_median"]
    bad = [r for r in ok if abs(rec[r] - tab[r]) > 0.002]
    R.check("d", "per-run MetRS-L / aaRS-median TPM recomputed from the count tables equals the per-run table", f"{OM}/metatx_fvag_per_run.tsv",
            f"{len(ok)} runs; mismatches {bad}", not bad)
    rk = [int(x.split("/")[0]) for x in per.set_index("run").loc[ok, "MetRSL_rank_among_aaRS"]]
    q1, q3 = (float(x) for x in str(sm.MetRSL_over_aaRS_median_IQR).split("-"))
    pl_lo, pl_hi = (float(x) for x in str(sm.pooledALL_ratio_95CI).split("-"))
    out = dict(n_runs=int(sm.n_runs), min_reads=minr, n_pass=len(ok), median_ratio=float(sm.MetRSL_over_aaRS_median_median), iqr=[q1, q3],
               rank_median=float(np.median(rk)), n_genes=len(aars) + 1, zero_read_runs=int(sm.runs_with_zero_MetRSL_reads),
               pooled_n_runs=int(sm.pooledALL_n_runs), pooled_ratio=float(sm.pooledALL_ratio), pooled_ci=[pl_lo, pl_hi], pooled_rank=str(sm.pooledALL_rank),
               cv=float(sm.MetRSL_CV), aaRS_cv_median=float(sm.aaRS_CV_median), rho_module=float(sm.rho_MetRSL_aaRS_module),
               rho_loo_median=float(sm.aaRS_LOO_rho_median), rho_pct_vs_loo=float(sm.MetRSL_rho_pct_vs_aaRS_LOO),
               rho_ribosomal=float(sm.rho_MetRSL_ribosomal_module), rho_pct_all_expressed=float(sm.MetRSL_rho_pct_vs_all_expressed_genes),
               n_expressed_genes=int(sm.n_expressed_genes),
               recomputed_median=round(float(M.loc[mlt].median()), 3))
    R.num("d", "fvag_invivo", out)
    R.check("d", "in 20 runs with >= 20k reads MetRS-L is 0.54x the aaRS median (IQR 0.44-0.72), rank 19/22; pooled 0.546 (0.433-0.661); CV 0.49 vs "
            "0.62; rho 0.46 (LOO median 0.51) (IQR compared to 2 decimals, table 0.435)", "analysis notes",
            {k: out[k] for k in ("n_pass", "median_ratio", "iqr", "rank_median", "pooled_ratio", "pooled_ci", "cv", "aaRS_cv_median", "rho_module",
                                 "rho_loo_median")},
            out["n_pass"] == 20 and round(out["median_ratio"], 2) == 0.54 and all(abs(a - b) <= 0.006 for a, b in zip(out["iqr"], [0.44, 0.72]))
            and out["rank_median"] == 19 and out["pooled_ratio"] == 0.546 and out["pooled_ci"] == [0.433, 0.661] and round(out["cv"], 2) == 0.49
            and round(out["aaRS_cv_median"], 2) == 0.62 and round(out["rho_module"], 2) == 0.46 and round(out["rho_loo_median"], 2) == 0.51)
    # plot: per gene, the distribution over runs of log2(TPM / aaRS median), sorted by median; MetRS-L highlighted
    L2 = np.log2(M.clip(lower=1e-3))
    order = L2.median(axis=1).sort_values(ascending=False).index.tolist()
    for i, gid in enumerate(order):
        v = L2.loc[gid].dropna().values
        col = MV_() if gid == mlt else BEARING
        q = np.percentile(v, [10, 25, 50, 75, 90])
        ax.plot([i, i], [q[0], q[4]], color=col, lw=0.6, zorder=2)
        ax.add_patch(Rectangle((i - 0.3, q[1]), 0.6, q[3] - q[1], fc=col if gid == mlt else "white", ec=col, lw=0.6, zorder=3))
        ax.plot([i - 0.3, i + 0.3], [q[2], q[2]], color=INK if gid != mlt else "white", lw=0.8, zorder=4)
    ax.axhline(0, color=AXIS, lw=0.5, zorder=1)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(["MetRS-L" if gid == mlt else names[gid] for gid in order], rotation=90, fontsize=FS_TINY)
    ax.set_xlim(-0.7, len(order) - 0.3)
    # y range down to 1/32 (audit N15: whiskers were clipped silently at 1/8). Lower whiskers that still run past it come from runs with
    # no reads for that gene (TPM floored at 1e-3): marked with a triangle at the axis floor and listed in the legend
    YMIN = -5.3
    whi = max(np.percentile(L2.loc[gid].dropna().values, 90) for gid in order)
    lab_ = {-5: "1/32", -4: "1/16", -3: "⅛", -2: "¼", -1: "½", 0: "1", 1: "2", 2: "4", 3: "8"}
    yt = [k for k in lab_ if k <= np.ceil(whi)]
    ax.set_yticks(yt); ax.set_yticklabels([lab_[k] for k in yt], fontsize=FS_TINY)
    ax.set_ylim(YMIN, whi + 0.3)
    below = [gid for gid in order if np.percentile(L2.loc[gid].dropna().values, 10) < YMIN]
    for i, gid in enumerate(order):
        if gid in below:
            ax.plot([i], [YMIN], marker="v", ms=2.6, color=MV_() if gid == mlt else BEARING, clip_on=False, zorder=5)
    zero_frac = {("MetRS-L" if gid == mlt else names[gid]): round(float((M.loc[gid] <= 1e-3).mean()), 3) for gid in below}
    R.num("d", "whiskers_below_axis", dict(axis_floor_log2=YMIN, genes=zero_frac))
    ax.set_ylabel("TPM / aaRS median", fontsize=FS_SMALL)
    clean_ax(ax, "y"); ax.tick_params(axis="x", length=0)
    w_, h_ = ax_mm(ax)
    t_ = panel_title(ax, italic_taxa(f"F. vaginae in {out['n_runs']} vaginal metatranscriptomes (VMRC)"), dx_mm=11.0, dy_mm=1.5,
                     math_fontfamily="custom")
    # the run / ratio / CV / rho summary is in the legend ; numbers: R.num 'fvag_invivo'
