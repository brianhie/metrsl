#!/usr/bin/env python3
"""Clade-level test of the tRNA-Gln discriminator shift (A73) in route-less Bacteriovoracaceae.

Maximal route-less and route-bearing clades of the Bacteriovoracaceae species tree are called majority-A73 or not and compared
with Fisher's exact test (definitions below); robustness variants and genome- and locus-level counts are reported alongside.

Inputs (read-only; under genomics/ in the data root):
  - species tree  profile/tree/B_bdellovibrionota.nwk  (53 concatenated markers, MAFFT + FastTree -lg -gamma). It is the tree
    Figure S1B draws (figures/src/fig1.py:panel_f, via data.PATHS['B_tree']).
  - taxonomy      meta/gtdb_r226_subset.tsv  (GTDB r226 class/genus per tip)
  - route calls   profile/route_calls.tsv  (routes, routeless, isolate, hq)
  - tRNA calls    profile/trna/trna_features.tsv  (one row per ARAGORN tRNA-Gln/Glu locus of every isolate or
    high-quality genome; discriminator N73 read from the tRNAscan-SE -B cloverleaf)

Definitions (primary analysis):
  - Analysis tips: tips of the tree in GTDB class c__Bacteriovoracia (all are f__Bacteriovoracaceae in this study set) whose
    genome is a cultured isolate or high-quality genome (route_calls isolate == 1 or hq == 1) AND has >= 1 tRNA-Gln locus with
    a discriminator call. Tips without tRNA-Gln data (low-quality MAGs, or no tRNA-Gln locus) are pruned: they are ignored
    when clades are formed, so they neither split nor join clades.
  - Route state: route-less = routes == 'NONE' (no GlnRS, no GatCAB, no GatDE-like pair); route-bearing = any other call.
    GatDE-like-only genomes count as route-bearing, as in the paper's census.
  - Rooting (primary, 'stem'): the 384-tip Bdellovibrionota tree is rooted on a non-Bacteriovoracia tip; c__Bacteriovoracia
    is a split of the unrooted tree (checked), so the Bacteriovoracia subtree is rooted on its stem, i.e. on the branch
    that joins it to the other Bdellovibrionota classes (Bdellovibrionia, UBA1018, FAC87, ...). Figure S1B draws the same
    rooted subtree: its code asks for an Oligoflexia outgroup, but tree B has no Oligoflexia tips, so the call is a no-op
    and the FastTree root (outside Bacteriovoracia) is kept, which gives the identical Bacteriovoracia subtree.
  - Maximal clades: on the rooted tree restricted to analysis tips, a node is route-less-pure (route-bearing-pure) if all
    analysis tips below it are route-less (route-bearing). A maximal route-less clade is a route-less-pure node whose parent
    is not route-less-pure (likewise route-bearing). Every analysis tip belongs to exactly one maximal clade; singletons are
    clades. Polytomies are kept as given (FastTree output is binary).
  - Per-genome A73 fraction = A73 loci / tRNA-Gln loci with a call (one genome has two loci, A and G -> 0.5).
  - Clade call: majority-A73 if the mean per-genome A73 fraction over the clade's genomes is > 0.5 (strict; a tie is not a
    majority). Variants: >= 0.5 (ties count), any-A73 (>= 1 A73 locus), all-A73.
  - Test: two-sided Fisher's exact test on [[RL majority-A73, RL not], [RB majority-A73, RB not]]; sample odds ratio
    (a*d)/(b*c), plus the conditional MLE odds ratio and its exact 95% CI (scipy).

Robustness (rows of <prefix>_variants.tsv):
  - definition: majority (strict), majority (ties count), any-A73, all-A73;
  - rooting: stem (primary); midpoint of the full 384-tip tree; midpoint of the tree
    pruned to Bacteriovoracia; midpoint of the tree pruned to the analysis tips; and every possible root position (each
    edge of the unrooted analysis-tip tree; min/median/max reported);
  - tip handling: clades formed on all route-called (isolate/HQ) Bacteriovoracia tips, A73 scored on tips with tRNA data,
    clades without tRNA data dropped;
  - GatDE-like-only genomes dropped; nodes with FastTree SH-like support < 0.7 collapsed.
Also: genome-level and locus-level counts (not phylogenetically independent) and the within-Halobacteriovorax comparison
(genera Halobacteriovorax + Halobacteriovorax_A, route-less vs route-bearing).

Outputs: <prefix>_clades.tsv (one row per maximal clade, primary analysis), <prefix>_variants.tsv, <prefix>_rootings.tsv
(one row per root position), <prefix>_summary.json.
Usage: python -I trna_a73_clade_test.py <out_prefix>
"""
import copy, csv, json, os, sys
from collections import Counter
import numpy as np, pandas as pd
from Bio import Phylo
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))   # data bundle root
GEN = os.path.join(DATA, "genomics")
P = f"{GEN}/profile"
TREE = f"{P}/tree/B_bdellovibrionota.nwk"
TAX = f"{GEN}/meta/gtdb_r226_subset.tsv"
ROUTES = f"{P}/route_calls.tsv"
TRNA = f"{P}/trna/trna_features.tsv"
CLASS = "c__Bacteriovoracia"
HAL = ("g__Halobacteriovorax", "g__Halobacteriovorax_A")


def load():
    tax = {r["accession"][3:]: dict(zip("dpcofgs", r["gtdb_taxonomy"].split(";")))
           for r in csv.DictReader(open(TAX), delimiter="\t")}
    rc = pd.read_csv(ROUTES, sep="\t", dtype={"routes": str}).set_index("acc")
    if rc.index.duplicated().any():
        raise ValueError("route_calls.tsv has duplicate accessions")
    tf = pd.read_csv(TRNA, sep="\t")
    g = tf[tf.aa == "Gln"].copy()
    bad = g[~g.N73.isin(list("ACGT"))]
    if len(bad):
        raise ValueError(f"unexpected N73 values: {bad.N73.unique()}")
    per = g.groupby("acc").agg(n_loci=("N73", "size"), n_A=("N73", lambda s: int((s == "A").sum())),
                               n_G=("N73", lambda s: int((s == "G").sum())))
    per["n_other"] = per.n_loci - per.n_A - per.n_G
    per["fracA"] = per.n_A / per.n_loci
    return tax, rc, g, per


def fisher(a, b, c, d):
    """[[a, b], [c, d]] = [[RL yes, RL no], [RB yes, RB no]]."""
    tab = [[a, b], [c, d]]
    sor, p = fisher_exact(tab, alternative="two-sided")
    out = dict(table=tab, p_two_sided=float(p), sample_OR=(float(sor) if np.isfinite(sor) else "inf"))
    if min(a + b, c + d, a + c, b + d) > 0:
        r = odds_ratio(tab, kind="conditional")
        ci = r.confidence_interval(0.95)
        out.update(cond_MLE_OR=float(r.statistic), cond_OR_95CI=[float(ci.low), float(ci.high)])
    return out


def is_good(rc, a):
    return a in rc.index and (rc.loc[a, "isolate"] == 1 or rc.loc[a, "hq"] == 1)


def rooted_subtree(tree, bac, how):
    """Return a rooted Bio.Phylo tree whose tips include all Bacteriovoracia tips (other tips may remain; they are ignored)."""
    t = copy.deepcopy(tree)
    names = {x.name for x in t.get_terminals()}
    if how == "stem":
        out = next(x for x in t.get_terminals() if x.name not in bac)
        t.root_with_outgroup(out)
        ca = t.common_ancestor([x for x in t.get_terminals() if x.name in bac])
        got = {x.name for x in ca.get_terminals()}
        if got != bac:
            raise ValueError(f"{CLASS} is not a split of the unrooted tree: MRCA holds {len(got)} tips vs {len(bac)}")
        return Phylo.BaseTree.Tree(root=ca, rooted=True)
    if how == "midpoint_full":
        t.root_at_midpoint()
        ca = t.common_ancestor([x for x in t.get_terminals() if x.name in bac])
        return Phylo.BaseTree.Tree(root=ca, rooted=True)
    if how == "midpoint_class":
        for x in [x for x in t.get_terminals() if x.name not in bac]:
            t.prune(x)
        t.root_at_midpoint()
        return t
    raise ValueError(how)


def prune_to(tree, keep):
    t = copy.deepcopy(tree)
    for x in [x for x in t.get_terminals() if x.name not in keep]:
        t.prune(x)
    return t


def maximal_clades(tree, state):
    """state: tip name -> 1 (route-less) / 0 (route-bearing); tips not in state are ignored.
    Returns a list of (state, [tip names], node)."""
    sets = {}
    for cl in tree.find_clades(order="postorder"):
        if cl.is_terminal():
            sets[cl] = {state[cl.name]} if cl.name in state else set()
        else:
            sets[cl] = set().union(*[sets[c] for c in cl.clades])
    parent = {ch: cl for cl in tree.find_clades(order="preorder") for ch in cl.clades}
    out = []
    for cl, s in sets.items():
        if len(s) != 1:
            continue
        p = parent.get(cl)
        if p is not None and sets[p] == s:
            continue
        tips = [x.name for x in cl.get_terminals() if x.name in state]
        out.append((next(iter(s)), tips, cl))
    n = sum(len(t_) for _, t_, _ in out)
    if n != len(state) or len({a for _, t_, _ in out for a in t_}) != len(state):
        raise RuntimeError(f"clade partition covers {n} tips, expected {len(state)}")
    return out


RULES = {
    "majority_strict": lambda f: np.mean(f) > 0.5,
    "majority_ties_count": lambda f: np.mean(f) >= 0.5,
    "any_A73": lambda f: max(f) > 0,
    "all_A73": lambda f: min(f) == 1.0,
}


def clade_test(clades, per, rule, scored=None):
    """clades from maximal_clades(); per-genome fracA from per; scored = set of tips with tRNA data (None = all clade tips).
    Returns the Fisher summary and the number of clades dropped for lacking tRNA data."""
    cnt = Counter()
    dropped = Counter()
    for s, tips, _ in clades:
        tt = [a for a in tips if scored is None or a in scored]
        if not tt:
            dropped[s] += 1
            continue
        cnt[(s, bool(RULES[rule](per.loc[tt, "fracA"].values)))] += 1
    a, b, c, d = cnt[(1, True)], cnt[(1, False)], cnt[(0, True)], cnt[(0, False)]
    r = fisher(a, b, c, d)
    r.update(RL_clades=a + b, RL_A73=a, RB_clades=c + d, RB_A73=c,
             RL_dropped_no_trna=dropped[1], RB_dropped_no_trna=dropped[0])
    return r


def collapse_low_support(tree, thr):
    t = copy.deepcopy(tree)
    n = 0
    while True:
        weak = [cl for cl in t.get_nonterminals() if cl is not t.root and cl.confidence is not None and cl.confidence < thr]
        if not weak:
            return t, n
        t.collapse(weak[0]); n += 1


def all_edge_rootings(tree_data, state, per, rule):
    """Root the (unrooted) analysis-tip tree on every edge in turn; return one row per root position."""
    base = copy.deepcopy(tree_data)
    # with a bifurcating root, the root's two child branches are one edge of the unrooted tree: keep the first only
    skip = {id(base.root.clades[1])} if len(base.root.clades) == 2 else set()
    idx = [i for i, cl in enumerate(base.find_clades()) if cl is not base.root and id(cl) not in skip]
    rows = []
    for i in idx:
        t = copy.deepcopy(base)
        cand = list(t.find_clades())[i]
        lab = cand.name if cand.is_terminal() else f"internal:{len(cand.get_terminals())}tips"
        t.root_with_outgroup(cand)
        r = clade_test(maximal_clades(t, state), per, rule)
        rows.append(dict(edge=i, outgroup=lab, RL_clades=r["RL_clades"], RL_A73=r["RL_A73"], RB_clades=r["RB_clades"],
                         RB_A73=r["RB_A73"], p_two_sided=r["p_two_sided"], sample_OR=r["sample_OR"]))
    return pd.DataFrame(rows)


def main(prefix):
    tax, rc, g, per = load()
    tree = Phylo.read(TREE, "newick")
    tips = [x.name for x in tree.get_terminals()]
    miss = [a for a in tips if a not in tax]
    if miss:
        raise ValueError(f"tree tips without GTDB taxonomy: {miss[:3]}")
    bac = {a for a in tips if tax[a]["c"] == CLASS}
    fams = Counter(tax[a]["f"] for a in bac)
    if len(bac) != 233:
        raise ValueError(f"{len(bac)} {CLASS} tips, expected 233 (Figure S1B)")
    called = {a for a in bac if is_good(rc, a)}                       # route call trusted
    data = {a for a in called if a in per.index}                       # + tRNA-Gln discriminator call
    state = {a: int(rc.loc[a, "routes"] == "NONE") for a in data}
    state_called = {a: int(rc.loc[a, "routes"] == "NONE") for a in called}
    if any((rc.loc[a, "routeless"] == 1) != bool(s) for a, s in state.items()):
        raise ValueError("routes == 'NONE' disagrees with the routeless flag")

    # ---------------- genome-level and locus-level counts (not independent)
    def glevel(accs):
        rl = [a for a in accs if state_all[a] == 1]; rb = [a for a in accs if state_all[a] == 0]
        A = lambda xs, thr: int(sum(per.loc[a, "fracA"] > thr for a in xs))
        return dict(RL_genomes=len(rl), RL_A73_majority=A(rl, 0.5), RL_A73_any=A(rl, 0),
                    RB_genomes=len(rb), RB_A73_majority=A(rb, 0.5), RB_A73_any=A(rb, 0),
                    fisher_majority=fisher(A(rl, 0.5), len(rl) - A(rl, 0.5), A(rb, 0.5), len(rb) - A(rb, 0.5)),
                    RL_loci=int(per.loc[rl, "n_loci"].sum()), RL_A73_loci=int(per.loc[rl, "n_A"].sum()),
                    RB_loci=int(per.loc[rb, "n_loci"].sum()), RB_A73_loci=int(per.loc[rb, "n_A"].sum()))
    fam_all = {a for a in rc.index if rc.loc[a, "group"] == "BAC" and is_good(rc, a) and a in per.index}
    state_all = {a: int(rc.loc[a, "routes"] == "NONE") for a in fam_all | data}
    hal = {a for a in fam_all if rc.loc[a, "genus"] in HAL}
    nonhal = fam_all - hal
    genome_level = dict(tree_tips=glevel(sorted(data)), study_set_all=glevel(sorted(fam_all)),
                        study_set_excl_Halobacteriovorax=glevel(sorted(nonhal)))
    halres = glevel(sorted(hal))
    halres["route_bearing_routes"] = dict(Counter(rc.loc[a, "routes"] for a in hal if state_all[a] == 0))
    halres["by_genus"] = {gname: glevel(sorted(a for a in hal if rc.loc[a, "genus"] == gname)) for gname in HAL}

    # ---------------- primary
    t_stem = rooted_subtree(tree, bac, "stem")
    cl_primary = maximal_clades(t_stem, state)
    prim = clade_test(cl_primary, per, "majority_strict")

    rows = []
    order = sorted(cl_primary, key=lambda x: min(tips.index(a) for a in x[1]))
    for i, (s, tt, node) in enumerate(order):
        f = per.loc[tt, "fracA"].values
        gen = Counter(tax[a]["g"][3:] for a in tt)
        rows.append(dict(clade_id=f"BV{i + 1:02d}", route_state="route-less" if s == 1 else "route-bearing",
                         n_genomes=len(tt), n_loci=int(per.loc[tt, "n_loci"].sum()),
                         n_A73_loci=int(per.loc[tt, "n_A"].sum()), n_G73_loci=int(per.loc[tt, "n_G"].sum()),
                         n_other_loci=int(per.loc[tt, "n_other"].sum()),
                         n_A73_genomes=int((f > 0.5).sum()), n_tied_genomes=int((f == 0.5).sum()),
                         mean_genome_A73_fraction=round(float(np.mean(f)), 4),
                         majority_A73=bool(RULES["majority_strict"](f)), majority_A73_ties_count=bool(RULES["majority_ties_count"](f)),
                         any_A73=bool(RULES["any_A73"](f)), all_A73=bool(RULES["all_A73"](f)),
                         SH_support=("" if node.is_terminal() or node.confidence is None else node.confidence),
                         routes=";".join(f"{k}:{v}" for k, v in sorted(Counter(rc.loc[a, "routes"] for a in tt).items())),
                         genera=";".join(f"{k}:{v}" for k, v in gen.most_common()),
                         genomes=";".join(tt),
                         genome_N73=";".join(f"{a}:{'/'.join(g[g.acc == a].N73)}" for a in tt)))
    ct = pd.DataFrame(rows)
    ct.to_csv(f"{prefix}_clades.tsv", sep="\t", index=False)
    # consistency: the table reproduces the test
    chk = ct.groupby("route_state").majority_A73.agg(["size", "sum"])
    if (int(chk.loc["route-less", "sum"]), int(chk.loc["route-less", "size"]), int(chk.loc["route-bearing", "sum"]),
            int(chk.loc["route-bearing", "size"])) != (prim["RL_A73"], prim["RL_clades"], prim["RB_A73"], prim["RB_clades"]):
        raise RuntimeError("clade table does not reproduce the primary counts")

    # ---------------- variants
    var = []

    def add(name, rooting, tips_rule, rule, r, note=""):
        var.append(dict(variant=name, rooting=rooting, tips=tips_rule, rule=rule, RL_A73=r["RL_A73"], RL_clades=r["RL_clades"],
                        RB_A73=r["RB_A73"], RB_clades=r["RB_clades"], sample_OR=r["sample_OR"],
                        cond_MLE_OR=r.get("cond_MLE_OR", ""), cond_OR_95CI=r.get("cond_OR_95CI", ""),
                        p_two_sided=r["p_two_sided"], RL_dropped_no_trna=r["RL_dropped_no_trna"],
                        RB_dropped_no_trna=r["RB_dropped_no_trna"], note=note))
    trees = dict(stem=t_stem, midpoint_full=rooted_subtree(tree, bac, "midpoint_full"),
                 midpoint_class=rooted_subtree(tree, bac, "midpoint_class"))
    t_data_mid = prune_to(t_stem, set(data)); t_data_mid.root_at_midpoint()
    trees["midpoint_analysis_tips"] = t_data_mid
    for rooting, tr in trees.items():
        cl = maximal_clades(tr, state)
        for rule in RULES:
            add(f"{rooting}|{rule}", rooting, "tRNA-data tips", rule, clade_test(cl, per, rule),
                "PRIMARY" if (rooting, rule) == ("stem", "majority_strict") else "")
    # clades formed on all route-called tips; A73 scored on tips with tRNA data
    t_called_mid = prune_to(t_stem, set(called)); t_called_mid.root_at_midpoint()
    trees_called = {k: v for k, v in trees.items() if k != "midpoint_analysis_tips"}
    trees_called["midpoint_route_called_tips"] = t_called_mid
    for rooting, tr in trees_called.items():
        cl = maximal_clades(tr, state_called)
        for rule in ("majority_strict", "any_A73"):
            add(f"{rooting}|{rule}|clades_on_route_called_tips", rooting, "route-called tips (clades); tRNA-data tips (A73)",
                rule, clade_test(cl, per, rule, scored=data))
    # GatDE-like-only genomes dropped
    gatde = {a for a in data if rc.loc[a, "routes"] == "GatDE"}
    st2 = {a: s for a, s in state.items() if a not in gatde}
    for rule in ("majority_strict", "any_A73"):
        add(f"stem|{rule}|drop_GatDE_like_only", "stem", f"tRNA-data tips minus {len(gatde)} GatDE-like-only", rule,
            clade_test(maximal_clades(t_stem, st2), per, rule))
    # weak nodes collapsed
    t_col, ncol = collapse_low_support(prune_to(t_stem, set(data)), 0.7)
    for rule in ("majority_strict", "any_A73"):
        add(f"stem|{rule}|SH<0.7_collapsed", "stem", "tRNA-data tips", rule, clade_test(maximal_clades(t_col, state), per, rule),
            f"{ncol} internal nodes with SH < 0.7 collapsed")
    vt = pd.DataFrame(var)
    vt.to_csv(f"{prefix}_variants.tsv", sep="\t", index=False)

    # ---------------- every root position
    t_data = prune_to(t_stem, set(data))
    er = {}
    for rule in ("majority_strict", "any_A73"):
        d = all_edge_rootings(t_data, state, per, rule)
        d.insert(0, "rule", rule)
        er[rule] = d
    edf = pd.concat(er.values(), ignore_index=True)
    edf.to_csv(f"{prefix}_rootings.tsv", sep="\t", index=False)
    edge_summary = {rule: dict(n_root_positions=int(len(d)),
                               p_min=float(d.p_two_sided.min()), p_median=float(d.p_two_sided.median()),
                               p_max=float(d.p_two_sided.max()), n_p_lt_0_05=int((d.p_two_sided < 0.05).sum()),
                               combos=d.groupby(["RL_A73", "RL_clades", "RB_A73", "RB_clades"]).size()
                               .rename("n").reset_index().assign(key=lambda x: x.RL_A73.astype(str) + "/" + x.RL_clades.astype(str)
                                                                 + " vs " + x.RB_A73.astype(str) + "/" + x.RB_clades.astype(str))
                               .set_index("key").n.astype(int).to_dict())
                    for rule, d in er.items()}

    summ = dict(
        inputs=dict(tree=TREE, taxonomy=TAX, route_calls=ROUTES, trna_features=TRNA),
        tree=dict(n_tips=len(tips), class_tips=len(bac), class_families=dict(fams),
                  class_tips_route_called=len(called), analysis_tips=len(data),
                  analysis_tips_routeless=int(sum(state.values())), analysis_tips_route_bearing=int(len(state) - sum(state.values())),
                  analysis_routes=dict(Counter(rc.loc[a, "routes"] for a in data)),
                  route_called_without_trna=len(called - data),
                  genomes_with_2plus_loci=[a for a in sorted(data) if per.loc[a, "n_loci"] > 1]),
        primary=dict(definition="stem-rooted Bacteriovoracia subtree, tips with tRNA-Gln data, maximal route-less / route-bearing "
                                "clades, clade majority-A73 = mean per-genome A73 fraction > 0.5, two-sided Fisher", **prim),
        variants=vt.to_dict(orient="records"),
        every_root_position=edge_summary,
        genome_level=genome_level,
        halobacteriovorax=halres,
        notes_claim=dict(text="majority-A73 in 10/20 route-less clades vs 2/19 route-bearing (Fisher OR 8.5, p = 0.014)",
                         recomputed_p_for_10_20_vs_2_19=fisher(10, 10, 2, 17)),
    )
    json.dump(summ, open(f"{prefix}_summary.json", "w"), indent=1, default=str)
    print(json.dumps(dict(primary=prim, every_root_position=edge_summary), indent=1, default=str))
    print(vt[["variant", "RL_A73", "RL_clades", "RB_A73", "RB_clades", "sample_OR", "p_two_sided", "note"]].to_string())
    print(json.dumps(dict(genome_level=genome_level, halobacteriovorax=halres), indent=1, default=str))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
