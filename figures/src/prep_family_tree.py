#!/usr/bin/env python3
"""Family subtrees of the GTDB r226 bac120 species tree with per-tip route, MetRS-L and loss-clade annotation (heavy: parses the
136,646-tip tree). for the convergence panel (route loss from both routes within one
family).

Inputs : data/genomics/census_gtdb/tree/bac120_r226.tree.gz (internal labels 'support:taxon'), census_final, routes_fig1b, metrsl_per_genome
         (all via data.py), the recomputed loss clades (data.loss_clades_audited; audited tiers).
Outputs: $CACHE/family_trees/<family>.nwk (high-quality species representatives only; branch lengths kept; internal names = GTDB
         support) and <family>_tips.tsv (acc, route class GatCAB / GlnRS / both / route-less, metrsl, loss clade id and tier).
Usage  : python prep_family_tree.py f__UBA1242 [f__Bacteriovoracaceae ...]
"""
import gzip, os, re, sys
from Bio import Phylo
import pandas as pd
import data as D
from figstyle import CACHE

from figstyle import GEN
OUT = f"{CACHE}/family_trees"


def route_class(r, final):
    if final == "routeless":
        return "route-less"
    s = set(str(r).split("+"))
    g, c = "GlnRS" in s, "GatCAB" in s
    return "both" if g and c else "GlnRS" if g else "GatCAB" if c else "other"


def main(fams):
    os.makedirs(OUT, exist_ok=True)
    t = Phylo.read(gzip.open(f"{GEN}/census_gtdb/tree/bac120_r226.tree.gz", "rt"), "newick")
    cen = D.census().set_index("acc")
    with gzip.open(f"{GEN}/census_gtdb/routes_fig1b.tsv.gz", "rt") as f:
        rt = pd.read_csv(f, sep="\t").set_index("acc")
    ml = pd.read_csv(f"{GEN}/census_gtdb/metrsl_per_genome.tsv.gz", sep="\t", usecols=["acc", "metrsl"]).set_index("acc")
    lc = D.loss_clades_audited()
    lcid = {a: (r.clade_id, r.tier) for r in lc.itertuples() for a in r.routeless_accs.split(";")}
    for fam in fams:
        pat = re.compile(rf"(^|[:; ]){re.escape(fam)}($|[;'])")
        hits = [c for c in t.find_clades() if not c.is_terminal() and c.name and pat.search(c.name)]
        if len(hits) != 1:
            raise ValueError(f"{fam}: {len(hits)} internal nodes labelled with the family, expected 1")
        sub = hits[0]
        tips = sub.get_terminals()
        acc = {tp: re.sub(r"^(RS_|GB_)", "", tp.name) for tp in tips}
        miss = [a for a in acc.values() if a not in cen.index]
        if miss:
            raise ValueError(f"{fam}: tips missing from the census: {miss[:3]}")
        fam_c = {cen.loc[a, "family"] for a in acc.values()}
        if fam_c != {fam}:
            raise ValueError(f"{fam}: subtree tips span families {sorted(fam_c)[:5]}")
        keep = [tp for tp in tips if bool(cen.loc[acc[tp], "hq"])]
        sub_tree = Phylo.BaseTree.Tree(root=sub, rooted=True)
        for tp in tips:
            if tp not in keep:
                sub_tree.prune(tp)
        for tp in sub_tree.get_terminals():
            tp.name = re.sub(r"^(RS_|GB_)", "", tp.name)
        for c in sub_tree.find_clades():
            if not c.is_terminal():
                m = re.match(r"^'?([0-9.]+)", c.name or "")
                c.name, c.confidence = None, (float(m.group(1)) if m else None)
        rows = []
        for tp in sub_tree.get_terminals():
            a = tp.name
            fin = cen.loc[a, "final"]
            cid, tier = lcid.get(a, ("", ""))
            rows.append(dict(acc=a, genus=cen.loc[a, "genus"], final=fin, routes=rt.loc[a, "routes"], route=route_class(rt.loc[a, "routes"], fin),
                             metrsl=bool(ml.loc[a, "metrsl"]), isolate=bool(cen.loc[a, "isolate"]), loss_clade=cid, tier=tier))
        tab = pd.DataFrame(rows)
        if (tab.final == "routeless").any() and (tab[tab.final == "routeless"].loss_clade == "").any():
            raise ValueError(f"{fam}: route-less tips without a loss clade")
        Phylo.write(sub_tree, f"{OUT}/{fam}.nwk", "newick")
        tab.to_csv(f"{OUT}/{fam}_tips.tsv", sep="\t", index=False)
        print(fam, "tips (all, high-quality):", len(tips), len(tab), "routes:", tab.route.value_counts().to_dict(),
              "MetRS-L by route:", tab.groupby("route").metrsl.sum().to_dict(), "loss clades:", tab[tab.loss_clade != ""].loss_clade.nunique())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
