#!/usr/bin/env python3
"""Where did each loss clade's MetRS-L come from? (convergence of route loss)

MetRS-L gene tree over all 3,058 carriers (one MetRS-L per genome; metrsl_gene_tree.sh: MAFFT, trimAl -gt 0.5,
FastTree LG+G). For each loss clade with MetRS-L, the nearest MetRS-L outside the clade by patristic distance (unrooted, so no
rooting assumption) and its host: same family as the clade, another family of the same phylum, or another phylum. Also the
k = 5 nearest outside the clade, and whether the nearest is one of the clade's own sister genomes.

Usage: python -I convergence_metrsl_hosts.py <tree.nwk> <headers.tsv> <paths_clades.tsv> <out_prefix>
"""
import gzip, json, os, sys
from collections import Counter
import numpy as np
import pandas as pd
from Bio import Phylo

DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))   # data bundle root
GEN = os.path.join(DATA, "genomics")
K = 5


def patristic(tree):
    tips = tree.get_terminals()
    idx = {t: i for i, t in enumerate(tips)}
    n = len(tips)
    depth = {}
    for cl in tree.find_clades(order="preorder"):
        if cl is tree.root:
            depth[cl] = 0.0
        for ch in cl.clades:
            depth[ch] = depth[cl] + (ch.branch_length or 0.0)
    under = {}
    for cl in tree.find_clades(order="postorder"):
        under[cl] = [idx[cl]] if cl.is_terminal() else [i for ch in cl.clades for i in under[ch]]
    td = np.array([depth[t] for t in tips])
    D = np.zeros((n, n))
    for cl in tree.find_clades(order="postorder"):
        if cl.is_terminal():
            continue
        groups = [np.array(under[ch]) for ch in cl.clades]
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ga, gb = groups[a], groups[b]
                blk = td[ga][:, None] + td[gb][None, :] - 2 * depth[cl]
                D[np.ix_(ga, gb)] = blk
                D[np.ix_(gb, ga)] = blk.T
    return [t.name for t in tips], D


def main(nwk, headers, paths, prefix):
    tree = Phylo.read(nwk, "newick")
    names, D = patristic(tree)
    if len(names) != 3058 or len(set(names)) != 3058:
        raise ValueError(f"tree: {len(names)} tips ({len(set(names))} unique), expected 3,058")
    h = pd.read_csv(headers, sep="\t", header=None, names=["acc", "status", "family", "genus"]).set_index("acc")
    cen = pd.read_csv(f"{GEN}/census_gtdb/metrsl_per_genome.tsv.gz", sep="\t",
                      usecols=["acc", "phylum", "class", "order", "family", "genus", "final", "hq"]).set_index("acc")
    miss = [a for a in names if a not in cen.index]
    if miss:
        raise ValueError(f"tree tips missing from the census: {miss[:3]}")
    tax = cen.loc[names].copy()
    nun = int(tax.family.isna().sum())
    print(f"tips without GTDB taxonomy in the census (labelled unassigned): {nun}")
    for col in ("phylum", "class", "order", "family", "genus"):
        tax[col] = tax[col].fillna(col[0] + "__unassigned")
    pos = {a: i for i, a in enumerate(names)}
    mem = pd.read_csv(f"{GEN}/scan/clade_members.tsv", sep="\t")
    pc = pd.read_csv(paths, sep="\t")
    rows = []
    for c in pc.itertuples():
        m = mem[mem.clade_id == c.clade_id]
        cla = [a for a in m[m.side == "clade"].acc if a in pos]
        sis = set(m[m.side == "sister"].acc)
        if not cla:
            continue
        ci = np.array([pos[a] for a in cla])
        out = np.ones(len(names), bool); out[ci] = False
        d = D[np.ix_(ci, np.where(out)[0])].min(axis=0)          # distance from the clade's nearest MetRS-L to every outside tip
        oi = np.where(out)[0]
        order = oi[np.argsort(d)][:K]
        fam, phy = "f__" + c.family, "p__" + c.phylum
        near = tax.iloc[order]
        cat = lambda r: ("unassigned" if r.family == "f__unassigned" else "same family" if r.family == fam else
                         "same phylum" if r.phylum == phy else "other phylum")
        cats = [cat(r) for r in near.itertuples()]
        rows.append(dict(clade_id=c.clade_id, tier=c.tier, phylum=c.phylum, family=c.family, sister_route=c.sister_route,
                         metrsl_pattern=c.metrsl_pattern, subtype=c.subtype, n_clade_metrsl=len(cla),
                         nearest=names[order[0]], nearest_dist=round(float(np.sort(d)[0]), 4),
                         nearest_phylum=near.phylum.iloc[0].replace("p__", ""), nearest_family=near.family.iloc[0].replace("f__", ""),
                         nearest_status=near.final.iloc[0], nearest_is_sister=names[order[0]] in sis,
                         nearest_category=cats[0], k5_categories=";".join(cats),
                         k5_majority=Counter(cats).most_common(1)[0][0],
                         k5_families=";".join(f.replace("f__", "") for f in near.family)))
    t = pd.DataFrame(rows)
    t.to_csv(f"{prefix}_clades.tsv", sep="\t", index=False)
    # global: does each MetRS-L's nearest neighbour share its host family / phylum?
    Dn = D + np.diag(np.full(len(names), np.inf))
    nn = Dn.argmin(axis=1)
    same_fam = (tax.family.values == tax.family.values[nn]); same_phy = (tax.phylum.values == tax.phylum.values[nn])
    rel = t[t.tier.isin(["isolate", "multi"])]
    summ = dict(n_tips=len(names), nn_same_family=round(float(same_fam.mean()), 3), nn_same_phylum=round(float(same_phy.mean()), 3),
                reliable=dict(n=int(len(rel)), nearest_category=dict(Counter(rel.nearest_category)),
                              by_path={f"{r}|{p}": dict(Counter(g.nearest_category)) for (r, p), g in rel.groupby(["sister_route", "metrsl_pattern"])},
                              nearest_is_sister=int(rel.nearest_is_sister.sum())),
                single=dict(n=int((t.tier == "single").sum()), nearest_category=dict(Counter(t[t.tier == "single"].nearest_category))))
    json.dump(summ, open(f"{prefix}_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
