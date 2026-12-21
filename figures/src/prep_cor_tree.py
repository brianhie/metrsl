#!/usr/bin/env python3
"""Fig 2E prep: family-level cladogram of Coriobacteriia from the GTDB r226 bac120 species tree.

The panel asks whether MetRS-L was present before the route losses. This script only reads the tree and the census:
1. Tips -> GTDB class / family (census_final.tsv.gz, all species representatives; tip key RS_/GB_ + accession).
2. Coriobacteriia = MRCA of all c__Coriobacteriia tips; monophyly checked (foreign tips under it counted, not assumed zero).
3. Each Coriobacteriia family: MRCA of its tips, foreign tips under that MRCA (monophyly), support of the MRCA (the tree's
   internal labels), depth.
4. Family-level tree: the Coriobacteriia subtree with every monophyletic family collapsed to one leaf (non-monophyletic
   families stop the run: the cladogram would need a different construction). The outgroup is the sister of the
   Coriobacteriia MRCA (its tips' classes recorded).
5. The question: do the MetRS-L-carrying families form one clade? MRCA of the union of their tips and the
   families under it (exclusive or not), with support.
6. Per-family counts as Fig 2F/2E: HQ species with a verified route call (final in routeless/bearing/bearing_rescued),
   route-bearing with MetRS-L k/n, route-less with MetRS-L k/n (metrsl_per_genome.tsv.gz, relaxed call `metrsl`).
Inputs : data/genomics/census_gtdb/{census_final.tsv.gz, metrsl_per_genome.tsv.gz, tree/bac120_r226.tree.gz}
Outputs: $CACHE/cor_tree/{family_tree.nwk, families.tsv, summary.json}"""
import os, sys, gzip, json, re
import numpy as np, pandas as pd
from Bio import Phylo
from Bio.Phylo.BaseTree import Clade, Tree
sys.setrecursionlimit(200000)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import CACHE
import data as D

OUT = f"{CACHE}/cor_tree"
os.makedirs(OUT, exist_ok=True)
CLASS = "c__Coriobacteriia"
METRSL_FAMS = ["f__Coriobacteriaceae", "f__Eggerthellaceae", "f__Atopobiaceae", "f__QAMH01", "f__UMGS124"]   # list

cen = D.census()
cen = cen.assign(key=np.where(cen.acc.str.startswith("GCF"), "RS_", "GB_") + cen.acc).set_index("key")
if not cen.index.is_unique:
    raise ValueError("duplicate tip keys in the census")
t = Phylo.read(gzip.open(D.PATHS["gtdb_tree"], "rt"), "newick")
nodes = list(t.find_clades(order="preorder"))
idx = {id(n): i for i, n in enumerate(nodes)}
N = len(nodes)
parent = np.full(N, -1, dtype=np.int64)
for n in nodes:
    for ch in n.clades:
        parent[idx[id(ch)]] = idx[id(n)]
is_tip = np.array([n.is_terminal() for n in nodes])
tip_names = [n.name for n in nodes]
miss = [n.name for n in nodes if n.is_terminal() and n.name not in cen.index]
if miss:     # no taxonomy: counted as foreign wherever they fall, so a Coriobacteriia family with one of them under it stops the run
    print(f"WARNING {len(miss)} tree tips are not in the census, e.g. {miss[:5]}", flush=True)
known = set(cen.index)
cls = np.array([cen.at[nm, "class"] if tip and nm in known else "" for nm, tip in zip(tip_names, is_tip)], dtype=object)
fam = np.array([cen.at[nm, "family"] if tip and nm in known else "" for nm, tip in zip(tip_names, is_tip)], dtype=object)
phy = np.array([cen.at[nm, "phylum"] if tip and nm in known else "" for nm, tip in zip(tip_names, is_tip)], dtype=object)
order_rev = np.arange(N)[::-1]                       # preorder reversed: children before parents


def below(mask):
    """Number of marked tips below each node."""
    c = mask.astype(np.int64).copy()
    for i in order_rev:
        p = parent[i]
        if p >= 0:
            c[p] += c[i]
    return c


ntips = below(is_tip)


def mrca(mask):
    """Deepest node holding every marked tip: the node with count == total and the fewest tips below."""
    c = below(mask)
    tot = int(mask.sum())
    cand = np.where(c == tot)[0]
    return int(cand[np.argmin(ntips[cand])]), tot


def support(i):
    """Node support: the confidence label, or for GTDB-decorated nodes ('100:o__Coriobacteriales') the number before the taxon."""
    n = nodes[i]
    if n.confidence is not None:
        return float(n.confidence)
    mm = re.match(r"^\s*(\d+(?:\.\d+)?):", str(n.name or ""))
    return float(mm.group(1)) if mm else None


def taxon(i):
    mm = re.match(r"^\s*(?:\d+(?:\.\d+)?:)?\s*((?:[a-z]__[^;]+)(?:;\s*[a-z]__[^;]+)*)\s*$", str(nodes[i].name or ""))
    return mm.group(1) if mm and not nodes[i].is_terminal() else None


def fams_under(i):
    sub = [j for j in _subtree(i) if is_tip[j]]
    return pd.Series([fam[j] for j in sub]).value_counts().to_dict()


def _subtree(i):
    out, stack = [], [nodes[i]]
    while stack:
        n = stack.pop(); out.append(idx[id(n)]); stack.extend(n.clades)
    return out


cor_mask = is_tip & (cls == CLASS)
ci, n_cor = mrca(cor_mask)
cor_foreign = int(ntips[ci] - n_cor)
print(f"{CLASS}: {n_cor} tips, MRCA holds {ntips[ci]} tips ({cor_foreign} foreign), support {support(ci)}", flush=True)
if cor_foreign:
    raise ValueError(f"{CLASS} is not monophyletic in the tree ({cor_foreign} foreign tips under its MRCA)")
families = sorted(set(fam[cor_mask]))
frows, fnode = [], {}
for f in families:
    fi, nf = mrca(is_tip & (fam == f))
    foreign = int(ntips[fi] - nf)
    frows.append(dict(family=f, tips=nf, mrca_tips=int(ntips[fi]), foreign_tips=foreign, monophyletic=foreign == 0, support=support(fi)))
    fnode[f] = fi
    print(f"  {f}: {nf} tips, foreign {foreign}, support {support(fi)}", flush=True)
bad = [r["family"] for r in frows if not r["monophyletic"]]
if bad:
    raise ValueError(f"non-monophyletic Coriobacteriia families {bad}: the family cladogram needs another construction")

# family-level tree: collapse each family MRCA to a leaf; drop unary nodes
fam_at = {v: k for k, v in fnode.items()}


def build(n, depth0):
    i = idx[id(n)]
    if i in fam_at:
        return Clade(branch_length=0.0, name=fam_at[i].replace("f__", ""))
    kids = [build(ch, 0.0) for ch in n.clades]
    kids = [k for k in kids if k is not None]
    if not kids:
        raise ValueError("a Coriobacteriia tip outside every family MRCA")
    if len(kids) == 1:
        return kids[0]
    c = Clade(branch_length=0.0, clades=kids)
    c.confidence = support(i)
    if taxon(i):
        decor.append(dict(taxon=taxon(i), support=support(i), families=sorted(fams_under(i))))
    return c


decor = []
fam_tree = build(nodes[ci], 0.0)
fam_tree.confidence = support(ci)
# outgroup: the sister of the Coriobacteriia MRCA
pi = int(parent[ci])
sis = [idx[id(ch)] for ch in nodes[pi].clades if idx[id(ch)] != ci]
sis_tips = [j for s in sis for j in _subtree(s) if is_tip[j]]
sis_cls = pd.Series([cls[j] for j in sis_tips]).value_counts().to_dict()
sis_phy = pd.Series([phy[j] for j in sis_tips]).value_counts().to_dict()
print("sister of Coriobacteriia:", sis_cls, flush=True)
root = Clade(branch_length=0.0, clades=[Clade(branch_length=0.0, name="OUTGROUP"), fam_tree])
root.confidence = support(pi)
Phylo.write(Tree(root=root, rooted=True), f"{OUT}/family_tree.nwk", "newick")

# MetRS-L-carrying families: one clade?
mk = is_tip & np.isin(fam, METRSL_FAMS)
mi, nm = mrca(mk)
under = fams_under(mi)
extra = {k: v for k, v in under.items() if k not in METRSL_FAMS}
excl = not extra and set(under) == set(METRSL_FAMS)
print(f"MetRS-L families MRCA: {ntips[mi]} tips, families {under}, exclusive {excl}, support {support(mi)}", flush=True)
ordr = np.array([cen.at[nm, "order"] if tip and nm in known else "" for nm, tip in zip(tip_names, is_tip)], dtype=object)
clade_tips = [j for j in _subtree(mi) if is_tip[j]]
clade_orders = pd.Series([ordr[j] for j in clade_tips]).value_counts().to_dict()
cor_orders = pd.Series(ordr[cor_mask]).value_counts().to_dict()
order_of_family = {f: sorted(set(ordr[is_tip & (fam == f)])) for f in families}
in_clade = {f for f in under}
print("orders in the MetRS-L clade:", clade_orders, "| orders in Coriobacteriia:", cor_orders, flush=True)
print("node names: class MRCA", repr(nodes[ci].name), "clade MRCA", repr(nodes[mi].name), "parent", repr(nodes[pi].name) if False else "", flush=True)
# every smaller grouping that is a clade (for the description): pairs/triples of the five that have an exclusive MRCA
sub_clades = []
import itertools
for r in range(2, len(METRSL_FAMS)):
    for comb in itertools.combinations(METRSL_FAMS, r):
        j, n_ = mrca(is_tip & np.isin(fam, list(comb)))
        if int(ntips[j]) == n_:
            sub_clades.append(dict(families=[x.replace("f__", "") for x in comb], support=support(j)))

# per-family counts (as Fig 2F): HQ species with a verified route call
m = D.metrsl_pg()
hq = m[m.hq & m.final.isin(["routeless", "bearing", "bearing_rescued"])].copy()
hq["rl"] = hq.final == "routeless"
rows = []
for f in families:
    x = hq[hq.family == f]
    r0, r1 = x[~x.rl], x[x.rl]
    rows.append(dict(family=f.replace("f__", ""), gtdb_species=int((fam == f).sum()), hq_called=int(len(x)),
                     bearing_metrsl=int(r0.metrsl.sum()), bearing=int(len(r0)), routeless_metrsl=int(r1.metrsl.sum()), routeless=int(len(r1)),
                     metrsl_family=f in METRSL_FAMS, in_metrsl_clade=f in in_clade, order=";".join(order_of_family[f])))
ft = pd.DataFrame(rows).merge(pd.DataFrame(frows).assign(family=lambda d: d.family.str.replace("f__", "")), on="family")
ft.to_csv(f"{OUT}/families.tsv", sep="\t", index=False)
act = hq[(hq.phylum == "p__Actinomycetota") & (hq["class"] != CLASS) & ~hq.rl]
summ = dict(class_tips=n_cor, class_support=support(ci), class_monophyletic=True,
            families=len(families), families_monophyletic=True,
            outgroup=dict(classes=sis_cls, phyla=sis_phy, tips=len(sis_tips), support_of_joint_node=support(pi)),
            metrsl_families=[x.replace("f__", "") for x in METRSL_FAMS],
            metrsl_families_mrca=dict(tips=int(ntips[mi]), families={k.replace("f__", ""): int(v) for k, v in under.items()},
                                      exclusive=bool(excl), other_families={k.replace("f__", ""): int(v) for k, v in extra.items()},
                                      support=support(mi)),
            metrsl_family_subclades=sub_clades,
            clade_orders={k: int(v) for k, v in clade_orders.items()}, class_orders={k: int(v) for k, v in cor_orders.items()},
            node_names=dict(class_mrca=nodes[ci].name, clade_mrca=nodes[mi].name, class_parent=nodes[pi].name),
            decorated_nodes=decor, family_mrca_labels={f.replace("f__", ""): nodes[fnode[f]].name for f in families},
            pooled=dict(in_clade_bearing=[int(ft[ft.in_metrsl_clade].bearing_metrsl.sum()), int(ft[ft.in_metrsl_clade].bearing.sum())],
                        in_clade_routeless=[int(ft[ft.in_metrsl_clade].routeless_metrsl.sum()), int(ft[ft.in_metrsl_clade].routeless.sum())],
                        outside_bearing=[int(ft[~ft.in_metrsl_clade].bearing_metrsl.sum()), int(ft[~ft.in_metrsl_clade].bearing.sum())],
                        outside_routeless=[int(ft[~ft.in_metrsl_clade].routeless_metrsl.sum()), int(ft[~ft.in_metrsl_clade].routeless.sum())]),
            other_actinomycetota_bearing=[int(act.metrsl.sum()), int(len(act))],
            newick=open(f"{OUT}/family_tree.nwk").read().strip())
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1), flush=True)
