#!/usr/bin/env python3
"""Fig 1b data prep: circular layout of the GTDB r226 bac120 species tree with per-tip
route status, and the maximal Dollo loss clades recomputed with the exact algorithm (pipeline/gtdb_census_final.py,
pipeline/metrsl_tree_test.py) so they can be drawn and cross-checked against the tables.

Tip state: 1 = HQ and final == 'routeless'; 0 = HQ and final in {bearing, bearing_rescued}; None otherwise.
Loss clade = maximal clade with no route-bearing tip and >= 1 route-less tip. Tier: 'isolate' (contains a route-less
isolate), 'multi' (>= 2 route-less HQ tips), 'single'.
Ring category per tip: figstyle.ring_category(ring_route, final) with the routes_fig1b.tsv.gz (GatB cross-hits dropped; bacterial
GatDE-like pair labelled) joined to census_final.tsv.gz (all GTDB reps, any quality).

Inputs : data/genomics/census_gtdb/census_final.tsv.gz, data/genomics/census_gtdb/routes_fig1b.tsv.gz, data/genomics/census_gtdb/tree/bac120_r226.tree.gz
Outputs: $CACHE/gtdb_tree/{tips.tsv.gz, segments.npz, loss_clades.tsv, phylum_runs.tsv, summary.json}
Layout: tips ladderized (Bio.Phylo ladderize), angular coordinate t in [0,1) by tip order, radius = root-to-node
branch-length distance."""
import os, sys, gzip, json, collections
import numpy as np, pandas as pd
from Bio import Phylo
sys.setrecursionlimit(200000)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import GEN, CACHE, ring_category

OUT = f"{CACHE}/gtdb_tree"
os.makedirs(OUT, exist_ok=True)
cols = ["acc", "hq", "final", "routes", "isolate", "domain", "phylum", "class", "order", "family", "genus", "genome_size"]
c = pd.read_csv(f"{GEN}/census_gtdb/census_final.tsv.gz", sep="\t", usecols=cols, low_memory=False)
c["key"] = np.where(c.acc.str.startswith("GCF"), "RS_", "GB_") + c.acc
rr = pd.read_csv(f"{GEN}/census_gtdb/routes_fig1b.tsv.gz", sep="\t", usecols=["acc", "ring_route"])
if rr.acc.duplicated().any() or set(c.acc) - set(rr.acc):
    raise ValueError("routes_fig1b.tsv.gz does not cover the census one-to-one")
c = c.merge(rr, on="acc", how="left")
c["rcat"] = [ring_category(r, f) for r, f in zip(c.ring_route, c.final)]
c["gatde_like_only"] = c.ring_route == "GatDE-like(bact)"
info = c.set_index("key")
if not info.index.is_unique:
    raise ValueError("duplicate accessions in census_final.tsv.gz")
print(len(c), "census rows", flush=True)

t = Phylo.read(gzip.open(f"{GEN}/census_gtdb/tree/bac120_r226.tree.gz", "rt"), "newick")
t.ladderize()
tips = t.get_terminals()
N = len(tips)
missing = [x.name for x in tips if x.name not in info.index]
if missing:
    print(f"WARNING {len(missing)} tree tips not in the census (drawn as unknown): {missing[:5]}", flush=True)
print(N, "tips", flush=True)

# ---- node indexing, depth, parent
nodes = list(t.find_clades(order="preorder"))
idx = {id(n): i for i, n in enumerate(nodes)}
parent = np.full(len(nodes), -1, dtype=np.int64)
depth = np.zeros(len(nodes))
for n in nodes:
    i = idx[id(n)]
    for ch in n.clades:
        j = idx[id(ch)]
        parent[j] = i
        depth[j] = depth[i] + (ch.branch_length or 0.0)
tip_rank = {id(x): k for k, x in enumerate(tips)}
tpos = np.zeros(len(nodes)); tmin = np.zeros(len(nodes)); tmax = np.zeros(len(nodes))
for n in reversed(nodes):                       # reverse preorder = children before parents
    i = idx[id(n)]
    if n.is_terminal():
        tpos[i] = tmin[i] = tmax[i] = (tip_rank[id(n)] + 0.5) / N
    else:
        ch = [idx[id(x)] for x in n.clades]
        tmin[i] = tpos[ch[0]]; tmax[i] = tpos[ch[-1]]
        tpos[i] = 0.5 * (tmin[i] + tmax[i])
radial = np.array([(tpos[j], depth[parent[j]], depth[j]) for j in range(len(nodes)) if parent[j] >= 0])
inner = [idx[id(n)] for n in nodes if not n.is_terminal()]
arcs = np.array([(depth[i], tmin[i], tmax[i]) for i in inner])
np.savez_compressed(f"{OUT}/segments.npz", radial=radial, arcs=arcs, max_depth=depth.max())
print("segments", radial.shape, arcs.shape, "max depth", round(depth.max(), 3), flush=True)

# ---- tip table + states
def state(key):
    if key not in info.index:
        return None
    r = info.loc[key]
    if not bool(r.hq):
        return None
    if r.final == "routeless":
        return 1
    if r.final in ("bearing", "bearing_rescued"):
        return 0
    return None

rows = []
st = {}
for x in tips:
    k = x.name
    s = state(k); st[id(x)] = s
    if k in info.index:
        r = info.loc[k]
        rows.append(dict(key=k, acc=r.acc, t=tpos[idx[id(x)]], r=depth[idx[id(x)]], rcat=r["rcat"], hq=bool(r["hq"]),
                         final=r.final, isolate=bool(r.isolate), phylum=r.phylum, family=r.family, genus=r.genus,
                         state=s))
    else:
        rows.append(dict(key=k, acc=k[3:], t=tpos[idx[id(x)]], r=depth[idx[id(x)]], rcat="unknown", hq=False,
                         final="not_in_census", isolate=False, phylum="", family="", genus="", state=None))
tt = pd.DataFrame(rows)

# ---- loss clades (algorithm)
al = {}
for n in reversed(nodes):
    if n.is_terminal():
        s = st[id(n)]; al[id(n)] = (s != 0, s == 1)
    else:
        al[id(n)] = (all(al[id(ch)][0] for ch in n.clades), any(al[id(ch)][1] for ch in n.clades))
lc_rows = []
tip_clade = {}
for n in nodes:
    a, b = al[id(n)]
    i = idx[id(n)]
    if not (a and b):
        continue
    if parent[i] >= 0 and al[id(nodes[parent[i]])][0]:
        continue
    cid = f"L{len(lc_rows):03d}"
    term = n.get_terminals()
    rl = [x for x in term if st[id(x)] == 1]
    rlk = [x.name for x in rl]
    for x in term:
        tip_clade[x.name] = cid
    sub = info.loc[[k for k in rlk]]
    iso = int(sub.isolate.astype(bool).sum())
    tier = "isolate" if iso > 0 else ("multi" if len(rl) >= 2 else "single")
    ts = np.array([tpos[idx[id(x)]] for x in rl])
    fam = collections.Counter(sub.family).most_common(1)[0][0]
    lc_rows.append(dict(clade_id=cid, tier=tier, n_tips=len(term), n_routeless=len(rl), n_isolates=iso,
                        t_min=tmin[i] if not n.is_terminal() else tpos[i], t_max=tmax[i] if not n.is_terminal() else tpos[i],
                        t_mid=float(np.mean(ts)), r_mrca=depth[i], phylum=collections.Counter(sub.phylum).most_common(1)[0][0],
                        family=fam, genera=";".join(sorted({g[3:] for g in sub.genus}))[:150],
                        routeless_accs=";".join(sub.acc)))
lc = pd.DataFrame(lc_rows)
tt["clade_id"] = tt.key.map(tip_clade).fillna("")
lc.to_csv(f"{OUT}/loss_clades.tsv", sep="\t", index=False)
tt.to_csv(f"{OUT}/tips.tsv.gz", sep="\t", index=False)

# ---- phylum runs (contiguous blocks of tips in layout order)
runs = []
ph = tt.phylum.values
start = 0
for k in range(1, N + 1):
    if k == N or ph[k] != ph[start]:
        runs.append(dict(phylum=ph[start], i0=start, i1=k - 1, n=k - start,
                         n_routeless=int((tt.state.values[start:k] == 1).sum())))
        start = k
pr = pd.DataFrame(runs)
pr.to_csv(f"{OUT}/phylum_runs.tsv", sep="\t", index=False)

summ = dict(n_tips=N, n_missing_in_census=len(missing), n_loss_clades=len(lc),
            tiers=lc.tier.value_counts().to_dict(), n_ge2=int((lc.n_routeless >= 2).sum()),
            n_with_isolate=int((lc.n_isolates >= 1).sum()), n_routeless_tips=int((tt.state == 1).sum()),
            n_hq_bearing_tips=int((tt.state == 0).sum()), cat_counts=tt.rcat.value_counts().to_dict())
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
print("done")
