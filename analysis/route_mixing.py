"""Route mixing within taxa (GTDB r226 HQ bacterial species representatives, census of Fig 1).
For families and genera with >= MIN route-bearing species: does the taxon hold both GatCAB-only and GlnRS-only species, and
route-less ones? Robust variant: >= 2 species of each class. Usage: python -I route_mixing.py <out_prefix>"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "src"))
import pandas as pd
import data as D

out = sys.argv[1]
c = D.census()
hq = c[c.hq & (c.domain == "d__Bacteria")].copy()
print("routes values:", hq.routes.value_counts().head(12).to_dict())
def cls(r, f):
    if f == "routeless":
        return "routeless"
    s = set(str(r).split("+")) if isinstance(r, str) else set()
    s = {x.strip() for x in s}
    g, a = "GlnRS" in s, "GatCAB" in s
    return "both" if g and a else "GlnRS" if g else "GatCAB" if a else "other"
hq["rc"] = [cls(r, f) for r, f in zip(hq.routes, hq.final)]
print("route classes:", hq.rc.value_counts().to_dict())
bad = set(hq[hq.rc == "other"].routes) - {"NONE", "GatDE"}   # NONE but not verified route-less, or GatDE-like only
if bad:
    raise ValueError(f"unclassified route strings: {bad}")
res = {}
rows = []
for rank in ("family", "genus"):
    tab = hq.groupby(rank).rc.value_counts().unstack(fill_value=0)
    for k in ("GatCAB", "GlnRS", "both", "routeless", "other"):
        if k not in tab:
            tab[k] = 0
    tab["bearing"] = tab.GatCAB + tab.GlnRS + tab.both
    r = {}
    for mn in (5, 10):
        t = tab[tab.bearing >= mn]
        mix1 = (t.GatCAB >= 1) & (t.GlnRS >= 1)
        mix2 = (t.GatCAB >= 2) & (t.GlnRS >= 2)
        r[f"min{mn}"] = dict(n_taxa=int(len(t)), GatCAB_and_GlnRS_only=int(mix1.sum()), GatCAB_and_GlnRS_only_ge2=int(mix2.sum()),
                             with_routeless=int((t.routeless >= 1).sum()),
                             mixed_ge2_with_routeless=int((mix2 & (t.routeless >= 1)).sum()))
    res[rank] = r
    tt = tab[tab.bearing >= 5].reset_index().rename(columns={rank: "taxon"}); tt.insert(0, "rank", rank)   # the taxa the summary counts
    rows.append(tt)
pd.concat(rows).to_csv(f"{out}_taxa.tsv", sep="\t", index=False)
res["route_classes"] = hq.rc.value_counts().to_dict()
json.dump(res, open(f"{out}_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
