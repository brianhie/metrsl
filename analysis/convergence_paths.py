#!/usr/bin/env python3
"""Convergence of route loss.

Per loss clade (scan clades: clade genomes and their nearest route-bearing sister genomes, `genomics/scan/clade_members.tsv`):
  - the route the sister uses just before the loss: GlnRS only, GatCAB only, or both (GatDE-like pairs noted separately),
    from the census route calls of the sister's high-quality route-bearing genomes (`routes_fig1b.tsv.gz`), by majority, with
    the fraction of sister genomes that agree;
  - MetRS-L in clade / sister (the presence rule, >= 50% of genomes: mL_routeless / mL_sister >= 0.5);
  - MetRS-L subtype of the clade's carriers (one MetRS-L per genome, `profile/metrsl/gtdb_metrsl.faa`; KMSKS-type: KMSK[ST] and
    no K[AS]SS; KASSS-type: K[AS]SS and no KMSK[ST]; the rule of metrsl_subtypes.py, as in Fig 3E).
Reliable = audited tiers (>= 1 cultured isolate or >= 2 route-less genomes): the raw 'isolate' tier minus the single clade whose
only 'isolate' is the uncultured E. escacola (GCF_002464935.1), as in Figs 1D and 2. Raises if that does not give 59.

Usage: python -I convergence_paths.py <out_prefix>   (writes <out_prefix>_clades.tsv and <out_prefix>_summary.json)
"""
import gzip, json, os, re, sys
from collections import Counter
import pandas as pd

DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))   # data bundle root
GEN = os.path.join(DATA, "genomics")
UNCULTURED_ISOLATE = "GCF_002464935.1"


def route_class(r):
    s = set(r.split("+")) - {"NONE"}
    g, c, e = "GlnRS" in s, "GatCAB" in s, "GatDE" in s
    if g and c:
        return "both"
    if g:
        return "GlnRS"
    if c:
        return "GatCAB"
    if e:
        return "GatDE-like only"
    return "none"


def subtypes(fa):
    out, h, sq = {}, None, []

    def flush():
        if h is None:
            return
        f_ = h.split("|")
        if len(f_) != 4:
            raise ValueError(f"{fa}: header {h!r} is not acc|status|family|genus")
        q = "".join(sq)
        km, ka = bool(re.search(r"KMSK[ST]", q)), bool(re.search(r"K[AS]SS", q))
        out[f_[0]] = "KMSKS" if km and not ka else "KASSS" if ka and not km else "neither"
    for line in open(fa):
        line = line.rstrip()
        if line.startswith(">"):
            flush(); h, sq = line[1:], []
        else:
            sq.append(line)
    flush()
    return out


def main(prefix):
    cl = pd.read_csv(f"{GEN}/scan/clades.tsv", sep="\t")
    mem = pd.read_csv(f"{GEN}/scan/clade_members.tsv", sep="\t")
    with gzip.open(f"{GEN}/census_gtdb/routes_fig1b.tsv.gz", "rt") as f:
        rt = pd.read_csv(f, sep="\t").set_index("acc")
    st = subtypes(f"{GEN}/profile/metrsl/gtdb_metrsl.faa")
    if len(cl) != 324:
        raise ValueError(f"clades.tsv: {len(cl)} clades, expected 324")
    one_uncult = (cl.reliab == "isolate") & (cl.n_routeless == 1) & (cl.example.str.split(";").str[0] == UNCULTURED_ISOLATE)
    if one_uncult.sum() != 1:
        raise ValueError("expected exactly one raw-isolate clade resting on the uncultured E. escacola genome")
    cl["tier"] = cl.reliab.where(~one_uncult, "single")
    rows = []
    for c in cl.itertuples():
        m = mem[mem.clade_id == c.clade_id]
        sis, cla = m[m.side == "sister"].acc.tolist(), m[m.side == "clade"].acc.tolist()
        miss = [a for a in sis + cla if a not in rt.index]
        if miss:
            raise ValueError(f"{c.clade_id}: genomes missing from routes_fig1b: {miss[:3]}")
        bad = [a for a in sis if rt.loc[a, "final"] not in ("bearing", "bearing_rescued")]
        if bad:
            raise ValueError(f"{c.clade_id}: sister genomes not route-bearing: {bad[:3]}")
        bad = [a for a in cla if rt.loc[a, "final"] != "routeless"]
        if bad:
            raise ValueError(f"{c.clade_id}: clade genomes not route-less: {bad[:3]}")
        if len(sis) != c.n_sister_bearing or len(cla) != c.n_routeless:
            raise ValueError(f"{c.clade_id}: member counts differ from clades.tsv")
        sc = Counter(route_class(rt.loc[a, "routes"]) for a in sis)
        top, ntop = sc.most_common(1)[0]
        stc = Counter(st[a] for a in cla if a in st)
        rows.append(dict(clade_id=c.clade_id, tier=c.tier, phylum=c.phylum.replace("p__", ""), family=c.family.replace("f__", ""),
                         genera=c.genera, n_routeless=c.n_routeless, n_sister=len(sis),
                         sister_route=top, sister_route_agree=round(ntop / len(sis), 3),
                         sister_route_counts=";".join(f"{k}:{v}" for k, v in sorted(sc.items())),
                         sister_gatde=sum("GatDE" in rt.loc[a, "routes"] for a in sis),
                         metrsl_clade=c.mL_routeless >= 0.5, metrsl_sister=c.mL_sister >= 0.5,
                         mL_routeless=c.mL_routeless, mL_sister=c.mL_sister,
                         subtype=("+".join(sorted(k for k in stc if k != "neither")) or ("neither" if stc else "none")),
                         subtype_counts=";".join(f"{k}:{v}" for k, v in sorted(stc.items())), example=c.example))
    t = pd.DataFrame(rows)
    t["metrsl_pattern"] = [("clade+" if a else "clade-") + "/" + ("sister+" if b else "sister-") for a, b in zip(t.metrsl_clade, t.metrsl_sister)]
    t.to_csv(f"{prefix}_clades.tsv", sep="\t", index=False)
    rel = t[t.tier.isin(["isolate", "multi"])]
    if len(rel) != 59:
        raise ValueError(f"{len(rel)} audited reliable clades, expected 59")

    def summ(x):
        return dict(n=int(len(x)), phyla=int(x.phylum.nunique()), families=int(x.family.nunique()),
                    sister_route=dict(Counter(x.sister_route)),
                    sister_route_by_phylum={p: dict(Counter(g.sister_route)) for p, g in x.groupby("phylum")},
                    sister_route_agree_median=float(x.sister_route_agree.median()),
                    sister_route_agree_lt1=int((x.sister_route_agree < 1).sum()),
                    metrsl_pattern=dict(Counter(x.metrsl_pattern)),
                    subtype=dict(Counter(x.subtype)),
                    subtype_by_phylum={p: dict(Counter(g.subtype)) for p, g in x.groupby("phylum")},
                    route_x_pattern={f"{r}|{p}": int(n) for (r, p), n in Counter(zip(x.sister_route, x.metrsl_pattern)).items()})
    out = dict(reliable=summ(rel), single=summ(t[t.tier == "single"]), all=summ(t))
    json.dump(out, open(f"{prefix}_summary.json", "w"), indent=1)
    print(json.dumps(out["reliable"], indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
