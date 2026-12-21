"""MetRS-L versus the route a genome uses (GTDB r226 HQ bacterial species representatives that carry a route).

Route class from the census `routes` string ('+'-joined): GatCAB-only, GlnRS-only, both (GlnRS + GatCAB); GatDE-like calls are
ignored (GatDE-only and NONE genomes are excluded). MetRS-L: `metrsl` of the per-genome table (the Fig 2D call).

Tests whether MetRS-L avoids GlnRS within taxa:
  - pooled frequency per route class;
  - Mantel-Haenszel odds ratio (MetRS-L ~ GlnRS-containing vs GatCAB-only), stratified by family and by genus, with the CMH
    chi-square (1 df, no continuity correction); strata need >= 1 genome on each side and >= 1 MetRS-L carrier;
  - per-stratum sign test: in how many strata is the MetRS-L fraction higher in GatCAB-only than in GlnRS-containing genomes
    (ties dropped; two-sided binomial p), for all informative strata and for strata with >= 3 genomes per side.
Also: AsnRS (census AsnRS_strong) in GatCAB-only genomes with and without MetRS-L (is GatCAB kept for Asn-tRNA?), and in the\nroute-less HQ bacteria.

Usage: python -I metrsl_route_exclusivity.py <out_prefix>     (writes <out_prefix>_strata.tsv and <out_prefix>_summary.json)
"""
import os, sys, json
from math import comb
import numpy as np, pandas as pd
from scipy.stats import chi2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "src"))
import data as D

from figstyle import GEN


def route_class(r):
    s = set(str(r).split("+"))
    g, a = "GlnRS" in s, "GatCAB" in s
    return "both" if g and a else "GlnRS" if g else "GatCAB" if a else None


def binom2(k, n):
    """Two-sided exact binomial p (p = 0.5)."""
    if n == 0:
        return float("nan")
    lo = min(k, n - k)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2 ** n))


def mh(strata):
    """strata: list of (a, b, c, d) = (exposed carriers, exposed non-carriers, unexposed carriers, unexposed non-carriers);
    exposed = GlnRS-containing. Returns MH OR, CMH chi-square, p."""
    num = den = 0.0; o = e = v = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        num += a * d / n; den += b * c / n
        r1, r0, c1 = a + b, c + d, a + c
        o += a; e += r1 * c1 / n
        if n > 1:
            v += r1 * r0 * c1 * (n - c1) / (n * n * (n - 1))
    x2 = (o - e) ** 2 / v
    return num / den, x2, float(chi2.sf(x2, 1))


def main(out):
    c = D.census()
    hq = c[c.hq & (c.domain == "d__Bacteria") & (c.final == "bearing")].copy()
    hq["rc"] = hq.routes.map(route_class)
    print(f"route-bearing HQ bacteria: {len(hq):,}; no GlnRS/GatCAB call (GatDE-like only): {int(hq.rc.isna().sum())}")
    hq = hq[hq.rc.notna()]
    m = D.metrsl_pg().set_index("acc")
    miss = set(hq.acc) - set(m.index)
    if miss:
        raise ValueError(f"{len(miss)} genomes missing from the MetRS-L table, e.g. {sorted(miss)[:3]}")
    hq["mL"] = hq.acc.map(m.metrsl).astype(bool)
    cm = pd.read_csv(f"{GEN}/census_gtdb/census_merged.tsv.gz", sep="\t", usecols=["acc", "AsnRS_strong"]).set_index("acc")
    hq["asnrs"] = hq.acc.map(cm.AsnRS_strong)
    if hq.asnrs.isna().any():
        raise ValueError(f"{int(hq.asnrs.isna().sum())} genomes without an AsnRS call")
    hq["asnrs"] = hq.asnrs.astype(float) > 0

    res = {"n_genomes": int(len(hq))}
    res["by_route"] = {k: [int(g.mL.sum()), int(len(g))] for k, g in hq.groupby("rc")}
    hq["glnrs"] = hq.rc.isin(["GlnRS", "both"])
    rows = []
    for rank in ("family", "genus"):
        strata, sign = [], {"all": [0, 0, 0], "ge3": [0, 0, 0]}
        for tax, g in hq.groupby(rank):
            e, u = g[g.glnrs], g[~g.glnrs]
            if len(e) == 0 or len(u) == 0 or g.mL.sum() == 0:
                continue
            a, b = int(e.mL.sum()), int((~e.mL).sum()); cc, d = int(u.mL.sum()), int((~u.mL).sum())
            strata.append((a, b, cc, d))
            fe, fu = a / len(e), cc / len(u)
            s = 0 if fu > fe else 1 if fe > fu else 2           # 0: higher with GatCAB-only; 1: higher with GlnRS; 2: tie
            sign["all"][s] += 1
            if len(e) >= 3 and len(u) >= 3:
                sign["ge3"][s] += 1
            rows.append(dict(rank=rank, taxon=tax, glnrs_carriers=a, glnrs_n=len(e), gatcab_only_carriers=cc, gatcab_only_n=len(u)))
        orr, x2, p = mh(strata)
        A = np.array(strata).sum(0)
        res[rank] = dict(n_strata=len(strata), pooled_table=[[int(A[0]), int(A[1])], [int(A[2]), int(A[3])]],
                         pooled_frac_glnrs=float(A[0] / (A[0] + A[1])), pooled_frac_gatcab_only=float(A[2] / (A[2] + A[3])),
                         mh_or=float(orr), cmh_chi2=float(x2), cmh_p=p,
                         sign={k: dict(higher_gatcab_only=v[0], higher_glnrs=v[1], tied=v[2], p=binom2(v[0], v[0] + v[1]))
                               for k, v in sign.items()})
    ga = hq[hq.rc == "GatCAB"]
    res["asnrs_in_gatcab_only"] = dict(metrsl=[int(ga[ga.mL].asnrs.sum()), int(ga.mL.sum())],
                                       no_metrsl=[int(ga[~ga.mL].asnrs.sum()), int((~ga.mL).sum())])
    rl = c[c.hq & (c.domain == "d__Bacteria") & (c.final == "routeless")].copy()
    rl["mL"] = rl.acc.map(m.metrsl).astype(bool)
    rl["asnrs"] = rl.acc.map(cm.AsnRS_strong)
    if rl.asnrs.isna().any():
        raise ValueError(f"{int(rl.asnrs.isna().sum())} route-less genomes without an AsnRS call")
    rl["asnrs"] = rl.asnrs.astype(float) > 0
    res["asnrs_in_routeless"] = dict(metrsl=[int(rl[rl.mL].asnrs.sum()), int(rl.mL.sum())],
                                     no_metrsl=[int(rl[~rl.mL].asnrs.sum()), int((~rl.mL).sum())])
    pd.DataFrame(rows).to_csv(f"{out}_strata.tsv", sep="\t", index=False)
    json.dump(res, open(f"{out}_summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
