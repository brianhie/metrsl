#!/usr/bin/env python3
"""Route-less HQ species per family vs the number expected if route loss were an artefact of MAG incompleteness.

Used (i) to show only families whose
route-less count is above this expectation in Fig 2D and (ii) to add the per-family comparison as an Extended Data
control.

Null model: every species carries its route(s), and a MAG is called route-less when all of its route loci fall in the
part of the genome that was not assembled or binned. For an HQ MAG species with CheckM2 completeness c and k detected
routes (GlnRS, GatCAB, GatDE), P(called route-less) = (1 - c)^k. Route-less species and the 8 rescued genomes
('bearing_rescued') count as k = 1, the choice that gives the largest expectation. Isolates (non-MAG) count as complete
(P = 0). Expected route-less species in a family = sum of P over all its HQ bacterial species, route-less and
route-bearing.

Test: one-sided Poisson P(X >= observed | expected) per family; Benjamini-Hochberg over every family with an HQ
bacterial species (families with no route-less species have P = 1).

Usage: python routeless_vs_incompleteness.py out.tsv [summary.json]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson
from statsmodels.stats.multitest import multipletests

L = os.path.join(os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")), "genomics", "census_gtdb")
MAG = ["derived from metagenome", "derived from single cell"]


def load():
    c = pd.read_csv(f"{L}/census_final.tsv.gz", sep="\t", low_memory=False)
    m = pd.read_csv(f"{L}/metrsl_per_genome.tsv.gz", sep="\t", low_memory=False, usecols=["acc", "metrsl"])
    c = c.merge(m, on="acc", how="left", validate="one_to_one")
    c = c[(c.hq == True) & (c.domain == "d__Bacteria") & c.final.isin(["routeless", "bearing", "bearing_rescued"])].copy()
    if c.metrsl.isna().any():
        raise SystemExit(f"{c.metrsl.isna().sum()} genomes lack a MetRS-L call")
    if c.checkm2_completeness.isna().any() or (c.checkm2_completeness < 90).any():
        raise SystemExit("HQ genomes with missing or < 90% CheckM2 completeness")
    rl = c.final == "routeless"
    known = c.routes.notna() & c.routes.ne("NONE")
    if (rl & known).any():
        raise SystemExit("route-less genomes with a route call")
    c["mag"] = c.ncbi_genome_category.isin(MAG)
    c["k"] = np.where(known, c.routes.fillna("").str.count(r"\+") + 1, 1)
    c["p_artifact"] = np.where(c.mag, (1 - c.checkm2_completeness / 100.0) ** c.k, 0.0)
    return c


def per_family(c):
    sv = pd.read_csv(f"{L}/ce_species/species_verdicts.tsv", sep="\t")
    rows = []
    for fam, x in c.groupby("family"):
        rl, b = x[x.final == "routeless"], x[x.final != "routeless"]
        v = sv[sv.family == fam].verdict
        rows.append(dict(
            family=fam[3:], phylum=x.phylum.iloc[0][3:], hq_species=len(x), hq_species_metrsl=int(x.metrsl.sum()),
            routeless=len(rl), routeless_metrsl=int(rl.metrsl.sum()), routeless_mag=int(rl.mag.sum()),
            bearing=len(b), bearing_metrsl=int(b.metrsl.sum()),
            bearing_routes="; ".join(f"{k} {n}" for k, n in b.routes.fillna("NA").value_counts().items()),
            expected=x.p_artifact.sum(),
            # Fig 2E check, route-less species without MetRS-L only: conspecific genomes checked / with a route
            nometrsl_conspecific_checked=len(v), nometrsl_conspecific_with_route=int(v.str.startswith("artifact").sum())))
    t = pd.DataFrame(rows)
    t["obs_over_exp"] = t.routeless / t.expected
    t["poisson_p"] = np.where(t.routeless > 0, poisson.sf(t.routeless - 1, t.expected), 1.0)
    t["bh_q"] = multipletests(t.poisson_p, method="fdr_bh")[1]
    return t


def summary(t):
    s, rl = {}, t[t.routeless > 0]
    s["families_hq"] = len(t)
    s["families_with_routeless"] = len(rl)
    s["routeless_total"] = int(t.routeless.sum())
    s["expected_total"] = round(float(t.expected.sum()), 1)
    sig = t[t.bh_q < 0.05].sort_values("poisson_p")
    s["significant_q05"] = [dict(family=r.family, routeless=int(r.routeless), routeless_metrsl=int(r.routeless_metrsl),
                                 expected=round(r.expected, 2), q=float(f"{r.bh_q:.2g}")) for r in sig.itertuples()]
    s["significant_min_frac_metrsl"] = round(float((sig.routeless_metrsl / sig.routeless).min()), 2)
    nom = rl[rl.routeless_metrsl == 0]
    best = nom.sort_values("poisson_p").iloc[0]
    s["no_metrsl_routeless_families"] = len(nom)
    s["no_metrsl_min_p"] = dict(family=best.family, routeless=int(best.routeless), expected=round(best.expected, 2),
                                p=round(float(best.poisson_p), 3), q=round(float(best.bh_q), 2))
    f0 = t[t.hq_species_metrsl == 0]
    s["families_without_metrsl"] = dict(n=len(f0), routeless=int(f0.routeless.sum()),
                                        expected=round(float(f0.expected.sum()), 1),
                                        ratio=round(float(f0.routeless.sum() / f0.expected.sum()), 2))
    f1 = t[t.hq_species_metrsl > 0]
    s["families_with_metrsl"] = dict(n=len(f1), routeless=int(f1.routeless.sum()),
                                     expected=round(float(f1.expected.sum()), 1),
                                     ratio=round(float(f1.routeless.sum() / f1.expected.sum()), 2))
    for k in (3, 4):
        x = rl[rl.routeless >= k]
        up = x[x.obs_over_exp > 1]
        s[f"routeless_ge{k}"] = dict(families=len(x), above=len(up),
                                    above_without_metrsl_majority=up[up.routeless_metrsl * 2 <= up.routeless].family.tolist())
    big = rl[rl.routeless >= 8]
    s["fig2d_rule"] = dict(min_routeless=8, families_ge8=len(big),
                           kept=big[big.obs_over_exp > 1].sort_values("routeless", ascending=False).family.tolist(),
                           dropped=big[big.obs_over_exp <= 1].sort_values("routeless", ascending=False).family.tolist())
    return s


def main():
    t = per_family(load())
    s = summary(t)
    out = t[t.routeless > 0].sort_values(["routeless", "family"], ascending=[False, True])
    out.to_csv(sys.argv[1], sep="\t", index=False, float_format="%.6g")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as fh:
            json.dump(s, fh, indent=1)
    pd.set_option("display.width", 250)
    cols = ["family", "phylum", "hq_species", "routeless", "routeless_metrsl", "routeless_mag", "bearing_metrsl",
            "expected", "obs_over_exp", "poisson_p", "bh_q"]
    print(out[out.routeless >= 3][cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
