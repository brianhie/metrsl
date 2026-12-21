"""Route-less HQ species per family vs the number expected if route loss were an artefact of MAG incompleteness.
Used by the Fig 2D family filter and Extended Data Fig 2G . Figure-side port of the 
analysis/routeless_vs_incompleteness.py (2026-12-08): recomputed here from the census tables, then compared with
its routeless_vs_incompleteness.tsv and _summary.json by reference_mismatches() (the panels stop on any difference).

Null model: every species carries its route(s), and a MAG is called route-less when all of its route loci fall in the part of
the genome that was not assembled or binned. Species: HQ bacteria with final in {routeless, bearing, bearing_rescued}. For a MAG
(NCBI genome category 'derived from metagenome' or 'derived from single cell') with CheckM2 completeness c (%) and k detected
routes (GlnRS, GatCAB, GatDE; k = number of '+' in `routes` plus 1), P(called route-less) = (1 - c/100)^k. Route-less species
and the rescued genomes (routes NONE) count as k = 1, the choice that gives the largest expectation. Isolates (non-MAG): P = 0.
Expected route-less species of a family = sum of P over all its HQ species, route-less included. Test: one-sided Poisson
P(X >= observed | expected); Benjamini-Hochberg over every family with an HQ bacterial species (no route-less species: P = 1)."""
import json, os
from functools import lru_cache
import numpy as np, pandas as pd
from scipy.stats import poisson
import data as D

MAG = ("derived from metagenome", "derived from single cell")
FINALS = ("routeless", "bearing", "bearing_rescued")
FIG2D_MIN_RL = 8          # Fig 2D families: >= this many route-less HQ species AND more route-less species than expected
Q_SIG = 0.05              # BH q threshold drawn as "significant" in ED2G
COLS_INT = ["hq_species", "hq_species_metrsl", "routeless", "routeless_metrsl", "routeless_mag"]
COLS_FLOAT = ["expected", "obs_over_exp", "poisson_p", "bh_q"]


def bh(p):
    """Benjamini-Hochberg adjusted p-values (the same as statsmodels multipletests(p, method='fdr_bh')[1])."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


@lru_cache(None)
def species():
    """One row per HQ bacterial species representative with a route verdict: metrsl, mag, k, p_artifact."""
    c = D.census()
    m = pd.read_csv(D.PATHS["metrsl_per_genome"], sep="\t", usecols=["acc", "metrsl"], low_memory=False)
    c = c.merge(m, on="acc", how="left", validate="one_to_one")
    c = c[c.hq & (c.domain == "d__Bacteria") & c.final.isin(FINALS)].copy()
    if c.metrsl.isna().any():
        raise ValueError(f"{int(c.metrsl.isna().sum())} HQ bacterial genomes lack a MetRS-L call")
    c["metrsl"] = c.metrsl.astype(bool)
    if c.checkm2_completeness.isna().any() or (c.checkm2_completeness < 90).any():
        raise ValueError("HQ genomes with missing or < 90% CheckM2 completeness")
    known = c.routes.notna() & c.routes.ne("NONE")
    if ((c.final == "routeless") & known).any():
        raise ValueError("route-less genomes with a route call")
    c["mag"] = c.ncbi_genome_category.isin(MAG)
    c["k"] = np.where(known, c.routes.fillna("").str.count(r"\+") + 1, 1)
    c["p_artifact"] = np.where(c.mag, (1 - c.checkm2_completeness / 100.0) ** c.k, 0.0)
    return c


@lru_cache(None)
def families():
    """Per family (every family with an HQ bacterial species): counts, expected route-less species, obs/exp, Poisson p, BH q."""
    c = species()
    rows = []
    for fam, x in c.groupby("family"):
        rl = x[x.final == "routeless"]
        rows.append(dict(family=fam[3:], phylum=x.phylum.iloc[0][3:], hq_species=len(x), hq_species_metrsl=int(x.metrsl.sum()),
                         routeless=len(rl), routeless_metrsl=int(rl.metrsl.sum()), routeless_mag=int(rl.mag.sum()),
                         expected=float(x.p_artifact.sum())))
    t = pd.DataFrame(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        t["obs_over_exp"] = t.routeless / t.expected
    t["poisson_p"] = np.where(t.routeless > 0, poisson.sf(t.routeless - 1, t.expected), 1.0)
    t["bh_q"] = bh(t.poisson_p)
    t["frac_metrsl"] = np.where(t.routeless > 0, t.routeless_metrsl / t.routeless.where(t.routeless > 0, 1), np.nan)
    return t


def fig2d_rule(t=None):
    """Families with >= FIG2D_MIN_RL route-less HQ species, split into kept (observed > expected) and dropped; most route-less first."""
    t = families() if t is None else t
    big = t[t.routeless >= FIG2D_MIN_RL].sort_values(["routeless", "family"], ascending=[False, True])
    return big[big.routeless > big.expected], big[big.routeless <= big.expected]


def summary(t=None):
    """the summary JSON, recomputed with the same definitions and rounding (compared exactly)."""
    t = families() if t is None else t
    s, rl = {}, t[t.routeless > 0]
    s["families_hq"] = len(t)
    s["families_with_routeless"] = len(rl)
    s["routeless_total"] = int(t.routeless.sum())
    s["expected_total"] = round(float(t.expected.sum()), 1)
    sig = t[t.bh_q < Q_SIG].sort_values("poisson_p")
    s["significant_q05"] = [dict(family=r.family, routeless=int(r.routeless), routeless_metrsl=int(r.routeless_metrsl),
                                 expected=round(r.expected, 2), q=float(f"{r.bh_q:.2g}")) for r in sig.itertuples()]
    s["significant_min_frac_metrsl"] = round(float((sig.routeless_metrsl / sig.routeless).min()), 2)
    nom = rl[rl.routeless_metrsl == 0]
    best = nom.sort_values("poisson_p").iloc[0]
    s["no_metrsl_routeless_families"] = len(nom)
    s["no_metrsl_min_p"] = dict(family=best.family, routeless=int(best.routeless), expected=round(best.expected, 2),
                                p=round(float(best.poisson_p), 3), q=round(float(best.bh_q), 2))
    f0 = t[t.hq_species_metrsl == 0]
    s["families_without_metrsl"] = dict(n=len(f0), routeless=int(f0.routeless.sum()), expected=round(float(f0.expected.sum()), 1),
                                        ratio=round(float(f0.routeless.sum() / f0.expected.sum()), 2))
    f1 = t[t.hq_species_metrsl > 0]
    s["families_with_metrsl"] = dict(n=len(f1), routeless=int(f1.routeless.sum()), expected=round(float(f1.expected.sum()), 1),
                                     ratio=round(float(f1.routeless.sum() / f1.expected.sum()), 2))
    for k in (3, 4):
        x = rl[rl.routeless >= k]
        up = x[x.obs_over_exp > 1]
        s[f"routeless_ge{k}"] = dict(families=len(x), above=len(up),
                                    above_without_metrsl_majority=up[up.routeless_metrsl * 2 <= up.routeless].family.tolist())
    kept, dropped = fig2d_rule(t)
    s["fig2d_rule"] = dict(min_routeless=FIG2D_MIN_RL, families_ge8=len(kept) + len(dropped), kept=kept.family.tolist(),
                           dropped=dropped.family.tolist())
    return s


def reference_mismatches(t=None):
    """Differences from the reference files (empty list = identical): the per-family TSV (families with a route-less
    species; integer columns exact, float columns equal at the TSV's printed precision, 6 significant digits, i.e. relative
    difference <= 5e-6) and every value of the summary JSON (exact, same rounding)."""
    t = families() if t is None else t
    ref = pd.read_csv(D.PATHS["incompleteness_ref"], sep="\t")
    mine = t[t.routeless > 0].set_index("family")
    bad = []
    if set(ref.family) != set(mine.index):
        bad.append(f"family sets differ: only in TSV {sorted(set(ref.family) - set(mine.index))[:5]}, only here "
                   f"{sorted(set(mine.index) - set(ref.family))[:5]}")
    for r in ref.itertuples():
        if r.family not in mine.index:
            continue
        m = mine.loc[r.family]
        for col in COLS_INT:
            if int(getattr(r, col)) != int(m[col]):
                bad.append(f"{r.family} {col}: TSV {getattr(r, col)} vs {m[col]}")
        for col in COLS_FLOAT:
            if float(f"{float(m[col]):.6g}") != float(getattr(r, col)):
                bad.append(f"{r.family} {col}: TSV {getattr(r, col)!r} vs {float(m[col]):.10g}")
    js = json.load(open(D.PATHS["incompleteness_ref_summary"]))
    s = summary(t)
    for k in sorted(set(js) | set(s)):
        if js.get(k) != s.get(k):
            bad.append(f"summary {k}: JSON {js.get(k)!r} vs {s.get(k)!r}")
    return bad
