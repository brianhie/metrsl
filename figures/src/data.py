"""Cached, read-only loaders for every source table used by the figures (paths in one place).
This module never writes to the tables."""
import os, gzip, glob, json
from functools import lru_cache
import numpy as np, pandas as pd
from figstyle import DATA, RELEASE, GEN, CACHE

P = f"{GEN}/profile"
CEN = f"{GEN}/census_gtdb"
GTAB = f"{DATA}/genomics_tables"
GRES = f"{DATA}/genomics_results"
MRL = f"{P}/metrsl"
# inputs recomputed from public sources: S2A panel roles, S2B L. parvula RefSeq proteome structure search and fold-library
# calibration, S3A codon panel from GTDB Prodigal proteins, S4E/F six-frame ORF screen, tables with public protein ids
DF = f"{DATA}/recomputed"

PATHS = dict(
    census=f"{CEN}/census_final.tsv.gz",
    by_family=f"{CEN}/by_family_final.tsv",
    by_phylum=f"{CEN}/by_phylum_final.tsv",
    loss_clades=f"{CEN}/loss_clades_final.tsv",
    loss_clades_strict=f"{CEN}/loss_clades_final_strict.tsv",
    metrsl_loss_clades=f"{CEN}/metrsl_loss_clades.tsv",
    metrsl_per_genome=f"{CEN}/metrsl_per_genome.tsv.gz",
    gtdb_tree=f"{CEN}/tree/bac120_r226.tree.gz",
    conspecific=f"{GTAB}/metrsl_conspecific_test.tsv",
    counterexamples=f"{MRL}/counterexamples.tsv",
    metrsl_by_family=f"{GTAB}/metrsl_gtdb_by_family.tsv",
    route_calls=f"{P}/route_calls.tsv",
    route_status=f"{P}/route_status.tsv",
    iso_check=f"{GRES}/routeless_isolates_route_check.tsv",
    tc_models=f"{DATA}/core_library/db/core_lib_models.tsv",
    A_tree=f"{P}/tree/A_atopobiaceae.nwk", A_tips=f"{P}/tree/A_atopobiaceae_tips.tsv",
    A_losses=f"{P}/tree/losses_A_atopobiaceae.tsv",
    B_tree=f"{P}/tree/B_bdellovibrionota.nwk", C_tree=f"{P}/tree/C_butyrivibrio.nwk",
    B_losses=f"{P}/tree/losses_B_bdellovibrionota.tsv", C_losses=f"{P}/tree/losses_C_butyrivibrio.tsv",
    bac_loss_order=f"{GTAB}/bac_loss_order.tsv",
    gtdb_subset=f"{GEN}/meta/gtdb_r226_subset.tsv",
    amido=f"{P}/amido_domains_per_genome.tsv",
    codon=f"{DF}/s3a_codon/codon_test_by_lineage.tsv",
    codon_raw=f"{DF}/s3a_codon/codon_test_lineages.tsv", codon_panel=f"{DF}/s3a_codon/panel",
    bs_fs=f"{DF}/s2a_blastx/fsblast_summary.tsv", bs_fs_regions=f"{DF}/s2a_blastx/fsblast_regions.tsv",
    bs_roles=f"{DF}/s2a_blastx/panel_roles.tsv",
    orf_summary=f"{DF}/s4ef_orfs_v2/s4e_summary.json", orf_controls=f"{DF}/s4ef_orfs_v2/s4e_controls.tsv",
    orf_hmm=f"{DF}/s4ef_orfs_v2/hmm_route.tsv", orf_foldlib=f"{DF}/s4ef_orfs_v2/foldlib_best.tsv",
    orf_fold_numbers=f"{DF}/s4ef_orfs_v2/s4f_numbers.json",
    foldlib_calib=f"{DF}/s2b_lpar/calibration.tsv", foldlib_members=f"{GEN}/foldlib/lib_members.tsv",
    esm2_foldlib_hits=f"{DF}/s2b_lpar/foldseek/hits_foldlib_3di.tsv",
    esm2_metrics_dir=f"{DF}/s2b_lpar/metrics",
    locus=f"{GEN}/locus/locus_check.tsv", genes_dir=f"{GEN}/proteomes/genes",
    strict_fams=f"{DF}/ids/strict_profile_families_public.tsv", clade_gains=f"{P}/clade_gains.tsv",     # RefSeq labels (REPORT §10)
    gain_groups=f"{P}/gain_groups.tsv", enabler=f"{P}/enabler_gains.tsv", enabler_cross=f"{P}/enabler_cross_annot.tsv",
    core_rer=f"{P}/core_conv/rer_per_gene.tsv", core_convsub=f"{P}/core_conv/convsub_per_gene.tsv",
    targeted_rer=f"{P}/core_conv/targeted/targeted_rer.tsv", targeted_convsub=f"{P}/core_conv/targeted/targeted_convsub.tsv",
    metrsl_rer=f"{P}/core_conv/targeted/metrsl_rer.tsv",
    moon=f"{GTAB}/moonlighting_screen.tsv", moon_cn=f"{GTAB}/moonlighting_copynumber_by_lineage.tsv",
    proteome_struct=f"{DF}/s2b_lpar/proteome_structure_hits.tsv",
    complexes_dir=f"{GEN}/interact/esm2_complexes/metrics", complexes_tab=f"{GEN}/interact/complexes_ABC.tsv",
    genomewide_scan=f"{GTAB}/genomewide_sign_test.tsv",
    seg_annot=f"{MRL}/segments/segment_annotation.tsv",
    arch=f"{GTAB}/metrsl_architecture.tsv",
    pocket_np=f"{MRL}/pocket_np_metrsl_metrs.tsv", pocket_cons=f"{MRL}/pocket_conservation.tsv",
    reps_aln=f"{DF}/ids/reps_ref_public.aln",          # = the reps_ref.aln with the public id of the L. parvula MetRS reference (§9)
    neigh_dom=f"{MRL}/neighbourhood_by_domain.tsv", neigh_off=f"{MRL}/neighbourhood_by_offset.tsv",
    neigh_raw=f"{MRL}/neighbourhood_domains.tsv",
    tree_dir=f"{MRL}/tree", tree_deep_dir=f"{MRL}/tree_deep",
    # MetRS-family placement trees (verified by the, 5.1d, 5.1e): figure inputs + run table
    placement_fig=f"{MRL}/placement/figure", placement_runs=f"{MRL}/placement/robustness_table.tsv", placement_run_trees=f"{MRL}/placement/runs",
    # the no-NP control (T1_all minus the 5 NP ligases; the formats; robustness_noNP.tsv adds the T1_none.C60 run)
    placement_noNP_fig=f"{DATA}/placement_noNP/figure", placement_noNP_runs=f"{DATA}/placement_noNP/robustness_noNP.tsv",
    placement_noNP_run_trees=f"{DATA}/placement_noNP/runs",
    # the first no-NP C60 run (default -nm 1000, UFBoot not converged); superseded 2026-12-09 by the -nm 5000 rerun that runs/ now links to
    placement_noNP_superseded=f"{DATA}/placement_noNP/runs_nm1000",
    placement_aln=f"{MRL}/placement/aln", placement_noNP_aln=f"{DATA}/placement_noNP/aln",     # T1_all.afa / T1_noNP.afa (no-NP check)
    # reference for the route-loss vs MAG-incompleteness model (incompleteness.py recomputes it and must agree)
    incompleteness_ref=f"{DATA}/analysis/routeless_vs_incompleteness.tsv",
    incompleteness_ref_summary=f"{DATA}/analysis/routeless_vs_incompleteness_summary.json",
    # convergence (Fig 2F, 2026-12-18): per loss clade the sister's route and the MetRS-L pattern (convergence_paths.py), the MetRS-L
    # gene tree vs host taxonomy (convergence_metrsl_hosts.py), MetRS-L vs route within taxa (metrsl_route_exclusivity.py), route
    # mixing within taxa (route_mixing.py), and the per-family species trees (prep_family_tree.py)
    conv_clades=f"{DATA}/analysis/convergence_paths_clades.tsv",
    conv_summary=f"{DATA}/analysis/convergence_paths_summary.json",
    conv_hosts=f"{DATA}/analysis/convergence_metrsl_hosts_summary.json",
    metrsl_excl=f"{DATA}/analysis/metrsl_route_exclusivity_summary.json",
    route_mixing=f"{DATA}/analysis/route_mixing_summary.json",
    clade_members=f"{GEN}/scan/clade_members.tsv", family_trees=f"{CACHE}/family_trees",
    af2_dir=f"{GEN}/struct/af2_metrsl", pdb_ref_dir=f"{GEN}/interact/pdb_ref",
    isolate_audit=f"{GRES}/isolate_audit.tsv", isolate_audit_clades=f"{P}/mless/isolate_audit_clades.tsv",
    mless_clades=f"{GRES}/mless_clades.tsv", tree_loss_clades=f"{CACHE}/gtdb_tree/loss_clades.tsv",
    scan_audit=f"{CACHE}/scan_audit",
    conservation_sites=f"{DF}/ids/conservation_bfib_sites_public.tsv",   # experiments' conservation table with public reference ids (§9)
)

# ---- isolate audit (2026-11-28). GTDB's ncbi_genome_category 'none' (the census 'isolate' flag) admits uncultured
# genomes. A route-less genome counts as a CULTURED ISOLATE only if the audit tiers it cultured_documented or
# cultured_inferred. The audit covers every route-less genome with the raw flag (census) and the study set; route-bearing
# genomes are not audited, so route-less vs route-bearing comparisons keep the raw flag on both sides ("non-MAG").
AUDIT_TIERS = ("cultured_documented", "cultured_inferred", "uncultured_or_single_cell")
PREY_INDEP = ("axenic", "facultatively prey-independent (B. stolpii)")


def need(*keys):
    for k in keys:
        if not os.path.exists(PATHS[k]):
            raise FileNotFoundError(f"{k}: {PATHS[k]}")
    return [PATHS[k] for k in keys]


@lru_cache(None)
def census():
    cols = ["acc", "hq", "final", "strict", "routes", "isolate", "domain", "phylum", "class", "order", "family",
            "genus", "species", "genome_size", "ncbi_genome_category", "checkm2_completeness", "checkm2_contamination"]
    d = pd.read_csv(PATHS["census"], sep="\t", usecols=cols, low_memory=False)
    for c in ("hq", "isolate", "strict"):
        d[c] = d[c].astype(bool)
    return d


@lru_cache(None)
def isolate_audit():
    d = pd.read_csv(PATHS["isolate_audit"], sep="\t")
    tf = {True: True, False: False, "True": True, "False": False}
    for c in ("in_census38", "in_study47", "metrsl_uniform"):
        d[c] = d[c].map(tf)
        if d[c].isna().any():
            raise ValueError(f"isolate audit: non-boolean values in {c}")
    bad = set(d.tier) - set(AUDIT_TIERS)
    if bad or d.acc.duplicated().any():
        raise ValueError(f"isolate audit: unknown tiers {bad} or duplicated accessions")
    d["cultured"] = d.tier.str.startswith("cultured")
    d["axenic_or_prey_indep"] = d.cultured & d.culture_mode.isin(PREY_INDEP)
    return d


def cultured_accs():
    a = isolate_audit()
    return frozenset(a[a.cultured].acc)


def routeless_cultured(c):
    """Audited culture status for a census frame c: True for HQ route-less genomes with the raw isolate flag that the
    audit tiers cultured. Raises if a flagged route-less genome is missing from the audit (fail loudly, never default)."""
    rl = c.hq & (c.final == "routeless")
    a = isolate_audit().set_index("acc")
    miss = sorted(set(c[rl & c.isolate].acc) - set(a.index))
    if miss:
        raise ValueError(f"route-less isolates missing from the isolate audit: {miss[:5]}")
    return rl & c.isolate & c.acc.isin(cultured_accs())


@lru_cache(None)
def loss_clades_audited():
    """Fig 1b loss clades (recomputed on the GTDB tree by prep_gtdb_tree.py with the algorithm; full route-less
    membership) with audited culture counts. tier_raw = raw flag; tier = audited (isolate = >= 1 cultured isolate)."""
    lc = pd.read_csv(PATHS["tree_loss_clades"], sep="\t")
    cen = census().set_index("acc")
    cult = cultured_accs()
    a = isolate_audit().set_index("acc")
    ax = frozenset(a[a.axenic_or_prey_indep].index)
    mem = lc.routeless_accs.str.split(";")
    miss = sorted({x for m in mem for x in m if bool(cen.loc[x, "isolate"])} - set(a.index))
    if miss:
        raise ValueError(f"loss-clade isolates missing from the isolate audit: {miss[:5]}")
    lc["n_isolates_raw"] = mem.map(lambda m: sum(bool(cen.loc[x, "isolate"]) for x in m))
    if not (lc.n_isolates_raw == lc.n_isolates).all():
        raise ValueError("cached loss clades: raw isolate counts disagree with the census")
    lc["n_cultured"] = mem.map(lambda m: sum(x in cult for x in m))
    lc["n_axenic_or_prey_indep"] = mem.map(lambda m: sum(x in ax for x in m))
    lc["tier_raw"] = lc.tier
    lc["tier"] = np.where(lc.n_cultured > 0, "isolate", np.where(lc.n_routeless >= 2, "multi", "single"))
    return lc


def audit_l1_clades(t):
    """Add audited counts to an loss-clade table on the same (non-strict) clades (loss_clades_final bac120 rows or
    metrsl_loss_clades), matched through its first 'example' accession to the recomputed clades. Raises unless every
    row maps to exactly one clade with the same route-less count."""
    lc = loss_clades_audited().reset_index(drop=True)
    acc2 = {x: i for i, s in enumerate(lc.routeless_accs) for x in s.split(";")}
    idx = t.example.str.split(";").str[0].map(acc2)
    if idx.isna().any() or idx.duplicated().any() or len(idx) != len(lc):
        raise ValueError("loss-clade table does not map one-to-one onto the recomputed loss clades")
    m = lc.iloc[idx.astype(int).values]
    nrl = t["n_known_routeless"] if "n_known_routeless" in t else t["n_routeless"]
    if not (nrl.values == m.n_routeless.values).all():
        raise ValueError("loss-clade table: route-less counts differ from the recomputed clades")
    t = t.copy()
    for c in ("n_cultured", "n_axenic_or_prey_indep", "n_isolates_raw"):
        t[c] = m[c].values
    return t


def audit_strict_clades(t):
    """Strict-call loss clades (not recomputed here): n_cultured = n_isolates minus the uncultured audited isolates
    located through 'example'. Raises if an uncultured audited genome with the strict route-less call cannot be placed
    in exactly one clade."""
    a = isolate_audit()
    cen = census().set_index("acc")
    unc = [x for x in a[~a.cultured].acc if x in cen.index and bool(cen.loc[x, "strict"]) and cen.loc[x, "final"] == "routeless"]
    t = t.copy(); t["n_uncultured"] = 0
    for x in unc:
        hit = t.example.str.split(";").map(lambda e: x in e)
        if int(hit.sum()) != 1:
            raise ValueError(f"uncultured audited genome {x} not located in exactly one strict loss clade")
        t.loc[hit, "n_uncultured"] += 1
    t["n_cultured"] = t.n_isolates - t.n_uncultured
    return t


@lru_cache(None)
def metrsl_pg():
    d = pd.read_csv(PATHS["metrsl_per_genome"], sep="\t", low_memory=False)
    for c in ("hq", "isolate", "metrsl", "metrsl_strict"):
        d[c] = d[c].astype(bool)
    return d


@lru_cache(None)
def tsv(key, **kw):
    return pd.read_csv(PATHS[key], sep="\t", **kw)


@lru_cache(None)
def tc():
    m = tsv("tc_models")
    return dict(zip(m.model, m.cut_seq.astype(float)))


def genes(acc):
    return pd.read_csv(f"{PATHS['genes_dir']}/{acc}.tsv.gz", sep="\t")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def circmean_t(ts):
    """Circular mean of fractional positions t in [0,1)."""
    a = 2 * np.pi * np.asarray(ts)
    m = np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi)
    return m % 1.0
