#!/usr/bin/env python3
"""Fig 2b under the audited isolate definition.

the genome-wide sign-test scan (scan/scan_test.py, scan_metrsl.py, scan_controls.py)
was run over the 60 'reliable' loss clades of the raw isolate flag. The isolate audit (2026-11-28) demotes clades whose
only isolate is uncultured. This script re-runs the per-family test over the audited reliable clades with the own family
definitions (rel30 and rel50 clusterings, family ids as in the tables):
  1. replicates the 60-clade test and requires it to reproduce the source table's tables exactly (all families, all thresholds);
  2. re-runs it over the audited reliable clades (same families, same procedure, BH-FDR over tested families);
  3. does the same for the HMM-defined control unions (GatA/GatB/GatC/GlnRS/AsnA, all-clades scope) and the MetRS-L unions.
Inputs : data/genomics/scan/{clades.tsv, clade_members.tsv, mm/{rel30,rel50,all30}_clu.tsv, test_{rel30,rel50,all30_single}.tsv,
         controls_rel30.tsv, controls_rel30_proteins.tsv, protein_labels.tsv, metrsl_{rel30,rel50,all30_single}.txt},
         data/genomics/census_gtdb/metrsl_per_genome.tsv.gz (genome sizes), results/isolate_audit.tsv
Outputs: $CACHE/scan_audit/{test_rel30_audited.tsv.gz, test_rel50_audited.tsv.gz, test_all30_single_audited.tsv.gz,
         controls_audited.tsv, metrsl_union_audited.tsv, clades_audited.tsv, summary.json}
Single-MAG tier: the all30 clustering over the single-MAG clades (264 raw; the audit moves the demoted clade here)."""
import os, sys, re, json
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import GEN, CACHE
import data as D

S = f"{GEN}/scan"
OUT = f"{CACHE}/scan_audit"
os.makedirs(OUT, exist_ok=True)
THRS = {"t50": 0.5, "t1g": 1e-9, "t80": 0.8}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = q
    return np.minimum(out, 1.0)


def gsm_members(mem, gs):
    rows = []
    for cid, d in mem.groupby("clade_id"):
        cl, si = d[d.side == "clade"], d[d.side == "sister"]
        med = gs.reindex(cl.acc).median()
        sz = gs.reindex(si.acc).values
        ok = si[(sz >= 0.8 * med) & (sz <= 1.25 * med)]
        if len(ok) == 0:
            ok = si.assign(dd=np.abs(sz - med)).nsmallest(min(3, len(si)), "dd").drop(columns="dd")
        rows.append(ok.assign(side="sister_gsm"))
    return pd.concat([mem] + rows)


def family_pairs(clu, genomes, extra=frozenset()):
    """(fam id, acc) pairs with the family numbering: ids in order of first appearance among the scanned genomes.
    Genomes in 'extra' (scanned only under the audited tier) get pairs too; families seen only in them are numbered
    after the families, so the ids are unchanged."""
    fam_ids, pairs, late = {}, set(), []
    with open(clu) as f:
        for line in f:
            rep, m = line.rstrip("\n").split("\t")
            acc = m.split("|", 1)[0]
            if acc in genomes:
                pairs.add((fam_ids.setdefault(rep, len(fam_ids)), acc))
            elif acc in extra:
                late.append((rep, acc))
    for rep, acc in late:
        pairs.add((fam_ids.setdefault(rep, len(fam_ids)), acc))
    return fam_ids, pd.DataFrame(list(pairs), columns=["fam", "acc"])


def union_genomes(clu, reps):
    g = set()
    with open(clu) as f:
        for line in f:
            rep, m = line.rstrip("\n").split("\t")
            if rep in reps:
                g.add(m.split("|", 1)[0])
    return g


def family_test(pr, mem, nfam, nclades):
    nsize = mem.groupby(["clade_id", "side"]).size()
    j = pr.merge(mem, on="acc")
    cnt = j.groupby(["fam", "clade_id", "side"]).size().rename("n").reset_index()
    cnt["frac"] = cnt.n / cnt.set_index(["clade_id", "side"]).index.map(nsize).values
    wide = cnt.pivot_table(index=["fam", "clade_id"], columns="side", values="frac", fill_value=0.0)
    for c in ("clade", "sister", "sister_gsm"):
        if c not in wide.columns:
            wide[c] = 0.0
    wide = wide.reset_index()
    out = pd.DataFrame({"fam": range(nfam)})
    for tname, thr in THRS.items():
        for sis, sfx in (("sister", ""), ("sister_gsm", "_gsm")):
            a = wide.clade >= thr; b = wide[sis] >= thr
            g = wide.assign(n10=(a & ~b).astype(int), n01=(~a & b).astype(int), n11=(a & b).astype(int))
            agg = g.groupby("fam")[["n10", "n01", "n11"]].sum().reindex(range(nfam), fill_value=0)
            agg["n00"] = nclades - agg.n10 - agg.n01 - agg.n11
            k = f"{tname}{sfx}"
            for c in ("n10", "n01", "n11", "n00"):
                out[f"{c}_{k}"] = agg[c].values
            disc = (agg.n10 + agg.n01).values
            p = np.ones(nfam); idx = np.where(disc > 0)[0]; cache = {}
            for i in idx:
                key = (int(agg.n10.values[i]), int(disc[i]))
                if key not in cache:
                    cache[key] = binomtest(key[0], key[1], 0.5, alternative="two-sided").pvalue
                p[i] = cache[key]
            q = np.ones(nfam)
            if len(idx):
                q[idx] = bh(p[idx])
            out[f"p_{k}"] = p; out[f"q_{k}"] = q
    return out


def union_counts(pres, mem, clade_ids, thr):
    o = dict(n10=0, n11=0, n01=0, n00=0)
    for cid in clade_ids:
        d = mem[mem.clade_id == cid]
        a = d[d.side == "clade"].acc.isin(pres).mean() >= thr
        b = d[d.side == "sister"].acc.isin(pres).mean() >= thr
        o[{(True, False): "n10", (True, True): "n11", (False, True): "n01", (False, False): "n00"}[(a, b)]] += 1
    n = o["n10"] + o["n01"]
    o["p"] = binomtest(o["n10"], n, 0.5).pvalue if n else 1.0
    return o


def main():
    lc = pd.read_csv(f"{S}/clades.tsv", sep="\t")
    mem_all = pd.read_csv(f"{S}/clade_members.tsv", sep="\t")
    cult = D.cultured_accs()
    au = D.isolate_audit().set_index("acc")
    cen = D.census().set_index("acc")
    cl_side = mem_all[mem_all.side == "clade"]
    raw_iso = cl_side[cl_side.acc.map(lambda x: bool(cen.loc[x, "isolate"]) if x in cen.index else False)]
    miss = sorted(set(raw_iso.acc) - set(au.index))
    if miss:
        raise ValueError(f"scan clade isolates missing from the audit: {miss[:5]}")
    n_iso = raw_iso.groupby("clade_id").size().reindex(lc.clade_id, fill_value=0).values
    if not ((n_iso > 0).astype(int) == lc.isolate.values).all():
        raise ValueError("scan clades.tsv isolate flag disagrees with the census")
    n_cult = cl_side[cl_side.acc.isin(cult)].groupby("clade_id").size().reindex(lc.clade_id, fill_value=0).values
    lc["n_cultured"] = n_cult
    lc["reliab_audited"] = np.where(lc.n_cultured > 0, "isolate", np.where(lc.n_routeless >= 2, "multi", "single"))
    lc.to_csv(f"{OUT}/clades_audited.tsv", sep="\t", index=False)
    raw = lc[lc.reliab != "single"]; aud = lc[lc.reliab_audited != "single"]
    dropped = raw[~raw.clade_id.isin(aud.clade_id)]
    added = aud[~aud.clade_id.isin(raw.clade_id)]
    if len(added):
        raise ValueError(f"audit adds reliable clades (not expected): {list(added.clade_id)}")
    print(f"reliable raw {len(raw)}, audited {len(aud)}; dropped {list(dropped.clade_id)} {list(dropped.example)}", flush=True)
    gs = pd.read_csv(f"{GEN}/census_gtdb/metrsl_per_genome.tsv.gz", sep="\t", usecols=["acc", "genome_size"]).set_index("acc").genome_size
    summ = dict(reliable_raw=int(len(raw)), reliable_audited=int(len(aud)),
                dropped=[dict(clade_id=r.clade_id, example=r.example, family=r.family, genera=r.genera) for r in dropped.itertuples()],
                validation={})
    mem_raw = gsm_members(mem_all[mem_all.clade_id.isin(set(raw.clade_id))], gs)
    mem_aud = gsm_members(mem_all[mem_all.clade_id.isin(set(aud.clade_id))], gs)
    cols_cmp = [f"{c}_{t}{s}" for t in THRS for s in ("", "_gsm") for c in ("n10", "n01", "n11", "n00")]
    single_raw = lc[lc.reliab == "single"]; single_aud = lc[lc.reliab_audited == "single"]
    mem_sraw = gsm_members(mem_all[mem_all.clade_id.isin(set(single_raw.clade_id))], gs)
    mem_saud = gsm_members(mem_all[mem_all.clade_id.isin(set(single_aud.clade_id))], gs)
    pat = re.compile(r"union of MetRS-L families \[(.+?)\]: n10/n11/n01/n00 (\d+)/(\d+)/(\d+)/(\d+)")
    urows = []
    for tag, clu, m_raw, m_aud, n_raw, n_aud in (("rel30", "rel30", mem_raw, mem_aud, len(raw), len(aud)),
                                                 ("rel50", "rel50", mem_raw, mem_aud, len(raw), len(aud)),
                                                 ("all30_single", "all30", mem_sraw, mem_saud, len(single_raw), len(single_aud))):
        g_raw, g_aud = set(m_raw.acc), set(m_aud.acc)
        fam_ids, pr = family_pairs(f"{S}/mm/{clu}_clu.tsv", g_raw, frozenset(g_aud - g_raw))
        L = pd.read_csv(f"{S}/test_{tag}.tsv", sep="\t").sort_values("fam").reset_index(drop=True)
        n_l1 = len(L)
        print(f"{tag}: {n_l1} families (+{len(fam_ids) - n_l1} seen only in genomes added by the audit), {len(pr)} pairs", flush=True)
        rep_of = {v: k for k, v in fam_ids.items()}
        if not (L.fam.values == np.arange(n_l1)).all() or not (L.rep.values == np.array([rep_of[i] for i in range(n_l1)])).all():
            raise ValueError(f"{tag}: family numbering differs from the table")
        r_raw = family_test(pr[pr.acc.isin(g_raw)], m_raw, n_l1, n_raw)
        ok = bool((r_raw[cols_cmp].values == L[cols_cmp].values).all()) and bool(np.allclose(r_raw.p_t50.values, L.p_t50.values, rtol=1e-9, atol=0))
        summ["validation"][f"{tag}: raw-tier replication equals test_{tag}.tsv"] = ok
        print(f"{tag}: raw-tier replication equals {ok}", flush=True)
        if not ok:
            raise ValueError(f"{tag}: replication of the test failed; not writing audited tables")
        ra = family_test(pr[pr.acc.isin(g_aud)], m_aud, len(fam_ids), n_aud)
        ra["rep"] = [rep_of[i] for i in range(len(fam_ids))]
        for c in ("n_metrsl", "n_metrs_canon"):
            ra[c] = np.concatenate([L[c].values, np.zeros(len(fam_ids) - n_l1, dtype=int)])
        ra.to_csv(f"{OUT}/test_{tag}_audited.tsv.gz", sep="\t", index=False)
        summ[f"{tag}_clades"] = [int(n_raw), int(n_aud)]
        summ[f"{tag}_families"] = int(len(ra))
        summ[f"{tag}_tested_raw"] = int(((L.n10_t50 + L.n01_t50) > 0).sum())
        summ[f"{tag}_tested_audited"] = int(((ra.n10_t50 + ra.n01_t50) > 0).sum())
        # MetRS-L union over this clustering's MetRS-L families; raw must equal the metrsl_<tag>.txt
        ug = union_genomes(f"{S}/mm/{clu}_clu.tsv", set(L[L.n_metrsl > 0].rep))
        l1u = {m_.group(1): tuple(int(m_.group(i)) for i in range(2, 6)) for m_ in pat.finditer(open(f"{S}/metrsl_{tag}.txt").read())}
        for lab_, thr, tn, mm in (("t50", 0.5, "t50", "plain"), ("t1g", 1e-9, "t1g", "plain"), ("t80", 0.8, "t80", "plain"),
                                  ("t50, genome-size-matched sisters", 0.5, "t50_gsm", "gsm")):
            if lab_ not in l1u:
                continue
            def mem_for(m):
                if mm == "plain":
                    return m[m.side != "sister_gsm"]
                x = m[m.side != "sister"].copy(); x.loc[x.side == "sister_gsm", "side"] = "sister"
                return x
            o_raw = union_counts(ug, mem_for(m_raw), m_raw.clade_id.unique(), thr)
            ok = (o_raw["n10"], o_raw["n11"], o_raw["n01"], o_raw["n00"]) == l1u[lab_]
            summ["validation"][f"{tag} MetRS-L union [{lab_}] reproduces the source table"] = ok
            if not ok:
                raise ValueError(f"{tag} MetRS-L union [{lab_}]: {o_raw} vs {l1u[lab_]}")
            oa = union_counts(ug, mem_for(m_aud), m_aud.clade_id.unique(), thr)
            other = ra[(ra.n_metrsl == 0) & (ra[f"n10_{tn}"] > ra[f"n01_{tn}"])].sort_values(f"p_{tn}")
            bo = other.iloc[0]
            gained = ra[ra[f"n10_{tn}"] > ra[f"n01_{tn}"]].sort_values(f"p_{tn}").reset_index(drop=True)
            big = int(L.sort_values("n_metrsl", ascending=False).iloc[0].fam)
            urows.append(dict(tier=tag, variant=lab_, n_clades=int(n_aud), **oa, n10_raw=o_raw["n10"], n01_raw=o_raw["n01"],
                              better_non_metrsl=int((other[f"p_{tn}"] < oa["p"]).sum()),
                              best_other_fam=int(bo.fam), best_other_n10=int(bo[f"n10_{tn}"]), best_other_n01=int(bo[f"n01_{tn}"]),
                              best_other_p=float(bo[f"p_{tn}"]),
                              largest_metrsl_family=big,
                              largest_metrsl_family_rank_gained=(int(gained.index[gained.fam == big][0]) + 1) if (gained.fam == big).any() else None,
                              n_metrsl_families=int((L.n_metrsl > 0).sum())))
    pd.DataFrame(urows).to_csv(f"{OUT}/metrsl_union_audited.tsv", sep="\t", index=False)

    # control unions (all-clades scope) and MetRS-L unions
    cp = pd.read_csv(f"{S}/controls_rel30_proteins.tsv", sep="\t")
    ctl = pd.read_csv(f"{S}/controls_rel30.tsv", sep="\t")
    ctl = ctl[ctl.scope == "all clades"].set_index("set")
    lab = pd.read_csv(f"{S}/protein_labels.tsv", sep="\t")
    sets = {k: set(cp[cp.set == k].acc) for k in ("GatA", "GatB", "GatC", "GlnRS", "AsnA")}
    sets["MetRS-L (label)"] = set(lab[lab.label == "MetRS-L"].acc)
    rows = []
    for k, g in sets.items():
        o60 = union_counts(g, mem_raw, raw.clade_id, 0.5)
        okc = all(int(o60[c]) == int(ctl.loc[k, c]) for c in ("n10", "n11", "n01", "n00"))
        summ["validation"][f"control {k} reproduces the source table"] = okc
        if not okc:
            raise ValueError(f"control {k}: replication {o60} differs from controls_rel30.tsv")
        oa = union_counts(g, mem_aud, aud.clade_id, 0.5)
        rows.append(dict(set=k, scope="all clades", n_clades=len(aud), **oa, n10_raw=o60["n10"], n01_raw=o60["n01"], p_raw=o60["p"]))
    pd.DataFrame(rows).to_csv(f"{OUT}/controls_audited.tsv", sep="\t", index=False)
    json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print("done")


if __name__ == "__main__":
    main()
