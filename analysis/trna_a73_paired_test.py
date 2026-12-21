#!/usr/bin/env python3
"""Paired clade-vs-sister test of the tRNA-Gln discriminator (A73) across the paper's 59 reliable loss clades
(companion of trna_a73_clade_test.py).

Loss clades and sisters: scan (`genomics/scan/clades.tsv`, `genomics/scan/clade_members.tsv`; scan/
scan_clades.py): loss clade = maximal clade of the GTDB r226 bac120 tree whose high-quality (HQ) tips are all route-less;
members = its route-less HQ tips; sister = HQ route-bearing tips of the parent's other children (moving up while empty).
Reliable = audited tiers 'isolate' or 'multi' (>= 1 cultured isolate or >= 2 route-less genomes), i.e. the 59 clades of
Figs 1D and 2 (analysis/convergence_paths_clades.tsv, tier column; raises if that is not 59).

tRNA-Gln discriminator per locus, with the same procedure as pipeline/call_genes.py + pipeline/trna_identity.py (the
calls behind the Bacteriovoracaceae result): ARAGORN 1.2.41 -t -gc11 -w on the genome; tRNA-Gln loci (ARAGORN label)
extracted strand-aware, 'CCA' appended if not encoded; tRNAscan-SE -B on the extracted sequences; N73 = the base after the
3' strand of the acceptor stem in the tRNAscan-SE cloverleaf (features() below is copied from trna_identity.py).
Genome FASTA: the same accession.version from local copies (study genomes, census downloads, GTDB r226 complete
representatives, GTDB v220 genome set); the rest downloaded from NCBI with `datasets` (public assemblies).

Test: per side (clade, sister), per-genome A73 fraction = A73 loci / tRNA-Gln loci; a side is majority-A73 if the mean over
its genomes with >= 1 tRNA-Gln call is > 0.5 (as the primary clade-level test). Pairs where either side has no call are
dropped. Exact two-sided sign test (binomial, p = 0.5) on discordant pairs (clade A73 & sister not vs clade not & sister A73).
Variants: any-A73; excluding Bacteriovoracaceae clades (they overlap the clade-level test).

Usage:
  python -I trna_a73_paired_test.py manifest <workdir>                 # -> <workdir>/manifest.tsv, <workdir>/to_download.txt
  python -I trna_a73_paired_test.py call <workdir> <shard> <nshards>   # -> <workdir>/calls/shard_<i>.tsv (needs aragorn,
                                                                       #    tRNAscan-SE on PATH)
  python -I trna_a73_paired_test.py test <workdir> <out_prefix>        # -> <out_prefix>_clades.tsv, <out_prefix>_summary.json
"""
import glob, gzip, json, os, re, subprocess, sys
from collections import Counter
import numpy as np, pandas as pd
from scipy.stats import binomtest

DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))   # data bundle root
GEN = os.path.join(DATA, "genomics")
CLADES = f"{DATA}/analysis/convergence_paths_clades.tsv"
MEMBERS = f"{GEN}/scan/clade_members.tsv"
TRNA_FEATURES = f"{GEN}/profile/trna/trna_features.tsv"
SOURCES = [  # (label, function acc -> candidate glob)
    ("study_set", lambda a: f"{GEN}/genomes/ncbi_dataset/data/{a}/*.fna"),
    ("census_dl", lambda a: f"{GEN}/census_gtdb/genomes_dl/ncbi_dataset/data/{a}/*.fna"),
    ("mless_dl", lambda a: f"{GEN}/census_gtdb/mless_dl/ncbi_dataset/data/{a}/*.fna"),
    ("isolate_audit_dl", lambda a: f"{GEN}/census_gtdb/isolate_audit_dl/ncbi_dataset/data/{a}/*.fna"),
    ("gtdb_r226_complete", lambda a: f"{DATA}/public/gtdb_r226/genomes_complete/{a}_genomic.fna"),
    ("gtdb_v220", lambda a: f"{DATA}/public/gtdb_r220/genomes/{a}.fna"),
]
COMPL = str.maketrans("ACGTacgt", "TGCAtgca")


def reliable():
    t = pd.read_csv(CLADES, sep="\t")
    rel = t[t.tier.isin(["isolate", "multi"])]
    if len(rel) != 59:
        raise ValueError(f"{len(rel)} reliable clades, expected 59")
    mem = pd.read_csv(MEMBERS, sep="\t")
    mem = mem[mem.clade_id.isin(rel.clade_id)]
    return rel, mem


def manifest(work):
    os.makedirs(work, exist_ok=True)
    rel, mem = reliable()
    meta_fna = dict(pd.read_csv(f"{GEN}/meta/genomes.tsv", sep="\t", usecols=["acc", "fna"]).dropna().values)
    rows, todo = [], []
    for a in sorted(mem.acc.unique()):
        src, path = "", ""
        if a in meta_fna and os.path.exists(meta_fna[a]):
            src, path = "meta_genomes", meta_fna[a]
        else:
            for lab, f in SOURCES + [("ncbi_download", lambda a: f"{work}/dl/ncbi_dataset/data/{a}/*.fna")]:
                hits = sorted(glob.glob(f(a)))
                if hits:
                    src, path = lab, hits[0]
                    break
        if not path:
            todo.append(a)
        rows.append(dict(acc=a, source=src, fna=path))
    pd.DataFrame(rows).to_csv(f"{work}/manifest.tsv", sep="\t", index=False)
    open(f"{work}/to_download.txt", "w").write("".join(f"{a}\n" for a in todo))
    print(f"{len(rows)} genomes; sources {dict(Counter(r['source'] for r in rows))}; to download {len(todo)}")


def read_fasta(fn):
    op = gzip.open if fn.endswith(".gz") else open
    out, n, b = {}, None, []
    for line in op(fn, "rt"):
        if line.startswith(">"):
            if n:
                out[n] = "".join(b)
            n, b = line[1:].split()[0], []
        else:
            b.append(line.strip())
    if n:
        out[n] = "".join(b)
    return out


def features(seq, st, acpos):
    # acceptor-stem, N73, N10 and anticodon logic copied from pipeline/trna_identity.py
    # (D-loop and variable-loop fields dropped)
    o = [i for i, c in enumerate(st) if c == '>']; c_ = [i for i, c in enumerate(st) if c == '<']
    if len(o) < 20 or len(c_) < 20: return None
    acc5 = o[:7]; acc3 = c_[-7:]
    n1, n72 = seq[acc5[0]], seq[acc3[-1]]
    n2, n71 = seq[acc5[1]], seq[acc3[-2]]
    n3, n70 = seq[acc5[2]], seq[acc3[-3]]
    n73 = seq[acc3[-1] + 1] if acc3[-1] + 1 < len(seq) else '-'
    rest = [i for i in o if i > acc5[-1] + 1]
    d5 = [rest[0]]
    for i in rest[1:]:
        if i == d5[-1] + 1: d5.append(i)
        else: break
    n10 = seq[d5[0]]
    a0 = acpos - 1
    ac = seq[a0:a0 + 3]
    return dict(pair1_72=n1 + n72, pair2_71=n2 + n71, pair3_70=n3 + n70, N73=n73, N10=n10, anticodon=ac, length=len(seq))


def call(work, shard, nshards):
    man = pd.read_csv(f"{work}/manifest.tsv", sep="\t", keep_default_na=False)
    if (man.fna == "").any():
        raise ValueError(f"{(man.fna == '').sum()} genomes without FASTA; rerun 'manifest' after the download")
    sub = man.iloc[shard::nshards]
    od = f"{work}/calls"; os.makedirs(od, exist_ok=True)
    fa, meta, gstat = f"{od}/shard_{shard:03d}.fa", {}, []
    with open(fa, "w") as fo:
        for r in sub.itertuples():
            g = read_fasta(r.fna)
            if not g:
                raise ValueError(f"{r.acc}: empty FASTA {r.fna}")
            res = subprocess.run(["aragorn", "-t", "-gc11", "-w", r.fna], capture_output=True, text=True, check=True)
            cur, k, ngln, nall = None, 0, 0, 0
            for line in res.stdout.splitlines():
                if line.startswith(">"):
                    cur = line[1:].split()[0]
                    continue
                m = re.match(r'^\d+\s+tRNA-(\w+)\s+(c?)\[(-?\d+),(\d+)\]\s+\S+\s+\((\w+)\)', line.strip())
                if not (m and cur):
                    continue
                nall += 1
                aa, comp, a_, b_, ac = m.groups()
                if aa != "Gln":
                    continue
                a_, b_ = int(a_), int(b_)
                if a_ < 1 or b_ < a_ or cur not in g:
                    print(f"WARNING {r.acc}: skipped tRNA-Gln {cur}:{a_}-{b_} (wraps the contig end or contig not found)", flush=True)
                    continue
                s = g[cur].upper()[a_ - 1:b_]
                if comp:
                    s = s.translate(COMPL)[::-1]
                if not s.endswith("CCA"):
                    s += "CCA"
                nm = f"{r.acc}|Gln|{ac}|{k}"; k += 1; ngln += 1
                meta[nm] = (r.acc, ac.upper(), cur, a_, b_, "-" if comp else "+")
                fo.write(f">{nm}\n{s}\n")
            if nall == 0:
                print(f"WARNING {r.acc}: ARAGORN found no tRNA at all", flush=True)
            gstat.append(dict(acc=r.acc, n_trna_aragorn=nall, n_gln_aragorn=ngln))
    pd.DataFrame(gstat).to_csv(f"{od}/shard_{shard:03d}_genomes.tsv", sep="\t", index=False)
    rows = []
    if meta:
        ss, out = f"{od}/shard_{shard:03d}.ss", f"{od}/shard_{shard:03d}.out"
        for f_ in (ss, out):
            if os.path.exists(f_):
                os.remove(f_)
        subprocess.run(["tRNAscan-SE", "-B", "-Q", "--brief", "--thread", os.environ.get("SLURM_CPUS_PER_TASK", "1"),
                        "-f", ss, "-o", out, fa], check=True, capture_output=True)
        recs, cur = {}, None
        for line in open(ss):
            if line.strip() == "":
                continue
            m = re.match(r'^(\S+)\.trna\d+\s+\((\d+)-(\d+)\)', line)
            if m:
                cur = m.group(1); recs[cur] = {}; continue
            if line.startswith("Type:"):
                mm = re.search(r'Anticodon: (\w+) at (\d+)-(\d+)', line)
                if mm and cur:
                    recs[cur]["acpos"] = int(mm.group(2)); recs[cur]["ts_type"] = line.split()[1]
            if line.startswith("Seq:") and cur:
                recs[cur]["seq"] = line.split()[1].upper()
            if line.startswith("Str:") and cur:
                recs[cur]["str"] = line.split()[1]
        for nm, (acc, ac, contig, a_, b_, strand) in meta.items():
            r = recs.get(nm)
            if not r or "str" not in r or "acpos" not in r:
                print(f"WARNING {nm}: no tRNAscan-SE structure", flush=True)
                continue
            f = features(r["seq"], r["str"], r["acpos"])
            if f is None:
                print(f"WARNING {nm}: structure parse failed", flush=True)
                continue
            rows.append(dict(name=nm, acc=acc, contig=contig, start=a_, end=b_, strand=strand, aragorn_anticodon=ac,
                             ts_type=r.get("ts_type", ""), **f))
    cols = ["name", "acc", "contig", "start", "end", "strand", "aragorn_anticodon", "ts_type", "pair1_72", "pair2_71",
            "pair3_70", "N73", "N10", "anticodon", "length"]
    pd.DataFrame(rows, columns=cols).to_csv(f"{od}/shard_{shard:03d}.tsv", sep="\t", index=False)
    print(f"shard {shard}: {len(sub)} genomes, {len(meta)} tRNA-Gln loci, {len(rows)} with N73", flush=True)


def test(work, prefix):
    rel, mem = reliable()
    man = pd.read_csv(f"{work}/manifest.tsv", sep="\t", keep_default_na=False)
    nsh = len(glob.glob(f"{work}/calls/shard_*_genomes.tsv"))
    shards = sorted(glob.glob(f"{work}/calls/shard_[0-9][0-9][0-9].tsv"))
    if nsh == 0 or len(shards) != nsh:
        raise ValueError(f"{len(shards)} locus tables vs {nsh} genome tables in {work}/calls")
    loc = pd.concat([pd.read_csv(f, sep="\t") for f in shards], ignore_index=True)
    gs = pd.concat([pd.read_csv(f, sep="\t") for f in glob.glob(f"{work}/calls/shard_*_genomes.tsv")], ignore_index=True)
    if set(gs.acc) != set(man.acc):
        raise ValueError(f"genome tables cover {gs.acc.nunique()} of {len(man)} genomes")
    loc = loc[loc.N73.isin(list("ACGT"))]
    per = loc.groupby("acc").agg(n_loci=("N73", "size"), n_A=("N73", lambda s: int((s == "A").sum())))
    per["fracA"] = per.n_A / per.n_loci

    # cross-check with the calls for the genomes in both sets
    gen_tab = pd.read_csv(TRNA_FEATURES, sep="\t"); gen_tab = gen_tab[gen_tab.aa == "Gln"]
    l1g = gen_tab.groupby("acc").agg(n_loci=("N73", "size"), n_A=("N73", lambda s: int((s == "A").sum())))
    both = sorted(set(l1g.index) & set(per.index))
    agree = int(sum(per.loc[a, "n_loci"] == l1g.loc[a, "n_loci"] and per.loc[a, "n_A"] == l1g.loc[a, "n_A"] for a in both))

    rows = []
    for c in rel.itertuples():
        m = mem[mem.clade_id == c.clade_id]
        side = {}
        for sd in ("clade", "sister"):
            accs = m[m.side == sd].acc.tolist()
            d = [a for a in accs if a in per.index]
            f = per.loc[d, "fracA"].values if d else np.array([])
            side[sd] = dict(n=len(accs), n_data=len(d), n_A73_genomes=int((f > 0.5).sum()),
                            mean=(float(f.mean()) if len(f) else np.nan),
                            maj=(bool(f.mean() > 0.5) if len(f) else None), any=(bool((f > 0).any()) if len(f) else None))
        rows.append(dict(clade_id=c.clade_id, tier=c.tier, phylum=c.phylum, family=c.family, genera=c.genera,
                         n_clade=side["clade"]["n"], n_clade_trna=side["clade"]["n_data"],
                         clade_A73_genomes=side["clade"]["n_A73_genomes"], clade_mean_A73=side["clade"]["mean"],
                         clade_majority_A73=side["clade"]["maj"], clade_any_A73=side["clade"]["any"],
                         n_sister=side["sister"]["n"], n_sister_trna=side["sister"]["n_data"],
                         sister_A73_genomes=side["sister"]["n_A73_genomes"], sister_mean_A73=side["sister"]["mean"],
                         sister_majority_A73=side["sister"]["maj"], sister_any_A73=side["sister"]["any"]))
    t = pd.DataFrame(rows)
    t.to_csv(f"{prefix}_clades.tsv", sep="\t", index=False)

    def sign(x, a, b):
        x = x[x[a].notna() & x[b].notna()]
        ca, sb = x[a].astype(bool), x[b].astype(bool)
        n10, n01 = int((ca & ~sb).sum()), int((~ca & sb).sum())
        n11, n00 = int((ca & sb).sum()), int((~ca & ~sb).sum())
        p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else None
        return dict(pairs=int(len(x)), clade_A73_sister_not=n10, clade_not_sister_A73=n01, both_A73=n11, neither_A73=n00,
                    sign_test_p_two_sided=p)
    nb = t[t.family != "Bacteriovoracaceae"]
    bv = t[t.family == "Bacteriovoracaceae"]

    def fam_genomes(fam):
        ids = set(t[t.family == fam].clade_id); out = {}
        for sd in ("clade", "sister"):
            a = sorted(set(mem[mem.clade_id.isin(ids) & (mem.side == sd)].acc))
            d = [x for x in a if x in per.index]
            ll = loc[loc.acc.isin(d)]
            out[sd] = dict(unique_genomes=len(a), with_call=len(d), A73_majority_genomes=int((per.loc[d, "fracA"] > 0.5).sum()),
                           loci=int(len(ll)), A73_loci=int((ll.N73 == "A").sum()))
        out["clades_majority_A73"] = f"{int((t[t.family == fam].clade_majority_A73 == True).sum())}/{len(ids)}"
        out["sisters_majority_A73"] = f"{int((t[t.family == fam].sister_majority_A73 == True).sum())}/{len(ids)}"
        return out
    summ = dict(
        workdir=work, n_reliable_clades=int(len(t)), n_genomes=int(len(man)), genome_sources=dict(Counter(man.source)),
        genomes_with_trna_gln_call=int(len(per)), genomes_without=int(len(man) - len(per)),
        loci_with_N73=int(len(loc)), N73_counts=dict(Counter(loc.N73)),
        crosscheck_L1=dict(genomes_in_both=len(both), identical_loci_and_A73_counts=agree),
        pairs_dropped_no_trna=int((t.clade_majority_A73.isna() | t.sister_majority_A73.isna()).sum()),
        majority=sign(t, "clade_majority_A73", "sister_majority_A73"),
        any_A73=sign(t, "clade_any_A73", "sister_any_A73"),
        majority_excl_Bacteriovoracaceae=sign(nb, "clade_majority_A73", "sister_majority_A73"),
        any_A73_excl_Bacteriovoracaceae=sign(nb, "clade_any_A73", "sister_any_A73"),
        majority_Bacteriovoracaceae_only=sign(bv, "clade_majority_A73", "sister_majority_A73"),
        genomes_by_family={f_: fam_genomes(f_) for f_ in ("Bacteriovoracaceae", "Ruminococcaceae")},
        clades_majority_A73_by_family=dict(Counter(t[t.clade_majority_A73 == True].family)),
        sisters_majority_A73_by_family=dict(Counter(t[t.sister_majority_A73 == True].family)),
    )
    json.dump(summ, open(f"{prefix}_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "manifest":
        manifest(sys.argv[2])
    elif cmd == "call":
        call(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "test":
        test(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
