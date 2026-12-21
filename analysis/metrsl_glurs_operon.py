#!/usr/bin/env python3
"""GluRS next to MetRS-L: the ordered orthologs, the carrier neighbourhood set, and the operon GluRS lineage.

GluRS-type protein = Pfam tRNA-synt_1c + Anticodon_2 and no tRNA-synt_1c_C (GlnRS-type), hmmsearch E <= 1e-5. This
Pfam call is used because the census TIGR00464/TIGR00463/NF003169 >= 289.95 call misses the low-scoring operon GluRS of
Hominimerdicola (R. albus 7: n_glurs = 0, glurs_dist empty in census_gtdb/metrsl_per_genome.tsv.gz).

Parts
1. Ordered orthologs (experiments/constructs.tsv): nearest GluRS-type protein to MetRS-L on GTDB r226 Prodigal calls
   (same contig: linear and circular gene distance, start-to-start kb), T-box call (omics metrsl_tbox_per_carrier).
2. Neighbourhood set (profile/metrsl/neighbourhood_domains.tsv: 343 route-less + 400 random route-bearing
   carriers, +-5 genes, Pfam-A): any tRNA-synt_1c within +-5 (the Fig 2G definition) and GluRS-type within +-5, by
   status and family; for the nearest tRNA-synt_1c neighbour: strand, order, intergenic gap; census GluRS_best,
   n_synt1c, AsnRS_best, routes.
3. Hominimerdicola: census GluRS_best by route status.
4. Global pairwise identity (BLOSUM62, open -11, extend -1; identity over aligned columns) of six GluRS-type proteins.

Usage: python metrsl_glurs_operon.py out_prefix
Outputs: <out_prefix>_carriers.tsv, <out_prefix>_ordered.tsv, <out_prefix>_identity.tsv, <out_prefix>_summary.json
"""
import itertools
import json
import os
import re
import sys

import pandas as pd
import pyhmmer
from Bio import Align
from Bio.Align import substitution_matrices

DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))   # data bundle root
GEN = os.path.join(DATA, "genomics")
PROT = os.path.join(DATA, "public", "gtdb_r226", "protein_faa_reps")
PFAM = os.path.join(DATA, "public", "pfam", "Pfam-A.hmm")
NEIGH = f"{GEN}/profile/metrsl/neighbourhood_domains.tsv"
CENSUS = f"{GEN}/census_gtdb/census_final.tsv.gz"
TBOX = os.path.join(DATA, "omics_results", "metrsl_tbox_per_carrier.tsv")
HDR = re.compile(r"#\s*(\d+)\s*#\s*(\d+)\s*#\s*(-?1)\s*#")

# ordered MetRS-L orthologs: label -> (GTDB accession, Prodigal id of MetRS-L, RefSeq protein, constructs)
ORDERED = {
    "B. fibrisolvens D1 (DSM 3071)": ("GCF_037113525.1", "NZ_CP146963.1_3121", "WP_242951204.1", "P01-P13, V01-V12"),
    "L. parvula DSM 20469": ("GCF_000024225.1", "NC_013203.1_878", "WP_012808967.1", "P14-P18, V15-V16"),
    "R. albus 7 (DSM 20455)": ("GCF_000179635.2", "NC_014825.1_3", "WP_013483668.1", "P19-P20, V17"),
    "F. vaginae DSM 15829": ("GCF_000159235.2", "NZ_ACGK02000001.1_366", "WP_006302539.1", "P21-P23, V18"),
    "B. stolpii DSM 12778": ("GCF_002872415.1", "NZ_CP025704.1_1253", "WP_102243018.1", "P24-P25, V19"),
}
# GluRS sets for the identity comparison; the two '<...>' entries are filled from the neighbourhood set
IDENT = {"R. albus 7 (route-less, operon)": "GCF_000179635.2",
         "H. aceti (route-bearing GatCAB, Hominimerdicola)": "GCF_025567495.1",
         "<RB Ruminococcaceae operon>": None, "<RL Erysipelotrichaceae operon>": None,
         "B. fibrisolvens D1 (route-less)": "GCF_037113525.1",
         "L. parvula (route-less)": "GCF_000024225.1"}

AL = pyhmmer.easel.Alphabet.amino()


def load_pfam():
    want = {"tRNA-synt_1c", "Anticodon_2", "tRNA-synt_1c_C"}
    hm = []
    with pyhmmer.plan7.HMMFile(PFAM) as fh:
        for h in fh:
            n = h.name.decode() if isinstance(h.name, bytes) else h.name
            if n in want:
                hm.append(h)
            if len(hm) == len(want):
                break
    if len(hm) != len(want):
        raise RuntimeError(f"Pfam models missing: found {[h.name for h in hm]}")
    return hm


def proteome(acc):
    for pre in ("RS_", "GB_"):
        fn = f"{PROT}/{pre}{acc}_protein.faa"
        if os.path.exists(fn):
            return fn
    raise FileNotFoundError(f"no Prodigal proteome for {acc}")


def read_proteome(acc):
    meta, seqs = {}, []
    with pyhmmer.easel.SequenceFile(proteome(acc), digital=True, alphabet=AL) as sf:
        for s in sf:
            nm = s.name.decode() if isinstance(s.name, bytes) else s.name
            desc = s.description.decode() if isinstance(s.description, bytes) else s.description
            m = HDR.search(desc)
            if m is None:
                raise ValueError(f"{acc} {nm}: unparsable Prodigal header {desc[:80]!r}")
            meta[nm] = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            seqs.append(s)
    if not seqs:
        raise RuntimeError(f"empty proteome for {acc}")
    return meta, seqs


def glurs_type(acc, hm):
    """Return [(pid, start, end, strand, seq, scores)] for GluRS-type proteins of a genome."""
    meta, seqs = read_proteome(acc)
    hits = {}
    for top in pyhmmer.hmmsearch(hm, pyhmmer.easel.DigitalSequenceBlock(AL, seqs), E=1e-5, cpus=2):
        q = top.query.name.decode() if isinstance(top.query.name, bytes) else top.query.name
        for h in top:
            if h.included:
                nm = h.name.decode() if isinstance(h.name, bytes) else h.name
                hits.setdefault(nm, {})[q] = round(h.score, 1)
    out = []
    for s in seqs:
        nm = s.name.decode() if isinstance(s.name, bytes) else s.name
        d = hits.get(nm, {})
        if "tRNA-synt_1c" in d and "Anticodon_2" in d and "tRNA-synt_1c_C" not in d:
            out.append((nm, *meta[nm], s.textize().sequence.rstrip("*"), d))
    if not out:
        raise RuntimeError(f"no GluRS-type protein in {acc}")
    return out, meta


def contig(p):
    return p.rsplit("_", 1)[0]


def idx(p):
    return int(p.rsplit("_", 1)[1])


def main(prefix):
    hm = load_pfam()
    summary = {}

    # ---- 1. ordered orthologs
    tb = pd.read_csv(TBOX, sep="\t")
    rows = []
    for lab, (acc, mp, wp, cons) in ORDERED.items():
        gl, meta = glurs_type(acc, hm)
        if mp not in meta:
            raise KeyError(f"{acc}: MetRS-L {mp} not in proteome")
        n_on = {}
        for p in meta:
            n_on[contig(p)] = max(n_on.get(contig(p), 0), idx(p))
        best = None
        for (p, s, e, st, _, d) in gl:
            if contig(p) != contig(mp):
                cand = (10 ** 9, p, "different contig", None, None)
            else:
                lin = abs(idx(p) - idx(mp))
                circ = min(lin, n_on[contig(p)] - lin)
                kb = abs(s - meta[mp][0]) / 1e3
                cand = (circ, p, "same contig", lin, round(kb, 1))
            if best is None or cand[0] < best[0]:
                best = cand
        t = tb[(tb.acc == acc) & (tb.pid == mp)]
        if len(t) != 1:
            raise KeyError(f"T-box table: {len(t)} rows for {acc} {mp}")
        t = t.iloc[0]
        rows.append(dict(ortholog=lab, constructs=cons, metrsl=wp, acc=acc, metrsl_pid=mp, glurs_pid=best[1],
                         where=best[2], genes_circular=None if best[2] != "same contig" else best[0],
                         genes_linear=best[3], start_to_start_kb=best[4],
                         tbox=t.tbox, tbox_codon=t.codon_K if t.tbox != "none" else "",
                         tbox_reading=t.joint_reading if isinstance(t.joint_reading, str) else ""))
    ordered = pd.DataFrame(rows)
    ordered.to_csv(f"{prefix}_ordered.tsv", sep="\t", index=False)
    print(ordered.to_string())

    # ---- 2. neighbourhood set
    d = pd.read_csv(NEIGH, sep="\t")
    d["domains"] = d["domains"].fillna("")
    car = d[d.offset == 0][["acc", "status", "family"]].drop_duplicates()
    if car.acc.duplicated().any():
        raise ValueError("carrier listed twice in the neighbourhood table")
    nb = d[(d.offset != 0) & d.domains.str.split("+").apply(lambda x: "tRNA-synt_1c" in x)].copy()
    nb["glnrs_type"] = nb.domains.str.split("+").apply(lambda x: "tRNA-synt_1c_C" in x)
    near = nb.loc[nb.groupby("acc").offset.apply(lambda s: s.abs().idxmin())]
    cen = pd.read_csv(CENSUS, sep="\t", low_memory=False,
                      usecols=["acc", "routes", "GluRS_best", "AsnRS_best", "n_synt1c"])
    m = car.merge(near[["acc", "offset", "pid", "domains", "glnrs_type"]], on="acc", how="left")
    m["adj_synt1c"] = m.pid.notna()
    m["adj_glurs_type"] = m.adj_synt1c & ~m.glnrs_type.fillna(False).astype(bool)
    m = m.merge(cen, on="acc", how="left")
    if m.GluRS_best.isna().any():
        raise KeyError(f"census rows missing for {m[m.GluRS_best.isna()].acc.tolist()[:5]}")
    # strand / order / gap for the nearest tRNA-synt_1c neighbour
    strand, upstream, gap = [], [], []
    for _, r in m.iterrows():
        if not r.adj_synt1c:
            strand.append(None); upstream.append(None); gap.append(None); continue
        mp = d[(d.acc == r.acc) & (d.offset == 0)].pid.iloc[0]
        meta, _ = read_proteome(r.acc)
        (s0, e0, st0), (s1, e1, st1) = meta[mp], meta[r.pid]
        strand.append(st0 == st1)
        upstream.append(((st0 == 1 and s1 < s0) or (st0 == -1 and s1 > s0)) if st0 == st1 else None)
        gap.append(s0 - e1 - 1 if s1 < s0 else s1 - e0 - 1)
    m["same_strand"], m["glurs_upstream"], m["gap_bp"] = strand, upstream, gap
    m.to_csv(f"{prefix}_carriers.tsv", sep="\t", index=False)

    def tally(x):
        a = x[x.adj_synt1c]
        imm = a[(a.offset.abs() == 1) & (a.same_strand == True)]
        return dict(n=int(len(x)), synt1c_pm5=int(x.adj_synt1c.sum()), glurs_type_pm5=int(x.adj_glurs_type.sum()),
                    same_strand=int((a.same_strand == True).sum()), glurs_upstream_same_strand=int((a.glurs_upstream == True).sum()),
                    immediate_same_strand=int(len(imm)), immediate_gap_bp_median=float(imm.gap_bp.median()) if len(imm) else None,
                    immediate_gap_bp_range=[int(imm.gap_bp.min()), int(imm.gap_bp.max())] if len(imm) else None,
                    adj_only_synt1c_in_genome=int((a.n_synt1c == 1).sum()),
                    adj_GluRS_best_median=float(a.GluRS_best.median()) if len(a) else None,
                    nonadj_GluRS_best_median=float(x[~x.adj_synt1c].GluRS_best.median()) if (~x.adj_synt1c).any() else None,
                    adj_routes=a.routes.value_counts().to_dict())
    summary["neighbourhood"] = {st: tally(m[m.status == st]) for st in ("RL", "RB")}
    fam = (m.groupby(["status", "family"]).adj_synt1c.agg(["count", "sum"]).reset_index()
           .sort_values(["status", "count"], ascending=[True, False]))
    summary["neighbourhood_by_family"] = {f"{r.status}|{r.family}": [int(r["sum"]), int(r["count"])] for _, r in fam.iterrows()}
    rum = m[(m.status == "RL") & (m.family == "Ruminococcaceae")]
    summary["ruminococcaceae_RL_GluRS_best_median"] = {"adjacent": float(rum[rum.adj_synt1c].GluRS_best.median()),
                                                       "not_adjacent": float(rum[~rum.adj_synt1c].GluRS_best.median())}

    # ---- 3. Hominimerdicola
    c = pd.read_csv(CENSUS, sep="\t", low_memory=False, usecols=["acc", "hq", "final", "routes", "genus", "species", "GluRS_best"])
    h = c[c.hq & (c.genus == "g__Hominimerdicola") & c.final.isin(["routeless", "bearing", "bearing_rescued"])]
    summary["hominimerdicola"] = {
        f: dict(n=int(len(x)), GluRS_best_min=float(x.GluRS_best.min()), GluRS_best_max=float(x.GluRS_best.max()),
                n_ge_450=int((x.GluRS_best >= 450).sum()), n_lt_400=int((x.GluRS_best < 400).sum()))
        for f, x in h.groupby("final")}

    # ---- 4. pairwise identity
    rb_rum = m[(m.status == "RB") & (m.family == "Ruminococcaceae") & m.adj_glurs_type & (m.offset.abs() <= 2)].acc.iloc[0]
    rl_ery = m[(m.status == "RL") & (m.family == "Erysipelotrichaceae") & m.adj_glurs_type & (m.offset.abs() <= 2)].acc.iloc[0]
    sets = dict(IDENT)
    sets[f"Ruminococcaceae route-bearing GatCAB, operon ({rb_rum})"] = sets.pop("<RB Ruminococcaceae operon>") or rb_rum
    sets[f"Erysipelotrichaceae route-less, operon ({rl_ery})"] = sets.pop("<RL Erysipelotrichaceae operon>") or rl_ery
    seqs = {}
    for lab, acc in sets.items():
        gl, _ = glurs_type(acc, hm)
        if len(gl) != 1:
            raise RuntimeError(f"{acc}: {len(gl)} GluRS-type proteins; expected 1")
        seqs[lab] = (gl[0][0], gl[0][4])
    aln = Align.PairwiseAligner()
    aln.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aln.open_gap_score, aln.extend_gap_score, aln.mode = -11, -1, "global"
    ir = []
    for a, b in itertools.combinations(seqs, 2):
        x = aln.align(seqs[a][1], seqs[b][1])[0]
        cols = [(i, j) for i, j in zip(x[0], x[1]) if i != "-" and j != "-"]
        ir.append(dict(a=a, a_pid=seqs[a][0], a_len=len(seqs[a][1]), b=b, b_pid=seqs[b][0], b_len=len(seqs[b][1]),
                       aligned_cols=len(cols), identity_pct=round(100 * sum(i == j for i, j in cols) / len(cols), 1)))
    ident = pd.DataFrame(ir)
    ident.to_csv(f"{prefix}_identity.tsv", sep="\t", index=False)
    print(ident[["identity_pct", "aligned_cols", "a", "b"]].to_string())

    with open(f"{prefix}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
