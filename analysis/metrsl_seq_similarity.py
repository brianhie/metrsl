#!/usr/bin/env python3
"""Sequence similarity of MetRS-L to canonical MetRS, GlnRS and GluRS.

Sequences: native NCBI records fetched for the experiments (metrsl_experiments/seqs/{metrsl_ncbi,controls_ncbi}.faa)
plus the GlnRS of B. fibrisolvens_C (GTDB r226 species rep GCF_023206215.1, the GlnRS+ GatCAB- closest relative of
D1), taken as the Pfam tRNA-synt_1c + tRNA-synt_1c_C protein of its Prodigal proteome.

Two measures per pair:
- BLASTp bl2seq (BLOSUM62, default gaps, composition-based statistics default). Best HSP: identity,
  positives, query coverage, E-value, bits. All HSPs with E <= 1e-3: number, union query coverage, pooled identity.
  E-values from bl2seq are for a one-sequence search space.
- Global alignment (Biopython PairwiseAligner, BLOSUM62, open -11, extend -1): identity and positives over aligned
  columns, and identity over the shorter sequence length.

Usage: python metrsl_seq_similarity.py out.tsv
"""
import os
import subprocess
import sys
import tempfile

import pandas as pd
import pyhmmer
from Bio import Align, SeqIO
from Bio.Align import substitution_matrices

SEQ = os.path.join(DATA, "experiments", "seqs")
DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))   # data bundle root
PROT = os.path.join(DATA, "public", "gtdb_r226", "protein_faa_reps")
PFAM = os.path.join(DATA, "public", "pfam", "Pfam-A.hmm")
BLASTP = os.environ.get("BLASTP", "blastp")   # BLAST+ blastp (not in environment.yml)

METRSL = {"WP_242951204.1": "MetRS-L B. fibrisolvens D1", "WP_012808967.1": "MetRS-L L. parvula",
          "WP_013483668.1": "MetRS-L R. albus 7", "WP_006302539.1": "MetRS-L F. vaginae",
          "WP_102243018.1": "MetRS-L B. stolpii (KMSKS type)"}
REFS = {"P00959.2": "MetRS E. coli", "P00962.3": "GlnRS E. coli",
        "WP_073388692.1": "MetRS B. fibrisolvens D1", "WP_012809170.1": "MetRS L. parvula",
        "WP_013496937.1": "MetRS R. albus 7", "WP_006302467.1": "MetRS F. vaginae", "WP_102242375.1": "MetRS B. stolpii",
        "WP_073386089.1": "GluRS B. fibrisolvens D1", "WP_012808593.1": "GluRS L. parvula",
        "WP_013483666.1": "GluRS R. albus 7", "WP_006303266.1": "GluRS F. vaginae", "WP_102242906.1": "GluRS B. stolpii"}
OWN = {"WP_242951204.1": ("WP_073388692.1", "WP_073386089.1"), "WP_012808967.1": ("WP_012809170.1", "WP_012808593.1"),
       "WP_013483668.1": ("WP_013496937.1", "WP_013483666.1"), "WP_006302539.1": ("WP_006302467.1", "WP_006303266.1"),
       "WP_102243018.1": ("WP_102242375.1", "WP_102242906.1")}


def load():
    s = {}
    for fn in ("metrsl_ncbi.faa", "controls_ncbi.faa"):
        for r in SeqIO.parse(f"{SEQ}/{fn}", "fasta"):
            acc = r.id.split("|")[1] if r.id.startswith("sp|") else r.id
            s[acc] = str(r.seq).rstrip("*")
    missing = (set(METRSL) | set(REFS)) - set(s)
    if missing:
        raise KeyError(f"missing sequences: {missing}")
    return s


def glnrs_bfibC():
    al = pyhmmer.easel.Alphabet.amino()
    hm = []
    with pyhmmer.plan7.HMMFile(PFAM) as fh:
        for h in fh:
            n = h.name.decode() if isinstance(h.name, bytes) else h.name
            if n in ("tRNA-synt_1c", "tRNA-synt_1c_C"):
                hm.append(h)
            if len(hm) == 2:
                break
    with pyhmmer.easel.SequenceFile(f"{PROT}/RS_GCF_023206215.1_protein.faa", digital=True, alphabet=al) as sf:
        seqs = list(sf)
    hits = {}
    for top in pyhmmer.hmmsearch(hm, pyhmmer.easel.DigitalSequenceBlock(al, seqs), E=1e-5):
        q = top.query.name.decode() if isinstance(top.query.name, bytes) else top.query.name
        for h in top:
            if h.included:
                hits.setdefault(h.name.decode() if isinstance(h.name, bytes) else h.name, set()).add(q)
    g = [s for s in seqs if hits.get(s.name.decode() if isinstance(s.name, bytes) else s.name, set()) >= {"tRNA-synt_1c", "tRNA-synt_1c_C"}]
    if len(g) != 1:
        raise RuntimeError(f"expected 1 GlnRS-type protein in GCF_023206215.1, found {len(g)}")
    nm = g[0].name.decode() if isinstance(g[0].name, bytes) else g[0].name
    return nm, g[0].textize().sequence.rstrip("*")


def blast(a, b, tmp):
    qa, sb = os.path.join(tmp, "q.faa"), os.path.join(tmp, "s.faa")
    open(qa, "w").write(f">q\n{a}\n")
    open(sb, "w").write(f">s\n{b}\n")
    out = subprocess.run([BLASTP, "-query", qa, "-subject", sb, "-evalue", "10",
                          "-outfmt", "6 pident length positive qstart qend evalue bitscore nident"],
                         capture_output=True, text=True, check=True).stdout.strip()
    if not out:
        return dict(blast_pident=None, blast_ppos=None, blast_qcov=None, blast_evalue=None, blast_bits=None,
                    sig_hsps=0, sig_qcov=0.0, sig_pident=None)
    hsps = [l.split("\t") for l in out.split("\n")]
    f = hsps[0]  # BLAST sorts HSPs by E-value; the first is the best
    L = int(f[1])
    # all HSPs with E <= 1e-3: union coverage on the query and pooled identity
    sig = [h for h in hsps if float(h[5]) <= 1e-3]
    cov = set()
    for h in sig:
        cov.update(range(int(h[3]), int(h[4]) + 1))
    pooled = round(100 * sum(int(h[7]) for h in sig) / sum(int(h[1]) for h in sig), 1) if sig else None
    return dict(blast_pident=float(f[0]), blast_ppos=round(100 * int(f[2]) / L, 1),
                blast_qcov=round(100 * (int(f[4]) - int(f[3]) + 1) / len(a), 1), blast_evalue=float(f[5]), blast_bits=float(f[6]),
                sig_hsps=len(sig), sig_qcov=round(100 * len(cov) / len(a), 1), sig_pident=pooled)


def glob(a, b, aln, b62):
    x = aln.align(a, b)[0]
    cols = [(i, j) for i, j in zip(x[0], x[1]) if i != "-" and j != "-"]
    ident = sum(i == j for i, j in cols)
    pos = sum(b62[i][j] > 0 for i, j in cols)
    return dict(glob_ident_aligned=round(100 * ident / len(cols), 1), glob_pos_aligned=round(100 * pos / len(cols), 1),
                glob_ident_shorter=round(100 * ident / min(len(a), len(b)), 1), aligned_cols=len(cols))


def main(out):
    s = load()
    nm, seq = glnrs_bfibC()
    s["bfibC_GlnRS"] = seq
    names = dict(METRSL, **REFS, bfibC_GlnRS=f"GlnRS B. fibrisolvens_C ({nm})")
    b62 = substitution_matrices.load("BLOSUM62")
    aln = Align.PairwiseAligner()
    aln.substitution_matrix = b62
    aln.open_gap_score, aln.extend_gap_score, aln.mode = -11, -1, "global"
    pairs = []
    for m in METRSL:
        own_m, own_e = OWN[m]
        for r, kind in ((own_m, "own MetRS"), ("P00959.2", "E. coli MetRS"), ("P00962.3", "E. coli GlnRS"),
                        ("bfibC_GlnRS", "B. fibrisolvens_C GlnRS"), (own_e, "own GluRS")):
            pairs.append((m, r, kind))
        if m != "WP_242951204.1":
            pairs.append(("WP_242951204.1", m, "MetRS-L vs MetRS-L"))
    # scale references
    pairs += [("WP_073388692.1", "P00959.2", "ref: MetRS vs MetRS"), ("P00962.3", "WP_073386089.1", "ref: GlnRS vs GluRS"),
              ("bfibC_GlnRS", "P00962.3", "ref: GlnRS vs GlnRS"), ("P00959.2", "P00962.3", "ref: MetRS vs GlnRS"),
              ("WP_073388692.1", "bfibC_GlnRS", "ref: MetRS vs GlnRS")]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for a, b, kind in pairs:
            r = dict(kind=kind, a=names[a], b=names[b], a_len=len(s[a]), b_len=len(s[b]))
            r.update(blast(s[a], s[b], tmp))
            r.update(glob(s[a], s[b], aln, b62))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out, sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
