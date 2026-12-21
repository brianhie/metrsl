#!/usr/bin/env python3
"""Fig 3b data prep: full-length sequences of the proteins drawn in the architecture panel, Pfam-A domains (pyhmmer,
i-Evalue <= 1e-3, envelope coordinates) and regex motifs (CxxC; HIGH-like H.GH in the first 80 aa; KMSKS-like K.S.S/T
after residue 200). Structure-based D1-D4 bounds for MetRS-L / NP members come from the segment_annotation.tsv in the
panel code; this script supplies lengths, Pfam domains of the references and motifs.
Outputs: $CACHE/struct/{arch_seqs.faa, arch_pfam.tsv, arch_motifs.tsv}"""
import os, sys, re, glob
import pandas as pd, pyhmmer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import DATA, GEN, CACHE
OUT = f"{CACHE}/struct"; os.makedirs(OUT, exist_ok=True)
M = f"{GEN}/profile/metrsl"


def read_fasta(fn):
    out, n, b = {}, None, []
    for line in open(fn):
        if line.startswith(">"):
            if n: out[n] = "".join(b)
            n, b = line[1:].split()[0], []
        else:
            b.append(line.strip())
    if n: out[n] = "".join(b)
    return out


seqs = {}
for q in ("Lpar_MetRSL", "Ralb_MetRSL", "Bstol_MetRSL"):
    a3m = f"{GEN}/struct/af2_metrsl/{q}.a3m"
    lines = [l.strip() for l in open(a3m) if l.strip() and not l.startswith("#")]
    seqs[q] = lines[1]
er = glob.glob(f"{GEN}/struct/af2_metrsl/Erysip_MetRSL_*.a3m")
if len(er) != 1:
    raise FileNotFoundError(er)
lines = [l.strip() for l in open(er[0]) if l.strip() and not l.startswith("#")]
seqs[os.path.basename(er[0])[:-4]] = lines[1]
seqs.update(read_fasta(f"{GEN}/struct/metrsl_members/members_new.faa"))
np_ = read_fasta(f"{M}/np_set.faa")
for k, v in np_.items():
    nm = "NP_" + k.split("|")[0].replace("NP_", "")
    seqs[nm] = v
ref = read_fasta(f"{M}/class1_refs.faa")
for k, nm in (("REF_SYM_ECOLI", "Ecoli_MetRS"), ("REF_SYQ_ECOLI", "Ecoli_GlnRS"), ("REF_SYE_THET8", "Tth_GluRS")):
    kk = [x for x in ref if x.startswith(k)]
    if len(kk) != 1:
        raise KeyError(k)
    seqs[nm] = ref[kk[0]]
seqs = {k: v.replace("*", "").replace("-", "").upper() for k, v in seqs.items()}
with open(f"{OUT}/arch_seqs.faa", "w") as f:
    for k, v in seqs.items():
        f.write(f">{k}\n{v}\n")
want = {"tRNA-synt_1g", "Anticodon_1", "tRNA_bind", "tRNA-synt_1c", "tRNA-synt_1c_C", "Anticodon_2", "Cupin_2", "PP-binding"}
with pyhmmer.plan7.HMMFile(os.path.join(DATA, "public", "pfam", "Pfam-A.hmm")) as fh:
    hmms = [h for h in fh if (h.name.decode() if isinstance(h.name, bytes) else h.name) in want]
if {(h.name.decode() if isinstance(h.name, bytes) else h.name) for h in hmms} != want:
    raise ValueError("missing Pfam models")
al = pyhmmer.easel.Alphabet.amino()
blk = pyhmmer.easel.TextSequenceBlock([pyhmmer.easel.TextSequence(name=k.encode(), sequence=v) for k, v in seqs.items()]).digitize(al)
rows = []
for top in pyhmmer.hmmsearch(hmms, blk, E=10, domE=10):
    qn = top.query.name.decode() if isinstance(top.query.name, bytes) else top.query.name
    for h in top:
        for d in h.domains:
            if d.i_evalue <= 1e-3:
                rows.append(dict(protein=h.name.decode() if isinstance(h.name, bytes) else h.name, pfam=qn, start=d.env_from,
                                 end=d.env_to, i_evalue=d.i_evalue, score=d.score))
pf = pd.DataFrame(rows).sort_values(["protein", "start"])
pf.to_csv(f"{OUT}/arch_pfam.tsv", sep="\t", index=False)
mot = []
for k, s in seqs.items():
    for m in re.finditer(r"(?=(C..C))", s):
        mot.append(dict(protein=k, motif="CxxC", start=m.start() + 1, seq=m.group(1)))
    h = [m for m in re.finditer(r"(?=(H.GH))", s[:80])]
    if h:
        mot.append(dict(protein=k, motif="HIGH", start=h[0].start() + 1, seq=h[0].group(1)))
    km = [m for m in re.finditer(r"(?=(KMSKS|KASSS|KMSKT|KFSTS|KASST|KMSRS))", s) if m.start() > 200]
    if km:
        mot.append(dict(protein=k, motif="KMSKS", start=km[0].start() + 1, seq=km[0].group(1)))
pd.DataFrame(mot).to_csv(f"{OUT}/arch_motifs.tsv", sep="\t", index=False)
print(pd.Series({k: len(v) for k, v in seqs.items()}).to_string())
print(pf.to_string())
print(pd.DataFrame(mot)[lambda x: x.motif != "CxxC"].to_string())
print(pd.DataFrame(mot)[lambda x: x.motif == "CxxC"].groupby("protein").size().to_string())
