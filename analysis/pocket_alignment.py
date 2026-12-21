#!/usr/bin/env python3
"""The command used for the Met-pocket table (MAFFT 7.526 L-INS-i, --localpair --maxiterate 100; run once, not part of the
verified figure pipeline).

Input: one FASTA of the 14 full-length sequences (6 MetRS-L, 5 NP ligases and the MetRS of E. coli (1F4L), L. parvula and
A. aeolicus), with the E. coli sequence named EcMetRS_1F4L. Output: the alignment and a table of the residues at the E. coli
pocket positions 12, 13, 14, 15, 52, 253, 256, 257, 260, 297 and 301 (author numbering of 1F4L = sequence position - 1, so
the column of E. coli position p is that of sequence residue p + 1).
Usage: python pocket_alignment.py sequences.faa out.aln out.tsv      (mafft on PATH)
"""
import csv
import subprocess
import sys

faa, out_aln, out_tsv = sys.argv[1:4]
POCKET = [12, 13, 14, 15, 52, 253, 256, 257, 260, 297, 301]
r = subprocess.run(["mafft", "--localpair", "--maxiterate", "100", "--quiet", faa], capture_output=True, text=True, check=True)
aln, name = {}, None
for line in r.stdout.splitlines():
    if line.startswith(">"):
        name = line[1:].strip()
        aln[name] = []
    else:
        aln[name].append(line.strip().upper())
aln = {k: "".join(v) for k, v in aln.items()}
open(out_aln, "w").write("".join(f">{k}\n{v}\n" for k, v in aln.items()))
ec = aln["EcMetRS_1F4L"]
pos2col, i = {}, 0
for j, ch in enumerate(ec):
    if ch != "-":
        i += 1
        pos2col[i] = j
with open(out_tsv, "w") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["protein"] + [f"Ec{p}" for p in POCKET])
    for k in aln:
        w.writerow([k] + [aln[k][pos2col[p + 1]] for p in POCKET])
print(open(out_tsv).read())
