#!/usr/bin/env python3
"""Fig 3b/3c/3d data prep: structure superposition, per-domain TM-scores, pocket mapping, renders,
and Pfam domain bounds of the reference class I aaRS (visualization-level computations only).

1. L. parvula MetRS-L AF2 model (struct/af2_metrsl, rank 1) vs E. coli MetRS crystal structure 1F4L chain A (the 
   local copy of the RCSB entry): TM-align whole chain and each MetRS-L domain (bounds: 
   profile/metrsl/segments/segment_annotation.tsv, member Lpar_MetRSL); TM-score normalised by the MetRS-L chain/domain.
2. Residue mapping from the TM-align structural alignment: E. coli Met-pocket residues (1F4L auth numbering) -> MetRS-L.
3. PyMOL (headless) renders: overview (MetRS-L by domain on transparent 1F4L + bound Met) and pocket close-up.
4. pyhmmer: Pfam-A domains (tRNA-synt_1g, Anticodon_1, tRNA_bind, tRNA-synt_1c, tRNA-synt_1c_C, Anticodon_2,
   Cupin_2, PP-binding) on the reference sequences (E. coli MetRS P00959, E. coli GlnRS P00962, T. thermophilus
   GluRS P27000) and all MetRS-L / NP sequences used in Fig 3b; CxxC motifs and HIGH / KMSKS-like motifs by regex.
Outputs: $CACHE/struct/*"""
import os, sys, re, glob, json, subprocess, shutil
import numpy as np, pandas as pd
from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Select
from Bio.PDB.Polypeptide import three_to_index, index_to_one
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import GEN, CACHE

OUT = f"{CACHE}/struct"; os.makedirs(OUT, exist_ok=True)
AF2 = f"{GEN}/struct/af2_metrsl"
model = sorted(glob.glob(f"{AF2}/Lpar_MetRSL_unrelaxed_rank_001_*.pdb"))
scores = sorted(glob.glob(f"{AF2}/Lpar_MetRSL_scores_rank_001_*.json"))
if len(model) != 1 or len(scores) != 1:
    raise FileNotFoundError(f"expected one rank-1 Lpar_MetRSL model/scores, got {model} {scores}")
model, scores = model[0], scores[0]
cif = f"{GEN}/interact/pdb_ref/dl_1f4l/1F4L.cif"
shutil.copy(cif, f"{OUT}/1F4L.cif")
seg = pd.read_csv(f"{GEN}/profile/metrsl/segments/segment_annotation.tsv", sep="\t")
dom = seg[seg.member == "Lpar_MetRSL"][["segment", "start", "end"]]
if len(dom) != 4:
    raise ValueError(f"expected 4 Lpar_MetRSL domains, got {dom}")

# ---- E. coli 1F4L chain A (protein) + bound Met
st = MMCIFParser(QUIET=True).get_structure("1F4L", f"{OUT}/1F4L.cif")
chains = [ch for ch in st[0] if sum(1 for r in ch if r.id[0] == " ") > 300]
ec = chains[0]


class ProtSel(Select):
    def accept_residue(self, r):
        return r.get_parent().id == ec.id and r.id[0] == " "


io = PDBIO(); io.set_structure(st); io.save(f"{OUT}/ecoli_1F4L_A.pdb", ProtSel())
met = [r for r in st[0].get_residues() if r.id[0].startswith("H_") and r.get_resname() == "MET"]
if not met:
    raise ValueError("no bound Met in 1F4L")


class MetSel(Select):
    def accept_residue(self, r):
        return r is met[0]


io.save(f"{OUT}/ecoli_1F4L_Met.pdb", MetSel())


def tmalign(a, b, extra=()):
    r = subprocess.run(["TMalign", a, b, *extra], capture_output=True, text=True, check=True)
    txt = r.stdout
    tm1 = float(re.search(r"TM-score= ([\d.]+) \((?:if )?normalized by length of (?:Chain_1|Structure_1)", txt).group(1))
    tm2 = float(re.search(r"TM-score= ([\d.]+) \((?:if )?normalized by length of (?:Chain_2|Structure_2)", txt).group(1))
    m = re.search(r"Aligned length=\s*(\d+), RMSD=\s*([\d.]+), Seq_ID=n_identical/n_aligned=\s*([\d.]+)", txt)
    lines = txt.split("\n")
    k = [i for i, l in enumerate(lines) if l.startswith('(":" denotes')]
    if len(k) != 1:
        raise ValueError("TM-align alignment block not found")
    aln = lines[k[0] + 1:k[0] + 4]
    return dict(tm_chain1=tm1, tm_chain2=tm2, aligned=int(m.group(1)), rmsd=float(m.group(2)), seqid=float(m.group(3)),
                aln=aln, raw=txt)


whole = tmalign(model, f"{OUT}/ecoli_1F4L_A.pdb", ["-m", f"{OUT}/tm_matrix.txt"])
open(f"{OUT}/tmalign_whole.txt", "w").write(whole["raw"])
# rotation: x2 = t + U x1 (TM-align matrix rotates chain 1 onto chain 2)
ml = [l for l in open(f"{OUT}/tm_matrix.txt") if re.match(r"^\s*[012]\s", l)]
t = np.array([float(l.split()[1]) for l in ml]); U = np.array([[float(x) for x in l.split()[2:5]] for l in ml])
lp = PDBParser(QUIET=True).get_structure("lp", model)
for a in lp.get_atoms():
    a.set_coord(t + U @ a.get_coord())
io2 = PDBIO(); io2.set_structure(lp); io2.save(f"{OUT}/lpar_metrsl_sup.pdb")

# per-domain TM-align (domain = chain 1)
lp0 = PDBParser(QUIET=True).get_structure("lp0", model)
domres = []
for r in dom.itertuples():
    class DSel(Select):
        def accept_residue(self, res, a=r.start, b=r.end):
            return a <= res.id[1] <= b
    fn = f"{OUT}/lpar_{r.segment}.pdb"
    io3 = PDBIO(); io3.set_structure(lp0); io3.save(fn, DSel())
    x = tmalign(fn, f"{OUT}/ecoli_1F4L_A.pdb")
    domres.append(dict(segment=r.segment, start=int(r.start), end=int(r.end), tm_domain=x["tm_chain1"], aligned=x["aligned"],
                       rmsd=x["rmsd"], seqid=x["seqid"]))
    print(r.segment, x["tm_chain1"], x["aligned"], x["rmsd"], flush=True)

# ---- residue mapping through the whole-chain structural alignment
def resids(path, chain=None):
    s = PDBParser(QUIET=True).get_structure("x", path)
    out = []
    for ch in s[0]:
        if chain and ch.id != chain:
            continue
        for r in ch:
            if r.id[0] == " ":
                out.append((r.id[1], index_to_one(three_to_index(r.get_resname()))))
    return out
r1 = resids(model); r2 = resids(f"{OUT}/ecoli_1F4L_A.pdb")
a1, mk, a2 = whole["aln"]
if a1.replace("-", "") != "".join(x[1] for x in r1) or a2.replace("-", "") != "".join(x[1] for x in r2):
    raise ValueError("TM-align alignment strings do not match the structure sequences")
i = j = 0; pairs = {}
for c1, c2 in zip(a1, a2):
    if c1 != "-" and c2 != "-":
        pairs[r2[j][0]] = (r1[i][0], r1[i][1], r2[j][1], c1 != "-" and c2 != "-")
    i += c1 != "-"; j += c2 != "-"
pd.DataFrame([dict(ecoli_resnum=k, ecoli_res=v[2], metrsl_resnum=v[0], metrsl_res=v[1]) for k, v in sorted(pairs.items())]).to_csv(
    f"{OUT}/residue_pairs_tmalign.tsv", sep="\t", index=False)
pocket_ec = [12, 13, 14, 15, 52, 253, 256, 257, 260, 297, 301]
pmap = [dict(ecoli_resnum=k, ecoli_res=pairs[k][2] if k in pairs else "-", metrsl_resnum=pairs[k][0] if k in pairs else None,
             metrsl_res=pairs[k][1] if k in pairs else "-") for k in pocket_ec]
# distance of each mapped MetRS-L pocket residue to the crystal Met (after superposition)
lps = PDBParser(QUIET=True).get_structure("s", f"{OUT}/lpar_metrsl_sup.pdb")
metxyz = np.array([a.get_coord() for a in met[0]])
lres = {r.id[1]: r for r in lps[0].get_residues()}
for p in pmap:
    if p["metrsl_resnum"] is not None:
        xyz = np.array([a.get_coord() for a in lres[p["metrsl_resnum"]]])
        p["min_dist_to_Met_A"] = float(np.min(np.linalg.norm(xyz[:, None] - metxyz[None], axis=2)))
pd.DataFrame(pmap).to_csv(f"{OUT}/pocket_map_tmalign.tsv", sep="\t", index=False)
print(pd.DataFrame(pmap).to_string(), flush=True)

# ---- pLDDT / pTM
sc = json.load(open(scores))
pl = np.array(sc["plddt"], dtype=float)
np.save(f"{OUT}/lpar_metrsl_plddt.npy", pl)
summ = dict(model=model, scores=scores, crystal="1F4L chain " + ec.id, mean_plddt=float(pl.mean()), ptm=float(sc.get("ptm", np.nan)),
            whole=dict((k, v) for k, v in whole.items() if k not in ("raw", "aln")), domains=domres, met_resname=met[0].get_resname())
json.dump(summ, open(f"{OUT}/struct_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1), flush=True)

# ---- PyMOL renders (headless)
import pymol
pymol.finish_launching(["pymol", "-qc"])
from pymol import cmd
from figstyle import DOMAIN as DC
hexrgb = lambda h: [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
cmd.load(f"{OUT}/ecoli_1F4L_A.pdb", "ec"); cmd.load(f"{OUT}/lpar_metrsl_sup.pdb", "lp"); cmd.load(f"{OUT}/ecoli_1F4L_Met.pdb", "met")
cmd.hide("everything")
cmd.bg_color("white"); cmd.set("ray_opaque_background", 0); cmd.set("antialias", 2); cmd.set("ray_shadows", 0)
cmd.set("cartoon_fancy_helices", 1); cmd.set("ambient", 0.45); cmd.set("specular", 0.1)
cmd.show("cartoon", "ec or lp")
cmd.set_color("ecgrey", hexrgb("#c2c2c2")); cmd.color("ecgrey", "ec"); cmd.set("cartoon_transparency", 0.55, "ec")
cmd.color("grey50", "lp")
for r in dom.itertuples():
    cmd.set_color(f"c_{r.segment}", hexrgb(DC[r.segment])); cmd.color(f"c_{r.segment}", f"lp and resi {r.start}-{r.end}")
cmd.show("sticks", "met"); cmd.set_color("metc", hexrgb("#191919")); cmd.color("metc", "met and elem C")
cmd.util.cnc("met")
cmd.orient("lp")
cmd.turn("x", -60); cmd.turn("y", 20)
cmd.zoom("lp", 2)
cmd.png(f"{OUT}/render_overview.png", width=1600, height=1300, dpi=300, ray=1)
# pocket close-up: mapped MetRS-L residues (coloured) vs E. coli residues (grey), bound Met
lp_sel = "+".join(str(p["metrsl_resnum"]) for p in pmap if p["metrsl_resnum"] is not None and p["ecoli_resnum"] in (12, 13, 15, 52, 253, 297, 301))
ec_sel = "+".join(str(k) for k in (12, 13, 15, 52, 253, 297, 301))
cmd.hide("everything"); cmd.show("cartoon", "lp within 12 of met"); cmd.set("cartoon_transparency", 0.75, "lp")
cmd.show("sticks", f"lp and resi {lp_sel} and not name N+C+O"); cmd.show("sticks", f"ec and resi {ec_sel} and not name N+C+O")
cmd.set("stick_radius", 0.18); cmd.set("stick_transparency", 0.0)
cmd.color("ecgrey", "ec and elem C"); cmd.util.cnc("ec")
cmd.set_color("lpstick", hexrgb("#6a4ce2")); cmd.color("lpstick", f"lp and resi {lp_sel} and elem C"); cmd.util.cnc(f"lp and resi {lp_sel}")
cmd.show("sticks", "met"); cmd.color("metc", "met and elem C"); cmd.util.cnc("met")
cmd.orient(f"met or (lp and resi {lp_sel})"); cmd.zoom(f"met or (lp and resi {lp_sel})", 3)
cmd.png(f"{OUT}/render_pocket.png", width=1200, height=1100, dpi=300, ray=1)
# 2D projections of selected atoms for matplotlib labels (pocket close-up): screen coordinates are not exported by
# PyMOL headless, so labels are placed in the panel by residue name only.
print("done")
