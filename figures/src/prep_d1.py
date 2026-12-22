#!/usr/bin/env python3
"""Fig 3c data prep: B. fibrisolvens DSM 3071 (D1) MetRS-L with tRNA^Met and L-Met placed by superposition.

Homology placement only (no co-folding):
1. Model: the AlphaFold3 model with the full MSA and no templates (top-ranked sample; SEQRES added,
   'dropin' PDB) + its metrics json; until then the ESMFold2 single-sequence model (Bfib_MetRSL.pdb). Native numbering
   (M1 = residue 1) checked against SEQRES; identities of the marked residues checked; mean pLDDT from B-factors, pTM from json.
2. tRNA^Met from A. aeolicus MetRS-tRNA^Met (PDB 2CSX, RCSB mmCIF; the local copy): the MetRS chain and the tRNA chain with
   the most contacts to it; anticodon bases 34-36 located (C-A-U).
3. Two placements of that tRNA into the D1 frame, both from TM-align rotation matrices (x_ref = t + U x_D1, inverted):
     global  : whole D1 chain -> 2CSX MetRS chain
     D4      : D1 anticodon-binding domain (segmentation, Bfib_MetRSL D4_Cterm) -> 2CSX MetRS chain
   For each: TM-scores (by D1 query and by reference), RMSD, aligned length; protein-tRNA heavy-atom clashes (< 2.5 A);
   anticodon (34-36) distance to R506 / D652 side chains and D4 residues within 4.5 A of 34-36; 3' end to the HIGH site.
   The placement with fewer clashes and the anticodon at D4 is used for the render (choice recorded, not hard-coded).
4. L-Met from E. coli MetRS-Met (PDB 1F4L chain A): TM-align D1 -> 1F4L chain A, Met carried over; distances to the marked
   pocket residues; D1 -> E. coli residue mapping of every marked residue from the structural alignment.
5. Render (PyMOL, headless, orthoscopic, display frame = principal axes of the complex): the image-to-angstrom mapping is
   measured on two probe spheres and stored, so the figure code can place labels in model coordinates.
Outputs: $CACHE/struct_d1/*"""
import os, sys, re, json, subprocess, shutil
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Select
from Bio.PDB.Polypeptide import three_to_index, index_to_one
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import GEN, CACHE, DATA

OUT = f"{CACHE}/struct_d1"; os.makedirs(OUT, exist_ok=True)
AF3 = f"{DATA}/structures/af3_metrsl_d1"
MODEL = f"{AF3}/D1MetRSL_AF3_fullMSA_top_dropin.pdb"          # AlphaFold3, full MSA, no templates
METRICS = f"{AF3}/D1MetRSL_AF3_fullMSA_top_metrics.json"
CIF_2CSX = f"{GEN}/interact/pdb_ref/dl_1f4l/2CSX.cif"          # RCSB entry file (crystal structure, not a model)
F1F4L_A, F1F4L_MET = f"{CACHE}/struct/ecoli_1F4L_A.pdb", f"{CACHE}/struct/ecoli_1F4L_Met.pdb"   # from prep_struct.py
SEG = f"{GEN}/profile/metrsl/segments/segment_annotation.tsv"
# marked residues (D1 native numbering; experiments/constructs.tsv P02, P05-P08, P09, P10-P12)
MARK = {"catalytic": [("H", 31), ("H", 34), ("K", 433)], "pocket": [("N", 388), ("Y", 392)],
        "anticodon": [("R", 506), ("D", 652)], "pocket_minor": [("D", 65), ("W", 344), ("M", 23)]}
ROT_DEG = (0.0, 0.0, 0.0)        # extra display rotation about x, y, z (deg), applied after the principal-axes frame
for p in (MODEL, METRICS, CIF_2CSX, F1F4L_A, F1F4L_MET, SEG):
    if not os.path.exists(p):
        raise FileNotFoundError(p)
shutil.copy(CIF_2CSX, f"{OUT}/2CSX.cif")


def heavy(atoms):
    return [a for a in atoms if a.element not in ("H", "D")]


def tmalign(a, b, mfile):
    r = subprocess.run(["TMalign", a, b, "-m", mfile], capture_output=True, text=True, check=True)
    txt = r.stdout
    tm1 = float(re.search(r"TM-score= ([\d.]+) \((?:if )?normalized by length of (?:Chain_1|Structure_1)", txt).group(1))
    tm2 = float(re.search(r"TM-score= ([\d.]+) \((?:if )?normalized by length of (?:Chain_2|Structure_2)", txt).group(1))
    m = re.search(r"Aligned length=\s*(\d+), RMSD=\s*([\d.]+), Seq_ID=n_identical/n_aligned=\s*([\d.]+)", txt)
    lines = txt.split("\n")
    k = [i for i, l in enumerate(lines) if l.startswith('(":" denotes')]
    if len(k) != 1:
        raise ValueError("TM-align alignment block not found")
    ml = [l for l in open(mfile) if re.match(r"^\s*[012]\s", l)]
    if len(ml) != 3:
        raise ValueError(f"TM-align matrix not parsed from {mfile}")
    t = np.array([float(l.split()[1]) for l in ml]); U = np.array([[float(x) for x in l.split()[2:5]] for l in ml])
    return dict(tm_query=tm1, tm_ref=tm2, aligned=int(m.group(1)), rmsd=float(m.group(2)), seqid=float(m.group(3)),
                aln=lines[k[0] + 1:k[0] + 4], t=t, U=U)


def seq_of(chain):
    return [(r.id[1], index_to_one(three_to_index(r.get_resname()))) for r in chain if r.id[0] == " "]


# ---------------------------------------------------------------- 1. D1 model
d1 = PDBParser(QUIET=True).get_structure("d1", MODEL)
d1c = [c for c in d1[0]]
if len(d1c) != 1:
    raise ValueError(f"expected one chain in {MODEL}")
d1c = d1c[0]
d1seq = seq_of(d1c)
seqres = []
for l in open(MODEL):
    if l.startswith("SEQRES"):
        seqres += l[19:].split()
seqres = "".join(index_to_one(three_to_index(x)) for x in seqres)
if [n for n, _ in d1seq] != list(range(1, len(d1seq) + 1)) or "".join(a for _, a in d1seq) != seqres:
    raise ValueError("D1 model numbering is not native 1..N or does not match SEQRES")
NRES = len(d1seq)
res_aa = dict(d1seq)
for grp, lst in MARK.items():
    for aa, n in lst:
        if res_aa.get(n) != aa:
            raise ValueError(f"D1 residue {n} is {res_aa.get(n)}, expected {aa} ({grp})")
ca_b = np.array([r["CA"].get_bfactor() for r in d1c if r.id[0] == " "])
plddt = ca_b * (100.0 if ca_b.max() <= 1.0 else 1.0)
met_json = json.load(open(METRICS))
seg = pd.read_csv(SEG, sep="\t")
dom = seg[seg.member == "Bfib_MetRSL"][["segment", "start", "end"]].sort_values("start")
if list(dom.segment) != ["D1_Rossmann_N", "D2_insertion", "D3_Rossmann_C_KMSKS", "D4_Cterm"]:
    raise ValueError(f"unexpected Bfib_MetRSL segments: {list(dom.segment)}")
dom = [dict(segment=r.segment, start=int(r.start), end=int(r.end)) for r in dom.itertuples()]
D4 = [d for d in dom if d["segment"] == "D4_Cterm"][0]
for g_, lst in MARK.items():
    pass
io = PDBIO()
io.set_structure(d1); io.save(f"{OUT}/d1_model.pdb")


class RangeSel(Select):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def accept_residue(self, r):
        return self.a <= r.id[1] <= self.b and r.id[0] == " "


io.save(f"{OUT}/d1_D4.pdb", RangeSel(D4["start"], D4["end"]))

# ---------------------------------------------------------------- 2. 2CSX: MetRS chain + its tRNA
cs = MMCIFParser(QUIET=True).get_structure("2CSX", f"{OUT}/2CSX.cif")
prot = [c for c in cs[0] if sum(1 for r in c if r.id[0] == " " and r.get_resname() in ("MET", "LYS", "LEU", "ALA", "GLY")) > 50]
rna = [c for c in cs[0] if sum(1 for r in c if r.id[0] == " " and r.get_resname() in ("A", "C", "G", "U")) > 50]
if not prot or not rna:
    raise ValueError("2CSX: protein or tRNA chains not found")
best = None
for pc in prot:
    pk = cKDTree(np.array([a.coord for a in heavy(pc.get_atoms()) if a.get_parent().id[0] == " "]))
    for rc in rna:
        ra = np.array([a.coord for a in heavy(rc.get_atoms()) if a.get_parent().id[0] == " "])
        n = int(sum(len(x) > 0 for x in pk.query_ball_point(ra, 4.0)))
        if best is None or n > best[2]:
            best = (pc, rc, n)
pc, rc, ncont = best
print(f"2CSX: MetRS chain {pc.id} + tRNA chain {rc.id} ({ncont} tRNA atoms within 4 A)", flush=True)


class ChainSel(Select):
    def __init__(self, cid):
        self.cid = cid

    def accept_residue(self, r):
        return r.get_parent().id == self.cid and r.id[0] == " "


io2 = PDBIO(); io2.set_structure(cs)
io2.save(f"{OUT}/ref_2CSX_{pc.id}.pdb", ChainSel(pc.id)); io2.save(f"{OUT}/ref_2CSX_{rc.id}_tRNA.pdb", ChainSel(rc.id))
rres = [r for r in rc if r.id[0] == " "]
rnum = {r.id[1]: r for r in rres}
if all(n in rnum for n in (34, 35, 36)) and [rnum[n].get_resname() for n in (34, 35, 36)] == ["C", "A", "U"]:
    anti = [34, 35, 36]
else:
    raise ValueError(f"2CSX tRNA chain {rc.id}: positions 34-36 are not C-A-U "
                     f"({[rnum[n].get_resname() if n in rnum else None for n in (34, 35, 36)]})")
last_nt = max(rnum)

# ---------------------------------------------------------------- 3. placements
prot_atoms = heavy([a for a in d1c.get_atoms()])
pxyz = np.array([a.coord for a in prot_atoms]); ptree = cKDTree(pxyz)
p_res = np.array([a.get_parent().id[1] for a in prot_atoms])
t_atoms = heavy([a for r in rres for a in r])
txyz_ref = np.array([a.coord for a in t_atoms]); t_res = np.array([a.get_parent().id[1] for a in t_atoms])


def side(n):
    r = d1c[n]
    at = [a for a in heavy(r) if a.get_id() not in ("N", "C", "O")]   # CA + side chain
    return np.array([a.coord for a in at])


def placement(name, query):
    x = tmalign(query, f"{OUT}/ref_2CSX_{pc.id}.pdb", f"{OUT}/tm_{name}_2CSX.txt")
    U, t = x["U"], x["t"]
    txyz = (txyz_ref - t) @ U          # inverse of x_ref = t + U x  ->  x = U^T (x_ref - t); row-vector form
    pairs = ptree.query_ball_point(txyz, 2.5)
    clash_pairs = int(sum(len(p) for p in pairs))
    clash_nt = sorted(set(int(t_res[i]) for i, p in enumerate(pairs) if p))
    clash_res = sorted(set(int(p_res[j]) for p in pairs for j in p))
    am = np.isin(t_res, anti)
    ac = txyz[am]
    d_r506 = float(np.min(np.linalg.norm(ac[:, None] - side(506)[None], axis=2)))
    d_d652 = float(np.min(np.linalg.norm(ac[:, None] - side(652)[None], axis=2)))
    near = ptree.query_ball_point(ac, 4.5)
    d4_near = sorted(set(int(p_res[j]) for p in near for j in p if D4["start"] <= p_res[j] <= D4["end"]))
    arm = np.isin(t_res, list(range(27, 44)))           # anticodon stem-loop 27-43
    arm_pairs = ptree.query_ball_point(txyz[arm], 2.5)
    arm_clash = int(sum(len(p) for p in arm_pairs))
    # clash breakdown by tRNA region (standard numbering) and by D1 domain
    REG = {"acceptor stem 1-7/66-72": list(range(1, 8)) + list(range(66, 73)), "D arm 8-26": list(range(8, 27)),
           "anticodon arm 27-43": list(range(27, 44)), "variable loop 44-48": list(range(44, 49)), "T arm 49-65": list(range(49, 66)),
           "3' end 73-76": list(range(73, 77))}
    by_reg = {k: int(sum(len(p) for p, rr in zip(pairs, t_res) if rr in v)) for k, v in REG.items()}
    dom_of = lambda n: next((d["segment"] for d in dom if d["start"] <= n <= d["end"]), "unassigned")
    by_dom = {}
    for p in pairs:
        for j in p:
            k = dom_of(int(p_res[j])); by_dom[k] = by_dom.get(k, 0) + 1
    endm = t_res == last_nt
    hi = np.vstack([side(31), side(34)])
    d_end_high = float(np.min(np.linalg.norm(txyz[endm][:, None] - hi[None], axis=2)))
    res = dict(name=name, query=os.path.basename(query), tm_query=x["tm_query"], tm_ref=x["tm_ref"], rmsd=x["rmsd"], aligned=x["aligned"],
               seqid=x["seqid"], clash_pairs_2p5A=clash_pairs, clash_nucleotides=len(clash_nt), clash_protein_residues=len(clash_res),
               anticodon_arm_clash_pairs=arm_clash, anticodon_min_dist_R506_A=round(d_r506, 2), anticodon_min_dist_D652_A=round(d_d652, 2),
               D4_residues_within_4p5A_of_34_36=d4_near, end_nt=int(last_nt), end_nt_min_dist_HIGH_A=round(d_end_high, 2),
               clash_pairs_by_tRNA_region=by_reg, clash_pairs_by_domain=by_dom, clash_protein_residue_list=clash_res)
    print(json.dumps(res), flush=True)
    return res, txyz


plc = {}
plc["global"], txyz_g = placement("global", f"{OUT}/d1_model.pdb")
plc["D4"], txyz_d4 = placement("D4", f"{OUT}/d1_D4.pdb")
# choice (declared rule): anticodon at D4 (>= 1 D4 residue within 4.5 A of 34-36) required; fewer protein-tRNA clash pairs wins,
# but totals within 5% of each other count as a tie, decided by fewer anticodon-arm clash pairs, then fewer clashing nucleotides
ok = {k: len(v["D4_residues_within_4p5A_of_34_36"]) > 0 for k, v in plc.items()}
cands = [k for k in plc if ok[k]] or list(plc)
cmin = min(plc[k]["clash_pairs_2p5A"] for k in cands)
tied = [k for k in cands if plc[k]["clash_pairs_2p5A"] <= 1.05 * cmin]
chosen = min(tied, key=lambda k: (plc[k]["anticodon_arm_clash_pairs"], plc[k]["clash_nucleotides"]))
choice_basis = ("total clashes within 5% (tie): fewer anticodon-arm clashes" if len(tied) > 1 else "fewer protein-tRNA clashes")
print("chosen placement:", chosen, flush=True)
txyz = txyz_d4 if chosen == "D4" else txyz_g

# ---------------------------------------------------------------- 4. Met from 1F4L
xm = tmalign(f"{OUT}/d1_model.pdb", F1F4L_A, f"{OUT}/tm_global_1F4L.txt")
met = PDBParser(QUIET=True).get_structure("met", F1F4L_MET)
met_atoms = heavy(list(met.get_atoms()))
mxyz = (np.array([a.coord for a in met_atoms]) - xm["t"]) @ xm["U"]
met_d = {f"{aa}{n}": round(float(np.min(np.linalg.norm(mxyz[:, None] - side(n)[None], axis=2))), 2)
         for g_ in ("pocket", "pocket_minor", "catalytic") for aa, n in MARK[g_]}
met_clash = int(sum(len(p) for p in ptree.query_ball_point(mxyz, 2.5)))
met_d_all = {f"{aa}{n}": round(float(np.min(np.linalg.norm(mxyz[:, None] - np.array([a.coord for a in heavy(d1c[n])])[None], axis=2))), 2)
             for g_ in ("pocket", "pocket_minor", "catalytic") for aa, n in MARK[g_]}
# every D1 residue with a heavy atom < 2.5 A from the placed Met (steric overlap; 2026-12-21: not only the marked residues)
met_overlap = {}
for r_ in d1c:
    if r_.id[0] != " ":
        continue
    dmin = float(np.min(np.linalg.norm(mxyz[:, None] - np.array([a.coord for a in heavy(r_)])[None], axis=2)))
    if dmin < 2.5:
        met_overlap[f"{index_to_one(three_to_index(r_.get_resname()))}{r_.id[1]}"] = round(dmin, 2)
# D1 -> E. coli mapping through the structural alignment
ec = PDBParser(QUIET=True).get_structure("ec", F1F4L_A)
ec_seq = seq_of([c for c in ec[0]][0])
a1, mk, a2 = xm["aln"]
if a1.replace("-", "") != "".join(a for _, a in d1seq) or a2.replace("-", "") != "".join(a for _, a in ec_seq):
    raise ValueError("TM-align alignment strings do not match the D1 / 1F4L sequences")
i = j = 0; d2e = {}
for c1, c2 in zip(a1, a2):
    if c1 != "-" and c2 != "-":
        d2e[d1seq[i][0]] = f"{ec_seq[j][1]}{ec_seq[j][0]}"
    i += c1 != "-"; j += c2 != "-"
mapping = {f"{aa}{n}": d2e.get(n, "-") for g_, lst in MARK.items() for aa, n in lst}
print("D1 -> E. coli:", mapping, "| Met distances:", met_d, flush=True)

# ---------------------------------------------------------------- 5. display frame + render
allxyz = np.vstack([pxyz, txyz])
cen = allxyz.mean(axis=0)
w_, V = np.linalg.eigh(np.cov((allxyz - cen).T))
Q = V[:, ::-1].T                                     # rows: PC1, PC2, PC3
if (Q @ (txyz.mean(axis=0) - cen))[1] < 0:            # tRNA on top
    Q[1] *= -1
pk = np.vstack([side(388), side(392)]).mean(axis=0)
if (Q @ (pk - cen))[2] < 0:                           # Met pocket faces the viewer
    Q[2] *= -1
if np.linalg.det(Q) < 0:
    Q[0] *= -1


def rot(ax, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]


# orientation search: maximise the worst visibility (not occluded in the orthoscopic projection) over the marked groups,
# the anticodon bases and the Met; rotations about y (spin) and x (tilt) of the principal-axes frame
# occluders = what is drawn: protein backbone (cartoon), marked side chains, tRNA backbone + anticodon bases, Met
marked = {n for lst in MARK.values() for _, n in lst}
bb_names = {"N", "CA", "C", "O"}
p_draw = np.array([a.coord for a in prot_atoms if a.get_id() in bb_names or a.get_parent().id[1] in marked])
rna_bb = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'", "C2'", "C1'", "O4'"}
t_draw = np.array([xyz for a, xyz, rr in zip(t_atoms, txyz, t_res) if a.get_id() in rna_bb or rr in anti])
all_atoms_xyz = np.vstack([p_draw, t_draw, mxyz])
targets = {}
for g_, lst in MARK.items():
    if g_ == "pocket_minor":
        continue
    targets[g_] = np.vstack([side(n) for _, n in lst])
targets["anticodon_bases"] = txyz[np.isin(t_res, anti)]
targets["met"] = mxyz


def visibility(Qm):
    A = (all_atoms_xyz - cen) @ Qm.T
    tree2 = cKDTree(A[:, :2])
    out = {}
    for k_, T in targets.items():
        Tt = (T - cen) @ Qm.T
        vis = 0
        for pt in Tt:
            idx = tree2.query_ball_point(pt[:2], 1.6)
            vis += not any(A[i, 2] > pt[2] + 1.5 for i in idx)
        out[k_] = vis / len(Tt)
    return out


best_v = None
for ay in range(-180, 180, 15):
    for ax_ in range(-60, 61, 15):
        Qc = rot("y", ay) @ rot("x", ax_) @ Q
        Qc2 = Qc.copy()
        if (Qc2 @ (txyz.mean(axis=0) - cen))[1] < 0:      # keep the tRNA above the protein
            continue
        v = visibility(Qc2)
        score = min(v.values()) + 0.2 * np.mean(list(v.values()))
        if best_v is None or score > best_v[0]:
            best_v = (score, ay, ax_, v)
print("orientation search: best spin %d deg, tilt %d deg, visibility %s" % (best_v[1], best_v[2], {k: round(x, 2) for k, x in best_v[3].items()}), flush=True)
Q = rot("y", best_v[1]) @ rot("x", best_v[2]) @ Q
Q = rot("z", ROT_DEG[2]) @ rot("y", ROT_DEG[1]) @ rot("x", ROT_DEG[0]) @ Q
VIS = dict(spin_deg=best_v[1], tilt_deg=best_v[2], visibility={k: round(float(x), 3) for k, x in best_v[3].items()})
disp = lambda xyz: (np.asarray(xyz) - cen) @ Q.T
# 2026-12-21 (AlphaFold3 model): keep the camera of the ESMFold2 render - the model is fitted onto that render's display frame
from frame_ref import fit_to_reference, REF_DIR
_R, _t, _rms, _n = fit_to_reference(d1c, f"{REF_DIR}/struct_d1/disp_d1.pdb")
disp = lambda xyz: np.asarray(xyz) @ _R.T + _t
VIS = dict(camera=f"the ESMFold2 render's display frame (Kabsch fit of {_n} backbone atoms onto {REF_DIR}/struct_d1/disp_d1.pdb)",
           fit_rmsd_A=round(_rms, 2), search_result_not_used=VIS)
print(f"camera: fitted onto the ESMFold2 render frame, {_n} atoms, RMSD {_rms:.2f} A", flush=True)
for a in d1c.get_atoms():
    a.set_coord(disp(a.coord))
io3 = PDBIO(); io3.set_structure(d1); io3.save(f"{OUT}/disp_d1.pdb")
for a, xyz in zip(t_atoms, txyz):
    a.set_coord(disp(xyz))
io4 = PDBIO(); io4.set_structure(cs); io4.save(f"{OUT}/disp_tRNA.pdb", ChainSel(rc.id))
for a, xyz in zip(met_atoms, mxyz):
    a.set_coord(disp(xyz))
io5 = PDBIO(); io5.set_structure(met); io5.save(f"{OUT}/disp_met.pdb")

d_all = disp(allxyz)
lo_, hi_ = d_all.min(axis=0), d_all.max(axis=0)
pad = 4.0
x0, x1, y0, y1 = lo_[0] - pad, hi_[0] + pad, lo_[1] - pad, hi_[1] + pad
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
Wpx = 1800; Hpx = int(round(Wpx * (y1 - y0) / (x1 - x0)))
fov = 20.0
dcam = ((y1 - y0) / 2) / np.tan(np.radians(fov / 2))
zr = float(np.abs(d_all[:, 2]).max()) + 10

import pymol
pymol.finish_launching(["pymol", "-qc"])
from pymol import cmd
from figstyle import D1VIEW as PAL
hexrgb = lambda h: [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def setup_view():
    cmd.set("field_of_view", fov); cmd.set("orthoscopic", 1)
    cmd.set_view((1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -dcam, cx, cy, 0, dcam - zr, dcam + zr, 1))


# probe render: two spheres at known display coordinates -> measured pixel mapping
cmd.bg_color("white"); cmd.set("ray_opaque_background", 1); cmd.set("antialias", 0); cmd.set("ray_shadows", 0)
probes = [(x0 + 8, y1 - 8), (x1 - 8, y0 + 8)]
for k, (px, py) in enumerate(probes):
    cmd.pseudoatom(f"probe{k}", pos=[float(px), float(py), 0.0]); cmd.show_as("spheres", f"probe{k}")
    cmd.set("sphere_scale", 2.0, f"probe{k}"); cmd.color("red", f"probe{k}")
cmd.set("ambient", 1.0); cmd.set("direct", 0.0); cmd.set("reflect", 0.0); cmd.set("specular", 0)
setup_view()
cmd.png(f"{OUT}/probe.png", width=Wpx, height=Hpx, dpi=300, ray=1)
import matplotlib.image as mpimg
im = mpimg.imread(f"{OUT}/probe.png")
red = (im[..., 0] > 0.6) & (im[..., 1] < 0.4) & (im[..., 2] < 0.4)
from scipy import ndimage
lab, nlab = ndimage.label(red)
if nlab != 2:
    raise ValueError(f"probe render: expected 2 red blobs, found {nlab}")
cents = ndimage.center_of_mass(red, lab, [1, 2])          # (row, col)
cents = sorted(cents, key=lambda rc_: rc_[1])              # left probe first
(r_a, c_a), (r_b, c_b) = cents
sx = (c_b - c_a) / (probes[1][0] - probes[0][0]); sy = (r_b - r_a) / (probes[1][1] - probes[0][1])   # px per A (sy < 0)
ext = [probes[0][0] - c_a / sx, probes[0][0] + (Wpx - c_a) / sx, probes[0][1] - (Hpx - r_a) / (-sy), probes[0][1] + r_a / (-sy)]
pred_sx = Wpx / (x1 - x0)
print(f"probe scale {sx:.3f} px/A (predicted {pred_sx:.3f}); extent {ext}", flush=True)
if abs(sx - pred_sx) / pred_sx > 0.03 or abs(abs(sy) - sx) / sx > 0.02:
    raise ValueError(f"orthoscopic mapping check failed: sx {sx:.3f} sy {sy:.3f} predicted {pred_sx:.3f}")
cmd.delete("probe*")

# real render
cmd.reinitialize()
import matte                                           # matte style (2026-12-21): soft light, no specular, thin dark outlines
matte.apply(cmd, outline_gain=0.10)
cmd.set("cartoon_transparency", 0.0)
cmd.load(f"{OUT}/disp_d1.pdb", "p"); cmd.load(f"{OUT}/disp_tRNA.pdb", "t"); cmd.load(f"{OUT}/disp_met.pdb", "m")
cmd.hide("everything"); cmd.show("cartoon", "p or t")
cmd.set("cartoon_ring_mode", 0, "t"); cmd.set("cartoon_nucleic_acid_mode", 4); cmd.set("cartoon_tube_radius", 0.9, "t")
for k_, h in PAL.items():
    cmd.set_color(f"pal_{k_}", matte.desat(h))
cmd.color("pal_unassigned", "p")
for d in dom:
    cmd.color(f"pal_{d['segment']}", f"p and resi {d['start']}-{d['end']}")
cmd.color("pal_tRNA", "t")
asel = "t and resi " + "+".join(str(n) for n in anti)
cmd.show("sticks", asel + " and not name P+OP1+OP2+O5'"); cmd.color("pal_anticodon_bases", asel)
cmd.set("stick_radius", 0.35)
grp_col = {"catalytic": "pal_grp_catalytic", "pocket": "pal_grp_pocket", "anticodon": "pal_grp_anticodon", "pocket_minor": "pal_grp_pocket_minor"}
for g_, lst in MARK.items():
    sel = "p and resi " + "+".join(str(n) for _, n in lst) + " and not name N+C+O"
    cmd.show("spheres", sel); cmd.color(grp_col[g_], sel)
    cmd.set("sphere_scale", 0.55 if g_ == "pocket_minor" else 0.8, sel)
cmd.show("sticks", "m"); cmd.color("pal_met", "m"); cmd.set("stick_radius", 0.45, "m")
setup_view()
cmd.png(f"{OUT}/render_d1.png", width=Wpx, height=Hpx, dpi=300, ray=1)

# label anchors (display frame, A): residue side-chain centroids, anticodon bases, Met, domain centroids (front-most atoms)
dd = PDBParser(QUIET=True).get_structure("dd", f"{OUT}/disp_d1.pdb")[0]
ddc = [c for c in dd][0]
anch = {}
for g_, lst in MARK.items():
    for aa, n in lst:
        at = [a.coord for a in heavy(ddc[n]) if a.get_id() not in ("N", "C", "O")]
        xyz = np.array(at).mean(axis=0); anch[f"{aa}{n}"] = dict(group=g_, x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
tt = PDBParser(QUIET=True).get_structure("tt", f"{OUT}/disp_tRNA.pdb")[0]
ttc = [c for c in tt][0]
for n in anti:
    xyz = np.array([a.coord for a in heavy(ttc[n])]).mean(axis=0)
    anch[f"{ttc[n].get_resname()}{n}"] = dict(group="anticodon_base", x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
mm = PDBParser(QUIET=True).get_structure("mm", f"{OUT}/disp_met.pdb")
xyz = np.array([a.coord for a in heavy(mm.get_atoms())]).mean(axis=0)
anch["Met"] = dict(group="met", x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
for d in dom:
    xyz = np.array([a.coord for r in ddc if d["start"] <= r.id[1] <= d["end"] for a in heavy(r)])
    anch[d["segment"]] = dict(group="domain", x=float(xyz[:, 0].mean()), y=float(xyz[:, 1].mean()), z=float(xyz[:, 2].mean()))
xyz = np.array([a.coord for a in heavy(ttc.get_atoms())])
anch["tRNA"] = dict(group="tRNA", x=float(xyz[:, 0].mean()), y=float(xyz[:, 1].mean()), z=float(xyz[:, 2].mean()))

if met_json.get("checkpoint") != "alphafold3" or met_json.get("status") != "ok":
    raise ValueError(f"{METRICS}: expected an AlphaFold3 model with status ok, got {met_json.get('checkpoint')} / {met_json.get('status')}")
summ = dict(model=MODEL, metrics=METRICS, model_kind=f"AlphaFold3 full MSA, no templates ({met_json.get('sample')})", n_res=NRES,
            mean_plddt_bfactor=round(float(plddt.mean()), 2), plddt_json=met_json.get("plddt"), ptm=met_json.get("ptm"),
            domains=dom, ref_2CSX=dict(protein_chain=pc.id, tRNA_chain=rc.id, contacts=ncont, anticodon=anti,
                                       anticodon_seq="".join(rnum[n].get_resname() for n in anti), end_nt=int(last_nt)),
            placements=plc, chosen=chosen, choice_basis=choice_basis,
            met_1F4L=dict(tm_query=xm["tm_query"], tm_ref=xm["tm_ref"], rmsd=xm["rmsd"], aligned=xm["aligned"], min_dist_A=met_d,
                          min_dist_all_atoms_A=met_d_all,
                          clash_pairs_2p5A=met_clash, overlap_residues_2p5A=met_overlap),
            d1_to_ecoli=mapping, view=VIS, render=dict(png=f"{OUT}/render_d1.png", extent=[float(v) for v in ext], width=Wpx, height=Hpx,
                                            px_per_A=float(sx)),
            anchors=anch)
json.dump(summ, open(f"{OUT}/d1_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "anchors"}, indent=1), flush=True)
