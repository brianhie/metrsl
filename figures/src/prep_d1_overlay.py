#!/usr/bin/env python3
"""Fig 3 structure panel prep (Proto Fig. 5F/H/J style): the B. fibrisolvens DSM 3071 (D1) MetRS-L
model (AlphaFold3, full MSA, since 2026-12-21) coloured by domain, superposed on E. coli MetRS (PDB 1F4L chain A) drawn in light grey. No tRNA, no Met, no residue
labels. No new computation: the superposition is prep_d1.py's TM-align of the D1 model onto 1F4L chain A (its rotation matrix,
tm_global_1F4L.txt); TM-align is re-run only to check that the matrix and the scores equal the cached ones (d1_summary.json met_1F4L),
and the CA RMSD over the aligned pairs is recomputed from the two structures as a check of the transform.
Display frame: principal axes of the D1 model, then the spin/tilt (15-degree grid) that spreads the four domain centroids most in the
projection (maximin pairwise distance). Render: PyMOL, headless, orthoscopic, transparent background.
Inputs : $CACHE/struct_d1/{d1_model.pdb, d1_summary.json, tm_global_1F4L.txt}, $CACHE/struct/ecoli_1F4L_A.pdb
Outputs: $CACHE/struct_d1_overlay/{disp_d1.pdb, disp_1F4L.pdb, render.png, summary.json}"""
import os, sys, re, json, subprocess, itertools
import numpy as np
from Bio.PDB import PDBParser, PDBIO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import CACHE, PAL, DOMAIN_3D

SD = f"{CACHE}/struct_d1"
OUT = f"{CACHE}/struct_d1_overlay"; os.makedirs(OUT, exist_ok=True)
MODEL, REF, MAT = f"{SD}/d1_model.pdb", f"{CACHE}/struct/ecoli_1F4L_A.pdb", f"{SD}/tm_global_1F4L.txt"
sm = json.load(open(f"{SD}/d1_summary.json"))
for p in (MODEL, REF, MAT):
    if not os.path.exists(p):
        raise FileNotFoundError(p)


def read_matrix(fn):
    ml = [l for l in open(fn) if re.match(r"^\s*[012]\s", l)]
    if len(ml) != 3:
        raise ValueError(f"TM-align matrix not parsed from {fn}")
    return np.array([float(l.split()[1]) for l in ml]), np.array([[float(x) for x in l.split()[2:5]] for l in ml])


t0, U0 = read_matrix(MAT)
chk = f"{OUT}/tm_check_1F4L.txt"
r = subprocess.run(["TMalign", MODEL, REF, "-m", chk], capture_output=True, text=True, check=True)
txt = r.stdout
m = re.search(r"Aligned length=\s*(\d+), RMSD=\s*([\d.]+)", txt)
tm1 = float(re.search(r"TM-score= ([\d.]+) \((?:if )?normalized by length of (?:Chain_1|Structure_1)", txt).group(1))
tm2 = float(re.search(r"TM-score= ([\d.]+) \((?:if )?normalized by length of (?:Chain_2|Structure_2)", txt).group(1))
t1, U1 = read_matrix(chk)
ref_nums = sm["met_1F4L"]
same = (int(m.group(1)) == ref_nums["aligned"] and abs(float(m.group(2)) - ref_nums["rmsd"]) < 1e-6 and abs(tm1 - ref_nums["tm_query"]) < 1e-6
        and abs(tm2 - ref_nums["tm_ref"]) < 1e-6 and np.allclose(t0, t1) and np.allclose(U0, U1))
if not same:
    raise ValueError(f"TM-align re-run differs from the cached D1 -> 1F4L superposition: {m.group(0)}, TM {tm1}/{tm2} vs {ref_nums}")
lines = txt.split("\n")
k = [i for i, l in enumerate(lines) if l.startswith('(":" denotes')][0]
a1, mk, a2 = lines[k + 1], lines[k + 2], lines[k + 3]

P = PDBParser(QUIET=True)
d1 = P.get_structure("d1", MODEL); ref = P.get_structure("ref", REF)
c1 = [c for c in d1[0]][0]; c2 = [c for c in ref[0]][0]
r1 = [x for x in c1 if x.id[0] == " "]; r2 = [x for x in c2 if x.id[0] == " "]
# aligned pairs (':' within 5 A, '.' the other aligned pairs: together the ones TM-align's 'Aligned length' and RMSD count)
i = j = 0; pairs = []
for x, y, z in zip(a1, mk, a2):
    if x != "-" and z != "-" and y in ":.":
        pairs.append((r1[i], r2[j]))
    i += x != "-"; j += z != "-"
for a in ref.get_atoms():                       # 1F4L into the D1 model frame: x = U^T (X - t)
    a.set_coord((a.coord - t0) @ U0)
ca1 = np.array([p[0]["CA"].coord for p in pairs]); ca2 = np.array([p[1]["CA"].coord for p in pairs])
rmsd_chk = float(np.sqrt(((ca1 - ca2) ** 2).sum(axis=1).mean()))
print(f"aligned pairs {len(pairs)} (TM-align {ref_nums['aligned']}), CA RMSD after the transform {rmsd_chk:.3f} A (TM-align {ref_nums['rmsd']})", flush=True)
# TM-align reports the RMSD of a least-squares fit of the aligned pairs, while -m writes the TM-score-optimal rotation used here, so the
# two differ slightly (ESMFold2 model: < 0.02 A; AlphaFold3 model, 2026-12-21: 0.024 A); 0.05 A still catches a wrong transform
if len(pairs) != ref_nums["aligned"] or abs(rmsd_chk - ref_nums["rmsd"]) > 0.05:
    raise ValueError("the transform does not reproduce TM-align's aligned pairs / RMSD")

# display frame
dom = sm["domains"]
xyz1 = np.array([a.coord for a in c1.get_atoms()])
cen = xyz1.mean(axis=0)
w_, V = np.linalg.eigh(np.cov((xyz1 - cen).T))
Q = V[:, ::-1].T
if np.linalg.det(Q) < 0:
    Q[2] *= -1
dc = np.array([np.array([a.coord for rr in r1 if d["start"] <= rr.id[1] <= d["end"] for a in rr]).mean(axis=0) for d in dom])


def rot(ax, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]


best = None
for ay in range(-180, 180, 15):
    for ax_ in range(-90, 91, 15):
        Qc = rot("y", ay) @ rot("x", ax_) @ Q
        pc = (dc - cen) @ Qc.T
        dmin = min(np.hypot(*(pc[a, :2] - pc[b, :2])) for a, b in itertools.combinations(range(len(dom)), 2))
        pa = (xyz1 - cen) @ Qc.T
        wide = (pa[:, 0].max() - pa[:, 0].min()) / max(pa[:, 1].max() - pa[:, 1].min(), 1e-6)     # landscape preferred (panel shape)
        score = dmin + 2.0 * min(wide, 1.6)
        if best is None or score > best[0]:
            best = (score, ay, ax_, dmin, wide)
print(f"view: spin {best[1]} deg, tilt {best[2]} deg; min projected domain-centroid distance {best[3]:.1f} A; aspect {best[4]:.2f}", flush=True)
Q = rot("y", best[1]) @ rot("x", best[2]) @ Q
# 2026-12-21 (AlphaFold3 model): keep the camera of the ESMFold2 render - fit the model onto that render's display frame
from frame_ref import fit_to_reference, REF_DIR
_R, _t, _rms, _n = fit_to_reference(c1, f"{REF_DIR}/struct_d1_overlay/disp_d1.pdb")
print(f"camera: fitted onto the ESMFold2 render frame, {_n} atoms, RMSD {_rms:.2f} A (view search above not used)", flush=True)
for a in c1.get_atoms():
    a.set_coord(a.coord @ _R.T + _t)
for a in c2.get_atoms():
    a.set_coord(a.coord @ _R.T + _t)
io = PDBIO(); io.set_structure(d1); io.save(f"{OUT}/disp_d1.pdb")
io = PDBIO(); io.set_structure(ref); io.save(f"{OUT}/disp_1F4L.pdb")
allxyz = np.vstack([np.array([a.coord for a in c1.get_atoms()]), np.array([a.coord for a in c2.get_atoms()])])
lo_, hi_ = allxyz.min(axis=0), allxyz.max(axis=0)
pad = 3.0
x0, x1, y0, y1 = lo_[0] - pad, hi_[0] + pad, lo_[1] - pad, hi_[1] + pad
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
Wpx = 2400; Hpx = int(round(Wpx * (y1 - y0) / (x1 - x0)))
fov = 20.0
dcam = ((y1 - y0) / 2) / np.tan(np.radians(fov / 2))
zr = float(np.abs(allxyz[:, 2]).max()) + 10

import pymol
pymol.finish_launching(["pymol", "-qc"])
from pymol import cmd
import matte
hexrgb = matte.desat                                   # matte style (2026-12-21)
matte.apply(cmd, outline_gain=0.08)
cmd.load(f"{OUT}/disp_d1.pdb", "m"); cmd.load(f"{OUT}/disp_1F4L.pdb", "r")
cmd.hide("everything"); cmd.show("cartoon", "m or r")
cmd.set_color("pal_ref", hexrgb(PAL["ref_3d"])); cmd.color("pal_ref", "r")
cmd.set("cartoon_transparency", 0.35, "r")
cmd.set_color("pal_unassigned", hexrgb(PAL["light"])); cmd.color("pal_unassigned", "m")
for d in dom:
    cmd.set_color(f"pal_{d['segment']}", hexrgb(DOMAIN_3D[d["segment"]]))
    cmd.color(f"pal_{d['segment']}", f"m and resi {d['start']}-{d['end']}")
cmd.set("field_of_view", fov); cmd.set("orthoscopic", 1)
cmd.set_view((1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -dcam, cx, cy, 0, dcam - zr, dcam + zr, 1))
cmd.png(f"{OUT}/render.png", width=Wpx, height=Hpx, dpi=300, ray=1)
summ = dict(model=MODEL, reference="PDB 1F4L chain A (E. coli MetRS; RCSB entry)", matrix=MAT, tm_query=tm1, tm_ref=tm2,
            rmsd=float(m.group(2)), aligned=int(m.group(1)), rmsd_check_ca=round(rmsd_chk, 3), mean_plddt=sm["mean_plddt_bfactor"],
            ptm=sm["ptm"], n_res=sm["n_res"], domains=dom, colours={d["segment"]: DOMAIN_3D[d["segment"]] for d in dom}, ref_colour=PAL["ref_3d"],
            view=dict(camera="the ESMFold2 render's display frame (Kabsch fit of the backbone)", fit_atoms=_n, fit_rmsd_A=round(_rms, 2),
                      search_result_not_used=dict(spin_deg=best[1], tilt_deg=best[2])),
            render=dict(png=f"{OUT}/render.png", extent_A=[float(x0), float(x1), float(y0), float(y1)], width=Wpx, height=Hpx))
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1), flush=True)
