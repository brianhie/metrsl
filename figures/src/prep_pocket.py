#!/usr/bin/env python3
"""Fig 3 pocket zoom prep: the amino-acid pocket of E. coli MetRS (crystal, PDB 1F4L chain A, with its bound
L-Met) next to the same region of the B. fibrisolvens DSM 3071 (D1) MetRS-L model (AlphaFold3, full MSA, since 2026-12-21), both drawn
with one camera.

Homology placement only (no docking, no co-folding): 1F4L is brought into the D1 model frame with prep_d1.py's TM-align rotation
matrix (tm_global_1F4L.txt; x_D1 = U^T (x_1F4L - t)). TM-align is re-run only to read its residue alignment (1F4L residue -> D1
residue) and to check that the matrix equals the cached one. The Met drawn on the MetRS-L model is the crystal Met carried over by
that superposition: it marks where the amino acid sits in MetRS and is not a model of a MetRS-L ligand.

Pocket residues: every 1F4L residue with a heavy atom within 4.5 A of a Met heavy atom (crystal contacts), mapped to D1 through the
structural alignment. Highlighted pair: E. coli I297/H301 = D1 N388/Y392 (the pair of Fig. 3F; checked against the alignment).
Camera: looks at the Met centroid from the direction where the fewest protein atoms lie in front of the Met (both structures,
5 A cylinder), rolled so that the highlighted pair runs left to right; front clipping plane CLIP_FRONT A in front of the Met.
Render: PyMOL, headless, orthoscopic, transparent background; the image-to-angstrom mapping is the camera's (stored in summary.json).
Inputs : $CACHE/struct_d1/{d1_model.pdb, tm_global_1F4L.txt}, $CACHE/struct/{ecoli_1F4L_A.pdb, ecoli_1F4L_Met.pdb}
Outputs: $CACHE/struct_pocket/{disp_metrs.pdb, disp_metrsl.pdb, disp_met.pdb, render_metrs.png, render_metrsl.png, summary.json}"""
import os, sys, re, json, subprocess
import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser, PDBIO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import CACHE, PAL

SD = f"{CACHE}/struct_d1"
OUT = f"{CACHE}/struct_pocket"; os.makedirs(OUT, exist_ok=True)
MODEL, MAT = f"{SD}/d1_model.pdb", f"{SD}/tm_global_1F4L.txt"
REF, REF_MET = f"{CACHE}/struct/ecoli_1F4L_A.pdb", f"{CACHE}/struct/ecoli_1F4L_Met.pdb"
for p in (MODEL, MAT, REF, REF_MET):
    if not os.path.exists(p):
        raise FileNotFoundError(p)
CONTACT_A = 4.5          # crystal contact cutoff (heavy atoms)
HIGHLIGHT = {297: ("I", "N", 388), 301: ("H", "Y", 392)}     # E. coli residue -> (E. coli aa, MetRS-L aa, D1 residue), checked below
CLIP_FRONT = 9.0         # A in front of the Met centroid
CONTEXT_A = 13.0         # cartoon drawn for residues with an atom within this distance of the Met
PAD = 3.5                # A around the drawn atoms
WPX = 1800               # render width (px)
AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M",
           PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V", MSE="M")


def read_matrix(fn):
    ml = [l for l in open(fn) if re.match(r"^\s*[012]\s", l)]
    if len(ml) != 3:
        raise ValueError(f"TM-align matrix not parsed from {fn}")
    return np.array([float(l.split()[1]) for l in ml]), np.array([[float(x) for x in l.split()[2:5]] for l in ml])


t0, U0 = read_matrix(MAT)
chk = f"{OUT}/tm_check_1F4L.txt"
r = subprocess.run(["TMalign", MODEL, REF, "-m", chk], capture_output=True, text=True, check=True)
t1, U1 = read_matrix(chk)
if not (np.allclose(t0, t1) and np.allclose(U0, U1)):
    raise ValueError("TM-align re-run gives a different D1 -> 1F4L matrix than the cached one")
lines = r.stdout.split("\n")
k = [i for i, l in enumerate(lines) if l.startswith('(":" denotes')][0]
a1, mk, a2 = lines[k + 1], lines[k + 2], lines[k + 3]

P = PDBParser(QUIET=True)
d1 = P.get_structure("d1", MODEL); ref = P.get_structure("ref", REF); met = P.get_structure("met", REF_MET)
c1 = [c for c in d1[0]][0]; c2 = [c for c in ref[0]][0]
r1 = [x for x in c1 if x.id[0] == " "]; r2 = [x for x in c2 if x.id[0] == " "]
eco2d1 = {}                                        # every aligned pair (TM-align ':' or '.'), as in prep_d1.py
i = j = 0
for x, y, z in zip(a1, mk, a2):
    if x != "-" and z != "-" and y in ":.":
        eco2d1[r2[j].id[1]] = r1[i].id[1]
    i += x != "-"; j += z != "-"
for e, (ea, la, dn) in HIGHLIGHT.items():
    got_e = AA3[c2[e].get_resname()]; got_l = AA3[c1[dn].get_resname()]
    if got_e != ea or got_l != la or eco2d1.get(e) != dn:
        raise ValueError(f"highlight check failed at E. coli {e}: 1F4L {got_e}, D1 {dn} {got_l}, alignment maps to {eco2d1.get(e)}")

# 1F4L and its Met into the D1 frame
for s in (ref, met):
    for a in s.get_atoms():
        a.set_coord((a.coord - t0) @ U0)
met_atoms = [a for a in met.get_atoms() if a.element != "H"]
met_xyz = np.array([a.coord for a in met_atoms])
if len(met_atoms) != 9:
    raise ValueError(f"expected 9 Met heavy atoms in {REF_MET}, found {len(met_atoms)}")
cen = met_xyz.mean(axis=0)

# crystal contacts
tree = cKDTree(met_xyz)
contacts = []
for res in r2:
    d = min(tree.query(a.coord)[0] for a in res if a.element != "H")
    if d <= CONTACT_A:
        contacts.append((res.id[1], AA3[res.get_resname()], round(float(d), 2)))
pocket = []
for e, ea, d in contacts:
    dn = eco2d1.get(e)
    pocket.append(dict(ecoli=e, ecoli_aa=ea, min_dist_met_A=d, d1=dn, d1_aa=(AA3[c1[dn].get_resname()] if dn else None),
                       d1_plddt=(round(float(c1[dn]["CA"].get_bfactor()), 2) if dn else None)))
print("crystal contacts (E. coli -> D1):", [(p["ecoli_aa"] + str(p["ecoli"]), (p["d1_aa"] or "-") + str(p["d1"] or "")) for p in pocket], flush=True)
for e in HIGHLIGHT:
    if e not in [p["ecoli"] for p in pocket]:
        raise ValueError(f"E. coli {e} is not a crystal contact of Met at {CONTACT_A} A")

# camera direction: fewest protein atoms in front of the Met (both structures), 5 A cylinder, up to 15 A in front
allp = np.vstack([np.array([a.coord for a in c1.get_atoms() if a.element != "H"]),
                  np.array([a.coord for a in c2.get_atoms() if a.element != "H"])])
rel = allp - cen
gold = np.pi * (3 - np.sqrt(5))
dirs = np.array([[np.cos(gold * n) * np.sqrt(1 - z * z), np.sin(gold * n) * np.sqrt(1 - z * z), z]
                 for n, z in enumerate(np.linspace(1 - 1 / 2000, -1 + 1 / 2000, 2000))])
best = None
for dv in dirs:
    along = rel @ dv
    lat = np.linalg.norm(rel - np.outer(along, dv), axis=1)
    occ = int(((along > 2.0) & (along < 15.0) & (lat < 5.0)).sum())
    if best is None or occ < best[0]:
        best = (occ, dv)
occ, vz = best
# roll: highlighted pair left -> right (E. coli 297 -> 301 side-chain centroids, averaged with D1 388 -> 392)
def sc_centroid(res):
    sc = [a.coord for a in res if a.get_id() not in ("N", "C", "O", "CA") and a.element != "H"]
    return np.mean(sc, axis=0) if sc else res["CA"].coord.copy()      # Gly: CA
pair = (sc_centroid(c2[301]) - sc_centroid(c2[297])) + (sc_centroid(c1[392]) - sc_centroid(c1[388]))
vx = pair - (pair @ vz) * vz; vx /= np.linalg.norm(vx)
vy = np.cross(vz, vx)
Q = np.vstack([vx, vy, vz])                       # rows: screen x, screen y, toward the camera
print(f"camera search: {occ} atoms in front of the Met; view vector {np.round(vz, 3).tolist()} (not used, see below)", flush=True)
# 2026-12-21 (AlphaFold3 model): keep the camera of the ESMFold2 pocket render - rotation from a fit of the MetRS-L backbone near the
# Met onto that render's display file (the camera stays centred on the carried-over Met, CLIP_FRONT in front of it)
from frame_ref import fit_to_reference, REF_DIR
near_ = {r.id[1] for r in c1 if r.id[0] == " " and min(np.linalg.norm(met_xyz - a.coord, axis=1).min() for a in r) < CONTEXT_A}
_R, _t, _rms, _n = fit_to_reference(c1, f"{REF_DIR}/struct_pocket/disp_metrsl.pdb", resnums=near_)
Q = _R
vz = Q[2]; occ = int((((allp - cen) @ vz > 2.0) & ((allp - cen) @ vz < 15.0)
                      & (np.linalg.norm((allp - cen) - np.outer((allp - cen) @ vz, vz), axis=1) < 5.0)).sum())
print(f"camera: the ESMFold2 render's rotation (fit of {_n} backbone atoms within {CONTEXT_A} A of the Met, RMSD {_rms:.2f} A); "
      f"{occ} atoms in front of the Met; view vector {np.round(vz, 3).tolist()}", flush=True)

for s in (d1, ref, met):
    for a in s.get_atoms():
        a.set_coord((a.coord - cen) @ Q.T)
for s, fn in ((d1, "disp_metrsl.pdb"), (ref, "disp_metrs.pdb"), (met, "disp_met.pdb")):
    io = PDBIO(); io.set_structure(s); io.save(f"{OUT}/{fn}")

# extent: drawn residues (pocket side chains of both structures) + Met, in front of the rear limit
drawn = [a.coord for p in pocket for a in c2[p["ecoli"]] if a.element != "H"]
drawn += [a.coord for p in pocket if p["d1"] for a in c1[p["d1"]] if a.element != "H"]
drawn += [a.coord for a in met.get_atoms() if a.element != "H"]
drawn = np.array(drawn)
x0, x1 = drawn[:, 0].min() - PAD, drawn[:, 0].max() + PAD
y0, y1 = drawn[:, 1].min() - PAD, drawn[:, 1].max() + PAD
HPX = int(round(WPX * (y1 - y0) / (x1 - x0)))
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
fov = 20.0
dcam = ((y1 - y0) / 2) / np.tan(np.radians(fov / 2))
rear = float(-drawn[:, 2].min()) + 6.0

# anchors for labels (display frame, A): side-chain centroids, the Met SD atom and the Met centroid
def disp_sc(res):
    return [float(v) for v in sc_centroid(res)]
anchors = {f"ecoli_{p['ecoli']}": disp_sc(c2[p["ecoli"]]) for p in pocket}
anchors.update({f"d1_{p['d1']}": disp_sc(c1[p["d1"]]) for p in pocket if p["d1"]})
sd = [a for a in met.get_atoms() if a.get_id() == "SD"][0]
anchors["met_SD"] = [float(v) for v in sd.coord]
anchors["met_centroid"] = [float(v) for v in np.mean([a.coord for a in met.get_atoms() if a.element != "H"], axis=0)]

# render
import pymol
pymol.finish_launching(["pymol", "-qc"])
from pymol import cmd
import matte
hexrgb = matte.desat                                   # matte style (2026-12-21): palette colours slightly desaturated at render time
COL = dict(context=PAL["ref_3d"], metrs_c="#9b9da1", metrs_hi="#5d5f63", metrsl_c=PAL["metrsl_mid"], metrsl_hi=PAL["metrsl"],
           met_c="#62b37a", N="#3d6fd1", O="#d9473f", S="#e6c02e")


def setup():
    cmd.reinitialize()
    matte.apply(cmd, outline_gain=0.08)
    cmd.set("stick_radius", 0.24); cmd.set("cartoon_transparency", 0.62); cmd.set("valence", 0)
    cmd.set("cartoon_oval_width", 0.18); cmd.set("cartoon_loop_radius", 0.16); cmd.set("cartoon_rect_width", 0.25)
    for k_, v in COL.items():
        cmd.set_color(f"c_{k_}", hexrgb(v))


def finish(png):
    cmd.set("field_of_view", fov); cmd.set("orthoscopic", 1)
    cmd.set_view((1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -dcam, cx, cy, 0, dcam - CLIP_FRONT, dcam + rear, 1))
    cmd.png(png, width=WPX, height=HPX, dpi=300, ray=1)


def colour_atoms(sel, carbon):
    cmd.color(f"c_{carbon}", f"{sel} and elem C")
    for el in ("N", "O", "S"):
        cmd.color(f"c_{el}", f"{sel} and elem {el}")


sc_sel = "(sidechain or name CA) and not hydro"
eco_pocket = "+".join(str(p["ecoli"]) for p in pocket)
d1_pocket = "+".join(str(p["d1"]) for p in pocket if p["d1"])
# E. coli MetRS (crystal) with Met
setup()
cmd.load(f"{OUT}/disp_metrs.pdb", "p"); cmd.load(f"{OUT}/disp_met.pdb", "met")
cmd.hide("everything")
cmd.show("cartoon", f"byres (p within {CONTEXT_A} of met)"); cmd.color("c_context", "p"); cmd.set("cartoon_color", "c_context", "p")
cmd.show("sticks", f"p and resi {eco_pocket} and {sc_sel}")
colour_atoms(f"p and resi {eco_pocket}", "metrs_c")
colour_atoms(f"p and resi {'+'.join(str(e) for e in HIGHLIGHT)}", "metrs_hi")
cmd.show("sticks", "met and not hydro"); colour_atoms("met", "met_c")
cmd.set("stick_radius", 0.27, "met")
finish(f"{OUT}/render_metrs.png")
# MetRS-L model with the crystal Met carried over (translucent)
setup()
cmd.load(f"{OUT}/disp_metrsl.pdb", "p"); cmd.load(f"{OUT}/disp_met.pdb", "met")
cmd.hide("everything")
cmd.show("cartoon", f"byres (p within {CONTEXT_A} of met)"); cmd.color("c_context", "p"); cmd.set("cartoon_color", "c_context", "p")
cmd.show("sticks", f"p and resi {d1_pocket} and {sc_sel}")
colour_atoms(f"p and resi {d1_pocket}", "metrsl_c")
colour_atoms(f"p and resi {'+'.join(str(v[2]) for v in HIGHLIGHT.values())}", "metrsl_hi")
cmd.show("sticks", "met and not hydro"); colour_atoms("met", "met_c")
cmd.set("stick_radius", 0.27, "met"); cmd.set("stick_transparency", 0.55, "met")
finish(f"{OUT}/render_metrsl.png")

# distances worth stating (crystal; model): Met SD / side chains to the highlighted residues
def min_d(res, atoms):
    A = np.array([a.coord for a in res if a.element != "H"]); B = np.array([a.coord for a in atoms])
    return round(float(np.min(np.linalg.norm(A[:, None] - B[None], axis=2))), 2)
dist = {f"ecoli_{e}": min_d(c2[e], met_atoms) for e in HIGHLIGHT}
dist.update({f"d1_{v[2]}": min_d(c1[v[2]], met_atoms) for v in HIGHLIGHT.values()})
summ = dict(model=MODEL, reference="PDB 1F4L chain A + its L-Met (E. coli MetRS; RCSB entry)", matrix=MAT, contact_cutoff_A=CONTACT_A,
            pocket=pocket, highlight={str(e): dict(ecoli_aa=v[0], d1_aa=v[1], d1=v[2]) for e, v in HIGHLIGHT.items()},
            min_dist_to_carried_met_A=dist, n_atoms_in_front=occ, view_vector=[float(v) for v in vz], clip_front_A=CLIP_FRONT,
            render=dict(metrs=f"{OUT}/render_metrs.png", metrsl=f"{OUT}/render_metrsl.png", extent_A=[float(x0), float(x1), float(y0), float(y1)],
                        width=WPX, height=HPX), anchors=anchors, colours=COL)
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps({k_: summ[k_] for k_ in ("pocket", "min_dist_to_carried_met_A", "n_atoms_in_front", "render")}, indent=1), flush=True)
