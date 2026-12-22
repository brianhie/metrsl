"""Same-camera helper.
The structure renders keep the views of the 2026-12-21 ESMFold2 renders: the new model is fitted (Kabsch, backbone atoms of the given
residues) onto the reference display file of the earlier render, and that rigid transform replaces the view search."""
import os
import numpy as np
from Bio.PDB import PDBParser

from figstyle import DATA
REF_DIR = os.path.join(DATA, "structures", "esmfold2_render_frames")   # renders of the ESMFold2 model


def kabsch(P, Q):
    """R, t minimising |R p + t - q| over the rows of P, Q; returns (R, t, rmsd)."""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - R @ pc
    rmsd = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(axis=1).mean()))
    return R, t, rmsd


def fit_to_reference(chain, ref_file, resnums=None, atoms=("N", "CA", "C")):
    """Rigid transform taking `chain` (Bio.PDB chain, current coordinates) onto the same residues of the single-chain reference display
    PDB `ref_file` (same sequence numbering). resnums: residues to fit (None = all shared). Raises if the reference is missing or the
    residue names differ."""
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"reference render frame {ref_file}")
    rc = [c for c in PDBParser(QUIET=True).get_structure("ref", ref_file)[0]][0]
    rres = {r.id[1]: r for r in rc if r.id[0] == " "}
    P, Q = [], []
    for r in chain:
        if r.id[0] != " " or r.id[1] not in rres or (resnums is not None and r.id[1] not in resnums):
            continue
        q = rres[r.id[1]]
        if q.get_resname() != r.get_resname():
            raise ValueError(f"reference frame {ref_file}: residue {r.id[1]} is {q.get_resname()}, model has {r.get_resname()}")
        for a in atoms:
            if a in r and a in q:
                P.append(r[a].coord); Q.append(q[a].coord)
    if len(P) < 30:
        raise ValueError(f"reference frame fit: only {len(P)} atoms in common with {ref_file}")
    R, t, rmsd = kabsch(np.array(P, float), np.array(Q, float))
    return R, t, rmsd, len(P)
