#!/usr/bin/env python3
"""Spot footprint by plate half: are the replicate-1 (left) spots smaller on the two 42 C plates where every construct grew further?
Drier agar absorbs a spotted drop faster, so the drop spreads
less and the spot footprint is smaller. Uses the grid fit of spot_assay_quant.py. Footprint = area of the detected blob (luminance
above local background > 12) matched to each grid node; size = equivalent diameter / local column spacing of that replicate block
(median spacing of adjacent matched V14 centres), so perspective differences between the halves cancel.
Usage: spot_size_by_half.py <raw_dir_with_cropped/> <out.tsv>"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spot_assay_quant as Q

raw, out = sys.argv[1], sys.argv[2]
rows = []
for fn in sorted(glob.glob(f"{raw}/cropped/*/*_crop.png")):
    plate = os.path.basename(fn).replace("_crop.png", "")
    L, rgb = Q.load(fn)
    B = Q.blobs(L - Q.background(L))
    origin, u, v, _ = Q.lattice(B)
    pitch = float(np.hypot(*v))
    for rep, off in ((1, 0), (2, 6)):
        match = {}
        for ci in range(6):
            for ri, con in enumerate(Q.ROWS):
                p = origin + (off + ci) * u + ri * v
                d = np.hypot(*(B[:, :2] - p).T)
                k = int(np.argmin(d))
                if d[k] < 0.4 * pitch:
                    match[(con, ci)] = B[k]
        v14 = [match[("V14", c)][:2] for c in range(6) if ("V14", c) in match]
        if len(v14) < 4:
            raise RuntimeError(f"{plate} rep{rep}: only {len(v14)} V14 spots matched")
        sp = float(np.median([np.hypot(*(b - a)) for a, b in zip(v14[:-1], v14[1:])]))
        for (con, ci), b in match.items():
            rows.append(dict(plate=plate, replicate=rep, construct=con, dil_index=ci, area_px=float(b[2]), local_spacing_px=sp,
                             eq_diam_rel=float(2 * np.sqrt(b[2] / np.pi) / sp)))
import csv
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
print(len(rows), "matched spots ->", out)
