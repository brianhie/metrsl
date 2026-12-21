#!/usr/bin/env python3
"""Quantify glnS1(ts) spot-assay plates (photographs) and write aligned spot crops for the figure.

Experiment: AB4143 (glnS1 ts) + pAM014 clones, spotted 2026-12-11.
Plate layout: rows V14, V00, V01, V02, V03, V13 (top to bottom); columns 1-6 replicate 1 and 7-12 replicate 2, each
10^0 ... 10^-5 left to right. Conditions: 0.2% glucose, 0 / 0.002 / 0.02 / 0.2% L-arabinose; 30 and 42 C.

Method (per cropped photograph):
1. Grey level L = luminance. Spots are brighter than agar. Local background = median filter of a 4x down-sampled image
   (window 101 px at full size), up-sampled; D = L - background.
2. Blobs: D > 12, connected components of 400-6000 px, roughly round. A 12 x 6 affine grid (origin o, column step u,
   row step v) is fitted to the blob centroids by least squares (see lattice()); the V14 row and the 10^0 columns grow on
   every plate and fix the grid extent.
3. Spot centre (row r, column c) = o + c*u + r*v, moved to the nearest detected blob centroid within 0.4 row step (spots pipetted off the grid).
4. Density of a spot = mean L in a disk of radius 0.29 * row step minus the median L in an annulus 0.43-0.49 * row step
   (agar between spots). Relative density = density / density of the V14 spot of the same plate, replicate and dilution.
5. Every plate gets an overlay PNG (grid, spot disks, labels) for visual QC, and an aligned crop of each replicate block
   (affine resampling of the fitted grid onto a square lattice).

Usage: python spot_assay_quant.py <raw_dir_with_cropped/> <out_dir>
Outputs: spots.tsv (one row per spot), qc/<plate>_overlay.png, crops/<plate>_rep<1|2>.png (6 x 6 cells of 80 px on the\nfitted grid), crops/meta.json
"""
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROWS = ["V14", "V00", "V01", "V02", "V03", "V13"]
EXCLUDE = {("04_0.02pct_Ara_30C", 2, "V03", 1)}   # (plate, replicate, construct, dilution index): spot crossed out on the plate (X)


def load(fn):
    im = np.asarray(Image.open(fn).convert("RGB")).astype(float)
    return 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2], im


def background(L):
    small = L[::4, ::4]
    bg = ndimage.median_filter(small, size=25)
    bg = ndimage.zoom(bg, (L.shape[0] / bg.shape[0], L.shape[1] / bg.shape[1]), order=1)
    return bg[:L.shape[0], :L.shape[1]]


def blobs(D):
    lab, n = ndimage.label(D > 12)
    if n == 0:
        raise RuntimeError("no blobs detected")
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(D), lab, idx)
    cy, cx = np.array(ndimage.center_of_mass(np.ones_like(D), lab, idx)).T
    sl = ndimage.find_objects(lab)
    out = []
    for k in range(n):
        h = sl[k][0].stop - sl[k][0].start
        w = sl[k][1].stop - sl[k][1].start
        if 400 <= area[k] <= 6000 and 0.6 <= h / max(w, 1) <= 1.7 and area[k] / (h * w) > 0.5:
            out.append((cx[k], cy[k], area[k]))
    return np.array(out)


def lattice(B):
    """Fit the 12 x 6 spot grid: p(i, j) = o + i*u + j*v (i = column 0-11, j = row 0-5), least squares on blob centroids.

    Grid axes are seeded by the tilt and period that make the spot projections most periodic; every blob is assigned to its nearest integer node,
    the affine fit is repeated, and blobs > 0.3 pitch from their node (satellite colonies, debris) are dropped. The grid
    extent is fixed by the V14 row (12 columns, present on every plate) and the 10^0 columns (6 rows, every plate).
    """
    P = B[:, :2]
    big = B[:, 2] >= 0.4 * np.median(np.sort(B[:, 2])[-20:])      # seed only from full-size spots
    Q = P[big]
    d = Q[None] - Q[:, None]
    n = np.hypot(d[..., 0], d[..., 1])
    nn = np.median(np.sort(np.where(n > 0, n, np.inf), axis=1)[:, 0])  # nearest-neighbour distance ~ one grid step

    def phase_fit(base_deg):
        """Direction (normal angle near base_deg) and period that make the projections of the spots most periodic.
        Long-baseline coherence, so column-to-column pipetting jitter (+-10 px) does not bias the tilt."""
        best = (-1, None, None)
        for th in np.radians(np.arange(base_deg - 12, base_deg + 12.01, 0.25)):
            proj = Q @ np.array([np.cos(th), np.sin(th)])
            for p in np.arange(0.8 * nn, 1.25 * nn, 0.5):
                R = abs(np.exp(2j * np.pi * proj / p).mean())
                if R > best[0]:
                    best = (R, th, p)
        R, th, p = best
        nrm = np.array([np.cos(th), np.sin(th)])
        phase = np.angle(np.exp(2j * np.pi * (Q @ nrm) / p).mean()) / (2 * np.pi) * p
        return nrm, p, phase

    nc, pc, fc = phase_fit(0)      # column index varies along x
    nr, pr_, fr = phase_fit(90)    # row index varies along y
    ij = np.column_stack([np.rint((P @ nc - fc) / pc), np.rint((P @ nr - fr) / pr_)])
    keep = np.ones(len(P), bool)
    for _ in range(4):
        X = np.column_stack([np.ones(len(P)), ij])
        coef, *_ = np.linalg.lstsq(X[keep], P[keep], rcond=None)
        p0, u, v = coef[0], coef[1], coef[2]
        M = np.column_stack([u, v])
        res = np.hypot(*(X @ coef - P).T)
        keep = res < 0.3 * np.hypot(*v)
        ij = np.rint(np.linalg.solve(M, (P - p0).T).T)
    ij = ij[keep].astype(int)
    # grid window: the 12 x 6 block of nodes holding the most blobs (stray colonies outside the block are ignored). Faint
    # 10^0 spots at the bottom of a 42 C plate may not be detected as blobs, so the block may extend below the last blob.
    imin, imax, jmin, jmax = ij[:, 0].min(), ij[:, 0].max(), ij[:, 1].min(), ij[:, 1].max()
    cands = [(a, b) for a in range(imin, max(imin, imax - 11) + 1) for b in range(jmin, max(jmin, jmax - 5) + 1)]
    i0, j0 = max(cands, key=lambda ab: (((ij[:, 0] >= ab[0]) & (ij[:, 0] < ab[0] + 12) & (ij[:, 1] >= ab[1])
                                          & (ij[:, 1] < ab[1] + 6)).sum(), -ab[1]))
    inside = (ij[:, 0] >= i0) & (ij[:, 0] < i0 + 12) & (ij[:, 1] >= j0) & (ij[:, 1] < j0 + 6)
    have = {tuple(x) for x in ij[inside] - [i0, j0]}
    # must see: the V14 row (grows on every plate) and the V14 / V00 / V01 10^0 spots of both replicates
    need = {(i, 0) for i in range(12)} | {(c, j) for c in (0, 6) for j in range(3)}
    if len(need - have) > 2 or imax - imin > 11:
        raise RuntimeError(f"grid block (i {imin}-{imax}, j {jmin}-{jmax}) lacks expected spots at {sorted(need - have)}")
    origin = p0 + i0 * u + j0 * v
    return origin, u, v, float(np.median(res[keep]))


def analyse(fn, out_dir):
    plate = os.path.basename(fn).replace("_crop.png", "")
    L, rgb = load(fn)
    D = L - background(L)
    B = blobs(D)
    origin, u, v, fit_res = lattice(B)
    pitch = float(np.hypot(*v))
    r_in, a0, a1 = 0.29 * pitch, 0.43 * pitch, 0.49 * pitch
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    rows = []
    centres = {}
    for ci in range(12):
        for ri, con in enumerate(ROWS):
            p = origin + ci * u + ri * v
            near = [B[i, :2] for i in range(len(B)) if np.hypot(*(B[i, :2] - p)) < 0.4 * pitch]
            if near:
                p = min(near, key=lambda q: np.hypot(*(q - p)))
            rr = np.hypot(xx - p[0], yy - p[1])
            disk, ann = L[rr <= r_in], L[(rr >= a0) & (rr <= a1)]
            rep, dil = (1, ci) if ci < 6 else (2, ci - 6)
            centres[(rep, con, dil)] = (float(p[0]), float(p[1]))
            rows.append(dict(plate=plate, temp=plate.split("_")[-1], condition="_".join(plate.split("_")[1:-1]),
                             replicate=rep, construct=con, dilution=f"1e-{dil}", dil_index=dil, x=round(p[0], 1), y=round(p[1], 1),
                             density=round(float(disk.mean() - np.median(ann)), 2),
                             excluded=(plate, rep, con, dil) in EXCLUDE))
    # QC overlay
    ov = Image.fromarray(rgb.astype(np.uint8))
    dr = ImageDraw.Draw(ov)
    for (rep, con, dil), (x, y) in centres.items():
        dr.ellipse([x - r_in, y - r_in, x + r_in, y + r_in], outline=(255, 0, 0) if rep == 1 else (0, 0, 255), width=2)
        if dil == 0:
            dr.text((x - 3 * r_in, y - 6), con, fill=(0, 0, 0))
    os.makedirs(f"{out_dir}/qc", exist_ok=True)
    ov.save(f"{out_dir}/qc/{plate}_overlay.png")
    # aligned crops of each replicate block: resample the fitted grid onto a canonical square lattice (S px per step), so
    # tilt, shear and scale are removed and every block is a 6 x 6 array of S x S cells. Pipetting offsets stay visible.
    S = 80
    os.makedirs(f"{out_dir}/crops", exist_ok=True)
    meta = {}
    img = Image.fromarray(rgb.astype(np.uint8))
    agar = tuple(int(c) for c in np.median(rgb[D < 4], axis=0))   # fill for grid cells that fall outside the photograph
    for rep, off in ((1, 0), (2, 6)):
        c0 = origin + (off - 0.5) * u - 0.5 * v
        crop = img.transform((6 * S, 6 * S), Image.AFFINE, (u[0] / S, v[0] / S, c0[0], u[1] / S, v[1] / S, c0[1]),
                             resample=Image.BICUBIC, fillcolor=agar)
        crop.save(f"{out_dir}/crops/{plate}_rep{rep}.png")
        meta[f"{plate}_rep{rep}"] = dict(cell_px=S, origin=origin.tolist(), u=u.tolist(), v=v.tolist(), pitch=pitch,
                                         lattice_resid_px=fit_res)
    return rows, meta


def main(raw, out_dir):
    files = sorted(glob.glob(f"{raw}/cropped/*/*_crop.png"))
    if len(files) != 10:
        raise FileNotFoundError(f"expected 10 cropped plates, found {len(files)}")
    allrows, meta = [], {}
    for fn in files:
        r, m = analyse(fn, out_dir)
        allrows += r
        meta.update(m)
        print("analysed", os.path.basename(fn), flush=True)
    # relative density: to the V14 spot of the same plate, replicate and dilution
    ref = {(r["plate"], r["replicate"], r["dil_index"]): r["density"] for r in allrows if r["construct"] == "V14"}
    for r in allrows:
        d14 = ref[(r["plate"], r["replicate"], r["dil_index"])]
        r["rel_density_vs_V14"] = round(r["density"] / d14, 3) if d14 > 5 else ""
    keys = list(allrows[0])
    with open(f"{out_dir}/spots.tsv", "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in allrows:
            fh.write("\t".join(str(r[k]) for k in keys) + "\n")
    with open(f"{out_dir}/crops/meta.json", "w") as fh:
        json.dump(dict(rows=ROWS, plates=meta), fh, indent=1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
