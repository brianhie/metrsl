#!/usr/bin/env python3
"""Quantify hand-held photographs of 15 cm glnS1(ts) spot-assay plates (12 x 8 spots) and write aligned spot tiles.

Experiment: AB4143 and AB4135 (glnS1 ts) + pAM014 clones, spotted 2026-12-16 09:30, read at 22 h
(a 48 h read follows). 3 uL spots, 1:5 series from OD600 1.0, 9 mm pitch ("15 cm Spot Assay To-Scale Plate Template (1:5 Dilution)").
Photo layout (template transposed): columns left to right = rep 1 V14 V00 V01 V02 V03 V13, rep 2 V14 V00 V01 V02 V03 V13;
rows top to bottom = 5^0 ... 5^-7. Photo -> plate assignment: <exp_dir>/plates.tsv (read from the handwritten labels).

Method (per photograph; EXIF orientation applied, then down-sampled 2x):
1. Grey level L = luminance. Local background = median filter (window ~1 spot pitch) of a 4x down-sampled copy; D = L - background.
2. Blobs: D > 12, connected components of 250-9000 px, roughly round (as spot_assay_quant.py, size range scaled to these photos).
   Tip marks: components of 3-150 px with D > 15 (the pipette tip leaves a small bright dimple at every spot position).
3. Grid: see lattice(). Affine lattice from the blobs (column tilt first, then rows perpendicular, period ~ the nearest-neighbour
   spacing); the 12 x 8 window must contain both E. coli GlnRS (V14) columns (0 and 6; they grow at both temperatures); then a
   projective transform (homography; hand-held photos have perspective) is fitted to one blob or tip mark per node and gives
   every spot centre, detected or not.
4. Spot centre = homography node, moved to the nearest detected blob centroid within 0.4 local pitch (spots pipetted off the grid).
5. Density = mean L in a disk of radius 0.29 pitch minus the median L in an annulus 0.43-0.49 pitch (agar between spots), as in
   spot_assay_quant.py. Relative density (rel_density) = density / mean density of the two V14 spots (reps 1 and 2) of the same
   plate and dilution. (The rep-1 V14 column reads lower than rep 2 on every plate, so a same-replicate reference, kept as
   rel_density_same_rep, would inflate rep 1.)
6. QC: an overlay JPEG per plate. Figure tiles: the photograph is flat-fielded (each colour channel divided by its smooth
   background, agar scaled to grey 150); a square of 0.84 pitch centred on each spot's homography node is resampled
   through the homography onto S x S px; tiles keep their orientation in the photograph and are arranged per replicate as a
   6 x 8 block (rows V14, V00, V01, V02, V03, V13; columns 5^0 ... 5^-7).

Usage: python -I spot_assay_quant_15cm.py <raw_photo_dir> <exp_dir> <read_h> <image_out_dir>
       exp_dir must hold plates.tsv; writes <exp_dir>/<read_h>h/{spots.tsv, meta.json} (small, in the repo) and
       <image_out_dir>/<read_h>h/{qc/<plate>_overlay.jpg, tiles/<plate>_rep<1|2>.png} (images, on large storage)
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

CONS = ["V14", "V00", "V01", "V02", "V03", "V13"]
COLS = [(1, c) for c in CONS] + [(2, c) for c in CONS]      # photo columns, left to right
NCOL, NROW = 12, 8
DOWN = 2
S = 80                                                     # tile size, px
TILE_W = 0.84                                              # tile side in spot pitches (a spot is ~0.55 pitch across)


def load(fn):
    im = Image.open(fn)
    full = im.size
    im.draft("RGB", (full[0] // DOWN, full[1] // DOWN))       # JPEG DCT-domain down-scaling (fast decode)
    if abs(im.size[0] - full[0] / DOWN) > 1 or abs(im.size[1] - full[1] / DOWN) > 1:
        im = im.resize((full[0] // DOWN, full[1] // DOWN), Image.LANCZOS)
    im = ImageOps.exif_transpose(im).convert("RGB")
    a = np.asarray(im).astype(float)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2], im


def background(L, win):
    small = L[::4, ::4]
    bg = ndimage.median_filter(small, size=max(9, int(win / 4)))
    bg = ndimage.zoom(bg, (L.shape[0] / bg.shape[0], L.shape[1] / bg.shape[1]), order=1)
    return bg[:L.shape[0], :L.shape[1]]


def flatfield(img, win=300, target=150.0):
    """Divide each colour channel by its smooth background (median over ~3 spot pitches, computed 8x down-sampled) and scale the
    agar to a common grey, so tiles cut from different parts of a plate, and from different photographs, share one background."""
    a = np.asarray(img).astype(float)
    out = np.empty_like(a)
    for c in range(3):
        small = a[::8, ::8, c]
        bg = ndimage.median_filter(small, size=int(win / 8))
        bg = ndimage.zoom(bg, (a.shape[0] / bg.shape[0], a.shape[1] / bg.shape[1]), order=1)[:a.shape[0], :a.shape[1]]
        out[..., c] = a[..., c] / np.maximum(bg, 1.0) * target
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def blobs(D, thr=12, amin=250, amax=9000):
    lab, n = ndimage.label(D > thr)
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
        if amin <= area[k] <= amax and 0.6 <= h / max(w, 1) <= 1.7 and area[k] / (h * w) > 0.5:
            out.append((cx[k], cy[k], area[k]))
    if not out:
        raise RuntimeError("no round blobs of spot size")
    return np.array(out)


def homography(src, dst):
    """Least-squares (DLT, normalised) projective map src (N x 2) -> dst (N x 2)."""
    def norm(P):
        m = P.mean(0)
        s = np.sqrt(2) / np.mean(np.hypot(*(P - m).T))
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    Ts, Td = norm(src), norm(dst)
    a = (Ts @ np.column_stack([src, np.ones(len(src))]).T).T
    b = (Td @ np.column_stack([dst, np.ones(len(dst))]).T).T
    A = []
    for (x, y, _), (u, v, _) in zip(a, b):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(A))
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def apply_h(H, P):
    P = np.atleast_2d(P)
    q = (H @ np.column_stack([P, np.ones(len(P))]).T).T
    return q[:, :2] / q[:, 2:]


def dots(D, thr=15, amin=3, amax=150):
    """Small bright marks: the pipette-tip dimple at the centre of every spot position (visible on empty agar), plus single colonies."""
    lab, n = ndimage.label(D > thr)
    if n == 0:
        return np.zeros((0, 2))
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(D), lab, idx)
    cy, cx = np.array(ndimage.center_of_mass(np.ones_like(D), lab, idx)).T
    k = (area >= amin) & (area <= amax)
    return np.column_stack([cx[k], cy[k]])


def lattice(B, T):
    """Fit the 12 x 8 grid from spot blobs B (x, y, area) and tip marks T (x, y).

    1. Columns: the tilt that makes the projections of the large blobs most periodic, with the period held within 10% of the
       nearest-neighbour spacing (= one pitch). Points along a column fix the tilt even when only the two V14 columns grew.
    2. Rows: the grid is square (9 mm both ways), so the row direction is searched within 3 degrees of perpendicular to the
       columns, period again within 10% of one pitch.
    3. Blobs are assigned to integer nodes; an affine fit is iterated, dropping blobs > 0.25-0.3 pitch off their node.
    4. Window: among 12 x 8 blocks whose V14 columns (0 and 6) hold >= 12 of their 16 spots as blobs, the one with the most blobs inside.
    5. A homography (perspective of hand-held photos) is fitted to one point per node (the blob centroid if a blob lies within 0.25
       pitch, otherwise the nearest tip mark within 0.15 pitch), dropping points > 0.1 pitch off the fit.
    Returns H (window grid (i, j) -> image xy), the median residual (px), V14 blobs found, blobs inside, points fitted."""
    P = B[:, :2]
    big = B[:, 2] >= 0.4 * np.median(np.sort(B[:, 2])[-20:])
    Q = P[big]
    d = Q[None] - Q[:, None]
    n = np.hypot(d[..., 0], d[..., 1])
    nn = np.median(np.sort(np.where(n > 0, n, np.inf), axis=1)[:, 0])

    def phase_fit(pts, angles_deg, periods):
        best = (-1, None, None)
        for th in np.radians(angles_deg):
            proj = pts @ np.array([np.cos(th), np.sin(th)])
            for p in periods:
                R = abs(np.exp(2j * np.pi * proj / p).mean())
                if R > best[0]:
                    best = (R, th, p)
        R, th, p = best
        nrm = np.array([np.cos(th), np.sin(th)])
        phase = np.angle(np.exp(2j * np.pi * (pts @ nrm) / p).mean()) / (2 * np.pi) * p
        return nrm, p, phase, th

    nc, pc, fc, thc = phase_fit(Q, np.arange(-20, 20.01, 0.25), np.arange(0.9 * nn, 1.1 * nn, 0.25))
    base = np.degrees(thc) + 90
    nr, pr_, fr, _ = phase_fit(Q, np.arange(base - 3, base + 3.01, 0.1), np.arange(0.9 * nn, 1.1 * nn, 0.25))
    ij = np.column_stack([np.rint((P @ nc - fc) / pc), np.rint((P @ nr - fr) / pr_)])
    keep = np.ones(len(P), bool)
    for cut in (0.3, 0.3, 0.25, 0.25):
        X = np.column_stack([np.ones(len(P)), ij])
        coef, *_ = np.linalg.lstsq(X[keep], P[keep], rcond=None)
        p0, u, v = coef
        res = np.hypot(*(X @ coef - P).T)
        keep = res < cut * np.hypot(*v)
        ij = np.rint(np.linalg.solve(np.column_stack([u, v]), (P - p0).T).T)
    pitch = 0.5 * (np.hypot(*u) + np.hypot(*v))
    nodes = {tuple(x) for x in ij[keep].astype(int)}
    imin, imax = min(x for x, _ in nodes), max(x for x, _ in nodes)
    jmin, jmax = min(y for _, y in nodes), max(y for _, y in nodes)

    def score(a, b):
        v14 = sum((a + c, b + j) in nodes for c in (0, 6) for j in range(NROW))
        inside = sum(a <= x < a + NCOL and b <= y < b + NROW for x, y in nodes)
        return v14, inside
    cands = [(a, b) for a in range(imin - 6, imax + 1) for b in range(jmin - 2, jmax + 1)]
    ok_c = [ab for ab in cands if score(*ab)[0] >= 12]           # both V14 columns (nearly) complete
    if not ok_c:
        best = max(cands, key=lambda ab: score(*ab))
        raise RuntimeError(f"E. coli GlnRS columns incomplete: best window {best} has {score(*best)[0]}/16; blob nodes {sorted(nodes)}")
    i0, j0 = max(ok_c, key=lambda ab: score(*ab)[::-1])         # then the most blobs inside, then V14 completeness
    v14, inside = score(i0, j0)
    # one point per node: blob centroid (within 0.25 pitch) or else the nearest tip mark (within 0.15 pitch)
    pred = lambda i, j: p0 + i * u + j * v
    g, xy = [], []
    for i in range(NCOL):
        for j in range(NROW):
            c = pred(i0 + i, j0 + j)
            db = np.hypot(*(P - c).T)
            if db.min() < 0.25 * pitch:
                g.append((i, j)); xy.append(P[np.argmin(db)])
            elif len(T):
                dt = np.hypot(*(T - c).T)
                if dt.min() < 0.15 * pitch:
                    g.append((i, j)); xy.append(T[np.argmin(dt)])
    g, xy = np.array(g, float), np.array(xy)
    if len(g) < 30 or len(set(g[:, 0])) < 6:
        raise RuntimeError(f"too few grid points for the projective fit: {len(g)} points in {len(set(g[:, 0]))} columns")
    H = homography(g, xy)
    for _ in range(3):
        r = np.hypot(*(apply_h(H, g) - xy).T)
        ok = r < 0.1 * pitch
        H = homography(g[ok], xy[ok])
    r = np.hypot(*(apply_h(H, g[ok]) - xy[ok]).T)
    return H, float(np.median(r)), int(v14), int(inside), int(ok.sum())


def local_pitch(H, i, j):
    a = apply_h(H, [(i, j), (i + 1, j), (i, j + 1)])
    return 0.5 * (np.hypot(*(a[1] - a[0])) + np.hypot(*(a[2] - a[0])))


def analyse(fn, meta_row, img_dir):
    plate = f"{meta_row['strain']}_{meta_row['temp']}_{meta_row['condition']}"
    L, img = load(fn)
    D = L - background(L, win=100)               # window ~ one spot pitch (~110 px at this scale)
    B = blobs(D)
    H, fit_res, v14, inside, nfit = lattice(B, dots(D))
    rows, centres = [], {}
    for ci, (rep, con) in enumerate(COLS):
        for dj in range(NROW):
            p = apply_h(H, [(ci, dj)])[0]
            pitch = local_pitch(H, ci, dj)
            dist = np.hypot(*(B[:, :2] - p).T)
            snapped = bool(dist.min() < 0.4 * pitch)
            if snapped:
                p = B[np.argmin(dist), :2]
            r_in, a0, a1 = 0.29 * pitch, 0.43 * pitch, 0.49 * pitch
            x0, x1 = int(p[0] - a1 - 2), int(p[0] + a1 + 3)
            y0, y1 = int(p[1] - a1 - 2), int(p[1] + a1 + 3)
            if x0 < 0 or y0 < 0 or x1 > L.shape[1] or y1 > L.shape[0]:
                raise RuntimeError(f"{plate}: spot {rep} {con} 5^-{dj} lies outside the photograph")
            yy, xx = np.mgrid[y0:y1, x0:x1]
            rr = np.hypot(xx - p[0], yy - p[1])
            sub = L[y0:y1, x0:x1]
            disk, ann = sub[rr <= r_in], sub[(rr >= a0) & (rr <= a1)]
            centres[(rep, con, dj)] = (float(p[0]), float(p[1]), r_in)
            rows.append(dict(plate=plate, strain=meta_row["strain"], temp=meta_row["temp"], condition=meta_row["condition"],
                             read_h=meta_row["read_h"], photo=os.path.basename(fn), replicate=rep, construct=con,
                             dil_index=dj, dilution=f"5^-{dj}", x=round(float(p[0]), 1), y=round(float(p[1]), 1),
                             pitch_px=round(float(pitch), 1), blob_snapped=snapped,
                             density=round(float(disk.mean() - np.median(ann)), 2)))
    # QC overlay
    ov = img.copy()
    dr = ImageDraw.Draw(ov)
    for (rep, con, dj), (x, y, r_in) in centres.items():
        dr.ellipse([x - r_in, y - r_in, x + r_in, y + r_in], outline=(255, 0, 0) if rep == 1 else (0, 0, 255), width=2)
        if dj == 0:
            dr.text((x - r_in, y - 2.2 * r_in), con, fill=(0, 0, 0))
    os.makedirs(f"{img_dir}/qc", exist_ok=True)
    ov.save(f"{img_dir}/qc/{plate}_overlay.jpg", quality=85)
    # tiles: a 0.84-pitch square around each homography node, resampled through the homography (keeps photo orientation)
    os.makedirs(f"{img_dir}/tiles", exist_ok=True)
    img = flatfield(img)
    agar = (150, 150, 150)
    Hs = np.diag([TILE_W / S, TILE_W / S, 1.0])             # tile px -> grid units
    for rep in (1, 2):
        block = Image.new("RGB", (NROW * S, len(CONS) * S), agar)
        for k, con in enumerate(CONS):
            ci = COLS.index((rep, con))
            for dj in range(NROW):
                T = np.array([[1, 0, ci - TILE_W / 2], [0, 1, dj - TILE_W / 2], [0, 0, 1]])  # tile grid units -> lattice coords
                M = H @ T @ Hs                                          # tile px -> image px
                Mi = M / M[2, 2]
                tile = img.transform((S, S), Image.PERSPECTIVE, tuple(Mi.flatten()[:8]), resample=Image.BICUBIC, fillcolor=agar)
                block.paste(tile, (dj * S, k * S))
        block.save(f"{img_dir}/tiles/{plate}_rep{rep}.png")
    meta = dict(photo=os.path.basename(fn), homography=H.tolist(), fit_resid_px=fit_res, v14_spots_found=v14,
                blobs_in_window=inside, points_fitted=nfit, n_blobs=int(len(B)), down=DOWN, tile_px=S, tile_pitch=TILE_W)
    return rows, {plate: meta}


def main(raw, exp_dir, read_h, img_root):
    with open(f"{exp_dir}/plates.tsv") as fh:
        plates = [r for r in csv.DictReader(fh, delimiter="\t") if r["use"] == "yes" and r["read_h"] == read_h]
    if len(plates) != 20:
        raise ValueError(f"expected 20 plates at {read_h} h in plates.tsv, found {len(plates)}")
    ids = [f"{r['strain']}_{r['temp']}_{r['condition']}" for r in plates]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate plate ids in plates.tsv")
    out_dir = f"{exp_dir}/{read_h}h"
    img_dir = f"{img_root}/{read_h}h"
    os.makedirs(out_dir, exist_ok=True)
    allrows, meta = [], {}
    for r in plates:
        rr, m = analyse(f"{raw}/{r['photo']}", r, img_dir)
        allrows += rr
        meta.update(m)
        k = next(iter(m))
        print(f"{k}: resid {m[k]['fit_resid_px']:.2f} px, V14 {m[k]['v14_spots_found']}/16, blobs in window {m[k]['blobs_in_window']}, "
              f"points fitted {m[k]['points_fitted']}", flush=True)
    # relative density: to the mean of the two E. coli GlnRS (V14) spots of the same plate and dilution. The rep-1 V14 column (first
    # column, next to the dish wall) reads lower than rep 2 on every plate at both temperatures, so a same-replicate reference would
    # inflate every rep-1 value; the same-replicate ratio is kept as rel_density_same_rep for comparison.
    ref = {(r["plate"], r["replicate"], r["dil_index"]): r["density"] for r in allrows if r["construct"] == "V14"}
    for r in allrows:
        d14 = ref[(r["plate"], r["replicate"], r["dil_index"])]
        dm = 0.5 * (ref[(r["plate"], 1, r["dil_index"])] + ref[(r["plate"], 2, r["dil_index"])])
        r["rel_density"] = round(r["density"] / dm, 3) if dm > 5 else ""
        r["rel_density_same_rep"] = round(r["density"] / d14, 3) if d14 > 5 else ""
    keys = list(allrows[0])
    with open(f"{out_dir}/spots.tsv", "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in allrows:
            fh.write("\t".join(str(r[k]) for k in keys) + "\n")
    with open(f"{out_dir}/meta.json", "w") as fh:
        json.dump(dict(constructs=CONS, columns=[f"rep{a} {b}" for a, b in COLS], image_dir=img_dir, plates=meta), fh, indent=1)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
