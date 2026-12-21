#!/usr/bin/env python3
"""Compare panels reproduced one at a time (reproduce_panel.py --outdir DIR) with the committed build.

Usage: verify_panels.py DIR [--ref-panels ../panels] [--ref-out out]
Per panel:
  png      identical SHA-256 of DIR/<fig>_<key>.png and the reference PNG; if the hashes differ, the pixel diff
           (number of pixels that differ, after decoding) and the image sizes are reported
  numbers  the panel's entry in the reference src/out/numbers_<fig>.json vs the reproduced provenance (canonical JSON)
  checks / sources   the panel's rows of checks_<fig>.tsv / sources_<fig>.tsv vs the reproduced ones (figure id ignored)
PDFs are not compared (they embed a creation date). Writes DIR/equivalence.tsv; exits 1 if any panel is not identical
(png identical or 0 differing pixels, and identical numbers)."""
import os, sys, csv, json, hashlib, argparse
import numpy as np
from PIL import Image
from figstyle import PANELDIR, OUTDIR
import reproduce_panel as RP


def sha(fn):
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


def canon(x):
    return json.dumps(x, sort_keys=True)          # NaN -> "NaN" on both sides, so NaN compares equal


def tsv_rows(fn, key):
    with open(fn, newline="") as f:
        return [{c: r[c] for c in r if c != "figure"} for r in csv.DictReader(f, delimiter="\t") if r["panel"] == key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref-panels", default=PANELDIR)
    ap.add_argument("--ref-out", default=OUTDIR)
    a = ap.parse_args()
    rows, bad = [], 0
    for fig, key in RP.panels(slide=False):          # normal mode always (SLIDE_EXPORT does not change what is verified)
        new_png, ref_png = os.path.join(a.dir, f"{fig}_{key}.png"), os.path.join(a.ref_panels, f"{fig}_{key}.png")
        prov = os.path.join(a.dir, "provenance", f"{fig}_{key}.json")
        r = dict(panel=f"{fig}_{key}")
        if not (os.path.exists(new_png) and os.path.exists(prov)):
            r.update(png="MISSING", pixels_differing="", size="", numbers="MISSING", checks="", sources="", identical="no")
            rows.append(r); bad += 1
            continue
        same_hash = sha(new_png) == sha(ref_png)
        A, B = np.asarray(Image.open(new_png)), np.asarray(Image.open(ref_png))
        if A.shape != B.shape:
            npx, size = "size differs", f"{A.shape[1]}x{A.shape[0]} vs {B.shape[1]}x{B.shape[0]}"
        else:
            npx = int((A != B).reshape(A.shape[0], A.shape[1], -1).any(axis=2).sum()); size = f"{A.shape[1]}x{A.shape[0]}"
        p = json.load(open(prov))
        ref_num = json.load(open(os.path.join(a.ref_out, f"numbers_{fig}.json"))).get(key, {})
        num_ok = canon(p["numbers"].get(key, {})) == canon(ref_num) and set(p["numbers"]) <= {key}
        chk_new = [{c: str(v) for c, v in x.items() if c != "figure"} for x in p["checks"]]
        src_new = [{c: str(v) for c, v in x.items() if c != "figure"} for x in p["sources"]]
        chk_ok = canon(chk_new) == canon(tsv_rows(os.path.join(a.ref_out, f"checks_{fig}.tsv"), key))
        src_ok = canon(src_new) == canon(tsv_rows(os.path.join(a.ref_out, f"sources_{fig}.tsv"), key))
        ident = (same_hash or npx == 0) and num_ok
        bad += not ident
        r.update(png="identical hash" if same_hash else "hash differs", pixels_differing=npx, size=size,
                 numbers=("identical" if num_ok else "DIFFERENT") + ("" if ref_num else " (panel has no numbers)"),
                 checks="identical" if chk_ok else "DIFFERENT", sources="identical" if src_ok else "DIFFERENT",
                 identical="yes" if ident else "no")
        rows.append(r)
    cols = ["panel", "identical", "png", "pixels_differing", "size", "numbers", "checks", "sources"]
    with open(os.path.join(a.dir, "equivalence.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t"); w.writeheader(); w.writerows(rows)
    for r in rows:
        print("\t".join(str(r.get(c, "")) for c in cols))
    print(f"{len(rows) - bad}/{len(rows)} panels identical; table: {os.path.join(a.dir, 'equivalence.tsv')}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
