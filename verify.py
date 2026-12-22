#!/usr/bin/env python3
"""Compare the regenerated outputs with the reference copies the paper's figures were built with (reference/).

Compared, for every file in reference/:
  numbers_<fig>.json   every number registered by the panel code (parsed JSON; exact, or within --rtol for floats)
  checks_<fig>.tsv     cross-checks of recomputed numbers against the claims in the text (cell by cell)
  sources_<fig>.tsv    the source files and columns behind every panel (cell by cell; rows in any order)
  crosschecks.tsv      all cross-checks with their status
  SOURCES.tsv          the per-panel source table (rows in any order)
  LEGENDS.md           the figure legends, section by section (every "## <figure> | <title>" section); the header is ignored
and, for every file under the data bundle's reference/ directory (data/reference/<prep step>/...), the same file regenerated
by the prep step in the cache (cache/<prep step>/...): the outputs of prep_scan_audit.py that the loss-clade tiers and the scan
statistics of the paper come from (JSON parsed; tables cell by cell, gzipped tables line by line).
The data root and the cache are $GLNTRNA_DATA and $GLNTRNA_CACHE, as for make_all.sh (default: ./data and ./cache).
Exit status 0 when every output matches, 1 otherwise. Usage: python verify.py [--rtol 1e-9] [--report verify_report.tsv]
"""
import argparse
import csv
import difflib
import gzip
import itertools
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference")
OUT = os.path.join(HERE, "figures", "src", "out")
FIG = os.path.join(HERE, "figures")
DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(HERE, "data"))
CACHE = os.path.abspath(os.environ.get("GLNTRNA_CACHE") or os.path.join(HERE, "cache"))
DATA_REF = os.path.join(DATA, "reference")


def generated_path(name):
    if name in ("SOURCES.tsv", "LEGENDS.md"):
        return os.path.join(FIG, name)
    return os.path.join(OUT, name)


def json_diffs(a, b, rtol, path="", out=None, limit=12):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                out.append((f"{path}/{k}", "<absent>", b[k]))
            elif k not in b:
                out.append((f"{path}/{k}", a[k], "<absent>"))
            else:
                json_diffs(a[k], b[k], rtol, f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{path}[len]", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            json_diffs(x, y, rtol, f"{path}[{i}]", out, limit)
    elif isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool) or \
            isinstance(b, float) and isinstance(a, (int, float)) and not isinstance(a, bool):
        if not (a == b or (math.isnan(a) and math.isnan(b)) or (rtol > 0 and math.isclose(a, b, rel_tol=rtol, abs_tol=0.0))):
            out.append((path, a, b))
    elif a != b or type(a) is not type(b):
        out.append((path, a, b))
    return out


def tsv_rows(fn):
    with open(fn, newline="") as f:
        return list(csv.reader(f, delimiter="\t"))


def tsv_diffs(a, b, limit=8):
    out = []
    if a[:1] != b[:1]:
        out.append(("header", a[:1], b[:1]))
    if len(a) != len(b):
        out.append(("rows", len(a), len(b)))
    hdr = a[0] if a else []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y and len(out) < limit:
            cols = [hdr[j] if j < len(hdr) else str(j) for j in range(max(len(x), len(y)))
                    if (x[j] if j < len(x) else None) != (y[j] if j < len(y) else None)]
            out.append((f"row {i + 1} ({', '.join(cols)})", "\t".join(x)[:300], "\t".join(y)[:300]))
    n = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    return out, n


def gz_tsv_diffs(a, b, limit=8):
    """Two gzipped tables, line by line, without loading them."""
    out, n = [], 0
    with gzip.open(a, "rt", newline="") as fa, gzip.open(b, "rt", newline="") as fb:
        for i, (x, y) in enumerate(itertools.zip_longest(fa, fb), 1):
            if x != y:
                n += 1
                if len(out) < limit:
                    out.append((f"line {i}", (x or "<end of file>").rstrip("\n")[:300], (y or "<end of file>").rstrip("\n")[:300]))
    return out, n


def legend_sections(text):
    secs = {}
    for s in re.split(r"\n(?=## )", text):
        m = re.match(r"## ([^|\n]+?) \|", s)
        if m:
            secs[m.group(1)] = s.rstrip("\n")
    return secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rtol", type=float, default=0.0, help="relative tolerance for floats in numbers_*.json (default: exact)")
    ap.add_argument("--report", default=None, help="write a TSV of every difference here")
    a = ap.parse_args()
    names = sorted(os.listdir(REF))
    if not names:
        sys.exit(f"no reference files in {REF}")
    items = [(name, os.path.join(REF, name), generated_path(name)) for name in names]
    if not os.path.isdir(DATA_REF):
        sys.exit(f"no {DATA_REF}: the data bundle's reference copies of the prep outputs are missing (see README.md)")
    for root, dns, fns in os.walk(DATA_REF):
        dns.sort()
        for fn in sorted(fns):
            sub = os.path.relpath(os.path.join(root, fn), DATA_REF)
            items.append((f"data/reference/{sub}", os.path.join(DATA_REF, sub), os.path.join(CACHE, sub)))
    same, differ, rows = [], [], []
    for name, ref, gen in items:
        if not os.path.exists(gen):
            differ.append(name)
            rows.append((name, "missing", "", "", ""))
            print(f"MISSING  {name}  (expected {gen})")
            continue
        if name.endswith(".json"):
            d = json_diffs(json.load(open(ref)), json.load(open(gen)), a.rtol)
            n = len(d)
        elif name.endswith(".tsv") and (name.startswith("sources_") or name == "SOURCES.tsv"):
            a_, b_ = tsv_rows(ref), tsv_rows(gen)       # source lists: rows compared as a multiset (order is not meaningful;
            d, n = tsv_diffs(a_[:1] + sorted(a_[1:]), b_[:1] + sorted(b_[1:]))   # some rows come from path-sorted lists)
        elif name.endswith(".tsv"):
            d, n = tsv_diffs(tsv_rows(ref), tsv_rows(gen))
        elif name.endswith(".tsv.gz"):
            d, n = gz_tsv_diffs(ref, gen)
        elif name == "LEGENDS.md":
            r, g = legend_sections(open(ref).read()), legend_sections(open(gen).read())
            d = []
            for k in sorted(set(r) | set(g)):
                if r.get(k) != g.get(k):
                    ud = list(difflib.unified_diff((r.get(k) or "").splitlines(), (g.get(k) or "").splitlines(), "reference",
                                                   "generated", n=0, lineterm=""))
                    d.append((k, "\n".join(ud[2:8])[:600], ""))
            n = len(d)
        else:
            sys.exit(f"{ref}: no comparison defined for this file type")
        if n == 0:
            same.append(name)
            print(f"ok       {name}")
        else:
            differ.append(name)
            print(f"DIFFERS  {name}  ({n} difference{'s' if n != 1 else ''})")
            for where, x, y in d[:6]:
                print(f"    {where}: reference {str(x)[:200]!s} | generated {str(y)[:200]!s}")
            rows += [(name, "differs", str(w), str(x), str(y)) for w, x, y in d]
    if a.report:
        with open(a.report, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["file", "status", "where", "reference", "generated"])
            w.writerows(rows)
    print(f"verify: {len(same)} of {len(same) + len(differ)} outputs match the reference"
          + (f"; differ or missing: {', '.join(differ)}" if differ else ""))
    sys.exit(0 if not differ else 1)


if __name__ == "__main__":
    main()
