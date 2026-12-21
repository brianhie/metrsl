#!/usr/bin/env python3
"""Download the public third-party inputs that the data bundle does not contain, and place them where the code reads them.

The files (public_files.json): the GTDB release 226 bacterial and archaeal species trees, five PDB entries and the Pfam 38.0
models the code uses. Each is checked against the SHA-256 the figures were built with (for .gz files: of the uncompressed
content); a mismatch stops with an error (an updated upstream file may change results), unless --allow-changed is given.

Usage: python fetch_public.py                    download into $GLNTRNA_DATA (default ./data)
       python fetch_public.py --data DIR         another data root
       python fetch_public.py --source-dir DIR   no download: take the source files from DIR (named as the last part of the
                                                 URL, e.g. bac120_r226.tree, 1F4L.cif, Pfam-A.hmm.gz; a .gz copy of a plain
                                                 file or an uncompressed Pfam-A.hmm also works)
       python fetch_public.py --check            only report which files are present and match
"""
import argparse
import gzip
import hashlib
import http.client
import json
import os
import shutil
import sys
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def content_sha256(fn):
    """SHA-256 of the file, or of its uncompressed content for .gz files."""
    h = hashlib.sha256()
    op = gzip.open if fn.endswith(".gz") else open
    with op(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _open_source(path):
    with open(path, "rb") as f:
        magic = f.read(2)
    return gzip.open(path, "rb") if magic == b"\x1f\x8b" else open(path, "rb")


def _find_source(entry, source_dir):
    name = os.path.basename(entry["url"])
    cands = [name, name + ".gz", name[:-3] if name.endswith(".gz") else None]
    for c in cands:
        if c and os.path.exists(os.path.join(source_dir, c)):
            return os.path.join(source_dir, c)
    raise FileNotFoundError(f"{entry['bundle_path']}: none of {[c for c in cands if c]} in {source_dir}")


def _download(url, tmpdir, tries=8):
    """Download url into tmpdir; a connection that drops early is resumed (HTTP Range) until the size matches Content-Length."""
    out = os.path.join(tmpdir, os.path.basename(url))
    print(f"  downloading {url}", flush=True)
    total = None
    for attempt in range(tries):
        have = os.path.getsize(out) if os.path.exists(out) else 0
        headers = {"User-Agent": "glntrna-figures-fetch/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:
                    raise RuntimeError(f"{url}: the server does not resume downloads (HTTP {r.status})")
                if total is None:
                    n = r.headers.get("Content-Length")
                    total = (int(n) + have) if n is not None else None
                with open(out, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
        except (OSError, http.client.HTTPException) as e:
            print(f"  connection lost after {os.path.getsize(out) if os.path.exists(out) else 0} bytes ({e}); retrying", flush=True)
            continue
        size = os.path.getsize(out)
        if total is None or size == total:
            return out
        print(f"  incomplete: {size} of {total} bytes; resuming", flush=True)
    raise OSError(f"{url}: download incomplete after {tries} attempts")


def pfam_subset(src, out, models):
    """Copy the HMM records whose NAME is in models, in source order; fail if any model is missing."""
    want, seen = set(models), set()
    with _open_source(src) as fin, open(out, "wb") as fout:
        rec, name = [], None
        for line in fin:
            rec.append(line)
            if line.startswith(b"NAME "):
                name = line.split()[1].decode()
            if line.startswith(b"//"):
                if name in want:
                    fout.writelines(rec)
                    seen.add(name)
                rec, name = [], None
    if seen != want:
        raise ValueError(f"Pfam models not found in {src}: {sorted(want - seen)}")


def make_file(entry, source_dir, out):
    """Build the bundle file of one entry at out (from source_dir, or downloaded)."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = _find_source(entry, source_dir) if source_dir else _download(entry["url"], tmp)
        how = entry["transform"]
        part = out + ".part"
        if how == "gzip":                       # stored gzip-compressed; the code reads it with gzip
            with _open_source(src) as fin, open(part, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
                shutil.copyfileobj(fin, gz, 1 << 20)
        elif how == "copy":
            with _open_source(src) as fin, open(part, "wb") as fout:
                shutil.copyfileobj(fin, fout, 1 << 20)
        elif how == "pfam_subset":
            pfam_subset(src, part, entry["pfam_models"].split())
        else:
            raise ValueError(f"unknown transform {how!r}")
        os.replace(part, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("GLNTRNA_DATA") or os.path.join(HERE, "data"))
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--allow-changed", action="store_true", help="keep a file whose checksum differs (warn instead of failing)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    entries = json.load(open(os.path.join(HERE, "public_files.json")))
    bad = []
    for e in entries:
        out = os.path.join(a.data, e["bundle_path"])
        if os.path.exists(out) and content_sha256(out) == e["sha256"]:
            print(f"ok       {e['bundle_path']}")
            continue
        if a.check:
            print(f"{'differs' if os.path.exists(out) else 'missing'}  {e['bundle_path']}")
            bad.append(e["bundle_path"])
            continue
        print(f"fetching {e['bundle_path']}  ({e['note']})", flush=True)
        make_file(e, a.source_dir, out)
        got = content_sha256(out)
        if got != e["sha256"]:
            msg = f"{e['bundle_path']}: SHA-256 {got} differs from the one the figures were built with ({e['sha256']})"
            if a.allow_changed:
                print("WARNING:", msg)
            else:
                bad.append(e["bundle_path"])
                print("ERROR:", msg, file=sys.stderr)
        else:
            print(f"ok       {e['bundle_path']}")
    if bad:
        sys.exit(f"{len(bad)} public file(s) missing or different: {', '.join(bad)}")


if __name__ == "__main__":
    main()
