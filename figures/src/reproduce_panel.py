#!/usr/bin/env python3
"""Reproduce one standalone figure panel, with the code path of `compose.py --panels` (compose.standalone_panel).

Usage:
  reproduce_panel.py <fig> <letter> [--outdir DIR]
  reproduce_panel.py --list          one line per panel: '<fig> <key> [prep caches the panel needs]'
Run it through ../reproduce_panel.sh, which also builds the prep caches the panel needs.

Outputs:
  DIR/<fig>_<key>.{png,pdf}                 (default DIR = ../panels, where make_all.sh writes the panels)
  <prov>/<fig>_<key>.json                   the panel's numbers, sources and cross-checks; <prov> = DIR/provenance with
                                            --outdir, else src/out/panel_provenance
The full-figure tables (src/out/{numbers,sources,checks}_<fig>.*), LEGENDS.md and SOURCES.tsv are written only by
make_all.sh; this script never touches them."""
import os, sys, json, argparse
import compose
from figstyle import PANELDIR, OUTDIR, FIGDIR, _json_default, _relative_paths

# SLIDE_EXPORT=1: slide copies of lettered panels (no panel letter, 300-dpi PNG cropped to content) into --outdir or
# ../panels_slides; never into panels/. --all covers the Fig 1-4 panels (panels(slide=True)); an Extended Data panel is exported
# when named explicitly (e.g. ed2 G). Default (unset or 0): normal panels, as verified.
SLIDE = os.environ.get("SLIDE_EXPORT", "0").strip() not in ("", "0")
SLIDE_FIGS = ("fig1", "fig2", "fig3", "fig4")
SLIDEDIR = os.path.join(FIGDIR, "panels_slides")

# prep caches read by each panel (same names as in reproduce_panel.sh / make_all.sh)
#   tree: prep_gtdb_tree.py ($CACHE/gtdb_tree; loss clades with full membership, also behind the isolate-audit helpers)
#   scan_audit: prep_scan_audit.py ($CACHE/scan_audit)   d1_overlay: prep_d1_overlay.py ($CACHE/struct_d1_overlay)
#   cor_tree: prep_cor_tree.py ($CACHE/cor_tree)   struct: prep_domains.py + prep_struct.py ($CACHE/struct)
#   d1: prep_d1.py ($CACHE/struct_d1)   pocket: prep_pocket.py ($CACHE/struct_pocket)   family_trees: prep_family_tree.py
#   ($CACHE/family_trees). make_all.sh builds every missing cache before drawing.
PREP_DEPS = {("fig1", "b"): ["tree"], ("fig1", "d"): ["tree"],
             ("fig2", "a"): ["tree"], ("fig2", "b"): ["scan_audit"], ("fig2", "c"): ["tree"], ("fig2", "e"): ["cor_tree"],
             ("fig3", "b"): ["struct"], ("fig3", "c"): ["struct", "d1", "d1_overlay"], ("fig3", "d"): ["struct"],
             ("ed5", "e"): ["tree"], ("ed6", "d"): ["struct", "d1"]}


def panels(slide=SLIDE):
    """All (fig, key) pairs, in build order (the keys drawn by compose.py --panels); slide mode: Fig 1-4 lettered panels only."""
    out = []
    for f in compose.FIGS:
        if slide and f not in SLIDE_FIGS:
            continue
        _, _, _, funcs, _ = compose.layout(f)
        out += [(f, k) for k in sorted(funcs) if not (slide and len(k) != 1)]
    return out


def reproduce(fig, key, outdir=None):
    H, L, letters, funcs, _ = compose.layout(fig)
    if key not in funcs:
        raise SystemExit(f"{fig} has no panel {key!r}; panels: {', '.join(sorted(funcs))}")
    if SLIDE and len(key) != 1:
        raise SystemExit(f"SLIDE_EXPORT covers lettered panels only, not {fig} {key!r}")
    pdir = outdir or (SLIDEDIR if SLIDE else PANELDIR)
    prov = os.path.join(pdir, "provenance") if (outdir or SLIDE) else os.path.join(OUTDIR, "panel_provenance")
    os.makedirs(pdir, exist_ok=True); os.makedirs(prov, exist_ok=True)
    print(f"[{fig}{key}] drawing standalone{' (slide export)' if SLIDE else ''}", flush=True)
    R = compose.standalone_panel(fig, key, L, letters, funcs, outdir=pdir, slide=SLIDE)
    rec = _relative_paths(json.loads(json.dumps(dict(figure=fig, panel=key, numbers=R.numbers, sources=R.sources, checks=R.checks),
                                                default=_json_default)))
    with open(os.path.join(prov, f"{fig}_{key}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    for ext in (("png",) if SLIDE else ("png", "pdf")):
        print("panel written:", os.path.join(pdir, f"{fig}_{key}.{ext}"), flush=True)
    print("provenance written:", os.path.join(prov, f"{fig}_{key}.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fig", nargs="?", choices=compose.FIGS)
    ap.add_argument("key", nargs="?", help="panel letter")
    ap.add_argument("--outdir", default=None, help="write the panel here instead of ../panels")
    ap.add_argument("--list", action="store_true", help="list every panel and the prep caches it needs")
    a = ap.parse_args()
    if a.list:
        for f, k in panels():
            print(f, k, *PREP_DEPS.get((f, k), []))
        sys.exit(0)
    if not (a.fig and a.key):
        ap.error("give <fig> <letter>, or --list")
    reproduce(a.fig, a.key.lower(), a.outdir)          # 'G' (as printed in the figure) or 'g'; registry keys are lowercase
