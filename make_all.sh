#!/usr/bin/env bash
# Regenerate every main and supplementary figure (Figures 1-4, S1-S9) of the Gln-tRNA paper, the figure legends (LEGENDS.md), the per-panel source
# table (SOURCES.tsv) and the cross-checks from the data bundle, then compare the regenerated numbers with the reference copies.
#
# Usage: ./make_all.sh              prep caches (only the missing ones), every figure, legends, verify
#        ./make_all.sh prep [STEP..] build the prep caches (default: every step whose outputs are missing)
#        ./make_all.sh figures [FIG..]  draw figures (default: all) from the data bundle and the prep caches
#        ./make_all.sh legends      write LEGENDS.md, SOURCES.tsv and figures/src/out/crosschecks.tsv (needs every figure drawn)
#        ./make_all.sh verify       compare figures/src/out/ and LEGENDS.md with reference/ (verify.py)
#        ./make_all.sh list         list the figures and the prep steps
# Environment:
#        GLNTRNA_DATA=DIR   data bundle root (default: ./data)
#        GLNTRNA_CACHE=DIR  prep outputs (default: ./cache)
#        PYTHON=EXE         Python of the environment in environment.yml (default: python)
#        FORCE_PREP=1       rebuild every prep cache even if present
#        PANELS=1           also write every panel as a standalone PDF/PNG into figures/panels/
#        STYLE_AUDIT=report report text-style violations instead of stopping (default: stop)
# Heavy steps (any scheduler works; run the same commands inside a job): prep scan_audit needs about 5 GB of memory;
# see README.md for measured run times and memory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GLNTRNA_DATA="${GLNTRNA_DATA:-$HERE/data}"
export GLNTRNA_CACHE="${GLNTRNA_CACHE:-$HERE/cache}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$GLNTRNA_CACHE/mplconfig}"
PY="${PYTHON:-python}"
SRC="$HERE/figures/src"
mkdir -p "$GLNTRNA_CACHE" "$MPLCONFIGDIR"

# name|command(s) (';'-separated, run in figures/src)|output file(s) that mark the cache as built (';'-separated, under GLNTRNA_CACHE)
PREP_STEPS=(
  "tree|prep_gtdb_tree.py|gtdb_tree/summary.json"
  "struct|prep_domains.py;prep_struct.py|struct/struct_summary.json;struct/arch_pfam.tsv"
  "d1|prep_d1.py|struct_d1/d1_summary.json"
  "d1_overlay|prep_d1_overlay.py|struct_d1_overlay/summary.json"
  "pocket|prep_pocket.py|struct_pocket/summary.json"
  "cor_tree|prep_cor_tree.py|cor_tree/summary.json"
  "family_trees|prep_family_tree.py f__UBA1242|family_trees/f__UBA1242_tips.tsv"
  "scan_audit|prep_scan_audit.py|scan_audit/summary.json"
)

check_data() {
  if [ ! -d "$GLNTRNA_DATA" ]; then
    echo "data bundle not found at $GLNTRNA_DATA (download it, see README.md, or set GLNTRNA_DATA)" >&2; exit 1
  fi
  for f in genomics/census_gtdb/tree/bac120_r226.tree.gz public/pfam/Pfam-A.hmm genomics/interact/pdb_ref/dl_1f4l/1F4L.cif; do
    if [ ! -s "$GLNTRNA_DATA/$f" ]; then
      echo "missing public input $GLNTRNA_DATA/$f: run '$PY fetch_public.py' first (README.md, step 3)" >&2; exit 1
    fi
  done
}

prep_one() {   # prep_one NAME: run the step if forced or if one of its marker files is missing
  local name="$1" entry cmds marks found=0 need=0 c m
  for entry in "${PREP_STEPS[@]}"; do
    IFS='|' read -r n cmds marks <<< "$entry"
    [ "$n" = "$name" ] || continue
    found=1
    if [ "${FORCE_PREP:-0}" = "1" ]; then need=1; fi
    IFS=';' read -ra M <<< "$marks"
    for m in "${M[@]}"; do [ -f "$GLNTRNA_CACHE/$m" ] || need=1; done
    if [ "$need" = "1" ]; then
      IFS=';' read -ra CMDS <<< "$cmds"
      for c in "${CMDS[@]}"; do
        echo "[prep $name] $PY -u $c"
        local t0=$SECONDS
        (cd "$SRC" && $PY -u $c)
        echo "[prep $name] done in $((SECONDS - t0)) s"
      done
      for m in "${M[@]}"; do
        [ -f "$GLNTRNA_CACHE/$m" ] || { echo "[prep $name] finished but $GLNTRNA_CACHE/$m is missing" >&2; exit 1; }
      done
    else
      echo "[prep $name] cached ($GLNTRNA_CACHE/${M[0]})"
    fi
  done
  [ "$found" = "1" ] || { echo "unknown prep step: $name" >&2; exit 1; }
}

prep() {
  check_data
  local steps=("$@") e
  if [ ${#steps[@]} -eq 0 ]; then for e in "${PREP_STEPS[@]}"; do steps+=("${e%%|*}"); done; fi
  for s in "${steps[@]}"; do prep_one "$s"; done
}

all_figs() { (cd "$SRC" && $PY -c "import compose; print(' '.join(compose.FIGS))"); }

figures() {
  check_data
  local figs=("$@") p=""
  if [ ${#figs[@]} -eq 0 ]; then read -ra figs <<< "$(all_figs)"; fi
  [ "${PANELS:-0}" = "1" ] && p="--panels"
  for f in "${figs[@]}"; do
    local t0=$SECONDS
    (cd "$SRC" && $PY -u compose.py "$f" $p)
    echo "[figure $f] done in $((SECONDS - t0)) s"
  done
}

legends() { (cd "$SRC" && $PY -u make_legends.py); }
verify() { (cd "$HERE" && $PY verify.py); }

cmd="${1:-all}"; [ $# -gt 0 ] && shift
case "$cmd" in
  all)     prep; figures; legends; verify ;;
  prep)    prep "$@" ;;
  figures) figures "$@" ;;
  legends) legends ;;
  verify)  verify ;;
  list)    echo "figures: $(all_figs)"; for e in "${PREP_STEPS[@]}"; do echo "prep: ${e%%|*}"; done ;;
  -h|--help|help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown command: $cmd (try ./make_all.sh help)" >&2; exit 1 ;;
esac
