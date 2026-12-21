#!/usr/bin/env bash
# Reproduce one standalone figure panel with the code path of make_all.sh (compose.py --panels), building the prep caches first
# if they are missing.
#
# Usage: ./reproduce_panel.sh <fig> <letter>     e.g. ./reproduce_panel.sh fig1 D ; ./reproduce_panel.sh ed4 D (capital or lowercase)
#        ./reproduce_panel.sh --list             every panel and the prep caches it reads
# Env:   OUT=DIR  write <fig>_<letter>.{png,pdf} and provenance/<fig>_<letter>.json to DIR instead of figures/panels/
#        GLNTRNA_DATA, GLNTRNA_CACHE, PYTHON as for make_all.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GLNTRNA_DATA="${GLNTRNA_DATA:-$HERE/data}"
export GLNTRNA_CACHE="${GLNTRNA_CACHE:-$HERE/cache}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$GLNTRNA_CACHE/mplconfig}"
PY="${PYTHON:-python}"
cd "$HERE/figures/src"
case "${1:-}" in
  ""|-h|--help) sed -n '2,8p' "$HERE/reproduce_panel.sh" | sed 's/^# \{0,1\}//'; exit 0 ;;
  --list) $PY reproduce_panel.py --list; exit 0 ;;
esac
[ -n "${2:-}" ] || { echo "give <fig> <letter>" >&2; exit 1; }
"$HERE/make_all.sh" prep                       # every missing prep cache (a no-op when all are built)
OUTARGS=(); [ -n "${OUT:-}" ] && OUTARGS=(--outdir "$OUT")
$PY -u reproduce_panel.py "$1" "$2" ${OUTARGS[@]+"${OUTARGS[@]}"}
