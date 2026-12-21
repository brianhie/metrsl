#!/usr/bin/env bash
# MetRS-L gene tree over all carriers (one MetRS-L per genome; genomics/profile/metrsl/gtdb_metrsl.faa), the input of
# convergence_metrsl_hosts.py (host congruence / independent acquisition). MAFFT FFT-NS-2 (--auto), trimAl 50% gap filter,
# FastTree LG+G. Upstream step: make_all.sh reads its outputs from the data bundle (analysis/metrsl_gene_tree/) and does not run it.
# Needs mafft, trimal and FastTreeMP (or FastTree) on PATH (not in environment.yml). About 6 h on 32 cores in our hands.
#
# Usage: analysis/metrsl_gene_tree.sh [OUTDIR]     (default OUTDIR: ./metrsl_gene_tree; THREADS=32 by default)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${GLNTRNA_DATA:-$HERE/../data}"
OUT="${1:-metrsl_gene_tree}"
THREADS="${THREADS:-32}"
FAA="$DATA/genomics/profile/metrsl/gtdb_metrsl.faa"
mkdir -p "$OUT"; cd "$OUT"
# accession-only names (headers are acc|status|family|genus); the mapping keeps the rest
awk -F'|' '/^>/{sub(/^>/,"",$1); print ">"$1; next} {print}' "$FAA" > metrsl_all.faa
grep '^>' "$FAA" | sed 's/^>//; s/|/\t/g' > metrsl_all_headers.tsv
n=$(grep -c '^>' metrsl_all.faa); echo "sequences: $n"
[ "$n" -eq 3058 ] || { echo "expected 3058 sequences" >&2; exit 1; }
mafft --auto --thread "$THREADS" metrsl_all.faa > metrsl_all.aln
trimal -in metrsl_all.aln -out metrsl_all_gt50.aln -gt 0.5
export OMP_NUM_THREADS="$THREADS"
FT=$(command -v FastTreeMP || command -v FastTree)
"$FT" -lg -gamma -log metrsl_all_fasttree.log metrsl_all_gt50.aln > metrsl_all.nwk
echo done
