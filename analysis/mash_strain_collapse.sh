#!/usr/bin/env bash
# The command used to find near-identical genomes among the audited isolates (Mash 2.3; run once, not part of the verified
# figure pipeline). Sketch size 5,000 and the default k-mer size (21); all-against-all distances; pairs with distance < 0.002
# are written out. Genomes closer than 0.0005 were then collapsed to one strain in the isolate audit.
# Usage: analysis/mash_strain_collapse.sh accessions_fna.tsv out.tsv      (accessions_fna.tsv: accession <TAB> genome FASTA)
set -euo pipefail
IN=$1; OUT=$2
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
while IFS=$'\t' read -r a f; do ln -s "$(readlink -f "$f")" "$T/$a.fna"; done < "$IN"
mash sketch -s 5000 -p 4 -o "$T/iso" "$T"/*.fna > /dev/null 2>&1
mash dist -p 4 "$T/iso.msh" "$T/iso.msh" \
  | awk '{n=split($1,a,"/"); m=split($2,b,"/"); x=a[n]; y=b[m]; sub(".fna","",x); sub(".fna","",y); if (x<y && $3<0.002) print x"\t"y"\t"$3}' \
  | sort -k3,3g > "$OUT"
cat "$OUT"
