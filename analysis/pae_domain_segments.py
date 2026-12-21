#!/usr/bin/env python3
"""The command used to segment MetRS-L models into domains from the predicted aligned error (run once with SciPy 1.17.1; not part
of the verified figure pipeline).

For each AlphaFold2 PAE file (rank-1 model): P = (PAE + PAE^T) / 2; average-linkage clustering of P (scipy linkage on the
condensed matrix) cut into k clusters (fcluster, 'maxclust'); segments = runs of consecutive residues in one cluster; a segment
shorter than 25 residues is merged into the preceding segment. All k from 2 to 7 are printed with the mean intra-segment PAE;
the domains used are k = 6 (5 for the Erysipelotrichaceae protein).
Usage: python pae_domain_segments.py MODEL_predicted_aligned_error_v1.json [...]
"""
import json
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

for fn in sys.argv[1:]:
    j = json.load(open(fn))
    pae = np.array(j["predicted_aligned_error"] if isinstance(j, dict) else j[0]["predicted_aligned_error"])
    n = len(pae)
    P = (pae + pae.T) / 2
    Z = linkage(squareform(P, checks=False), method="average")
    for k in range(2, 8):
        lab = fcluster(Z, k, criterion="maxclust")
        segs, s = [], 0
        for i in range(1, n + 1):                      # contiguous segments
            if i == n or lab[i] != lab[s]:
                segs.append((s + 1, i, lab[s]))
                s = i
        merged = []
        for a, b, c in segs:                           # segments < 25 residues join the preceding one
            if merged and (b - a + 1) < 25:
                merged[-1] = (merged[-1][0], b, merged[-1][2])
            else:
                merged.append((a, b, c))
        intra = np.mean([P[a - 1:b, a - 1:b].mean() for a, b, c in merged])
        print(fn, n, "k", k, "segments", [(a, b) for a, b, c in merged], "mean intra PAE", round(float(intra), 2))
    print()
