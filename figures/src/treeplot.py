"""Minimal tree layout/drawing helpers (rectangular and circular) for Bio.Phylo trees. Drawing only; no inference."""
import sys
import numpy as np
from matplotlib.collections import LineCollection
sys.setrecursionlimit(200000)


def layout(tree):
    """Return (nodes, parent_idx, depth, tpos, tmin, tmax, tips) with tips in current order; tpos in tip units (0..N-1)."""
    nodes = list(tree.find_clades(order="preorder"))
    idx = {id(n): i for i, n in enumerate(nodes)}
    par = np.full(len(nodes), -1, dtype=int)
    depth = np.zeros(len(nodes))
    for n in nodes:
        i = idx[id(n)]
        for ch in n.clades:
            j = idx[id(ch)]
            par[j] = i
            depth[j] = depth[i] + (ch.branch_length or 0.0)
    tips = [n for n in nodes if n.is_terminal()]
    rank = {id(x): k for k, x in enumerate(tips)}
    tpos = np.zeros(len(nodes)); tmin = np.zeros(len(nodes)); tmax = np.zeros(len(nodes))
    for n in reversed(nodes):
        i = idx[id(n)]
        if n.is_terminal():
            tpos[i] = tmin[i] = tmax[i] = rank[id(n)]
        else:
            ch = [idx[id(x)] for x in n.clades]
            tmin[i] = tpos[ch[0]]; tmax[i] = tpos[ch[-1]]
            tpos[i] = 0.5 * (tmin[i] + tmax[i])
    return dict(nodes=nodes, idx=idx, par=par, depth=depth, tpos=tpos, tmin=tmin, tmax=tmax, tips=tips)


def draw_rect(ax, lay, x0=0.0, xscale=1.0, color="#6d6e71", lw=0.25, rasterized=False, zorder=2):
    """Rectangular phylogram: x = x0 + depth*xscale, y = tip index (top = 0 if axis inverted)."""
    segs = []
    d, tp, par = lay["depth"], lay["tpos"], lay["par"]
    for j in range(len(lay["nodes"])):
        i = par[j]
        if i >= 0:
            segs.append([(x0 + d[i] * xscale, tp[j]), (x0 + d[j] * xscale, tp[j])])
    for n in lay["nodes"]:
        if not n.is_terminal():
            i = lay["idx"][id(n)]
            segs.append([(x0 + d[i] * xscale, lay["tmin"][i]), (x0 + d[i] * xscale, lay["tmax"][i])])
    lc = LineCollection(segs, colors=color, linewidths=lw, rasterized=rasterized, zorder=zorder, capstyle="butt")
    ax.add_collection(lc)
    return lc


def polar_xy(theta, r):
    return r * np.cos(theta), r * np.sin(theta)


def circular_segments(radial, arcs, theta_of, rscale=1.0, arc_step=np.deg2rad(0.4)):
    """radial: (t, r0, r1); arcs: (r, t0, t1); theta_of maps fractional t -> angle (rad). Returns list of polylines."""
    segs = []
    th = theta_of(radial[:, 0])
    x0, y0 = polar_xy(th, radial[:, 1] * rscale)
    x1, y1 = polar_xy(th, radial[:, 2] * rscale)
    segs.extend(np.stack([np.stack([x0, y0], 1), np.stack([x1, y1], 1)], 1))
    for r, t0, t1 in arcs:
        a0, a1 = theta_of(t0), theta_of(t1)
        n = max(2, int(abs(a1 - a0) / arc_step) + 1)
        a = np.linspace(a0, a1, n)
        segs.append(np.stack(polar_xy(a, np.full(n, r * rscale)), 1))
    return segs


def draw_circular(ax, radial, arcs, theta_of, rscale=1.0, color="#6d6e71", lw=0.15, rasterized=True, zorder=2):
    segs = circular_segments(radial, arcs, theta_of, rscale)
    lc = LineCollection(segs, colors=color, linewidths=lw, rasterized=rasterized, zorder=zorder, capstyle="butt")
    ax.add_collection(lc)
    return lc


def ring_runs(values):
    """Run-length encode a sequence: list of (start, end_inclusive, value)."""
    out = []
    s = 0
    for k in range(1, len(values) + 1):
        if k == len(values) or values[k] != values[s]:
            out.append((s, k - 1, values[s]))
            s = k
    return out


def equal_angle(tree):
    """Unrooted equal-angle layout (Felsenstein): every subtree gets an angular wedge proportional to its number of leaves, and each
    node sits one branch length from its parent along the middle of its wedge. The root only fixes the centre. Returns
    {id(clade): (x, y)} and the list of (parent, child) clade pairs."""
    nleaf = {}
    for c in tree.find_clades(order="postorder"):
        nleaf[id(c)] = 1 if c.is_terminal() else sum(nleaf[id(ch)] for ch in c.clades)
    pos, edges = {id(tree.root): (0.0, 0.0)}, []

    def place(node, a0, a1):
        x, y = pos[id(node)]
        a = a0
        for ch in node.clades:
            w = (a1 - a0) * nleaf[id(ch)] / nleaf[id(node)]
            mid = a + w / 2
            L = ch.branch_length or 0.0
            pos[id(ch)] = (x + L * np.cos(mid), y + L * np.sin(mid))
            edges.append((node, ch))
            place(ch, a, a + w)
            a += w
    place(tree.root, 0.0, 2 * np.pi)
    return pos, edges
