#!/usr/bin/env python3
"""Compose the main figures from the per-panel functions.
Usage: compose.py fig1|fig2|fig3|fig4|ed1|ed2|ed3|ed4|ed5[|ed6]|ed7|ed8|ed9 [--panels] [--only a,b,...]   (ed6 exists only with
       figstyle.NONP_3A; the spot-assay Extended Data figures are figstyle.ED_SPOTS (replicate experiment, every plate), ED_SPOTS_Q
       (its quantification) and ED_SPOTS_1 (the first experiment))
  --panels  also write each panel standalone to ../panels/figN_<letter>.{pdf,png} (single panels: reproduce_panel.py)
  --only    draw only these panels (others left blank) for quick iteration; full figure files are NOT overwritten.
Outputs: ../figN.pdf, ../figN.png; src/out/{sources,numbers,checks}_figN.*"""
import sys, os, argparse, traceback
from figstyle import *


def layout_fig1():
    import fig1 as F
    # 2026-12-21 (letter page, 171.9 mm wide at true size, packed, horizontal): left column A over C; right column the tree B
    # (one-column ring key in its lower-right corner; the left call-out sits in the gutter between A and C).
    # 2026-12-21 restructure (external review): C = the loss clades as one stacked bar of evidence tiers (the waffle with the
    # real/artefact split and the ~163 estimate -> Fig S2E); old C (route-less species per family) -> Fig S1C; old E, F -> D, E
    H = 128          # C's bar about half as thick (8.5 -> 3.8 mm); the tree 4 mm shorter, D and E 4 mm higher; D tighter
    #                  between C and E, E's letter clear of its header line
    L = {
        "a": (1, 0.15, 79, 40.85),        # three equal row bands (enzyme above, substrates below each arrow)
        "b": (70, 0, 101.9, 68),
        "c": (1, 56, 78, 9),
        "d": [(22, 73, 60, 13), (111, 73, 60.9, 13)],
        "e": [(31, 98, 78, 22), (121, 99, 50.9, 21)],          # right: primary analysis only, three rows ; widened left to close the gap
    }
    letters = {"a": (0, 0), "b": (82, 0), "c": (0, 49), "d": (0, 68.5), "e": (0, 88.5)}
    funcs = {"a": F.panel_a,
             "b": lambda ax, R: F.panel_b(ax, R, u=20.5, cx=43.0, cy=33.0, leg_x=76.0, leg_y=48.5, leg_ncol=1, sb_at=(14.0, 66.0)),
             "c": lambda ax, R: F.panel_c_tiers(ax, R, bar_h=3.8),
             "d": lambda axs, R: F.panel_j(axs, Remap(R, {"j": "d"})),
             "e": lambda axs, R: F.panel_prot2(axs, Remap(R, {"g": "e"}), title_inline=True)}
    return H, L, letters, funcs


def layout_fig2():
    import fig2 as F
    return F.LAYOUT()


def layout_fig3():
    import fig3 as F
    return F.LAYOUT()


def layout_fig4():
    import fig4 as F
    return F.LAYOUT()


def layout_ed_spots():
    import fig4 as F
    return F.ED_LAYOUT()


def layout_ed_spots_q():
    import fig4 as F
    return F.EDQ_LAYOUT()


def layout_ed_spots_1():
    import fig4 as F
    return F.ED1_LAYOUT()


def layout_ed(n):
    import edfigs
    return getattr(edfigs, f"ED{n}")()


FIGS = (["fig1", "fig2", "fig3", "fig4", "ed1", "ed2", "ed3", "ed4", "ed5"] + (["ed6"] if NONP_3A else [])   # ED6 (phylogeny + structure) only with the no-NP Fig 3A
        + [ED_SPOTS, ED_SPOTS_Q, ED_SPOTS_1])                            # spot assays (Fig 4 + its EDs; 2026-12-15, -17)
LAYOUTS = {"fig1": layout_fig1, "fig2": layout_fig2, "fig3": layout_fig3, "fig4": layout_fig4, "ed1": lambda: layout_ed(1),
           "ed2": lambda: layout_ed(2), "ed3": lambda: layout_ed(3), "ed4": lambda: layout_ed(4), "ed5": lambda: layout_ed(5),
           "ed6": lambda: layout_ed(6)}
LAYOUTS[ED_SPOTS] = layout_ed_spots
LAYOUTS[ED_SPOTS_Q] = layout_ed_spots_q
LAYOUTS[ED_SPOTS_1] = layout_ed_spots_1


# figures still laid out for the earlier 183 mm page (drawn at FIG_W_OLD until their layouts are redone for the 171.9 mm text width)
W_OLD = set()


def layout(fig_id):
    """(page height mm, {key: axes spec(s)}, {key: letter position}, {key: panel function}, page width mm) of one figure. A layout
    returns the first four; a fifth element overrides the page width (figstyle.FIG_W, the 171.9 mm text width of the manuscript)."""
    res = LAYOUTS[fig_id]()
    if len(res) not in (4, 5):
        raise ValueError(f"{fig_id}: a layout returns (H, L, letters, funcs[, W]), got {len(res)} items")
    return tuple(res) if len(res) == 5 else (*res, FIG_W_OLD if fig_id in W_OLD else FIG_W)


def build_standalone(fig_id, k, L, letters, funcs, R=None, slide=False):
    """Draw panel k on its own page; returns (figure, Registry). Normal mode adds the panel letter; slide=True omits it."""
    R = Registry(fig_id + "_panel") if R is None else R
    spec = L[k]
    specs = spec if isinstance(spec, list) else [spec]
    x0 = min(s[0] for s in specs); y0 = min(s[1] for s in specs)
    x1 = max(s[0] + s[2] for s in specs); y1 = max(s[1] + s[3] for s in specs)
    lx, ly = letters.get(k, (x0, y0))
    ox, oy = min(x0, lx) - 1, min(y0, ly) - 1
    W, Hh = max(x1 - ox + 4, 62), y1 - oy + 18
    pf = new_figure(Hh, W)
    axs = [mm_axes(pf, s[0] - ox, s[1] - oy, s[2], s[3]) for s in specs]
    funcs[k](axs if isinstance(spec, list) else axs[0], R)
    if not slide and k in letters:
        letter(pf, lx - ox, ly - oy, k)
    return pf, R


SLIDE_DPI, CROP_PAD_IN = 300, 0.04


def standalone_panel(fig_id, k, L, letters, funcs, outdir=PANELDIR, R=None, slide=False):
    """Draw panel k on its own page and save <outdir>/<fig_id>_<k>.{pdf,png}; the one code path for standalone panels
    (compose.py --panels and reproduce_panel.py). slide=True: no letter, 300-dpi PNG only, cropped to everything
    drawn (figstyle.content_bbox, which also holds legends re-added with ax.add_artist; matplotlib's tight crop drops them).
    Both modes refuse to write a crop that would cut a drawn artist (figstyle.check_crop) and remove a PNG with non-white
    pixels in its outer 2 px (figstyle.edge_ink), raising with the panel and the artist. Returns the panel's Registry."""
    pf, R = build_standalone(fig_id, k, L, letters, funcs, R=R, slide=slide)
    name, stem = f"{fig_id}_{k}", os.path.join(outdir, f"{fig_id}_{k}")
    if slide:
        pf.set_dpi(SLIDE_DPI)                                   # measure as the PNG is drawn
        pf.canvas.draw()
        r = pf.canvas.get_renderer()
        box = content_bbox(pf, r)                               # inches; the letter is not drawn in slide mode
        check_crop(pf, inches_to_px(box, pf), r, name, "slide crop")
        pf.savefig(stem + ".png", dpi=SLIDE_DPI, bbox_inches=box.padded(CROP_PAD_IN))
    else:
        pf.canvas.draw()
        r = pf.canvas.get_renderer()
        check_crop(pf, inches_to_px(pf.get_tightbbox(r), pf), r, name, "panel crop")   # the box save(tight=True) keeps
        save(pf, stem, tight=True)
    plt.close(pf)
    ink = edge_ink(stem + ".png")
    if ink:
        os.remove(stem + ".png")
        raise ValueError(f"{name}: {name}.png has non-white pixels in its outer 2 px {ink}, so the crop cut content (PNG removed)")
    return R


def draw(fig_id, only=None, panels=False):
    H, L, letters, funcs, W = layout(fig_id)
    R = Registry(fig_id)
    fig = new_figure(H, W)                                    # H = the content height (the page)
    owners = {}
    for k in sorted(funcs):
        if only and k not in only:
            continue
        spec = L[k]
        axs = [mm_axes(fig, *s) for s in spec] if isinstance(spec, list) else mm_axes(fig, *spec)
        for a_ in (axs if isinstance(axs, list) else [axs]):
            a_.set_facecolor("none")
            owners[a_] = k
        print(f"[{fig_id}{k}] drawing", flush=True)
        funcs[k](axs, R)
        if k in letters:
            letter(fig, *letters[k], k)
    fig.canvas.draw()
    for a_ in fig.axes:                  # axes a panel function added itself (insets, twins) belong to the panel of their neighbour
        if a_ not in owners:
            owners[a_] = next((k for b_, k in owners.items() if b_.get_position().overlaps(a_.get_position())), "?")
    issues = style_audit(fig, owners)
    with open(os.path.join(OUTDIR, f"style_{fig_id}{'_partial' if only else ''}.tsv"), "w") as f_:
        f_.write("panel\ttext\tissue\n" + "".join(f"{o}\t{t}\t{i}\n" for o, t, i in issues))
    if issues:
        print(f"[{fig_id}] text-rule violations: {len(issues)} (out/style_{fig_id}.tsv)", flush=True)
        if os.environ.get("STYLE_AUDIT", "fail") != "report":
            raise ValueError(f"{fig_id}: {len(issues)} text-rule violations (colour / bold / HQ / case), e.g. {issues[:4]}")
    if only:
        stem = os.path.join(OUTDIR, f"{fig_id}_partial_{''.join(sorted(only))}")
        save(fig, stem)
        print("partial figure written:", stem)
    else:
        save(fig, os.path.join(FIGDIR, fig_id))
        R.write()
        print("figure written:", os.path.join(FIGDIR, fig_id))
    plt.close(fig)
    if panels:
        for k in sorted(funcs):
            if only and k not in only:
                continue
            standalone_panel(fig_id, k, L, letters, funcs)
            print("panel written:", fig_id, k, flush=True)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fig", choices=FIGS)
    ap.add_argument("--panels", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    draw(a.fig, only=set(a.only.split(",")) - {""} or None, panels=a.panels)
