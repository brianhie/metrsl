"""Extended Data figure layouts. Moved panels reuse the main-figure panel functions; a Remap proxy records their sources and
numbers under the new ED letters. Numbering follows first citation (figstyle.ED_NUM; the pick):
ED1 clade-level trees (from Fig 1e/f); ED2 absence of the route (A recovery, B Foldseek, C best HMM scores from
old Fig 1E, D route loss vs MAG incompleteness, E counterexamples from old Fig 2E); ED3 Gln decoding in route-less genomes and
proteomes (old ED2C-F + the proteomics detail from old Fig 1G); ED4 no other candidate (from Fig 2); ED5 MetRS-L expression and genomic
context (+ F antiterminator N and G Lys-pattern test from old Fig 3I); ED6 MetRS-L phylogeny and structure (only with figstyle.NONP_3A:
A the MetRS-family tree with the NP ligases, B per-run robustness, C RER from old Fig 3G, D the detailed D1 model from old Fig 3C)."""
from figstyle import *
import fig1 as F1, fig2 as F2, fig3 as F3, ed1 as E


def ED1():
    H = 148          # 2026-12-21: 171.9 mm letter width; B's two trees fill the height of A
    L = {"a": (13, 17, 60, 112), "b": [(97, 17, 46, 78), (97, 103, 46, 27)]}
    letters = {"a": (0, 0), "b": (90, 0)}
    funcs = {"a": lambda ax, R: F1.panel_e(ax, Remap(R, {"e": "a"})),
             "b": lambda axs, R: F1.panel_f(axs, Remap(R, {"f": "b"}))}
    return H, L, letters, funcs


def ED2():
    H = 138          # absence: A B / C | D (D spans rows 2-3) / E (horizontal strip) under C, next to D; 2026-12-21: 171.9 mm letter
    #                  width, A = the frameshift-aware blastx only (the annotation-free gene finding is gone)
    L = {"a": (12, 13, 52, 32), "b": (118, 11, 52, 37), "c": (13, 74, 64, 28), "d": (97.5, 66, 74, 60), "e": (29, 120, 48, 9)}
    letters = {"a": (0, 0), "b": (88, 0), "c": (0, 57), "d": (88, 57), "e": (0, 111)}
    funcs = {"a": lambda ax, R: F1.panel_h(ax, Remap(R, {"h": "a"})),
             "b": lambda ax, R: F1.panel_i(ax, Remap(R, {"i": "b"})),
             "c": lambda ax, R: F1.panel_g(ax, Remap(R, {"g": "c"})),
             "d": lambda ax, R: F2.panel_incompleteness(ax, Remap(R, {"inc": "d"})),
             "e": lambda ax, R: F2.panel_e(ax, Remap(R, {"e": "e"}))}
    return H, L, letters, funcs


def ED3():
    H = 158          # Gln decoding: A B / C | D, E under D (2026-12-21: 171.9 mm letter width)
    L = {"a": [(31, 10, 22, 38), (57, 10, 22, 38)], "b": (125, 7, 37, 42), "c": (36, 68, 28, 76), "d": (122, 67, 24, 38),
         "e": [(113, 122, 24, 24), (143, 122, 24, 24)]}
    letters = {"a": (0, 0), "b": (84, 0), "c": (0, 58), "d": (84, 58), "e": (84, 108)}
    funcs = {"a": lambda axs, R: F1.panel_k(axs, Remap(R, {"k": "a"})),
             "b": lambda ax, R: E.panel_c(ax, Remap(R, {"c": "b"})),
             "c": lambda ax, R: E.panel_d(ax, Remap(R, {"d": "c"})),
             "d": lambda ax, R: E.panel_e(ax, Remap(R, {"e": "d"})),
             "e": lambda axs, R: F1.panel_prot_ed(axs, Remap(R, {"g": "e"}))}
    return H, L, letters, funcs


def ED4():
    H = 151          # no other candidate (was ED3): rows A B C / D E / F G (2026-12-21: 171.9 mm letter width; E = the HMM screen of
    #                  the six-frame ORFs, with its long row labels; F = their fold screen, beside the interaction screen G)
    L = {"a": (26, 9, 25, 24), "b": (74, 9, 36, 27), "c": (128, 9, 43, 27),
         "d": (18, 66, 36, 31), "e": (100, 66, 55, 31), "f": (30.5, 117, 37, 23), "g": (110, 114, 59.5, 27)}
    letters = {"a": (0, 0), "b": (58, 0), "c": (115, 0), "d": (0, 57), "e": (58, 57), "f": (0, 107), "g": (70, 107)}
    funcs = {k: (lambda f_, k_: (lambda ax, R: f_(ax, Remap(R, {"g": k_}))))(f_, k)
             for k, f_ in zip("abcdef", (F2._g1, F2._g2, F2._g3, F2._g4, F2._g5, F2._g6))}
    funcs["g"] = lambda ax, R: F2.panel_h(ax, Remap(R, {"h": "g"}))
    return H, L, letters, funcs


def ED5():
    H = 142          # MetRS-L expression and context (was ED4) + F antiterminator N, G Lys-pattern test (old Fig 3I)
    #                  2026-12-21: rows A | B, C | D, E | F | G at the 171.9 mm letter width
    L = {"a": (13, 9, 60, 29.5), "b": (127, 7, 24, 31), "c": (56, 56, 20, 30.5), "d": (116, 60, 55.9, 21), "e": (45, 100, 26, 33),
         "f": (105, 110.5, 26, 17.5), "g": (146, 115, 22, 17)}
    letters = {"a": (0, 0), "b": (78, 0), "c": (0, 47), "d": (104, 47), "e": (0, 96), "f": (85, 96), "g": (134, 96)}
    funcs = {"a": lambda ax, R: E.panel_a(ax, R),
             "b": lambda ax, R: E.panel_b(ax, R),
             "c": lambda ax, R: E.panel_f(ax, Remap(R, {"f": "c"})),
             "d": lambda ax, R: E.panel_fvag(ax, R),
             "e": lambda ax, R: E.panel_rs18740(ax, R),
             "f": lambda ax, R: F3.panel_i([ax], Remap(R, {"i": "f"}), parts=("anti",)),
             "g": lambda ax, R: F3.panel_i([ax], Remap(R, {"i": "g"}), parts=("lys",))}
    return H, L, letters, funcs


def ED6():
    H = 150          # NONP_3A only (was ED5). A: the T1_all_C60_rooted with the five NP ligases, in Fig 3A's 84 mm box (the same drawing);
    #                  B: per-run table; C: RER (old Fig 3G); D: the detailed D1 model (old Fig 3C), right under B (2026-12-21: 171.9 mm)
    L = {"a": (0, 4, 80.5, 84), "b": (80.8, 9, 91.1, 86), "c": (13, 102, 52, 38),
         "d": [(74, 107, 52, 42), (128.5, 99, 43, 49)]}
    letters = {"a": (0, 0), "b": (80.5, 0), "c": (0, 93), "d": (70, 93)}
    funcs = {"a": lambda ax, R: F3.panel_ed5a(ax, R, sb_at=(1.5, 3.2)),     # scale bar in the empty top-left corner (2026-12-21)
             "b": lambda ax, R: F3.panel_ed5b(ax, R),
             "c": lambda ax, R: F3.panel_g(ax, Remap(R, {"g": "c"})),
             "d": lambda axs, R: F3.panel_c(axs, Remap(R, {"c": "d"}))}
    return H, L, letters, funcs
