"""Shared style, palette, layout helpers and provenance registries for the Gln-tRNA paper figures.

Palette (roles in PAL, table and validation in README.md): route-bearing categories are blues (the Fig 1B
  ring: GlnRS #b5d1ff, GatCAB #5f8fe0, both #1e4c80; GatDE-like teal #69c8ac); route-less is the one accent (#be6598) everywhere;
  MetRS-L violet or slate-indigo (FIG_PALETTE A / B); domains, logos and the structure in cool Proto pastels; neutrals are warm greys.
Text (rules of 2026-12-09): ink #231f20 only, regular weight (bold only for the panel letters), sentence case; style_audit() checks
  every figure and stops the build on a violation.
"""
import os, json, csv, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.dirname(HERE)                      # paper/gln_trna/figures
PANELDIR = os.path.join(FIGDIR, "panels")
OUTDIR = os.path.join(HERE, "out")                  # provenance fragments, numbers
RELEASE = os.path.dirname(FIGDIR)                  # release root (figures/, analysis/, experiments/)
DATA = os.path.abspath(os.environ.get("GLNTRNA_DATA") or os.path.join(RELEASE, "data"))   # data bundle root
# Extended Data numbering (order of first citation): every in-figure and legend pointer uses this map
ED_NUM = {"trees": 1, "absence": 2, "decoding": 3, "nulls": 4, "metrsl": 5}     # ED2 split into absence + Gln decoding
# Fig 3A without the five NP ligases (the no-NP control, placement_noNP/); the NP-including tree
# (the family test) and the per-run robustness become Extended Data Fig. 5. True since the go (2026-12-09, the control
# checked): 3A is the no-NP tree, ED5 and its cross-references are built. False = the earlier 3A (with the NP ligases) and no ED5.
NONP_3A = True
if NONP_3A:
    ED_NUM["phylogeny"] = 6                        # MetRS-L phylogeny + structure (RER, detailed D1 model)
# glnS1(ts) spot assays (Fig 4). the replicate experiment (AB4143 + AB4135, spotted 2026-12-16) is the main example;
# its every-plate images and its quantification get one ED figure each, and the first experiment (AB4143, 2026-12-11) moves to a third.
ED_NUM["spots"] = max(ED_NUM.values()) + 1        # replicate experiment: every plate
ED_NUM["spots_quant"] = ED_NUM["spots"] + 1       # replicate experiment: quantification
ED_NUM["spots_first"] = ED_NUM["spots"] + 2       # first experiment (2026-12-11): every plate + quantification
ED_SPOTS = f"ed{ED_NUM['spots']}"
ED_SPOTS_Q = f"ed{ED_NUM['spots_quant']}"
ED_SPOTS_1 = f"ed{ED_NUM['spots_first']}"
GEN = f"{DATA}/genomics"
CACHE = os.path.abspath(os.environ.get("GLNTRNA_CACHE") or os.path.join(RELEASE, "cache"))   # prep outputs (prep_*.py)
os.makedirs(PANELDIR, exist_ok=True); os.makedirs(OUTDIR, exist_ok=True); os.makedirs(CACHE, exist_ok=True)

# ---------------------------------------------------------------- palette (one palette, semantic roles)
# Phage/Proto blues for the routes, a magenta accent for route-less genomes and Arial-grey neutrals; domains, logos and the
# structure use the cool Proto Cell Fig. 5 pastels (dusty blue, sage, lavender, mauve, taupe, wheat). Every role keeps ONE meaning in every figure. Text is always ink (#231f20):
# no coloured or grey text; colour goes on marks only, fills behind text are light tints. Validator numbers: README.
# FIG_PALETTE selects the MetRS-L variant for the 2026-12-09 checkpoint: A = violet (MetRS-L #6a55a5; canonical MetRS blues and the
# NP ligases re-separated so they clear it), B = slate-indigo (MetRS-L #434b8e; the 2026-12-08 blues and NP kept).
PALETTE_VARIANT = os.environ.get("FIG_PALETTE", "A").strip().upper()
PAL = {
    # neutrals (no pure black fills; text in near-black ink)
    "ink": "#231f20", "ink2": "#6d6e71", "dark": "#6d6e71", "mid": "#b6b8ba", "mid2": "#cbcdce", "light": "#e2e3e4", "faint": "#f2f2f2",
    # route status: blues for route-bearing categories (darker = more routes), teal for the GatDE-like pair, magenta = route-less
    "route_GlnRS": "#b5d1ff", "route_GatCAB": "#5f8fe0", "route_both": "#1e4c80", "route_GatDE": "#69c8ac", "routeless": "#be6598",
    "routeless_light": "#efd3e4",
    "route_bearing": "#93aadd",            # any route, when contrasted with route-less genomes
    "route_gene": "#5f8fe0",               # the route genes as marks (GatA/B/C, GlnRS; Fig 2B)
    "route_gene_tint": "#a1c7f8",          # 'lost with the route' cells (Fig 2A, 2C; route-gene hue, light enough for black text 9.3:1)
    # loss-clade evidence grades (Fig 1D; one hue, light -> dark = weaker -> stronger evidence): cultured isolate, >= 2 route-less
    # genomes, single MAG (the share estimated real); expected artefacts are outlines only
    "tier_isolate": "#8a3866", "tier_multi": "#be6598", "tier_single": "#d197b5", "tier_artifact_edge": "#b6b8ba",
    # MetRS-family domains (Fig 3B bars and keys; cool Proto pastels, lightness staggered so that sequence neighbours separate) and
    # their slightly deeper versions for the PyMOL render (pastels wash out under lighting); non-aaRS parts in taupe / wheat / greys
    # (validator: bars, sequence-adjacent pairs incl. the cupin / PP / OB neighbours, worst normal dE 18.5, CVD 16.9 (D2-D3); render,
    # all pairs with the grey reference, worst normal 16.9 (D1-D3), CVD 8.1 (D1-D4))
    "D1": "#71a0b6", "D2": "#c4e2b4", "D3": "#b6aeee", "D4": "#b16f89",
    "D1_3d": "#4283a0", "D2_3d": "#86b47a", "D3_3d": "#a39ae0", "D4_3d": "#994c6c", "ref_3d": "#d4d5d7",
    "dom_cupin": "#dfcfb4", "dom_pp": "#e0c8ae", "dom_ob": "#e2e3e4", "dom_glx_cat": "#cbcdce", "dom_glx_barrel": "#e2e3e4",
    "dom_glx_anticodon": "#b6b8ba",
    # Fig 3C detailed view (moved to Extended Data): residue groups, tRNA, anticodon bases, Met
    "grp_catalytic": "#ad4c3f", "grp_pocket": "#365c8c", "grp_pocket_minor": "#be6598", "grp_anticodon": "#69c8ac",
    "tRNA": "#b6b8ba", "anticodon_bases": "#6d6e71", "met": "#3d3e41",
    # sequence logos and the pocket table (Fig 3D, 3E): chemistry classes in deeper Proto tones that read as letters (contrast >= 3)
    "logo_hydrophobic": "#231f20", "logo_polar": "#70a05c", "logo_amide": "#8c84c8", "logo_basic": "#365c8c", "logo_acidic": "#ad4c3f",
    # codon classes (Fig 3I / 2H) and tRNA discriminator bases (ED2E)
    # (fills that carry black counts: CAA 4.7:1, CAG 13.7:1, GAC 8.7:1, AUG 8.4:1; segments separated by white gaps)
    # GAC (Asp) is the calm Proto peach #e0b593 (the 3 route-less GAC T-boxes must not be the loudest mark), which
    # passes only with the Gln greys re-stepped (CAA darker, CAG lighter); 'other / unreadable' is an outlined white segment; stacked
    # neighbours CAA-CAG-GAC pass all pairs (palette_sheet '2H codon fills': CVD 14.6, normal 15.4); AUG (Met) has its own row
    "codon_CAA": "#88898b", "codon_CAG": "#eaebed", "codon_GAC": "#e0b593", "codon_other": "#ffffff", "codon_other_edge": "#6d6e71",
    "codon_AUG": "#8fbdf7",
}
_VARIANTS = {
    # A, violet: the closest MetRS-L to the #7a68b0 that clears the route-less magenta under CVD (#7a68b0: protan dE 5.6);
    # the canonical blues shift (MetRS2 lighter, MetRS1 cyan-leaning) and the NP ligases become a deep brown so all clear the violet,
    # the route-less magenta and the route-bearing blue (rosy brown #b5978f was 11.3 from route-bearing)
    "A": {"metrsl": "#6a55a5", "metrsl_light": "#dfdaf5", "metrsl_mid": "#b3a9d9", "metrsl_cell": "#9586ca",
          "metrs": "#3f82f0", "metrs1": "#59bbfb", "metrs2": "#3f82f0", "np": "#7d5b40", "np_light": "#e2d9d2", "outgroup": "#cbcdce"},
    # B, slate-indigo: darker; passes against the 2026-12-08 blues and NP unchanged
    "B": {"metrsl": "#434b8e", "metrsl_light": "#d8ddf4", "metrsl_mid": "#a6afd8", "metrsl_cell": "#848ec3",
          "metrs": "#4174dd", "metrs1": "#7badff", "metrs2": "#4174dd", "np": "#82564d", "np_light": "#dfc9c4", "outgroup": "#cbcdce"},
}
if PALETTE_VARIANT not in _VARIANTS:
    raise ValueError(f"FIG_PALETTE={PALETTE_VARIANT!r}: expected one of {sorted(_VARIANTS)}")
PAL.update(_VARIANTS[PALETTE_VARIANT])
INK, INK2, GRID, AXIS, FAINT = PAL["ink"], PAL["ink2"], PAL["light"], PAL["mid"], PAL["faint"]
DARK, MID, MID2, LIGHT = PAL["dark"], PAL["mid"], PAL["mid2"], PAL["light"]
ROUTE = {"GatCAB": PAL["route_GatCAB"], "GlnRS": PAL["route_GlnRS"], "both": PAL["route_both"], "GatDE": PAL["route_GatDE"],
         "none": PAL["routeless"]}
ROUTE_LABEL = {"GatCAB": "GatCAB", "GlnRS": "GlnRS", "both": "GlnRS + GatCAB", "GatDE": "GatDE (± others)",
               "none": "None (route-less)"}
UNKNOWN = PAL["light"]
BEARING = PAL["route_bearing"]
RL = PAL["routeless"]
RL_LIGHT = PAL["routeless_light"]
METRSL = {"present": PAL["metrsl"], "absent": PAL["light"]}
METRSL_LIGHT = PAL["metrsl_light"]
METRSL_MID = PAL["metrsl_mid"]
METRSL_CELL = PAL["metrsl_cell"]                    # 'gained with the loss' cells (Fig 2A, 2C; black text 5.1:1)
ROUTE_GENE, ROUTE_GENE_TINT = PAL["route_gene"], PAL["route_gene_tint"]
SOURCE = {"isolate": PAL["dark"], "MAG": PAL["mid2"]}
TIER = {"isolate": PAL["tier_isolate"], "multi": PAL["tier_multi"], "single": PAL["tier_single"]}
TIER_LABEL = {"isolate": "With a cultured isolate", "multi": "≥2 route-less genomes", "single": "Single MAG"}
NP_LIGHT = PAL["np_light"]
NP = PAL["np"]
DOMAIN = {"D1_Rossmann_N": PAL["D1"], "D2_insertion": PAL["D2"], "D3_Rossmann_C_KMSKS": PAL["D3"], "D4_Cterm": PAL["D4"]}
DOMAIN_3D = {"D1_Rossmann_N": PAL["D1_3d"], "D2_insertion": PAL["D2_3d"], "D3_Rossmann_C_KMSKS": PAL["D3_3d"], "D4_Cterm": PAL["D4_3d"]}
DOMAIN_LABEL = {"D1_Rossmann_N": "Rossmann N-half", "D2_insertion": "Connective peptide", "D3_Rossmann_C_KMSKS": "Rossmann C-half",
                "D4_Cterm": "Anticodon-binding"}
CANON = PAL["metrs"]
# sequential ramp (phage blues, light -> dark) for heatmaps
SEQ_BLUE = ["#dfe6f5", "#b5d1ff", "#7badff", "#5f8fe0", "#4174dd", "#3b5e94", "#1e4c80"]


# Fig 3c (D1 MetRS-L + tRNA^Met) structure palette: the same domain colours as 3b; residue groups saturated; tRNA mid grey,
# anticodon bases dark grey, Met near-black grey.
D1VIEW = {"D1_Rossmann_N": PAL["D1_3d"], "D2_insertion": PAL["D2_3d"], "D3_Rossmann_C_KMSKS": PAL["D3_3d"], "D4_Cterm": PAL["D4_3d"],
          "unassigned": PAL["light"], "tRNA": PAL["tRNA"], "anticodon_bases": PAL["anticodon_bases"], "met": PAL["met"],
          "grp_catalytic": PAL["grp_catalytic"], "grp_pocket": PAL["grp_pocket"], "grp_anticodon": PAL["grp_anticodon"],
          "grp_pocket_minor": PAL["grp_pocket_minor"]}
D1VIEW_SHORT = {"D1_Rossmann_N": "Rossmann N", "D2_insertion": "Connective peptide", "D3_Rossmann_C_KMSKS": "Rossmann C (KASSS)",
                "D4_Cterm": "Anticodon-binding"}
D1VIEW_LABEL = {"D1_Rossmann_N": "Rossmann N-half", "D2_insertion": "Connective peptide",
                "D3_Rossmann_C_KMSKS": "Rossmann C-half (KASSS)", "D4_Cterm": "Anticodon-binding"}


def route_category(routes, final):
    """Map census 'routes' + 'final' to the five fixed display categories (+ 'unknown')."""
    r = str(routes)
    if "GatDE" in r:
        return "GatDE"
    if r == "GlnRS+GatCAB":
        return "both"
    if r == "GlnRS":
        return "GlnRS"
    if r == "GatCAB":
        return "GatCAB"
    if r == "NONE":
        return "none" if final == "routeless" else "unknown"
    raise ValueError(f"unexpected routes value {routes!r}")


def ring_category(ring_route, final):
    """Map the routes_fig1b.tsv.gz 'ring_route' (GatB cross-hits dropped; bacterial archaeal-type pair = 'GatDE-like(bact)') to the
    ring categories. The GatDE-like pair is shown only when it is a genome's sole route call ('GatDE' colour, footnoted)."""
    r = str(ring_route)
    if r == "NONE":
        return "none" if final == "routeless" else "unknown"
    parts = set(r.split("+"))
    unknown = parts - {"GlnRS", "GatCAB", "GatDE", "GatDE-like(bact)"}
    if unknown:
        raise ValueError(f"unexpected ring_route {ring_route!r}")
    if "GatDE" in parts:
        return "GatDE"
    gl, cab = "GlnRS" in parts, "GatCAB" in parts
    if gl and cab:
        return "both"
    if gl:
        return "GlnRS"
    if cab:
        return "GatCAB"
    return "GatDE"          # GatDE-like(bact) is the only call


# ---------------------------------------------------------------- fonts & rcParams (Nature: 5-7 pt, Arial-like)
def _setup_fonts():
    import sys
    envfonts = os.path.join(sys.prefix, "fonts")         # conda-forge mscorefonts installs Arial here
    if os.path.isdir(envfonts):
        for fn in os.listdir(envfonts):
            if fn.lower().startswith("arial") and fn.lower().endswith(".ttf"):
                fm.fontManager.addfont(os.path.join(envfonts, fn))
    names = {f.name for f in fm.fontManager.ttflist}
    if "Arial" in names:
        return "Arial"
    fontdir = os.path.join(HERE, "fonts")
    if os.path.isdir(fontdir):
        for fn in os.listdir(fontdir):
            if fn.lower().endswith(".ttf"):
                fm.fontManager.addfont(os.path.join(fontdir, fn))
    names = {f.name for f in fm.fontManager.ttflist}
    if "Liberation Sans" in names:
        return "Liberation Sans"
    raise RuntimeError("Neither Arial nor Liberation Sans available; install mscorefonts or copy LiberationSans TTFs to src/fonts")


FONT = _setup_fonts()
# mathtext in the body font everywhere (typography pass 2026-12-09): super/subscripts, \mathit taxon names and \mathrm render in Arial,
# not DejaVu Sans (the default 'dejavusans' fontset); a label's math_fontfamily="custom" is now the default
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
                     "mathtext.sf": FONT, "mathtext.cal": FONT})     # sf/cal unused; set so the 'cursive' default does not warn


def italic_species(label):
    """'E. coli MetRS' -> mathtext with only the binomial italic (italic_taxa)."""
    return italic_taxa(label)


def italic_binomial(label):
    """'Ruminococcus albus 7' -> mathtext with the genus and species italic, the strain roman (math_fontfamily='custom')."""
    import re
    m = re.match(r"^([A-Z][a-z]+ [a-z]+)(.*)$", label)
    if not m:
        return label
    return "$\\mathit{" + m.group(1).replace(" ", "\\ ") + "}$" + m.group(2).replace("$", "")


# genera named in the figures (GTDB r226; placeholder genera such as RUG721 are italic like any genus, GTDB convention). Families and
# higher ranks (Atopobiaceae, Coriobacteriia, UBA1242, CAG-272 ...) stay roman and are not listed.
TAXON_GENERA = ("Lancefieldella", "Parafannyhessea", "Fannyhessea", "Atopobium", "Olegusella", "Olsenella_I", "Olsenella", "Butyrivibrio",
                "Halobacteriovorax_A", "Halobacteriovorax", "Bacteriovorax", "Peredibacter", "Ruminococcus", "Ruminiclostridium",
                "Clostridium", "Collinsella", "Eggerthella", "RUG721", "MGBC105563", "UBA1367", "UBA845")
_NOT_EPITHET = ("etc", "sp", "spp", "and", "or", "only", "vs", "with", "in", "genomes", "species", "route")


def italic_taxa(s, require=False):
    """Genus and species names in s as mathtext italics, the rest unchanged: abbreviated binomials ('B. fibrisolvens', 'B. fibrisolvens_C',
    'D. rad.') and the genera of TAXON_GENERA, each with its species epithet when one follows ('Atopobium deltae'). Strain designations,
    'sp.' and 'etc.' stay roman; text already inside $...$ is left alone; no $...$ spans a line break. require: raise if
    s names no taxon (labels that are taxon names by construction)."""
    import re
    pat = (r"(?<![\w$\\])(?:[A-Z]\. (?:rad\.|[a-z]{3,}(?:_[A-Z])?)|(?:" + "|".join(TAXON_GENERA) + r")"
           r"(?: (?!(?:" + "|".join(_NOT_EPITHET) + r")\b)[a-z]{3,}(?:_[A-Z])?)?)(?!\w)")
    n = [0]

    def wrap(m):
        n[0] += 1
        t = m.group(0)
        if t[1] == ".":            # 'B. fibrisolvens': period and space outside the math (mathtext adds 0.2 em after every '.')
            ep = t[3:].rstrip(".")
            return "$\\mathit{" + t[0] + "}$. $\\mathit{" + ep.replace("_", "\\_") + "}$" + ("." if t.endswith(".") else "")
        return "$\\mathit{" + t.replace("_", "\\_").replace(" ", "\\ ") + "}$"
    out = "".join(p if p.startswith("$") else re.sub(pat, wrap, p) for p in re.split(r"(\$[^$]*\$)", str(s)))
    if require and not n[0]:
        raise ValueError(f"italic_taxa: no genus or species name in {s!r} (add the genus to TAXON_GENERA if it is one)")
    return out


# sizes as printed (restyle 2026-12-08; since 2026-12-21 every figure is drawn at the manuscript text width and placed at 100%, so these
# are the printed sizes): annotations and legends 6.5 pt (floor), ticks 7 pt, axis labels 7.5 pt, panel titles 7.5 pt, panel letters
# 10.5 pt bold capitals
FS, FS_SMALL, FS_TINY, FS_TITLE, FS_LETTER = 7.5, 7.0, 6.5, 7.5, 10.5
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": FS,
    "axes.titlesize": FS_TITLE, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_TINY, "legend.title_fontsize": FS_TINY, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.labelpad": 2.0, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 3.0,
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
    "legend.labelspacing": 0.25, "legend.columnspacing": 0.8, "lines.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
    "figure.dpi": 150, "hatch.linewidth": 0.4, "patch.linewidth": 0.5,
})

MM = 1 / 25.4
# the manuscript is US letter with 2.2 cm side and 2.5 cm top/bottom margins (text block 171.9 x 229.4 mm); every figure
# is drawn exactly 171.9 mm wide and included at true size (no scaling in LaTeX), main figures at most 210 mm tall so the caption title
# fits under them. FIG_W_OLD: the earlier 183 mm (Nature double column) width, kept for layouts not yet re-laid out (compose.W_OLD).
FIG_W = 171.9
FIG_W_OLD = 183.0


def new_figure(height_mm, width_mm=FIG_W):
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig._mm = (width_mm, height_mm)
    return fig


def fig_mm(ax):
    """(width_mm, height_mm) of the figure that holds ax."""
    return ax.figure._mm


def mm_axes(fig, x, y, w, h, **kw):
    """Axes at (x, y) from the TOP-LEFT corner, size w x h, all in mm."""
    W, H = fig._mm
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


_RAGG = None


def text_mm(s, fs=None, weight="normal", style="normal"):
    """Rendered width (mm) of the widest line of s in the figure font at fs pt (mathtext allowed), as drawn by Agg at 300 dpi
    (the PNG; the PDF is a few % narrower); layout only."""
    global _RAGG
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties
    _RAGG = _RAGG or RendererAgg(100, 100, 300)
    fp = FontProperties(family=FONT, size=fs or FS_TINY, weight=weight, style=style)
    return max((_RAGG.get_text_width_height_descent(l, fp, ismath=l.count("$") >= 2)[0] for l in str(s).split("\n")),
               default=0.0) * 25.4 / 300


def wrap_mm(s, width_mm, fs=None, weight="normal", style="normal"):
    """Greedy word wrap so that every line of s fits width_mm at fs pt (existing line breaks kept; $...$ never split)."""
    out = []
    for para in str(s).split("\n"):
        toks, cur = [], ""
        for w in para.split(" "):                      # re-join tokens split inside a $...$ span
            cur = (cur + " " + w) if cur else w
            if cur.count("$") % 2 == 0:
                toks.append(cur); cur = ""
        if cur:
            toks.append(cur)
        line = ""
        for w in toks:
            cand = (line + " " + w) if line else w
            if line and text_mm(cand, fs, weight, style) > width_mm:
                out.append(line); line = w
            else:
                line = cand
        out.append(line)
    return "\n".join(out)


def ax_mm(ax):
    """(width, height) of ax's panel box in mm (the box it was created with, not the aspect-adjusted one)."""
    p = ax.get_position(original=True)
    return p.width * ax.figure._mm[0], p.height * ax.figure._mm[1]


def panel_title(ax, s, dx_mm=0.0, dy_mm=1.5, fontsize=None, **kw):
    """Panel / sub-panel title at FS_TITLE, left-aligned dx_mm left of the axes (e.g. over its tick-label column), dy_mm above it."""
    w, h = ax_mm(ax)
    return ax.text(-dx_mm / w, 1.0 + dy_mm / h, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=fontsize or FS_TITLE,
                   color=kw.pop("color", INK), **kw)


def letter(fig, x, y, s):
    """Panel letter: bold capital (A, B, ...), FS_LETTER, top-left of the panel box."""
    W, H = fig._mm
    fig.text(x / W, 1 - y / H, str(s).upper(), fontsize=FS_LETTER, fontweight="bold", va="top", ha="left", color=INK)


def mark_overlaps(fig, mark, pad_mm=0.5):
    """What comes within pad_mm of the text artist `mark`: every axes with everything it draws (ticks, labels, keys, notes), every
    other text, patch, line, collection and image (legends re-added with ax.add_artist included; see drawn_extents). Empty
    list = clear."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    p = pad_mm / 25.4 * fig.dpi
    m = mark.get_window_extent(r)
    m = Bbox.from_extents(m.x0 - p, m.y0 - p, m.x1 + p, m.y1 + p)
    return [lab for lab, bb in drawn_extents(fig, r, skip=(mark,)) if m.overlaps(bb)]


# ---------------------------------------------------------------------------- what a figure draws, for crops and the mark
def _drawn_artists(fig):
    """(artist, owner) for every visible artist under fig. Skipped: invisible subtrees, the figure background, axis internals
    (tick objects outside the view interval stay 'visible' but are not drawn; each axes counts with ax.get_tightbbox, which
    knows which ticks are drawn) and the spines of axes drawn without a frame."""
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis
    from matplotlib.spines import Spine
    out = []

    def walk(a, owner):
        if not a.get_visible() or isinstance(a, Axis):
            return
        if isinstance(a, Spine) and not (a.axes.axison and a.axes.get_frame_on()):
            return
        if isinstance(a, Axes):
            i = fig.axes.index(a) if a in fig.axes else -1
            owner = f"axes {i} ({a.get_xlabel() or a.get_title() or a.get_ylabel() or 'unlabelled'!r})"
        out.append((a, owner))
        for c in a.get_children():
            walk(c, owner)

    for c in fig.get_children():
        if c is not fig.patch:
            walk(c, "figure")
    return out


def drawn_extents(fig, r, skip=()):
    """[(label, Bbox in display px)] of what fig draws, artist by artist: each axes with ax.get_tightbbox (frame, ticks, tick and
    axis labels), every text, patch, line, collection and image with its clipped extent. Legends and other offset boxes count
    through their contents (texts, handles, frame if drawn), so their invisible padding does not."""
    import numpy as np
    import matplotlib.text as mtext
    from matplotlib.legend import Legend
    from matplotlib.offsetbox import OffsetBox
    out = []
    for a, owner in _drawn_artists(fig):
        if any(a is s_ for s_ in skip) or isinstance(a, (Legend, OffsetBox)):
            continue
        if isinstance(a, mtext.Text) and not a.get_text().strip():
            continue
        bb = a.get_tightbbox(r)
        if bb is None or not np.all(np.isfinite(bb.extents)) or (bb.width <= 0 and bb.height <= 0):
            continue
        s_ = a.get_text().replace("\n", " ")[:40] if isinstance(a, mtext.Text) else ""
        out.append((f"{type(a).__name__}{' ' + repr(s_) if s_ else ''} in {owner}", bb))
    return out


def content_bbox(fig, r):
    """Bbox (inches, like fig.get_tightbbox) of everything fig draws: matplotlib's tight bbox plus every legend box. The tight
    bbox leaves out a legend re-added with ax.add_artist: that gives it the axes as clip box, so matplotlib counts it as
    clipped, but a legend draws unclipped (the Fig 1D key was cut from its slide copy this way)."""
    from matplotlib.legend import Legend
    from matplotlib.transforms import Bbox
    d = fig.dpi
    bbs = [fig.get_tightbbox(r)]
    for a, _ in _drawn_artists(fig):
        if isinstance(a, Legend):
            b = a.get_window_extent(r)
            bbs.append(Bbox.from_extents(b.x0 / d, b.y0 / d, b.x1 / d, b.y1 / d))
    return Bbox.union(bbs)


def inches_to_px(bb, fig):
    from matplotlib.transforms import Bbox
    return Bbox.from_extents(bb.x0 * fig.dpi, bb.y0 * fig.dpi, bb.x1 * fig.dpi, bb.y1 * fig.dpi)


def check_crop(fig, box, r, name, what, tol_px=1.0):
    """Raise unless box (display px) holds the drawn extent of every visible artist (drawn_extents), within tol_px."""
    miss = [(lab, bb) for lab, bb in drawn_extents(fig, r)
            if bb.x0 < box.x0 - tol_px or bb.y0 < box.y0 - tol_px or bb.x1 > box.x1 + tol_px or bb.y1 > box.y1 + tol_px]
    if miss:
        mm = 25.4 / fig.dpi
        H = fig.bbox.height
        raise ValueError(f"{name}: the {what} would cut {len(miss)} drawn artist(s): " + "; ".join(
            f"{lab} at x {bb.x0 * mm:.1f}-{bb.x1 * mm:.1f} mm, y {(H - bb.y1) * mm:.1f}-{(H - bb.y0) * mm:.1f} mm from the page top"
            for lab, bb in miss[:6]) + f" (crop x {box.x0 * mm:.1f}-{box.x1 * mm:.1f}, y {(H - box.y1) * mm:.1f}-{(H - box.y0) * mm:.1f})")


def edge_ink(png, edge_px=2, level=245):
    """{side: n} pixels of a saved PNG within edge_px of its border that are not white (any channel < level after compositing on
    white). A cropped export pads its content with white, so any hit means the crop cut content. Empty dict = clean."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(png).convert("RGBA")).astype(float)
    rgb = a[..., :3] * (a[..., 3:] / 255.0) + 255.0 * (1.0 - a[..., 3:] / 255.0)
    ink = rgb.min(axis=2) < level
    e = edge_px
    sides = dict(top=ink[:e].sum(), bottom=ink[-e:].sum(), left=ink[:, :e].sum(), right=ink[:, -e:].sum())
    return {k: int(v) for k, v in sides.items() if v}


# ---------------------------------------------------------------- text rules , checked on every built figure
_LOWER_OK = {"tRNA", "mRNA", "rRNA", "pLDDT", "pTM", "ipTM", "ipSAE", "log", "kb", "bp", "nt", "aa", "aaRS", "pp", "mm", "Da", "e.g.", "i.e.",
             "vs", "via", "et", "cf.", "sp.", "spp."}


CONT = "continuation"          # gid of a text that continues a phrase (key entries after 'Host:'): no capital needed


def _first_word(s):
    """First word of a label with mathtext markup removed ('$\\mathit{B.\\ fib}$ DSM' -> 'B.')."""
    import re
    t = re.sub(r"\\(mathit|mathrm|mathbf|it|rm|bf)\b", " ", str(s))
    t = t.replace("\\ ", " ").replace("$", " ").replace("{", " ").replace("}", " ")
    m = re.search(r"[A-Za-zÅ][A-Za-z0-9.\-]*", t)
    return m.group(0) if m else ""


def text_issues(s, color, weight, is_letter=False, continuation=False):
    """Rule violations of one text: colour other than ink, bold (panel letters excepted), 'HQ', a lowercase first word that is not
    lowercase by convention (gene names like gltX / gatBAC, tRNA, pLDDT, units, single-letter symbols such as p and n)."""
    import re
    from matplotlib.colors import to_hex
    out = []
    if not str(s).strip():
        return out
    if to_hex(color) != INK:
        out.append(f"colour {to_hex(color)}")
    w = weight if isinstance(weight, (int, float)) else {"bold": 700, "heavy": 800, "black": 900, "semibold": 600, "demibold": 600,
                                                          "extra bold": 800}.get(str(weight), 400)
    if w >= 600 and not is_letter:
        out.append("bold")
    if re.search(r"\bHQ\b", str(s)):
        out.append("'HQ'")
    lead = re.sub(r"^[\s(\[←→↓↑+−\-–—≥≤≈~*†#%:;,.×/]+", "", re.sub(r"\\(mathit|mathrm|it|rm)\b|[${}]|\\ ", "", str(s)))
    if re.match(r"[α-ωΑ-Ω]", lead):                  # a Greek symbol starts the phrase (β-barrel): no case rule
        return out
    fw = _first_word(s)
    if fw and fw[0].islower() and lead[:1].islower() and not continuation:   # a leading number is the first word: no case rule
        gene = (re.fullmatch(r"[a-z]{3}[A-Z0-9]+(-like)?", fw) is not None          # gltX, glnS, gatBAC
                or re.fullmatch(r"p[A-Z][A-Z0-9]+", fw) is not None)                  # plasmid names (pRUMAL02)
        sym = len(fw.rstrip(".")) == 1
        if not (gene or sym or fw in _LOWER_OK or fw.rstrip(".,;:") in _LOWER_OK or fw.split("-")[0] in _LOWER_OK):   # tRNA-Gln
            out.append(f"lowercase start '{fw}'")
    return out


def style_audit(fig, owners=None):
    """[(owner, text, issues)] for every drawn text of fig (axes texts, tick labels in view, axis labels and titles, legend texts and
    titles, figure texts). owners: {axes: panel key}; panel letters (figure texts, FS_LETTER, bold capitals) may be bold."""
    import matplotlib.text as mtext
    from matplotlib.legend import Legend
    owners = owners or {}
    out, seen = [], set()

    def add(t, owner, letter=False):
        if id(t) in seen or not t.get_visible():
            return
        seen.add(id(t))
        iss = text_issues(t.get_text(), t.get_color(), t.get_fontweight(), letter, continuation=t.get_gid() == CONT)
        if iss:
            out.append((owner, t.get_text().replace("\n", " ")[:90], "; ".join(iss)))

    for t in fig.texts:
        add(t, "figure", letter=(t.get_fontsize() == FS_LETTER and t.get_text().isalpha() and t.get_text().isupper() and len(t.get_text()) <= 2))
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        own = owners.get(ax, "axes")
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        for tl, loc in zip(ax.get_xticklabels(), ax.get_xticks()):
            if ax.xaxis.get_visible() and x0 - 1e-9 <= loc <= x1 + 1e-9:
                add(tl, own)
        for tl, loc in zip(ax.get_yticklabels(), ax.get_yticks()):
            if ax.yaxis.get_visible() and y0 - 1e-9 <= loc <= y1 + 1e-9:
                add(tl, own)
        for t in (ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title, ax._right_title):
            add(t, own)
        for a in ax.findobj(mtext.Text):
            if a.axes is ax or isinstance(a.get_figure(), type(fig)):
                add(a, own)
    for lg in fig.findobj(Legend):
        own = owners.get(lg.axes, "legend") if lg.axes is not None else "legend"
        for t in lg.get_texts() + [lg.get_title()]:
            add(t, own)
    return out


def cap1(s):
    """Sentence case for a display label whose registry key stays lowercase: first letter upper, the rest unchanged
    ('hidden GatA' -> 'Hidden GatA'; 'tRNA-Gln' and gene names untouched)."""
    s = str(s)
    fw = _first_word(s)
    import re
    if not fw or fw.split("-")[0] in _LOWER_OK or re.fullmatch(r"[a-z]{3}[A-Z0-9]+(-like)?", fw) or re.fullmatch(r"p[A-Z][A-Z0-9]+", fw):
        return s
    i = s.find(fw)
    return s[:i] + fw[0].upper() + s[i + 1:]


def status_dots(ax, ys, flags, color=None, gap_mm=1.6, ms=2.4):
    """Identity by a mark, not by text colour : a dot between the y tick labels and the axis on the flagged rows; the
    tick labels move gap_mm further left. Call after set_ylim. Returns a legend handle."""
    import matplotlib.transforms as mt
    from matplotlib.lines import Line2D
    color = color or RL
    tr = mt.blended_transform_factory(ax.transAxes, ax.transData) + mt.ScaledTranslation(-gap_mm / 2 / 25.4, 0, ax.figure.dpi_scale_trans)
    for y, f in zip(ys, flags):
        if f:
            ax.plot([0], [y], "o", ms=ms, mfc=color, mec="none", transform=tr, clip_on=False, zorder=5)
    ax.tick_params(axis="y", pad=plt.rcParams["ytick.major.pad"] + gap_mm * 72 / 25.4)
    return Line2D([0], [0], marker="o", ls="", ms=ms, mfc=color, mec="none")


def clean_ax(ax, grid_axis=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.4, zorder=0)
        ax.set_axisbelow(True)


def blank_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def placeholder(ax, title, detail, path_hint):
    """Labelled placeholder box for a PENDING panel (never mock data)."""
    blank_ax(ax)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=FAINT, ec=AXIS, lw=0.6, transform=ax.transAxes))
    ax.text(0.5, 0.66, "PENDING", ha="center", va="center", fontsize=FS + 1, fontweight="bold", color=INK2)
    ax.text(0.5, 0.50, title, ha="center", va="center", fontsize=FS, color=INK, wrap=True)
    ax.text(0.5, 0.30, detail, ha="center", va="center", fontsize=FS_SMALL, color=INK2, wrap=True)
    ax.text(0.5, 0.10, "renders automatically from: " + path_hint, ha="center", va="center", fontsize=FS_TINY,
            color=INK2, wrap=True)


def fmt_p(p):
    if p == 0:
        return "p < 1e-300"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"p = {m} × 10$^{{{int(e)}}}$"
    return f"p = {p:.2g}"


def ceil_pp(frac, nd=2):
    """Fraction -> percentage points, rounded UP to nd decimals (for '≤ bound' statements: never understate a bound)."""
    import math
    return f"{math.ceil(round(100 * frac * 10 ** nd, 9)) / 10 ** nd:.{nd}f}"


def r1(x, nd=1):
    """Round half up for display (Decimal on the value's shortest repr): r1(94.55) = '94.6' (f'{94.55:.1f}' gives 94.5)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def fmt_int(n):
    return f"{int(n):,}"


# ---------------------------------------------------------------- provenance registries
class Registry:
    """Collects, per figure, the source files of each panel and every number computed for its legend."""

    def __init__(self, fig_id):
        self.fig_id = fig_id
        self.sources = []
        self.numbers = {}
        self.checks = []

    def src(self, panel, files, columns_filter, script):
        for f in ([files] if isinstance(files, str) else files):
            if not (os.path.exists(f) or f.startswith("(")):
                raise FileNotFoundError(f"source for {self.fig_id}{panel} missing: {f}")
            self.sources.append(dict(figure=self.fig_id, panel=panel, source=f, columns_filter=columns_filter,
                                     script=script))

    def num(self, panel, key, value):
        self.numbers.setdefault(panel, {})[key] = value
        return value

    def check(self, panel, claim, where, recomputed, agrees, note=""):
        """Cross-check of a recomputed number against a claim in the draft text or analysis notes (claim text is for comparison only)."""
        self.checks.append(dict(figure=self.fig_id, panel=panel, claim=claim, claim_source=where,
                                recomputed=str(recomputed), agrees=str(bool(agrees)), note=note))

    def write(self):
        """Write sources_, numbers_ and checks_<fig>; absolute paths under the data root, the cache and the release are written
        relative to them (data/..., cache/..., figures/...), so that the outputs do not depend on where the release is installed."""
        rel = _relative_paths
        with open(os.path.join(OUTDIR, f"sources_{self.fig_id}.tsv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["figure", "panel", "source", "columns_filter", "script"], delimiter="\t")
            w.writeheader(); w.writerows(rel(self.sources))
        with open(os.path.join(OUTDIR, f"numbers_{self.fig_id}.json"), "w") as f:
            json.dump(rel(json.loads(json.dumps(self.numbers, default=_json_default))), f, indent=1)
        with open(os.path.join(OUTDIR, f"checks_{self.fig_id}.tsv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["figure", "panel", "claim", "claim_source", "recomputed", "agrees", "note"],
                               delimiter="\t")
            w.writeheader(); w.writerows(rel(self.checks))


def _relative_paths(o):
    """o with every absolute path under DATA, CACHE or RELEASE (also through symlinks) rewritten as data/..., cache/... or a
    release-relative path; dict keys included."""
    roots = []
    for root, name in ((DATA, "data"), (CACHE, "cache"), (RELEASE, "")):
        for r in {root, os.path.realpath(root)}:
            roots.append((r.rstrip("/") + "/", name + "/" if name else ""))
    roots.sort(key=lambda x: -len(x[0]))

    def fix(s):
        for r, name in roots:
            s = s.replace(r, name)
        return s
    if isinstance(o, dict):
        return {fix(k) if isinstance(k, str) else k: _relative_paths(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_relative_paths(v) for v in o]
    if isinstance(o, str):
        return fix(o)
    return o


class Remap:
    """Registry proxy that records a moved panel under its new letter (the panel code keeps its original letter)."""

    def __init__(self, R, mapping):
        self.R, self.m = R, mapping

    def src(self, panel, *a, **k):
        return self.R.src(self.m.get(panel, panel), *a, **k)

    def num(self, panel, *a, **k):
        return self.R.num(self.m.get(panel, panel), *a, **k)

    def check(self, panel, *a, **k):
        return self.R.check(self.m.get(panel, panel), *a, **k)


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def save(fig, stem, dpi=300, tight=False):
    """Vector PDF + 300-dpi PNG. Main figures keep their exact page size; standalone panels (tight=True) are cropped to
    their content so footnotes and side annotations outside the panel's axes are not clipped."""
    kw = dict(bbox_inches="tight", pad_inches=0.04) if tight else {}
    fig.savefig(stem + ".pdf", **kw)
    fig.savefig(stem + ".png", dpi=dpi, **kw)
