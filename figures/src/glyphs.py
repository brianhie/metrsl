"""Line-art glyphs shared by the conceptual panels Fig 1A and Fig 4A: a cloverleaf tRNA icon (pale fill, thin dark-grey outline) that can carry an amino-acid ball at its 3' end,
gradient connector arrows (pale to saturated, solid or dashed), soft enzyme pills, a hexagon sugar and a capsule cell. All sizes in mm
on an axes whose data units are mm (equal aspect, y pointing down)."""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from figstyle import PAL, INK, INK2, FS_SMALL, text_mm

LINE = INK2                                    # line-art outline (dark grey)
GLYPH_FC = PAL["faint"]                        # pale glyph fill
AA = {"Glu": PAL["logo_acidic"], "Gln": PAL["logo_amide"]}     # amino-acid balls: the Fig 3 logo colours for acidic / amide
PT = 25.4 / 72                                 # mm per point


def mix(c, f, to="white"):
    """Blend colour c with white (or another colour) by the fraction f of the other colour."""
    a, b = np.array(to_rgb(c)), np.array(to_rgb(to))
    return tuple((1 - f) * a + f * b)


# --------------------------------------------------------------------------------------------------------------- tRNA
TRNA_W, TRNA_TOP, TRNA_BOT = 6.2, 2.9, 3.45    # glyph width and extent above / below its centre (the arm axis), at scale 1
BALL_TOP = 4.35                                # extent above the centre with an amino-acid ball


def trna(ax, x, y, s=1.0, aa=None, fc="white", ec=LINE, lw=0.8, faded=False, z=3.0):     # white fill, thicker line
    """Cloverleaf tRNA at (x, y) (centre = where the D, T and anticodon arms meet, on the connector line); s scales it.
    aa: None (uncharged) or 'Glu' / 'Gln' (a filled ball on the 3' end). faded: pale colours (not alpha, which would show the
    internal strokes of the outline pass)."""
    alpha = 1.0
    ball = AA[aa] if aa else None
    if faded:
        fc, ec, ball = mix(fc, 0.6), mix(ec, 0.65), (mix(ball, 0.65) if ball else None)
    shapes = [Rectangle((-0.42, -2.9), 0.84, 2.9),                          # acceptor stem
              Rectangle((-1.5, -0.4), 1.5, 0.8), Circle((-2.1, 0.0), 1.0),       # D arm and loop
              Rectangle((0.0, -0.4), 1.5, 0.8), Circle((2.1, 0.0), 1.0),         # T arm and loop
              Rectangle((-0.42, 0.0), 0.84, 1.8), Circle((0.0, 2.45), 1.0),      # anticodon arm and loop
              Circle((0.0, 0.0), 0.68)]                                          # junction
    from matplotlib.transforms import Affine2D
    tr = Affine2D().scale(s).translate(x, y) + ax.transData
    for p in shapes[1:]:                       # outline pass: a 2 x lw stroke, half of which the fill pass covers -> union outline
        q = type(p)(**_args(p))
        q.set(fc="none", ec=ec, lw=2 * lw, alpha=alpha, zorder=z, transform=tr)
        ax.add_patch(q)
    # acceptor stem: only its two strands are outlined; the top stays open, because the 5' and 3' ends are paired,
    # not joined by a loop
    for xs_ in (-0.42, 0.42):
        ax.plot([xs_, xs_], [-2.9, 0.0], color=ec, lw=2 * lw, alpha=alpha, solid_capstyle="butt", zorder=z, transform=tr)
    for p in shapes:
        q = type(p)(**_args(p))
        q.set(fc=fc, ec="none", alpha=alpha, zorder=z + 0.01, transform=tr)
        ax.add_patch(q)
    # 3' end: a short stub up and right from the acceptor stem, with the amino acid when charged
    ax.plot([x + 0.42 * s, x + 0.95 * s], [y - 2.9 * s, y - 3.45 * s], color=ec, lw=1.6 * lw, alpha=alpha, solid_capstyle="round",
            zorder=z + 0.02)
    if aa:
        ax.add_patch(Circle((x + 1.33 * s, y - 3.73 * s), 0.62 * s, fc=ball, ec=ec, lw=lw, alpha=alpha, zorder=z + 0.03))


def _args(p):
    if isinstance(p, Circle):
        return dict(xy=p.center, radius=p.radius)
    return dict(xy=p.get_xy(), width=p.get_width(), height=p.get_height())


# --------------------------------------------------------------------------------------------------------------- arrows
ARROW_LW = 1.3                                 # pt
HEAD_L, HEAD_W = 1.5, 0.85                     # arrowhead length and half width (mm)


def grad_arrow(ax, x0, x1, y, c1, c0=None, lw=ARROW_LW, dashed=False, head=True, alpha=1.0, z=2.0):
    """Horizontal connector from x0 to x1 at y, colour ramping from c0 (default: a pale tint of c1) to c1, arrowhead in c1."""
    c0 = c0 if c0 is not None else mix(c1, 0.7)
    xe = x1 - HEAD_L if head else x1
    n = max(24, int((xe - x0) / 0.2))
    xs = np.linspace(x0, xe, n + 1)
    a0, a1 = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    segs, cols = [], []
    for i in range(n):
        xm = 0.5 * (xs[i] + xs[i + 1])
        if dashed and ((xm - x0) % 2.6) > 1.6:                 # 1.6 mm dashes, 1.0 mm gaps
            continue
        f = (xm - x0) / max(xe - x0, 1e-9)
        segs.append([(xs[i], y), (min(xs[i + 1] + 0.04, xe), y)])
        cols.append(tuple((1 - f) * a0 + f * a1))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, capstyle="butt", alpha=alpha, zorder=z))
    if head:
        ax.add_patch(Polygon([(xe - 0.05, y - HEAD_W), (x1, y), (xe - 0.05, y + HEAD_W)], closed=True, fc=c1, ec="none", alpha=alpha,
                             zorder=z))


# --------------------------------------------------------------------------------------------------------------- pills
PILL_H = 3.8


def pill_w(s, fs=FS_SMALL):
    return text_mm(s, fs) + 2.0


def pill(ax, xc, yc, s, fc, ec="none", lw=0.6, dashed=False, fs=FS_SMALL, alpha=1.0, z=4.0):
    """Soft pill centred at (xc, yc): pale fill, ink text."""
    w = pill_w(s, fs)
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - PILL_H / 2), w, PILL_H, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec=ec, lw=lw,
                                ls=(0, (1.6, 1.0)) if dashed else "-", alpha=alpha, zorder=z))
    ax.text(xc, yc, s, ha="center", va="center", fontsize=fs, color=INK, alpha=alpha, zorder=z + 0.1)
    return w


# --------------------------------------------------------------------------------------------------------------- small icons
def hexagon(ax, x, y, r, fc=GLYPH_FC, ec=LINE, lw=0.5, z=4.0):
    """A flat-topped hexagon (a sugar ring) of circumradius r centred at (x, y)."""
    a = np.radians(np.arange(0, 360, 60))
    ax.add_patch(Polygon(np.c_[x + r * np.cos(a), y + r * np.sin(a)], closed=True, fc=fc, ec=ec, lw=lw, zorder=z))


def capsule(ax, x0, y0, x1, y1, fc=GLYPH_FC, ec=LINE, lw=0.7, z=1.0):
    """A rod-shaped cell: a stadium from (x0, y0) to (x1, y1) (top-left, bottom-right), fully rounded ends."""
    h = y1 - y0
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, h, boxstyle=f"round,pad=0,rounding_size={h / 2:.3f}", fc=fc, ec=ec, lw=lw, zorder=z))
