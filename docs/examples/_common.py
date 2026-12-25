"""Shared helpers of the SCDC examples: paths, GDS drawing, sampling and plots.

Every example does the same four steps:
    1. draw a small GDS with gdstk (layers of the README, section 1);
    2. solve it with the package (`run.run`, or the library functions);
    3. compare a number with a known answer;
    4. save one figure in docs/images/.

Run an example from any folder:  python docs/examples/<name>.py [work_dir]
With `work_dir`, the GDS and the report of the package are kept there; without
it they go to a temporary folder.

Units: lengths in um, currents in A (printed in mA or uA), inductances in pH.
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
IMAGES = os.path.join(ROOT, 'docs', 'images')
# append, not insert: a PYTHONPATH set by the user takes priority
sys.path.append(ROOT)

import gdstk  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from core import MU0, PHI0  # noqa: E402,F401  (H/um and Wb)

# categorical colours, fixed order
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'
INK, MUTED, METAL = '#191919', '#666666', '#8c8c8c'
# one hue, light to dark, for the magnitude of the current
CMAP = LinearSegmentedColormap.from_list(
    'current', ['#eef2f7', '#b7d3f6', '#6da7ec', '#2a78d6', '#1c4f94', '#0d2a52'])

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
    'axes.edgecolor': '#bbbbbb', 'axes.linewidth': 0.8, 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'legend.frameon': False, 'legend.fontsize': 8.5, 'savefig.dpi': 150,
})


# ---------------------------------------------------------------- GDS
def rect(x0, y0, x1, y1, layer):
    return gdstk.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)


def disk(cx, cy, r, layer, n=96):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return gdstk.Polygon(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]),
                         layer=layer)


def label(text, x, y, layer):
    return gdstk.Label(text, (x, y), layer=layer)


def work_dir():
    """Folder of the GDS and of the package outputs (argument 1, else temporary)."""
    if len(sys.argv) > 1:
        os.makedirs(sys.argv[1], exist_ok=True)
        return sys.argv[1]
    return tempfile.mkdtemp(prefix='scdc_example_')


def write_gds(path, items):
    """Writes the polygons and labels `items` in the cell TOP, unit um."""
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell('TOP')
    cell.add(*items)
    lib.write_gds(path)
    return path


# ---------------------------------------------------------- sampling
def sheet_mesh(asm, sheet=0):
    """(Triangulation, slice of the triangles) of one sheet (0 = layer 1)."""
    s = asm.sheets[sheet]
    t0 = asm.tri_offset[sheet]
    sl = slice(t0, t0 + len(s.triangles))
    tri = asm.triangles[sl] - asm.node_offset[sheet]
    return mtri.Triangulation(s.points[:, 0], s.points[:, 1], tri), sl


def sample(asm, K, pts, sheet=0):
    """K at the points `pts` (N, 2); NaN outside the metal of the sheet."""
    T, sl = sheet_mesh(asm, sheet)
    pts = np.atleast_2d(pts)
    idx = T.get_trifinder()(pts[:, 0], pts[:, 1])
    out = np.full((len(pts), 2), np.nan)
    out[idx >= 0] = K[sl][idx[idx >= 0]]
    return out


def nodal(asm, K, sheet=0):
    """Area-weighted average of the triangle currents at the nodes."""
    T, sl = sheet_mesh(asm, sheet)
    acc = np.zeros((len(T.x), 2))
    w = np.zeros(len(T.x))
    for c in range(3):
        np.add.at(acc, T.triangles[:, c], K[sl] * asm.area[sl][:, None])
        np.add.at(w, T.triangles[:, c], asm.area[sl])
    return T, acc / np.maximum(w, 1e-30)[:, None]


# ------------------------------------------------------------- plots
def current_map(ax, asm, K, sheet=0, vmax=None, gamma=1.0, outline=True):
    """Colour map of |K| in uA/um on one sheet. Returns the artist."""
    from matplotlib.colors import PowerNorm
    T, sl = sheet_mesh(asm, sheet)
    mag = np.linalg.norm(K[sl], axis=1) * 1e6
    vmax = np.percentile(mag, 99.0) if vmax is None else vmax
    pc = ax.tripcolor(T, facecolors=mag, cmap=CMAP, shading='flat',
                      norm=PowerNorm(gamma, vmin=0, vmax=vmax), rasterized=True)
    if outline:
        outline_mesh(ax, T)
    ax.set_aspect('equal')
    ax.set_xlabel('x (um)')
    ax.set_ylabel('y (um)')
    return pc


def outline_mesh(ax, T, color=METAL, lw=0.7):
    """Draws the edges of the metal (triangle edges that belong to one triangle)."""
    e = np.sort(np.vstack([T.triangles[:, [0, 1]], T.triangles[:, [1, 2]],
                           T.triangles[:, [2, 0]]]), axis=1)
    u, n = np.unique(e, axis=0, return_counts=True)
    for a, b in u[n == 1]:
        ax.plot([T.x[a], T.x[b]], [T.y[a], T.y[b]], color=color, lw=lw)


def streamlines(ax, asm, K, xlim, ylim, sheet=0, density=1.0, color=INK, n=220):
    """Streamlines of K on the metal, on a regular grid."""
    T, Kn = nodal(asm, K, sheet)
    x = np.linspace(*xlim, n)
    y = np.linspace(*ylim, max(int(n * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])), 40))
    X, Y = np.meshgrid(x, y)
    U = mtri.LinearTriInterpolator(T, Kn[:, 0])(X, Y)
    V = mtri.LinearTriInterpolator(T, Kn[:, 1])(X, Y)
    ax.streamplot(x, y, U, V, color=color, density=density, linewidth=0.6,
                  arrowsize=0.8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def arrow(ax, p0, p1, color=ORANGE, lw=2.0, text=None, tpos=None, **kw):
    """Arrow from p0 to p1 in data coordinates, with an optional text."""
    ax.annotate('', xy=p1, xytext=p0, annotation_clip=False,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                                mutation_scale=13))
    if text:
        tx, ty = tpos if tpos else p0
        ax.text(tx, ty, text, color=INK, clip_on=False, **kw)


def pad(ax, x0, y0, x1, y1, color=ORANGE, **kw):
    """Outline of an injection or return pad."""
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               ec=color, lw=1.5, **kw))


def pad_disk(ax, cx, cy, r, color=ORANGE):
    ax.add_patch(plt.Circle((cx, cy), r, fill=False, ec=color, lw=1.5))


def save(fig, name):
    os.makedirs(IMAGES, exist_ok=True)
    path = os.path.join(IMAGES, name)
    fig.savefig(path, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('figure:', os.path.relpath(path, ROOT))


# ------------------------------------------------------------ checks
def check(name, expected, obtained, unit='', fmt='{:.4g}', note=''):
    """Prints one line "expected / obtained / difference"."""
    if expected == 0:
        diff = 'abs. {:.2g}'.format(obtained - expected)
    else:
        diff = '{:+.2f} %'.format(100 * (obtained - expected) / abs(expected))
    e, o = fmt.format(expected), fmt.format(obtained)
    print(f'  {name:52s} expected {e:>10s}  obtained {o:>10s} {unit:6s} '
          f'difference {diff}' + (f'   [{note}]' if note else ''))


def info(name, value, unit='', fmt='{:.4g}', note='no known answer'):
    print(f'  {name:52s} obtained {fmt.format(value):>10s} {unit:6s} [{note}]')


# ------------------------------------------- analytic reference fields
def filament_flux(ring, x0, x1, y0=0.0, n=400):
    """Flux per ampere (H) through the polygon `ring` (in the plane z = 0) of a
    straight filament along x from x0 to x1 at height y = y0 (Biot-Savart).

    A_x = (mu0/4pi) ln[(x1-x+r1)/(x0-x+r0)], and Phi = contour integral of A.dl.
    """
    ring = np.asarray(ring, float)
    total = 0.0
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        t = (np.arange(n) + 0.5) / n
        p = a + t[:, None] * (b - a)
        rho2 = (p[:, 1] - y0) ** 2
        u0, u1 = x0 - p[:, 0], x1 - p[:, 0]
        # ln(u + sqrt(u^2 + rho^2)) = asinh(u/rho) + ln(rho)
        rho = np.sqrt(np.maximum(rho2, 1e-18))
        Ax = MU0 / (4 * np.pi) * (np.arcsinh(u1 / rho) - np.arcsinh(u0 / rho))
        total += np.sum(Ax) * (b[0] - a[0]) / n
    return total


def strip_flux(ring, x0, x1, yc, width, m=48):
    """Same for a thin superconducting strip (Lambda << width) centred on y = yc:
    the current density is (I/pi)/sqrt((w/2)^2 - (y-yc)^2). Gauss-Chebyshev
    quadrature: m filaments of equal weight."""
    nodes = yc + 0.5 * width * np.cos((2 * np.arange(m) + 1) * np.pi / (2 * m))
    return np.mean([filament_flux(ring, x0, x1, y0) for y0 in nodes])
