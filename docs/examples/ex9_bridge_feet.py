"""Example 9: a line through an airbridge with large feet: is M right?

A line 1 um wide runs along x from 0 to 200 um. It is cut between x = 112 and
128 um, and a bridge 2 um wide, 3 um above the film, joins the two parts. A
rectangle 40 x 30 um lies 10 um from the line. The overlap of the bridge with
the line is changed by drawing a shorter or a longer bridge: the line and the
inner edges of the feet (x = 112 and 128) do not move.

Known answer (Biot-Savart, the current continuous along the path): the line in
the plane z = 0 and the strap at z = 3 um. Three paths are compared:
  * "drawing": the current is in the bridge over its whole drawn length;
  * "device":  a real foot rests on the film, so the current stays at z = 0
               over the foot and climbs at its inner edge;
  * "removed": no current at all over the two feet.
By default the film carries the current under a foot (bridge_contact='edge'), so
the package is expected to follow "device". With bridge_contact='foot', the only
model until version 1.0.0, a foot is one node: it is expected to follow
"removed". The script also repeats example 6 with short feet.
"""

import os

from shapely.geometry import Polygon, box

import ex6_airbridge as ex6
from _common import (BLUE, INK, METAL, MU0, MUTED, ORANGE, VIOLET, arrow, check,
                     info, label, np, plt, rect, save, work_dir, write_gds)
from run import run

I = 1e-3
CUT = (112.0, 128.0)                        # the line is absent between these x
ENDS = (1.0, 199.0)                         # centres of the two pads
H = 3.0                                     # height of the bridge, um
RING = [(80, 10), (120, 10), (120, 40), (80, 40)]
FEET = [22.0, 10.0, 5.0, 2.0, 1.0]          # overlap of each foot, um


# ------------------------------------------------------------ Biot-Savart
def segment_flux(x0, x1, z, n=400):
    """Flux per ampere (H) through RING of a straight filament along x, from x0
    to x1, at y = 0 and height z."""
    total = 0.0
    ring = np.asarray(RING, float)
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        t = (np.arange(n) + 0.5) / n
        p = a + t[:, None] * (b - a)
        rho = np.sqrt(p[:, 1] ** 2 + z ** 2)
        Ax = MU0 / (4 * np.pi) * (np.arcsinh((x1 - p[:, 0]) / rho)
                                  - np.arcsinh((x0 - p[:, 0]) / rho))
        total += np.sum(Ax) * (b[0] - a[0]) / n
    return total


def exact(foot, path):
    """M in pH of the path 'drawing', 'device' or 'removed' (see the top)."""
    a, b = CUT
    left, right = (a, b) if path == 'device' else (a - foot, b + foot)
    strap = (left, right) if path == 'drawing' else (a, b)
    return 1e12 * (segment_flux(ENDS[0], left, 0.0) + segment_flux(*strap, H)
                   + segment_flux(right, ENDS[1], 0.0))


# ------------------------------------------------------------------ SCDC
def geometry(foot):
    import gdstk
    line = gdstk.boolean(rect(0, -0.5, 200, 0.5, 1),
                         rect(CUT[0], -1, CUT[1], 1, 1), 'not', layer=1)
    return list(line) + [
        rect(CUT[0] - foot, -1, CUT[1] + foot, 1, 2),           # bridge
        rect(0, -0.5, 2, 0.5, 3), label('IN', 1, 0, 3),
        rect(198, -0.5, 200, 0.5, 4),
        rect(RING[0][0], RING[0][1], RING[2][0], RING[2][1], 5)]


def solve(folder, foot, contact):
    gds = write_gds(os.path.join(folder, f'feet_{foot:g}.gds'), geometry(foot))
    model, sols, res = run(gds, seg_len=0.25, seg_max=0.75, fine_radius=1000.0,
                           thickness=0.1, lambda_L=0.09, current=I, bridge_height=H,
                           pillars=False, bridge_contact=contact, plot=False,
                           verbose=False,
                           out_prefix=os.path.join(folder, f'feet_{foot:g}_{contact}'))
    return model['assembly'], sols[0].K, res['M'][0, 0] * 1e12


def section_current(asm, K, x, half=0.5):
    """Current along +x through the section at x, film plus bridge, in A."""
    total = 0.0
    band = box(x - half, -5, x + half, 5)
    tri = asm.points[asm.triangles]
    near = (tri[:, :, 0].max(axis=1) > x - half) & (tri[:, :, 0].min(axis=1) < x + half)
    for t in np.nonzero(near)[0]:
        total += Polygon(tri[t, :, :2]).intersection(band).area * K[t, 0]
    return total / (2 * half)


def share_of_example_6(folder, foot, contact):
    """Bridge share of example 6 (slot s = 12 um) with another overlap per foot."""
    items = [p for p in ex6.geometry(12.0) if p.layer != 2]
    items.append(rect(-3 - foot, -2, 3 + foot, 2, 2))
    gds = write_gds(os.path.join(folder, f'ex6_feet_{foot:g}.gds'), items)
    _, sols, _ = run(gds, seg_len=0.5, seg_max=1.5, thickness=0.1, lambda_L=0.09,
                     current=I, bridge_height=H, pillars=False,
                     bridge_contact=contact, plot=False, verbose=False,
                     out_prefix=os.path.join(folder, 'ex6_feet'))
    return 100 * np.abs(sols[0].info['contact_currents']).max() / I


def main():
    folder = work_dir()
    print('Example 9: line through an airbridge, M to a 40 x 30 um rectangle')
    device = exact(0.0, 'device')
    res = {}
    for foot in FEET:
        print(f' overlap of each foot {foot:g} um')
        for contact in ('edge', 'foot'):
            asm, K, M = solve(folder, foot, contact)
            res[foot, contact] = dict(asm=asm, K=K, M=M)
            check(f'M, contact "{contact}", against the exact flux of the device',
                  device, M, 'pH', '{:.3f}')
        check('M, contact "foot", against "no current over the feet"',
              exact(foot, 'removed'), M, 'pH', '{:.3f}')

    for contact in ('edge', 'foot'):
        print(f' current through a section, 22 um feet, contact "{contact}"')
        r = res[22.0, contact]
        for x, where in ((60, 'film'), (100, 'left foot'), (120, 'bridge'),
                         (139, 'right foot'), (170, 'film')):
            i = 1e3 * section_current(r['asm'], r['K'], x)
            if contact == 'foot' and where.endswith('foot'):
                info(f'x = {x} um ({where}), in mA', i, 'mA', '{:.4f}',
                     note='this model has no current here')
            else:
                check(f'x = {x} um ({where})', 1.0, i, 'mA', '{:.4f}')

    print(' example 6 (slot s = 12 um), share of the current in the bridge')
    for contact in ('edge', 'foot'):
        for foot in (6.0, 1.0, 0.5):
            info(f'contact "{contact}", overlap of each foot {foot:g} um',
                 share_of_example_6(folder, foot, contact), '%', '{:.2f}',
                 note='no closed formula')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(12.0, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1], height_ratios=[1.1, 1],
                          hspace=0.45, wspace=0.22)
    xlim = (66, 172)

    ax = fig.add_subplot(gs[0, 0])
    for x0, x1 in ((0, CUT[0]), (CUT[1], 200)):
        ax.add_patch(plt.Rectangle((x0, -0.7), x1 - x0, 1.4, fc=METAL, ec='none'))
    ax.add_patch(plt.Rectangle((CUT[0] - 22, -2), CUT[1] - CUT[0] + 44, 4,
                               fill=False, ec=ORANGE, lw=1.5))
    ax.add_patch(plt.Rectangle((80, 10), 40, 30, fill=False, ec=VIOLET, lw=1.5))
    ax.text(100, 25, 'rectangle 40 x 30 um\n(layer 5, flux up)', ha='center', va='center')
    for x0, x1 in ((CUT[0] - 22, CUT[0]), (CUT[1], CUT[1] + 22)):
        ax.annotate('', xy=(x1, -5.5), xytext=(x0, -5.5),
                    arrowprops=dict(arrowstyle='<->', color=INK, lw=0.9))
        ax.text((x0 + x1) / 2, -10, 'foot 22 um', ha='center', fontsize=8)
    ax.text(120, -10, 'cut 16 um', ha='center', fontsize=8)
    ax.text(120, 4, 'bridge, 3 um above', color=INK, fontsize=8, ha='center')
    arrow(ax, (68, 3.5), (78, 3.5))
    ax.text(68, 5.5, '1 mA in', fontsize=8)
    arrow(ax, (160, 3.5), (170, 3.5))
    ax.text(158, 5.5, 'return', fontsize=8)
    ax.text(68, -5.5, 'line, 1 um wide', fontsize=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(-12, 43)
    ax.set_ylabel('y (um)')
    ax.set_title('the drawing with 22 um feet (top view)')

    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(xlim[0] + 1, xlim[1], 1.0)
    for contact, color, ls, text in (('edge', BLUE, '-', "'edge' (default)"),
                                     ('foot', ORANGE, '--', "'foot'")):
        r = res[22.0, contact]
        cur = [1e3 * section_current(r['asm'], r['K'], x) for x in xs]
        ax.plot(xs, cur, ls, color=color, lw=1.8, label=text)
    for x0, x1 in ((CUT[0] - 22, CUT[0]), (CUT[1], CUT[1] + 22)):
        ax.axvspan(x0, x1, color='#000000', alpha=0.06, lw=0)
    ax.text(101, 0.45, "under the foot:\nno current\nwith 'foot'", ha='center',
            fontsize=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.08, 1.45)
    ax.set_xlabel('x (um)')
    ax.set_ylabel('current, film + bridge (mA)')
    ax.set_title('computed current through a section of the line, 22 um feet')
    ax.legend(loc='upper right', ncol=2)

    ax = fig.add_subplot(gs[:, 1])
    feet = np.linspace(0.0, 23.0, 100)
    ax.axhline(device, color=MUTED, lw=1.2, ls='--',
               label=f'exact, real device: {device:.2f} pH')
    ax.plot(feet, [exact(f, 'removed') for f in feet], color=INK, lw=1.2,
            label='exact, no current over the feet')
    for contact, color, mark, text in (
            ('edge', BLUE, 'o', "SCDC, bridge_contact='edge' (default)"),
            ('foot', ORANGE, 's', "SCDC, bridge_contact='foot'")):
        ax.plot(FEET, [res[f, contact]['M'] for f in FEET], mark, color=color, ms=7,
                label=text)
        for f in FEET:
            if f == 1.0 or (contact == 'edge' and f == 2.0):    # no room
                continue
            M = res[f, contact]['M']
            up = contact == 'edge'
            ax.text(f if up else f - 0.5 if f == 22.0 else f + 0.5,
                    M + (0.18 if up else -0.05), f'{100 * (M / device - 1):+.1f} %',
                    fontsize=8, ha='center' if up else 'right' if f == 22.0 else 'left')
    ax.set_xlim(0, 23.8)
    ax.set_ylim(5.0, 12.0)
    ax.set_xlabel('overlap of each foot, as drawn (um)')
    ax.set_ylabel('M from the line to the rectangle (pH)')
    ax.set_title('mutual inductance against the drawn overlap')
    ax.legend(loc='lower left')

    new = 100 * (res[22.0, 'edge']['M'] / device - 1)
    old = 100 * (res[22.0, 'foot']['M'] / device - 1)
    fig.suptitle(f'The film carries the current under a foot: with 22 um feet M is '
                 f'{new:+.1f} % from the exact value, {old:+.0f} % when a foot is one node',
                 fontsize=10.5, y=0.985)
    save(fig, 'ex9_bridge_feet.png')


if __name__ == '__main__':
    main()
