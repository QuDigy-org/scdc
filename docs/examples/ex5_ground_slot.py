"""Example 5: return of a current through a ground plane with a slot.

A plane 100 um x 60 um has a horizontal slot 50 um x 6 um. The current enters
above the slot and leaves through two ground pads below it (layer 4), each tied
to ground through a resistance (`--ground-resistances`, ordered by the x of the
pads).

Known answers:
  * the pads share the current as their conductances: I_k = I (1/R_k) / sum(1/R),
    whatever the inductances of the paths (the film is equipotential in DC);
  * conservation: the currents passing left and right of the slot add up to I;
  * symmetry: with equal resistances, I/2 on each side of the slot;
  * superposition: K(shares 3/4, 1/4) = 3/4 K(left pad only) + 1/4 K(right only).
"""

import os

from _common import (BLUE, INK, MUTED, ORANGE, arrow, check, current_map, disk, info,
                     label, np, pad_disk, plt, rect, save, streamlines, work_dir,
                     write_gds)
from shapely.geometry import Polygon, box

from fast import FastKernel, solve_currents_fast
from run import run
from solver import Contact, Terminal, contact_current_operator

I = 1e-3
SX, SY = 25.0, 3.0                                  # half sides of the slot
SOURCE, PADS, R = (0.0, 20.0), [(-32.0, -20.0), (32.0, -20.0)], 4.0


def geometry():
    plane = rect(-50, -30, 50, 30, 1)
    slot = rect(-SX, -SY, SX, SY, 1)
    import gdstk
    metal = gdstk.boolean(plane, slot, 'not', layer=1)
    return list(metal) + [
        disk(*SOURCE, R, 3), label('IN', *SOURCE, 3),
        disk(*PADS[0], R, 4), disk(*PADS[1], R, 4)]


def pad_currents(asm, K, nodes):
    """Net current leaving the film at each pad, from the weak divergence of K."""
    Dx, Dy = contact_current_operator(asm, [Contact(n, []) for n in nodes])
    return Dx @ K[:, 0] + Dy @ K[:, 1]


def passages(asm, K, half=2.0):
    """Current crossing the line of the slot towards -y, left and right of it:
    mean of the line integral of K_y over the band |y| < half, each triangle
    being clipped to the band."""
    tri = asm.points[asm.triangles]
    near = (tri[:, :, 1].max(axis=1) > -half) & (tri[:, :, 1].min(axis=1) < half)
    out = np.zeros(2)
    for side, (x0, x1) in enumerate([(-51.0, -SX), (SX, 51.0)]):
        band = box(x0, -half, x1, half)
        for t in np.nonzero(near)[0]:
            area = Polygon(tri[t]).intersection(band).area
            out[side] -= area * K[t, 1]
    return out / (2 * half)


def main():
    folder = work_dir()
    gds = write_gds(os.path.join(folder, 'slot.gds'), geometry())
    kw = dict(seg_len=1.0, seg_max=2.5, thickness=0.1, lambda_L=0.09, current=I,
              plot=False, verbose=False)
    model, sols_eq, _ = run(gds, out_prefix=os.path.join(folder, 'equal'), **kw)
    model31, sols_31, _ = run(gds, out_prefix=os.path.join(folder, 'r13'),
                              ground_resistances=[0.01, 0.03], **kw)
    asm = model['assembly']
    source, left, right = [t.nodes for t in model['terminal_sets'][0]]
    kernel = FastKernel(asm, near_cells=4, verbose=False)
    single = [solve_currents_fast(asm, [Terminal(source, I), Terminal(n, -I)],
                                  kernel=kernel, verbose=False).K
              for n in (left, right)]

    cases = [('R left = R right', asm, sols_eq[0].K, [0.5, 0.5]),
             ('R right = 3 R left', model31['assembly'], sols_31[0].K, [0.75, 0.25]),
             ('left pad only', asm, single[0], [1.0, 0.0])]
    print('Example 5: return through a plane with a slot, I = 1 mA')
    values = []
    for name, a, K, share in cases:
        nodes = [t.nodes for t in model['terminal_sets'][0]][1:]
        got = pad_currents(a, K, nodes) / I
        side = passages(a, K) / I
        values.append((got, side))
        print(f' {name}')
        check('current in the left pad', share[0], got[0], 'mA', '{:.5f}')
        check('current in the right pad', share[1], got[1], 'mA', '{:.5f}')
        check('left of the slot + right of the slot', 1.0, side.sum(), 'mA',
              '{:.4f}')
        info('current passing left of the slot', side[0], 'mA', '{:.4f}', note='result')
        info('current passing right of the slot', side[1], 'mA', '{:.4f}', note='result')
    check('equal R, symmetry: left of the slot', 0.5, values[0][1][0], 'mA', '{:.4f}')
    combo = 0.75 * single[0] + 0.25 * single[1]
    check('superposition, max |K(3:1) - 3/4 K_l - 1/4 K_r| / max |K|', 0.0,
          np.abs(sols_31[0].K - combo).max() / np.abs(combo).max(), '', '{:.1e}')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(12.0, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.9, 1.0], hspace=0.25, wspace=0.18)
    titles = ['equal resistances', 'R right = 3 R left', 'left pad only']
    for k, ((name, a, K, share), title) in enumerate(zip(cases, titles)):
        ax = fig.add_subplot(gs[0, k])
        pc = current_map(ax, a, K, vmax=60, gamma=0.6)
        streamlines(ax, a, K, (-49.5, 49.5), (-29.5, 29.5), density=0.8)
        pad_disk(ax, *SOURCE, R)
        for j, p in enumerate(PADS):
            if share[j] > 0:
                pad_disk(ax, *p, R)
            ax.text(p[0], p[1] + 6.5,
                    f'pad {"left" if j == 0 else "right"}: '
                    f'{values[k][0][j]:.2f} mA' if share[j] > 0 else 'not connected',
                    ha='center', fontsize=8,
                    bbox=dict(fc='white', ec='none', pad=1))
        arrow(ax, (0, 39), (0, 24.5), text='I = 1 mA', tpos=(2.5, 33))
        for j, p in enumerate(PADS):
            if share[j] > 0:
                arrow(ax, (p[0] * 1.15, -23), (p[0] * 1.45, -36))
        for j, x in enumerate((-37.5, 37.5)):
            ax.text(x, 0, f'{values[k][1][j]:.2f} mA', ha='center', va='center',
                    fontsize=10, bbox=dict(fc='white', ec=INK, lw=0.6, pad=2))
        ax.text(0, 0, 'slot', ha='center', va='center', color=MUTED)
        ax.set_xlim(-52, 52)
        ax.set_ylim(-38, 40)
        ax.set_title(title)
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)' if k == 0 else '')
        if k:
            ax.set_yticklabels([])
    cax = fig.add_axes([0.915, 0.47, 0.01, 0.38])
    fig.colorbar(pc, cax=cax, label='|K| (uA/um)')

    ax = fig.add_subplot(gs[1, :])
    x = np.arange(3)
    for off, color, lab, vals in [
            (-0.3, ORANGE, 'left pad', [v[0][0] for v in values]),
            (-0.1, '#f9b595', 'right pad', [v[0][1] for v in values]),
            (0.1, BLUE, 'left of the slot', [v[1][0] for v in values]),
            (0.3, '#a9ccf4', 'right of the slot', [v[1][1] for v in values])]:
        ax.bar(x + off, vals, 0.18, color=color, label=lab)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.03, f'{abs(v):.2f}', ha='center', fontsize=8)
    ax.set_xticks(x, titles)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel('current (mA)')
    ax.legend(ncol=4, loc='upper left', fontsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.suptitle('The resistances set the current in each ground pad; the geometry '
                 'sets the path around the slot', fontsize=10.5, y=0.925)
    save(fig, 'ex5_ground_slot.png')


if __name__ == '__main__':
    main()
