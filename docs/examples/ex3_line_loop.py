"""Example 3: mutual inductance between a straight line and a square loop.

A superconducting line 200 um long and 4 um wide carries the current. The loop
is a square of side 20 um, its near side a distance d from the axis of the line.
The loop is a layer-5 surface: a contour where the flux is computed, not metal.

M = Phi / I, the flux through the loop per ampere in the line.

Known answers:
  * infinite wire next to a rectangular loop: M = (mu0 b / 2 pi) ln((d + a) / d),
    a = side across, b = side along the wire;
  * the same for a wire of finite length (Biot-Savart), current spread over the
    width as in a thin superconducting strip, (I/pi)/sqrt((w/2)^2 - y^2);
  * mirror symmetry: a loop on the other side of the line gives -M.
"""

import os

from _common import (BLUE, INK, MU0, MUTED, ORANGE, AQUA, arrow, check,
                     current_map, filament_flux, label, np, pad, plt, rect, save,
                     strip_flux, work_dir, write_gds)
from run import run, surface_fluxes

L_LINE, W = 200.0, 4.0                  # um
A, B = 20.0, 20.0                       # loop side across and along, um
I = 1e-3                                # A
DIST = [3, 4, 5, 7, 10, 15, 20, 30, 40]  # um, axis of the line to the near side
# the current enters and leaves over 2 um pads: effective ends of the wire
X0, X1 = -L_LINE / 2 + 1, L_LINE / 2 - 1


def loop_ring(d):
    return np.array([(-B / 2, d), (B / 2, d), (B / 2, d + A), (-B / 2, d + A)])


def M_infinite(d):
    return MU0 * B / (2 * np.pi) * np.log((d + A) / d)


def main():
    folder = work_dir()
    gds = write_gds(os.path.join(folder, 'line_loop.gds'), [
        rect(-L_LINE / 2, -W / 2, L_LINE / 2, W / 2, 1),
        rect(-L_LINE / 2, -W / 2, -L_LINE / 2 + 2, W / 2, 3), label('line', -99, 0, 3),
        rect(L_LINE / 2 - 2, -W / 2, L_LINE / 2, W / 2, 4),
        rect(-B / 2, 5, B / 2, 5 + A, 5), label('loop', 0, 15, 5),
    ])
    model, sols, res = run(gds, seg_len=0.5, seg_max=2.0, fine_radius=1000.0,
                           thickness=0.1, lambda_L=0.09, current=I, plot=False,
                           out_prefix=os.path.join(folder, 'line_loop'),
                           verbose=False)
    asm, K = model['assembly'], sols[0].K

    def M_of(ring):
        flux = surface_fluxes(asm, K, [dict(exterior=ring, interiors=[])], seg=0.25)
        return flux[0] / I

    print('Example 3: line 200 um x 4 um next to a 20 um x 20 um loop')
    check('matrix of run() against the flux of the same contour, d = 5 um',
          M_of(loop_ring(5)) * 1e12, res['M'][0, 0] * 1e12, 'pH', '{:.5f}')
    M, Mi, Ms = [], [], []
    for d in DIST:
        M.append(M_of(loop_ring(d)))
        Mi.append(M_infinite(d))
        Ms.append(strip_flux(loop_ring(d), X0, X1, 0.0, W))
    M, Mi, Ms = map(np.array, (M, Mi, Ms))
    for d, m, ms, mi in zip(DIST, M, Ms, Mi):
        check(f'M at d = {d:2d} um, finite strip', ms * 1e12, m * 1e12, 'pH',
              '{:.4f}', note=f'infinite wire {mi * 1e12:.4f}, '
              f'{100 * (m / mi - 1):+.1f} %')
    check('loop mirrored to y < 0, d = 5 um: M(-) = -M(+)', -M_of(loop_ring(5)) * 1e12,
          M_of(loop_ring(5)[::-1] * [1, -1]) * 1e12, 'pH', '{:.4f}')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(11.0, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[2.2, 1],
                          hspace=0.12, wspace=0.22)
    ax = fig.add_subplot(gs[:, 0])
    pc = current_map(ax, asm, K, vmax=500)
    cb = fig.colorbar(pc, ax=ax, orientation='horizontal', pad=0.13, shrink=0.7)
    cb.set_label('|K| in the line (uA/um), I = 1 mA')
    ax.set_xlim(-32, 32)
    ax.set_ylim(-12, 52)
    for d, ls, color in [(5, '-', ORANGE), (15, '--', MUTED), (30, ':', MUTED)]:
        ring = np.vstack([loop_ring(d), loop_ring(d)[:1]])
        ax.plot(ring[:, 0], ring[:, 1], color=color, ls=ls, lw=1.6)
        ax.text(B / 2 + 1, d + A - 1, f'loop at d = {d} um', fontsize=8,
                color=INK, va='center')
    ax.annotate('', xy=(-13, 5), xytext=(-13, 0),
                arrowprops=dict(arrowstyle='<->', color=INK, lw=1))
    ax.text(-14, 2.5, 'd', ha='right', va='center')
    arrow(ax, (-30, -5.5), (-14, -5.5), text='I = 1 mA', tpos=(-30, -10))
    arrow(ax, (14, -5.5), (30, -5.5), text='to the return pad', tpos=(12, -10))
    ax.text(0, -3.8, 'superconducting line, w = 4 um', ha='center', va='center',
            fontsize=8)
    ax.text(0, 10.2, 'layer 5: flux\nsurface (no metal)\nPhi > 0 (along +z)',
            ha='center', va='center', fontsize=8.5)

    dd = np.linspace(3, 40, 80)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(dd, [M_infinite(d) * 1e12 for d in dd], color=MUTED, lw=1.4, ls='--',
            label='infinite wire formula')
    ax.plot(dd, [strip_flux(loop_ring(d), X0, X1, 0.0, W) * 1e12 for d in dd],
            color=BLUE, lw=1.6, label='wire of 198 um, strip current profile')
    ax.plot(DIST, M * 1e12, 'o', color=ORANGE, ms=6, label='SCDC')
    ax.set_ylabel('M (pH)')
    ax.set_ylim(0, None)
    ax.set_xticklabels([])
    ax.set_xlim(1.5, 42)
    ax.legend()
    ax = fig.add_subplot(gs[1, 1])
    ax.axhline(0, color='#bbbbbb', lw=0.8)
    ax.set_xlim(1.5, 42)
    ax.plot(DIST, 100 * (M / Mi - 1), 's-', color=MUTED, lw=1.4, ms=4,
            label='SCDC - infinite wire')
    ax.plot(DIST, 100 * (M / Ms - 1), 'o-', color=ORANGE, lw=1.4, ms=4,
            label='SCDC - finite strip')
    ax.set_xlabel('distance d from the axis of the line to the near side (um)')
    ax.set_ylabel('difference (%)')
    ax.legend(loc='lower left', fontsize=8)
    fig.suptitle(f'M = {M[2] * 1e12:.2f} pH at d = 5 um: within 0.6 % of a finite '
                 'strip from there on; the infinite wire is 11 % high at 40 um',
                 fontsize=10.5, y=0.97)
    save(fig, 'ex3_line_loop.png')


if __name__ == '__main__':
    main()
