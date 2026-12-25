"""Example 1: where does the current flow in a straight superconducting strip?

A strip 100 um long and W = 10 um wide carries 1 mA. Three films, from a
normal thick film (Lambda << W) to a very thin disordered one (Lambda = W).

Known answers:
  * the same London equation solved independently for an infinite strip (1D);
  * Lambda -> 0: K(y) = (I/pi) / sqrt((W/2)^2 - y^2);
  * Lambda >> W: uniform, K = I/W;
  * current conservation across a cut.
"""

import os

from _common import (BLUE, INK, MU0, MUTED, ORANGE, AQUA, arrow, check, current_map,
                     label, np, pad, plt, rect, save, work_dir, write_gds)
from run import run

W, LENGTH, I = 10.0, 100.0, 1e-3          # um, um, A
CASES = [(0.1, BLUE, 'o'), (1.0, ORANGE, 's'), (10.0, AQUA, '^')]   # Lambda (um)


def strip_1d(Lam, n=600):
    """Infinite strip: mu0 Lambda K(y) - (mu0/2pi) int K(y') ln|y-y'| dy' = const,
    int K dy = I. K is constant on n segments, finer near the edges."""
    y = -0.5 * W * np.cos(np.linspace(0, np.pi, n + 1))
    mid, h = 0.5 * (y[1:] + y[:-1]), np.diff(y)

    def F(u):                               # primitive of ln|u|
        return u * np.log(np.abs(u)) - u

    G = F(mid[:, None] - y[:-1][None, :]) - F(mid[:, None] - y[1:][None, :])
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = np.diag(np.full(n, Lam)) - G / (2 * np.pi)
    A[:n, n] = -1.0
    A[n, :n] = h
    b = np.zeros(n + 1)
    b[n] = I
    return y, np.linalg.solve(A, b)[:n]


def bin_average(edges, y, K):
    """Average of the piecewise constant K (segments y) over the bins `edges`."""
    Q = np.concatenate([[0], np.cumsum(K * np.diff(y))])
    return np.diff(np.interp(edges, y, Q)) / np.diff(edges)


def solve(Lam, folder):
    gds = write_gds(os.path.join(folder, 'strip.gds'), [
        rect(0, -W / 2, LENGTH, W / 2, 1),                       # film
        rect(0, -W / 2, 2, W / 2, 3), label('IN', 1, 0, 3),      # injection
        rect(LENGTH - 2, -W / 2, LENGTH, W / 2, 4),              # return
    ])
    model, sols, res = run(gds, seg_len=0.25, seg_max=0.8, L_square=MU0 * Lam,
                           current=I, out_prefix=os.path.join(folder, 'strip'),
                           plot=False, verbose=False)
    return model['assembly'], sols[0].K


def main():
    folder = work_dir()
    fig = plt.figure(figsize=(9.0, 6.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 2.2], hspace=0.38)
    ax_map, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    edges = np.linspace(-W / 2, W / 2, 41)            # 40 bins of 0.25 um
    mid = 0.5 * (edges[1:] + edges[:-1])
    print('Example 1: current profile of a strip, W = 10 um, I = 1 mA')
    for Lam, color, marker in CASES:
        asm, K = solve(Lam, folder)
        # profile in the middle of the strip, 30 um < x < 70 um
        sel = np.abs(asm.centroid[:, 0] - LENGTH / 2) < 20
        w = asm.area[sel]
        num, _ = np.histogram(asm.centroid[sel, 1], edges, weights=w * K[sel, 0])
        den, _ = np.histogram(asm.centroid[sel, 1], edges, weights=w)
        prof = num / den
        yref, kref = strip_1d(Lam)
        ref = bin_average(edges, yref, kref)

        print(f' Lambda = {Lam} um (L_sq = {MU0 * Lam * 1e12:.3g} pH/sq)')
        check('current through the middle cross-section', 1.0,
              np.sum(prof * np.diff(edges)) / I, 'mA', '{:.5f}')
        centre = np.abs(mid) < 0.5
        check('K at the centre, K W / I (1D solution)', ref[centre].mean() * W / I,
              prof[centre].mean() * W / I)
        check('K in the last 0.25 um bin, K W / I (1D solution)', ref[-1] * W / I,
              0.5 * (prof[0] + prof[-1]) * W / I)
        inner = np.abs(mid) < 0.45 * W
        check('rms deviation from the 1D profile, |y| < 0.45 W', 0.0,
              100 * np.sqrt(np.mean((prof[inner] - ref[inner]) ** 2))
              / ref[inner].mean(), '%', '{:.2f}')
        if Lam == 0.1:
            asm0, K0 = asm, K
        if Lam == 10.0:
            check('Lambda >> W: K(0) W / I = 1', 1.0, prof[centre].mean() * W / I,
                  note='limit, Lambda/W = 1 is not yet "much larger"')

        ax.plot(0.5 * (yref[1:] + yref[:-1]), kref * W / I, color=color, lw=1.6)
        ax.plot(mid, prof * W / I, marker, ms=4.5, color=color, ls='none',
                label=f'Lambda / W = {Lam / W:g}')

    # the limit Lambda -> 0 itself, for the reference and for the package
    Lam = 1e-3
    asm, K = solve(Lam, folder)
    sel = (np.abs(asm.centroid[:, 0] - LENGTH / 2) < 20) & (
        np.abs(asm.centroid[:, 1]) < 0.5)
    print(f' Lambda = {Lam} um (limit Lambda -> 0)')
    centre_formula = (2 / np.pi) * np.arcsin(2 * 0.5 / W) / (2 * 0.5 / W)
    yref, kref = strip_1d(1e-5)
    check('1D reference, |y| < 0.5 um, against the formula', centre_formula,
          bin_average(np.array([-0.5, 0.5]), yref, kref)[0] * W / I)
    check('SCDC, |y| < 0.5 um, against the formula', centre_formula,
          np.sum(asm.area[sel] * K[sel, 0]) / asm.area[sel].sum() * W / I)

    y = np.linspace(-0.499, 0.499, 400) * W
    ax.plot(y, W / np.pi / np.sqrt((W / 2) ** 2 - y ** 2), color=INK, lw=1.0,
            ls=(0, (4, 3)), label='formula for Lambda -> 0')
    ax.axhline(1.0, color=MUTED, lw=1.0, ls=':', label='uniform, I/W')
    ax.set_xlim(-W / 2, W / 2)
    ax.set_ylim(0, 3.0)
    ax.set_xlabel('position across the strip, y (um)')
    ax.set_ylabel('sheet current K / (I/W)')
    ax.legend(loc='upper center', ncol=2,
              title='markers: SCDC     full lines: independent 1D solution')

    pc = current_map(ax_map, asm0, K0, vmax=250)
    ax_map.set_aspect('auto')          # y stretched, to show the edges
    cb = fig.colorbar(pc, ax=ax_map, pad=0.01, aspect=8)
    cb.set_label('|K| (uA/um)')
    pad(ax_map, 0, -W / 2, 2, W / 2)
    pad(ax_map, LENGTH - 2, -W / 2, LENGTH, W / 2)
    ax_map.set_xlim(-16, LENGTH + 15)
    ax_map.set_ylim(-W / 2 - 4.5, W / 2 + 4.5)
    arrow(ax_map, (-13, 0), (0.5, 0), text='I = 1 mA', tpos=(-14, 2), fontsize=8.5)
    arrow(ax_map, (LENGTH - 0.5, 0), (LENGTH + 13, 0), text='return',
          tpos=(LENGTH + 2, 2), fontsize=8.5)
    ax_map.text(1, -W / 2 - 3.5, 'layer 3 (injection)', fontsize=8, ha='left')
    ax_map.text(LENGTH - 1, -W / 2 - 3.5, 'layer 4 (return)', fontsize=8, ha='right')
    ax_map.text(LENGTH / 2, 0, 'layer 1: superconducting strip, Lambda = 0.1 um',
                ha='center', va='center', fontsize=8.5)
    ax_map.text(LENGTH / 2, W / 2 + 1.0, 'dark edges: the current crowds there (y axis stretched)',
                ha='center', fontsize=8, color=INK)
    fig.suptitle('A thin strip carries its current on the edges when Lambda << W, '
                 'uniformly when Lambda is of order W', fontsize=10.5, y=0.94)
    save(fig, 'ex1_strip.png')


if __name__ == '__main__':
    main()
