"""Example 4: two current lines, two loops, the 2 x 2 matrix M and crosstalk.

Two superconducting lines 150 um long, 4 um wide, axes at y = -8 and +8 um.
Loop 1 (16 um x 16 um) sits outside line 1, loop 2 outside line 2. Line 1 is fed
from the right, line 2 from the left, so that each line gives a positive flux in
its own loop. The geometry is unchanged by a rotation of 180 degrees.

M[i, j] = Phi_i / I_j.  Crosstalk = |M[1, 2] / M[1, 1]|.
Currents that give the fluxes Phi:  I = M^-1 Phi.

Known answers:
  * symmetry: M11 = M22 and M12 = M21;
  * each element against a finite thin strip next to a rectangle (Biot-Savart),
    exact when the other line is removed;
  * superposition: a single computation with both currents I = M^-1 (Phi0, 0)
    gives Phi0 in loop 1 and nothing in loop 2.
"""

import os

from _common import (BLUE, INK, MUTED, ORANGE, AQUA, PHI0, arrow, check, current_map,
                     info, label, np, plt, rect, save, strip_flux, work_dir,
                     write_gds)
from fast import solve_currents_fast
from run import run, surface_fluxes
from solver import Terminal

LEN, W, Y, I = 150.0, 4.0, 8.0, 1e-3
A, B, GAP = 16.0, 16.0, 4.0             # loop sides, axis of the line to the loop
END = LEN / 2 - 1                       # effective end: centre of the 2 um pads
LOOPS = [np.array([(-B / 2, -Y - GAP - A), (B / 2, -Y - GAP - A),
                   (B / 2, -Y - GAP), (-B / 2, -Y - GAP)]),
         np.array([(-B / 2, Y + GAP), (B / 2, Y + GAP),
                   (B / 2, Y + GAP + A), (-B / 2, Y + GAP + A)])]


def line(yc, feed_right, name):
    """One line with its injection pad at one end and return pad at the other."""
    s = 1 if feed_right else -1
    x_in, x_out = s * LEN / 2, -s * LEN / 2
    return [rect(-LEN / 2, yc - W / 2, LEN / 2, yc + W / 2, 1),
            rect(x_in - 2 * s, yc - W / 2, x_in, yc + W / 2, 3),
            label(name, x_in - s, yc, 3),
            rect(x_out + 2 * s, yc - W / 2, x_out, yc + W / 2, 4)]


def loops():
    out = []
    for name, r in zip(('loop1', 'loop2'), LOOPS):
        out += [rect(r[0, 0], r[0, 1], r[2, 0], r[2, 1], 5),
                label(name, *r.mean(axis=0), 5)]
    return out


def solve(folder, name, items):
    gds = write_gds(os.path.join(folder, name + '.gds'), items)
    return run(gds, seg_len=0.5, seg_max=2.0, fine_radius=1000.0, thickness=0.1,
               lambda_L=0.09, current=I, out_prefix=os.path.join(folder, name),
               plot=False, verbose=False)


def main():
    folder = work_dir()
    both = line(-Y, True, 'line1') + line(Y, False, 'line2') + loops()
    model, sols, res = solve(folder, 'two_lines', both)
    asm = model['assembly']
    # the columns follow the position of the pads, not their names: reorder
    order = [res['source_names'].index(n) for n in ('line1', 'line2')]
    M = res['M'][:, order]                            # rows loop1, loop2 (H)

    print('Example 4: two lines, two loops')
    print(f"  columns of M as returned by the package: {res['source_names']}")
    print('  M (pH), rows loop1, loop2; columns line1, line2:')
    for row in M * 1e12:
        print('    ' + '  '.join(f'{v:9.4f}' for v in row))
    check('symmetry M22 = M11', M[0, 0] * 1e12, M[1, 1] * 1e12, 'pH', '{:.4f}')
    check('symmetry M21 = M12', M[0, 1] * 1e12, M[1, 0] * 1e12, 'pH', '{:.4f}')

    # analytic strips (line 1 runs towards -x, line 2 towards +x)
    formula = np.array([[-strip_flux(r, -END, END, -Y, W),
                         strip_flux(r, -END, END, Y, W)] for r in LOOPS])
    check('M11 vs finite strip alone (neighbour ignored)', formula[0, 0] * 1e12,
          M[0, 0] * 1e12, 'pH', '{:.4f}')
    check('M12 vs finite strip alone (neighbour ignored)', formula[0, 1] * 1e12,
          M[0, 1] * 1e12, 'pH', '{:.4f}')
    _, _, alone = solve(folder, 'one_line', line(-Y, True, 'line1') + loops())
    check('line 2 removed from the GDS: M11 vs finite strip', formula[0, 0] * 1e12,
          alone['M'][0, 0] * 1e12, 'pH', '{:.4f}')
    _, _, other = solve(folder, 'other_line', line(Y, False, 'line2') + loops())
    check('line 1 removed from the GDS: M12 vs finite strip', formula[0, 1] * 1e12,
          other['M'][0, 0] * 1e12, 'pH', '{:.4f}')
    info('screening by the passive neighbour, change of M11',
         100 * (M[0, 0] / alone['M'][0, 0] - 1), '%', '{:+.2f}')
    info('screening by the passive neighbour, change of M12',
         100 * (M[0, 1] / other['M'][0, 0] - 1), '%', '{:+.2f}')
    xtalk = abs(M[0, 1] / M[0, 0])
    info('crosstalk |M12 / M11|', 100 * xtalk, '%', '{:.2f}', note='result')

    cur = np.linalg.solve(M, [PHI0, 0.0])
    print(f'  currents for (Phi0, 0): I1 = {cur[0] * 1e3:.5f} mA, '
          f'I2 = {cur[1] * 1e3:.5f} mA; without crosstalk I1 = '
          f'{PHI0 / M[0, 0] * 1e3:.5f} mA')
    terms = []
    for k, j in enumerate(order):
        terms += [Terminal(t.nodes, t.current * cur[k] / I, t.name)
                  for t in model['terminal_sets'][j]]
    both_sol = solve_currents_fast(asm, terms, verbose=False)
    phi = surface_fluxes(asm, both_sol.K, model['rings'], seg=0.25) / PHI0
    check('both currents together, flux in loop 1', 1.0, phi[0], 'Phi0', '{:.5f}')
    check('both currents together, flux in loop 2', 0.0, phi[1], 'Phi0', '{:.1e}')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(11.0, 6.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.5, wspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    pc = current_map(ax, asm, both_sol.K, vmax=300)
    cb = fig.colorbar(pc, ax=ax, orientation='horizontal', pad=0.1, shrink=0.75)
    cb.set_label('|K| (uA/um) with both currents on')
    for k, (r, color) in enumerate(zip(LOOPS, (BLUE, AQUA))):
        ring = np.vstack([r, r[:1]])
        ax.plot(ring[:, 0], ring[:, 1], color=color, lw=1.8)
        ax.text(*r.mean(axis=0), f'loop {k + 1}\nPhi = '
                f'{phi[k] if abs(phi[k]) > 1e-3 else 0:.3f} Phi0',
                ha='center', va='center')
    arrow(ax, (32, -Y - 4.5), (13, -Y - 4.5),
          text=f'line 1: I1 = {cur[0] * 1e3:.3f} mA', tpos=(11, -Y - 10))
    arrow(ax, (-32, Y + 4.5), (-13, Y + 4.5),
          text=f'line 2: I2 = {cur[1] * 1e3:.3f} mA', tpos=(-33, Y + 8))
    arrow(ax, (-13, -Y - 4.5), (-32, -Y - 4.5),
          text='to its return pad', tpos=(-32, -Y - 10))
    arrow(ax, (13, Y + 4.5), (32, Y + 4.5),
          text='to its return pad', tpos=(12, Y + 8))
    ax.set_xlim(-34, 34)
    ax.set_ylim(-32, 32)
    ax.set_title('the pair of currents that puts flux in loop 1 only')

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(np.abs(M), cmap='Blues', vmin=0, vmax=np.abs(M).max() * 1.6)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{M[i, j] * 1e12:+.3f} pH', ha='center', va='center',
                    fontsize=11)
    ax.set_xticks([0, 1], ['line 1', 'line 2'])
    ax.set_yticks([0, 1], ['loop 1', 'loop 2'])
    ax.tick_params(length=0)
    ax.set_aspect(0.42)
    ax.set_title(f'M = Phi / I,  crosstalk |M12 / M11| = {100 * xtalk:.1f} %')

    ax = fig.add_subplot(gs[1, 1])
    drive_alone = M[:, 0] / M[0, 0]
    x = np.arange(2)
    ax.bar(x - 0.2, drive_alone, 0.38, color=ORANGE, label='line 1 alone')
    ax.bar(x + 0.2, phi, 0.38, color=BLUE, label='line 1 + line 2 (I = M^-1 Phi)')
    for xi, v in zip(x - 0.2, drive_alone):
        ax.text(xi, v + (0.04 if v > 0 else -0.14), f'{v:+.2f}', ha='center',
                fontsize=8.5)
    for xi, v in zip(x + 0.2, phi):
        ax.text(xi, max(v, 0) + 0.04, f'{v:.2f}' if abs(v) > 1e-3 else '0.00',
                ha='center', fontsize=8.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, ['loop 1', 'loop 2'])
    ax.set_ylim(-0.6, 1.55)
    ax.set_ylabel('flux (Phi0)')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('flux per loop for one quantum in loop 1')
    fig.suptitle(f'Crosstalk of {100 * xtalk:.0f} % is cancelled by driving the two '
                 'lines together with the inverse matrix', fontsize=10.5, y=0.97)
    save(fig, 'ex4_two_lines.png')


if __name__ == '__main__':
    main()
