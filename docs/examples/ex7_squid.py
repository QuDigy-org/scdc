"""Example 7: a DC SQUID next to a current line.

A square superconducting loop (mean side 12 um, arms 2 um) with two Josephson
junctions (layer 6, L_J = 1 nH each, I_c = 0.33 uA) sits 3 um from a line that
carries the current. The loop is not connected to any pad: the flux of the line
drives a current that circulates through both junctions.

Known answers:
  * the same circulating current in the two junctions;
  * linear junctions: I_J = Phi_ext / (L_loop + 2 L_J), so L_loop and Phi_ext
    fitted at L_J = 1 and 2 nH must predict the current at L_J = 4 nH;
  * Phi_ext is the flux of the line through the mean contour of the loop
    (finite thin strip, Biot-Savart), to the accuracy of "mean contour";
  * static junctions (I = I_c sin phi), by flux quantisation:
    2 arcsin(I_J / I_c) + 2 pi L_loop I_J / Phi0 = 2 pi Phi_ext / Phi0.

The option `nonlinear` of the package uses L_J0 / sqrt(1 - (I/I_c)^2), which is
the inductance seen by a SMALL signal around a bias. A static bias needs
L_J0 arcsin(x) / x with x = I/I_c. The example shows both, and how to obtain the
static answer with the package.
"""

import os

from scipy.optimize import brentq

from _common import (BLUE, INK, MUTED, ORANGE, AQUA, PHI0, arrow, check, current_map,
                     info, label, np, plt, rect, save, strip_flux, work_dir,
                     write_gds)
from core import MU0
from fast import FastKernel, solve_currents_fast
from run import run, solve_model
from solver import Terminal, junction_currents

LJ0 = 1e-9                                   # H
IC = PHI0 / (2 * np.pi * LJ0)                # A
I_REF = 0.1e-3                               # A in the line
SWEEP = np.array([0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28]) * 1e-3


def geometry():
    import gdstk
    loop = gdstk.boolean(rect(-7, 5, 7, 19, 1), rect(-5, 7, 5, 17, 1), 'not', layer=1)
    cuts = [rect(-0.5, 5, 0.5, 7, 1), rect(-0.5, 17, 0.5, 19, 1)]
    loop = gdstk.boolean(loop, cuts, 'not', layer=1)
    return list(loop) + [
        rect(-100, -2, 100, 2, 1),
        rect(-100, -2, -98, 2, 3), label('line', -99, 0, 3),
        rect(98, -2, 100, 2, 4),
        rect(-0.65, 5, 0.65, 7, 6), label('LJ=1nH', 0, 6, 6),          # junction 0
        rect(-0.65, 17, 0.65, 19, 6), label('LJ=1nH', 0, 18, 6),       # junction 1
        rect(-6, 6, 6, 18, 5), label('squid', 0, 12, 5)]


def main():
    folder = work_dir()
    gds = write_gds(os.path.join(folder, 'squid.gds'), geometry())
    model, sols, res = run(gds, seg_len=0.3, seg_max=1.5, fine_radius=1000.0,
                           thickness=0.1, lambda_L=0.09, current=I_REF, plot=False,
                           verbose=False, out_prefix=os.path.join(folder, 'lin'))
    asm, junctions = model['assembly'], model['junctions']
    kernel = FastKernel(asm, near_cells=4, verbose=False)
    source, ground = [t.nodes for t in model['terminal_sets'][0]]

    def solve_LJ(LJ, I_line):
        """Linear solution with the junction inductance LJ (H) in both patches."""
        for jn in junctions:
            asm.tri_Lambda[jn['tri']] = LJ / (MU0 * jn['F'])
        sol = solve_currents_fast(asm, [Terminal(source, I_line),
                                        Terminal(ground, -I_line)],
                                  kernel=kernel, verbose=False)
        return sol, junction_currents(asm, sol.K, junctions)

    print('Example 7: DC SQUID, L_J = 1 nH per junction, I_c = '
          f'{IC * 1e6:.4f} uA, line current {I_REF * 1e3} mA')
    IJ = res['junction_current'][0]
    # the two junctions point opposite ways around the loop: opposite signs
    check('|I_J| of junction 1 against junction 0', abs(IJ[0]) * 1e9,
          abs(IJ[1]) * 1e9, 'nA', '{:.3f}')
    check('sign: I_J0 + I_J1 = 0 (opposite reference directions)', 0.0,
          (IJ[0] + IJ[1]) / IJ[0], '', '{:.1e}')

    i1, i2, i4 = [abs(solve_LJ(lj, I_REF)[1][0]) for lj in (1e-9, 2e-9, 4e-9)]
    L_loop = 2 * (2e-9 * i2 - 1e-9 * i1) / (i1 - i2)
    phi_ext = i1 * (L_loop + 2e-9)
    M_eff = phi_ext / I_REF
    info('loop inductance fitted on L_J = 1 and 2 nH', L_loop * 1e12, 'pH', '{:.2f}',
         note='fit')
    check('I_J at L_J = 4 nH predicted by the fit', phi_ext / (L_loop + 8e-9) * 1e9,
          i4 * 1e9, 'nA', '{:.3f}')
    contour = np.array([(-6, 6), (6, 6), (6, 18), (-6, 18)], float)
    M_formula = strip_flux(contour, -99, 99, 0.0, 4.0)
    check('M line -> loop, against the mean contour (strip)', M_formula * 1e12,
          M_eff * 1e12, 'pH', '{:.3f}', note='choice of contour: a few %')

    # ------------------------------------------- static and non-linear cases
    def x_static(I_line):
        f = lambda x: (2 * np.arcsin(x) + 2 * np.pi * L_loop * IC * x / PHI0
                       - 2 * np.pi * M_eff * I_line / PHI0)
        return brentq(f, 0, 1) if f(1) > 0 else np.nan

    def x_tangent(I_line):                   # what L_J0/sqrt(1-x^2) solves
        f = lambda x: (x * IC * (2 * LJ0 / np.sqrt(1 - x * x) + L_loop)
                       - M_eff * I_line)
        return brentq(f, 0, 1 - 1e-12)

    def x_option(I_line):
        """The package with nonlinear=True at another line current."""
        m = dict(model, current=I_line, terminal_sets=[
            [Terminal(t.nodes, t.current * I_line / I_REF, t.name)
             for t in model['terminal_sets'][0]]])
        _, r = solve_model(m, 0.3, out_prefix=os.path.join(folder, 'nl'),
                           plot=False, report=False, verbose=False,
                           nonlinear=True, thickness=0.1)
        return abs(r['junction_current'][0, 0]) / IC

    def x_corrected(I_line, n=5):
        x = min(abs(solve_LJ(LJ0, I_line)[1][0]) / IC, 0.99)
        for _ in range(n):                   # damped fixed point
            sec = LJ0 * np.arcsin(x) / x
            new = min(abs(solve_LJ(sec, I_line)[1][0]) / IC, 0.999)
            x = 0.5 * (x + new)
        return x

    lin = np.array([abs(solve_LJ(LJ0, i)[1][0]) / IC for i in SWEEP])
    opt = np.array([x_option(i) for i in SWEEP])
    cor = np.array([x_corrected(i) for i in SWEEP])
    exact = np.array([x_static(i) for i in SWEEP])
    print('  I_line (mA)   I_J/I_c: static  linear  nonlinear=True  corrected')
    for i, e, a, b, c in zip(SWEEP, exact, lin, opt, cor):
        print(f'  {i * 1e3:8.2f}               {e:7.4f} {a:7.4f} {b:10.4f} {c:12.4f}')
    for i in (0.16e-3, 0.24e-3):
        k = np.argmin(np.abs(SWEEP - i))
        print(f' line current {i * 1e3:.2f} mA')
        check('linear run, against static', exact[k], lin[k], '')
        check('nonlinear=True, against static', exact[k], opt[k], '')
        check('corrected L_J, against static', exact[k], cor[k], '')
        check('nonlinear=True, against its own equation (tangent L_J)',
              x_tangent(SWEEP[k]), opt[k], '')
    check('nonlinear=True at 0.28 mA, its own equation (not converged)',
          x_tangent(SWEEP[-1]), opt[-1], '')
    print(' each junction at 0.16 mA (corrected L_J): current, I/I_c, phase')
    for k, i_j in enumerate(solve_LJ(LJ0 * np.arcsin(cor[3]) / cor[3],
                                     SWEEP[3])[1]):
        print(f'  J{k}: I_J = {i_j * 1e9:+8.2f} nA   I_J/I_c = {i_j / IC:+.4f}   '
              f'phase = arcsin = {np.arcsin(i_j / IC):+.4f} rad')

    # ---------------------------------------------------------------- figure
    sol, IJ = solve_LJ(LJ0 * np.arcsin(cor[3]) / cor[3], SWEEP[3])
    c = asm.centroid
    top = (np.abs(c[:, 0] + 3) < 1) & (np.abs(c[:, 1] - 18) < 1)
    check('direction: top arm current towards +x (clockwise), sign', 1.0,
          np.sign(np.sum(sol.K[top, 0] * asm.area[top])), '', '{:.0f}',
          note='screens the +z flux of the line')
    fig = plt.figure(figsize=(11.5, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.0], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    pc = current_map(ax, asm, sol.K, vmax=80, gamma=0.35)
    cb = fig.colorbar(pc, ax=ax, orientation='horizontal', pad=0.12, shrink=0.8)
    cb.set_label('|K| (uA/um), colour scale compressed to show the loop')
    cb.set_ticks([0, 1, 5, 20, 80])
    for k, y in enumerate((6, 18)):
        ax.add_patch(plt.Rectangle((-0.65, y - 1), 1.3, 2, fill=False, ec=ORANGE,
                                   lw=1.8))
        x = IJ[k] / IC
        ax.text(0, y + (2.2 if y > 10 else -2.0),
                f'J{k}: I/I_c = {x:+.2f}, phase {np.arcsin(x):+.2f} rad',
                ha='center', fontsize=8.5,
                bbox=dict(fc='white', ec='none', pad=0.5))
    # the flux of the line points along +z: the loop current screens it, clockwise
    t = np.linspace(2.4, -0.7, 60)
    ax.plot(3.2 * np.cos(t), 12 + 3.2 * np.sin(t), color=ORANGE, lw=2)
    arrow(ax, (3.2 * np.cos(-0.6), 12 + 3.2 * np.sin(-0.6)),
          (3.2 * np.cos(-0.9), 12 + 3.2 * np.sin(-0.9)))
    ax.text(0, 12, f'circulating\n{abs(IJ[0]) * 1e9:.0f} nA', ha='center',
            va='center', fontsize=9)
    arrow(ax, (-14, -4), (-5, -4), text=f'I = {SWEEP[3] * 1e3:.2f} mA',
          tpos=(-14, -7))
    arrow(ax, (5, -4), (14, -4), text='return', tpos=(9, -7))
    ax.set_xlim(-15, 15)
    ax.set_ylim(-8.5, 22)
    ax.set_title('SQUID (mean side 12 um) 3 um from the line')

    ax = fig.add_subplot(gs[1])
    ii = np.linspace(0, 0.295, 200) * 1e-3
    ax.plot(ii * 1e3, [x_static(i) for i in ii], color=INK, lw=1.8,
            label='static junctions, I = I_c sin(phi) (reference)')
    ax.plot(SWEEP * 1e3, lin, 's-', color=BLUE, lw=1.3, ms=5,
            label='SCDC, linear (L_J0)')
    ax.plot(SWEEP * 1e3, opt, '^-', color=ORANGE, lw=1.3, ms=6,
            label='SCDC, nonlinear=True')
    ax.plot(SWEEP * 1e3, cor, 'o', color=AQUA, ms=7,
            label='SCDC, L_J = L_J0 arcsin(x)/x, iterated')
    ax.axhline(1, color=MUTED, lw=0.8, ls=':')
    ax.text(0.005, 1.015, 'I_c', color=MUTED)
    ax.set_xlim(0, 0.295)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel('current in the line (mA)')
    ax.set_ylabel('junction current I_J / I_c')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title('the same circuit, three junction models')
    fig.suptitle(f'M = {M_eff * 1e12:.2f} pH from line to SQUID; near I_c correct '
                 'L_J by arcsin(x)/x, not by nonlinear=True', fontsize=10.5, y=0.97)
    save(fig, 'ex7_squid.png')


if __name__ == '__main__':
    main()
