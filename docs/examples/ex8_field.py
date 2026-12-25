"""Example 8: a uniform perpendicular field, screening and flux concentration.

Three films of outer radius b = 25 um in a field B = 10 uT along +z, cooled in
zero field: a full disk, a washer with a hole of radius a = 5 um, and the same
washer cut by a slit 1 um wide, as used for the loop of a SQUID whose junctions
close the slit at its outer end. No current is injected: layers 3 and 4 are empty
(command line, after `ex8_field.py work`: `run.py work/closed.gds --thickness 0.1
--lambda-london 0.09 --seg 0.5 --seg-max 1.8 --fine-radius 1000 --Bext 10
--out work/cli`).

The package reports C = Phi / (area x B) for each layer-5 surface.

Known answers:
  * thin disk, Lambda << b: K = -(4 B / (pi mu0)) r / sqrt(b^2 - r^2) and
    magnetic moment m = -8 B b^3 / (3 mu0);
  * closed washer: the hole keeps its flux (fluxoid 0), C close to 0;
  * closed washer carrying a current I: effective area m / I, leading order in
    a/b equal to (8 / pi) a b;
  * slit washer: what a junction across the slit sees is the fluxoid, that is
    flux + mu0 Lambda (integral of K.dl) in the film. By reciprocity it equals
    B m / I, with m the moment of the film fed with I through two pads at the
    two sides of the slit (second computation);
  * slit washer: effective area about (hole diameter) x (outer diameter)
    (Ketchen's estimate, stated for square washers).

The flux through the hole circle alone is NOT the flux seen by the junctions.
"""

import os

from _common import (BLUE, INK, MUTED, ORANGE, PHI0, check, current_map, disk, info,
                     label, np, plt, rect, sample, save, streamlines, work_dir,
                     write_gds)
from core import (MU0, build_dof_map, effective_penetration_depth,
                  magnetic_moment_z)
from fast import solve_currents_fast
from run import run, surface_fluxes

RB, RA, SLIT = 25.0, 5.0, 1.0          # um
BEXT = 10.0                            # uT
BZ = BEXT * 1e-6 * 1e-12               # Wb/um^2


PAD_X, PAD_Y = 24.0, 1.0               # pads of the reciprocity computation


def geometry(kind, pads=False):
    import gdstk
    film = disk(0, 0, RB, 1, 160)
    if kind == 'disk':
        metal = [film]
        surface = disk(0, 0, RB / 2, 5, 96)
    else:
        metal = gdstk.boolean(film, disk(0, 0, RA, 1, 96), 'not', layer=1,
                              precision=1e-6)
        if kind == 'slit':
            metal = gdstk.boolean(metal, rect(0, -SLIT / 2, RB + 1, SLIT / 2, 1),
                                  'not', layer=1, precision=1e-6)
        surface = disk(0, 0, RA, 5, 96)
    items = list(metal) + [surface, label('surface', 0, 0, 5)]
    if pads:                            # two pads across the slit, outer end
        items += [rect(PAD_X - 0.5, 0.5, PAD_X + 0.5, 1.5, 3),
                  rect(PAD_X - 0.5, -1.5, PAD_X + 0.5, -0.5, 4)]
    return items


def solve(folder, kind):
    gds = write_gds(os.path.join(folder, kind + '.gds'), geometry(kind))
    model, _, res = run(gds, seg_len=0.5, seg_max=1.8, fine_radius=1000.0,
                        thickness=0.1, lambda_L=0.09, Bext=BEXT, plot=False,
                        verbose=False, out_prefix=os.path.join(folder, kind))
    return model['assembly'], res['field']


def gap_fluxoid(asm, K, Lam, r=15.0, n=800):
    """Flux + mu0 Lambda int K.dl from the upper side of the slit to the lower
    one, along a path in the film (radius r), closed by a chord across the slit.
    Any path in the film gives the same value: it is the phase across the gap."""
    t0 = np.arcsin(PAD_Y / r)
    th = np.linspace(t0, 2 * np.pi - t0, n)
    path = np.vstack([
        np.column_stack([np.linspace(PAD_X, r * np.cos(t0), 200),
                         np.full(200, PAD_Y)]),
        r * np.column_stack([np.cos(th), np.sin(th)]),
        np.column_stack([np.linspace(r * np.cos(t0), PAD_X, 200),
                         np.full(200, -PAD_Y)])])
    area = 0.5 * np.sum(path[:, 0] * np.roll(path[:, 1], -1)
                        - np.roll(path[:, 0], -1) * path[:, 1])
    screening = surface_fluxes(asm, K, [dict(exterior=path, interiors=[])],
                               seg=0.2)[0]
    mid, dl = 0.5 * (path[1:] + path[:-1]), np.diff(path, axis=0)
    kinetic = MU0 * Lam * np.sum(sample(asm, K, mid) * dl)
    return BZ * area + screening + kinetic, path


def radial_profile(asm, K, r):
    """Azimuthal mean of the counter-clockwise component of K."""
    th = 2 * np.pi * (np.arange(180) + 0.5) / 180
    out = []
    for ri in r:
        v = sample(asm, K, ri * np.column_stack([np.cos(th), np.sin(th)]))
        out.append(np.nanmean(-v[:, 0] * np.sin(th) + v[:, 1] * np.cos(th)))
    return np.array(out)


def main():
    folder = work_dir()
    cases = {k: solve(folder, k) for k in ('disk', 'closed', 'slit')}
    print(f'Example 8: uniform field B = {BEXT:g} uT, b = 25 um, a = 5 um')

    asm, f = cases['disk']
    m_th = -8 * BZ * RB ** 3 / (3 * MU0)
    print(' disk')
    check('magnetic moment, thin-disk Meissner formula', m_th * 1e-12,
          f['m_z'] * 1e-12, 'A.m^2', '{:.4g}', note='Lambda/b = 0.0045, not 0')
    r = np.linspace(1.5, RB - 1.5, 45)
    prof = radial_profile(asm, f['K'], r)
    th = -(4 * BZ / (np.pi * MU0)) * r / np.sqrt(RB ** 2 - r ** 2)
    check('K(r) at r = b/2', -(4 * BZ / (np.pi * MU0)) * 0.5 / np.sqrt(0.75) * 1e6,
          np.interp(RB / 2, r, prof) * 1e6, 'uA/um', '{:.4f}')
    check('rms deviation of K(r) from the formula, r < b - 1.5 um', 0.0,
          100 * np.sqrt(np.mean((prof - th) ** 2) / np.mean(th ** 2)), '%', '{:.2f}')
    info('C of a circle of radius b/2 on the disk', f['concentration'][0], '',
         '{:.4f}', note='0 for perfect screening')

    asm_c, fc = cases['closed']
    print(' closed washer')
    check('C of the hole (flux kept at zero)', 0.0, fc['concentration'][0], '',
          '{:.4f}', note='not exactly 0: kinetic inductance')
    # effective area by reciprocity: the closed washer holding a fluxoid
    _, _, holes, _ = build_dof_map(asm_c)
    dof, loop = holes[0]
    s = solve_currents_fast(asm_c, [], fluxoid={loop: -1}, verbose=False)
    I = -s.info['g'][dof]
    A_eff = magnetic_moment_z(asm_c, s.K) / I                     # um^2
    L_hole = PHI0 / I

    asm_s, fs = cases['slit']
    check('A_eff = m / I of the closed washer, (8/pi) a b', 8 / np.pi * RA * RB,
          A_eff, 'um^2', '{:.1f}', note='leading order in a/b')
    info('inductance of the closed washer, Phi0 / I', L_hole * 1e12, 'pH', '{:.2f}',
         note='thin wide washer: about 2 mu0 a = 12.6')
    print(' slit washer')
    info('C from the flux through the hole circle only', fs['concentration'][0],
         '', '{:.3f}', note='not what a SQUID sees')
    Lam = effective_penetration_depth(0.09, 0.1)
    F, path = gap_fluxoid(asm_s, fs['K'], Lam)
    check('same fluxoid on another path, r = 10 um', F / PHI0,
          gap_fluxoid(asm_s, fs['K'], Lam, r=10.0)[0] / PHI0, 'Phi0', '{:.4f}')
    # reciprocity: feed the two sides of the slit, no field
    I = 1e-3
    gds = write_gds(os.path.join(folder, 'slit_pads.gds'), geometry('slit', True))
    model, sols, res = run(gds, seg_len=0.5, seg_max=1.8, fine_radius=1000.0,
                           thickness=0.1, lambda_L=0.09, current=I, plot=False,
                           verbose=False, out_prefix=os.path.join(folder, 'pads'))
    # moment of the film current, closed by the segment from the lower pad to
    # the upper one: (I/2) (x_low y_up - x_up y_low) = I x PAD_X x PAD_Y
    m = magnetic_moment_z(model['assembly'], sols[0].K) + I * PAD_X * PAD_Y
    A_slit = m / I
    check('A_eff at the gap: fluxoid / B against m / I (reciprocity)', A_slit,
          F / BZ, 'um^2', '{:.1f}')
    check('A_eff at the gap against (hole dia.) x (outer dia.)',
          4 * RA * RB, A_slit, 'um^2', '{:.1f}', note='estimate for square washers')
    C_gap = F / (BZ * np.pi * RA ** 2)
    info('concentration seen by the junctions, A_eff / (pi a^2)', C_gap, '',
         '{:.3f}', note='result')
    info('flux quanta at the junctions at 10 uT', F / PHI0, 'Phi0', '{:.3f}',
         note='result')
    info('inductance of the slit washer, 2 E / I^2', res['L_eff'][0] * 1e12, 'pH',
         '{:.2f}', note='result')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(11.5, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1.0], hspace=0.35, wspace=0.12)
    names = {'disk': 'full disk', 'closed': 'closed washer',
             'slit': 'washer with a slit'}
    for k, (kind, (a_, f_)) in enumerate(cases.items()):
        ax = fig.add_subplot(gs[0, k])
        pc = current_map(ax, a_, f_['K'], vmax=40, gamma=0.7)
        streamlines(ax, a_, f_['K'], (-25, 25), (-25, 25), density=0.75)
        ax.set_xlim(-27, 27)
        ax.set_ylim(-27, 27)
        where = 'in r < b/2' if kind == 'disk' else 'in the hole'
        c = f_['concentration'][0]
        if kind == 'slit':
            ax.set_title(f'{names[kind]}: C = {C_gap:.2f} at the gap')
            ax.plot(path[:, 0], path[:, 1], color=ORANGE, lw=1, ls='--')
            ax.plot([PAD_X, PAD_X], [PAD_Y, -PAD_Y], 'o', color=ORANGE, ms=3.5)
        else:
            ax.set_title(f'{names[kind]}: C {where} = {c:.2f}')
        radius = RB / 2 if kind == 'disk' else RA
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, ec=ORANGE, lw=1.6))
        if k:
            ax.set_ylabel('')
            ax.set_yticklabels([])
        ax.text(-26.5, -26, 'B out of\nthe page', fontsize=8)
    cax = fig.add_axes([0.915, 0.46, 0.01, 0.4])
    fig.colorbar(pc, cax=cax, label='|K| (uA/um)')

    ax = fig.add_subplot(gs[1, :2])
    ax.plot(r, -th * 1e6, color=INK, lw=1.6, label='thin-disk formula')
    ax.plot(r, -prof * 1e6, 'o', color=BLUE, ms=4, label='SCDC, full disk')
    ax.set_xlabel('radius (um)')
    ax.set_ylabel('screening current\nclockwise (uA/um)')
    ax.set_xlim(0, RB)
    ax.set_ylim(0, None)
    ax.legend(loc='upper left')

    ax = fig.add_subplot(gs[1, 2])
    vals = [cases[k][1]['concentration'][0] for k in ('disk', 'closed', 'slit')]
    vals.append(C_gap)
    ax.bar(range(4), vals, 0.6, color=[BLUE, BLUE, '#a9ccf4', BLUE])
    ax.axhline(1, color=MUTED, lw=0.9, ls=':')
    ax.text(-0.4, 1.2, 'no superconductor', fontsize=8, color=MUTED)
    ax.plot([3], [4 * RB / (np.pi * RA)], '_', color=ORANGE, ms=30, mew=2.5)
    ax.text(2.6, 7.4, 'orange: d x D\nestimate', ha='center', fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.25, f'{v:.2f}', ha='center', fontsize=9)
    ax.set_xticks(range(4), ['disk', 'closed\nwasher', 'slit: hole\ncircle only',
                             'slit: at\nthe gap'], fontsize=8)
    ax.set_ylim(0, 8.5)
    ax.set_ylabel('concentration C')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.suptitle(f'A slit washer multiplies the flux of its hole area by {C_gap:.1f} '
                 'at the junctions; a closed washer keeps its hole empty',
                 fontsize=10.5, y=0.955)
    save(fig, 'ex8_field.png')


if __name__ == '__main__':
    main()
