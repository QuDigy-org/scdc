"""Example 2: a superconducting ring with one trapped flux quantum.

A flat ring (mean radius 10 um, width 2 um) holds one flux quantum Phi0 (in the
language of the package: fluxoid n = 1 in its hole). A persistent current I
flows around it and its inductance is L = Phi0 / I. The film gets thinner from
500 nm to 2 nm at a fixed London length of 90 nm.

This example uses the library functions on a mesh built by hand, because a
trapped fluxoid is set with `fluxoid={hole: n}` and the command line has no
option for it.

Sign: the hole contour of the package is clockwise. `fluxoid={hole: 1}` gives a
clockwise current, so a flux along -z. To trap +Phi0 along +z (counter-clockwise
current) the example passes n = -1.

Known answers:
  * Lambda -> 0: L = mu0 R [ln(32 R / w) - 2]   (narrow flat ring, w << R);
  * Lambda >> w: L = L_kinetic + L_magnetic, L_kinetic = 2 pi mu0 Lambda / ln(r_out/r_in);
  * fluxoid: flux through the mean circle + mu0 Lambda (integral of K.dl) = Phi0;
  * energy: 2 E = Phi0 I.
"""

from _common import (BLUE, INK, MU0, MUTED, ORANGE, AQUA, PHI0, check, current_map,
                     mtri, nodal, np, plt, sample, save)
from core import (Assembly, Sheet, build_dof_map, effective_penetration_depth,
                  flux_through_polygon)
from solver import solve_currents, total_energy

R, W = 10.0, 2.0                       # um
LAMBDA_L = 0.09                        # London length, um
THICKNESS = [0.5, 0.1, 0.03, 0.01, 0.005, 0.002]      # um


def ring_mesh(n_r=12, n_t=128):
    """Triangles of the annulus, finer near both edges."""
    r = R - 0.5 * W * np.cos(np.linspace(0, np.pi, n_r + 1))
    t = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    pts = np.array([[ri * np.cos(tj), ri * np.sin(tj)] for ri in r for tj in t])

    def node(i, j):
        return i * n_t + j % n_t

    tri = []
    for i in range(n_r):
        for j in range(n_t):
            a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            tri += [[a, b, c], [a, c, d]]
    return pts, np.array(tri)


def solve(Lam, pts, tri):
    asm = Assembly([Sheet(pts, tri, z=0.0, Lambda=Lam)])
    _, _, holes, _ = build_dof_map(asm)
    dof, loop = holes[0]
    # n = -1: one flux quantum along +z (the hole contour is clockwise)
    sol = solve_currents(asm, [], fluxoid={loop: -1}, verbose=False)
    I = -sol.info['g'][dof]                      # counter-clockwise current, A
    E = total_energy(asm, sol.K)
    Ekin = 0.5 * np.sum(MU0 * Lam * asm.area * np.sum(sol.K ** 2, axis=1))
    return dict(asm=asm, K=sol.K, I=I, E=E, L=PHI0 / I, share=Ekin / E)


def L_narrow_ring():
    return MU0 * R * (np.log(32 * R / W) - 2)


def fluxoid_on_mean_circle(s, Lam, n=2000):
    th = 2 * np.pi * np.arange(n) / n
    ring = R * np.column_stack([np.cos(th), np.sin(th)])
    flux = flux_through_polygon(s['asm'], s['K'], ring, seg=0.1)
    # K is constant per triangle and R is a mesh circle: average both sides
    Kt = []
    for dr in (-0.05, 0.05):
        K = sample(s['asm'], s['K'], ring * (1 + dr / R))
        Kt.append(np.nanmean(-K[:, 0] * np.sin(th) + K[:, 1] * np.cos(th)))
    kinetic = MU0 * Lam * np.mean(Kt) * 2 * np.pi * R
    return flux, kinetic


def main():
    pts, tri = ring_mesh()
    print('Example 2: ring R = 10 um, w = 2 um, one trapped flux quantum')

    s0 = solve(1e-4, pts, tri)
    print(' limit Lambda -> 0 (Lambda = 0.1 nm)')
    check('L, narrow-ring formula mu0 R [ln(32R/w) - 2]', L_narrow_ring() * 1e12,
          s0['L'] * 1e12, 'pH', note='formula is leading order in w/R')

    Lam = 100.0
    s1 = solve(Lam, pts, tri)
    Lk = 2 * np.pi * MU0 * Lam / np.log((R + W / 2) / (R - W / 2))
    Lm = MU0 * R * (np.log(8 * R / (0.2231 * W)) - 2)    # uniform current
    print(' limit Lambda >> w (Lambda = 100 um)')
    check('L, kinetic 2 pi mu0 Lambda / ln(ro/ri) + magnetic', (Lk + Lm) * 1e12,
          s1['L'] * 1e12, 'pH')

    rows = []
    for d in THICKNESS:
        Lam = effective_penetration_depth(LAMBDA_L, d)
        rows.append(dict(d=d, Lam=Lam, **solve(Lam, pts, tri)))
    print(' thickness sweep, lambda_L = 90 nm')
    for r in rows:
        print(f"   d = {r['d'] * 1e3:5.0f} nm  Lambda = {r['Lam']:.3g} um   "
              f"I = {r['I'] * 1e6:6.2f} uA   L = {r['L'] * 1e12:6.2f} pH   "
              f"kinetic share = {100 * r['share']:4.1f} %")
    ref = rows[1]                                        # d = 100 nm
    flux, kin = fluxoid_on_mean_circle(ref, ref['Lam'])
    print(f"   d = 100 nm: flux through the mean circle = {flux / PHI0:.4f} Phi0, "
          f"kinetic term = {kin / PHI0:.4f} Phi0")
    check('fluxoid = flux + kinetic term, d = 100 nm', 1.0, (flux + kin) / PHI0,
          'Phi0', '{:.4f}')
    check('energy: 2 E / (Phi0 I), d = 100 nm', 1.0, 2 * ref['E'] / (PHI0 * ref['I']),
          '', '{:.6f}')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(10.5, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    pc = current_map(ax, ref['asm'], ref['K'], vmax=None)
    cb = fig.colorbar(pc, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label('|K| (uA/um)')
    th = np.linspace(0.25, 1.9, 60)
    ax.plot(7.6 * np.cos(th), 7.6 * np.sin(th), color=ORANGE, lw=2)
    ax.annotate('', xy=(7.6 * np.cos(1.95), 7.6 * np.sin(1.95)),
                xytext=(7.6 * np.cos(1.85), 7.6 * np.sin(1.85)),
                arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=2,
                                mutation_scale=14))
    ax.text(0, 0.4, f"I = {ref['I'] * 1e6:.1f} uA\ncirculating", ha='center')
    ax.text(0, -4.0, 'one Phi0 trapped\nin the hole', ha='center', color=MUTED)
    ax.set_xlim(-12.5, 12.5)
    ax.set_ylim(-12.5, 12.5)
    ax.set_title('current in the ring (d = 100 nm)')

    ax = fig.add_subplot(gs[0, 1])
    for r, color, lab in [(rows[0], BLUE, 'd = 500 nm'), (rows[3], ORANGE, 'd = 10 nm'),
                          (rows[5], AQUA, 'd = 2 nm')]:
        # nodal average of K, linearly interpolated (K is constant per triangle)
        T, Kn = nodal(r['asm'], r['K'])
        rr = R - 0.5 * W * np.cos(np.linspace(0, np.pi, 80))
        th = 2 * np.pi * (np.arange(90) + 0.37) / 90
        X, Y = np.outer(rr, np.cos(th)) * 0.99999, np.outer(rr, np.sin(th)) * 0.99999
        inner = np.hypot(X, Y) < R - W / 2 + 1e-3       # just outside the chord
        X[inner] *= 1.0002
        Y[inner] *= 1.0002
        Kx = mtri.LinearTriInterpolator(T, Kn[:, 0])(X, Y)
        Ky = mtri.LinearTriInterpolator(T, Kn[:, 1])(X, Y)
        prof = (-Kx * np.sin(th) + Ky * np.cos(th)).mean(axis=1)
        ax.plot(rr, np.array(prof) * W / r['I'], color=color, lw=1.6,
                label=f"{lab}, Lambda/w = {r['Lam'] / W:.2g}")
    ax.set_xlabel('radius (um)')
    ax.set_ylabel('K / (I/w)')
    ax.set_ylim(0, None)
    ax.legend(loc='upper center')
    ax.set_title('across the width: edge peaks disappear as the film thins')

    ax = fig.add_subplot(gs[1, :])
    d = np.array([r['d'] for r in rows]) * 1e3
    L = np.array([r['L'] for r in rows]) * 1e12
    share = np.array([r['share'] for r in rows])
    ax.semilogx(d, L, 'o-', color=BLUE, lw=1.8, label='total L = Phi0 / I')
    ax.semilogx(d, L * share, 's-', color=ORANGE, lw=1.8, label='kinetic part')
    ax.semilogx(d, L * (1 - share), '^-', color=AQUA, lw=1.8, label='magnetic part')
    ax.axhline(L_narrow_ring() * 1e12, color=INK, lw=1, ls=(0, (4, 3)),
               label='narrow ring, Lambda = 0')
    dd = np.logspace(np.log10(2), np.log10(500), 100)
    lam = np.array([effective_penetration_depth(LAMBDA_L, x * 1e-3) for x in dd])
    ax.semilogx(dd, 2 * np.pi * MU0 * lam / np.log((R + W / 2) / (R - W / 2)) * 1e12,
                color=MUTED, lw=1, ls=':', label='kinetic formula 2 pi mu0 Lambda / ln(ro/ri)')
    for x, y, sh in zip(d, L, share):
        ax.text(x, y + 6, f'{100 * sh:.0f} % kinetic', ha='center', fontsize=8)
    ax.set_xticks(d)
    ax.set_xticklabels([f'{x:g}' for x in d])
    ax.minorticks_off()
    ax.set_xlim(1.55, 720)
    ax.set_ylim(0, L.max() * 1.18)
    ax.set_xlabel('film thickness d (nm), London length 90 nm')
    ax.set_ylabel('inductance (pH)')
    ax.legend(loc='upper right')
    fig.suptitle(f"One trapped flux quantum drives {ref['I'] * 1e6:.0f} uA; in a thin "
                 'film most of the ring inductance is kinetic', fontsize=10.5, y=0.95)
    save(fig, 'ex2_ring.png')


if __name__ == '__main__':
    main()
