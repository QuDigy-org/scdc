"""Tests of the contact between a bridge and the film (option bridge_contact).

    python -m pytest tests -q

Four independent references are used: the exact flux of a straight line
(Biot-Savart), a plain film without bridge, a solve for the potential in the
kinetic limit, and the dense solver.
"""

import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

gdstk = pytest.importorskip('gdstk')
pytest.importorskip('triangle')
pytest.importorskip('shapely')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import core  # noqa: E402
import geometry  # noqa: E402
import run as R  # noqa: E402
import solver  # noqa: E402

MU0 = core.MU0


def rect(x0, y0, x1, y1, layer):
    return gdstk.rectangle((x0, y0), (x1, y1), layer=layer)


def write(path, *items):
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell('T')
    for it in items:
        cell.add(*(it if isinstance(it, list) else [it]))
    lib.write_gds(path)
    return str(path)


def solve(gds, tmp_path, **kw):
    opts = dict(thickness=0.1, lambda_L=0.09, current=1e-3, pillars=False,
                plot=False, verbose=False, out_prefix=str(tmp_path / 'out'))
    opts.update(kw)
    model, sols, res = R.run(gds, **opts)
    return model, sols, res


# ----------------------------------------- a line through a bridge, large feet
def line_flux(x0, x1, z, ring, n=400):
    """Flux per ampere (H) through ring of a filament on the x axis, height z."""
    total = 0.0
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        p = a + ((np.arange(n) + 0.5) / n)[:, None] * (b - a)
        rho = np.hypot(p[:, 1], z)
        A = np.arcsinh((x1 - p[:, 0]) / rho) - np.arcsinh((x0 - p[:, 0]) / rho)
        total += MU0 / (4 * np.pi) * A.sum() * (b[0] - a[0]) / n
    return total


@pytest.mark.parametrize('foot', [22.0, 5.0])
def test_line_through_a_bridge(tmp_path, foot):
    """The film carries the current under the feet: M is the exact value."""
    ring = np.array([(80, 10), (120, 10), (120, 40), (80, 40)], float)
    exact = (line_flux(1, 112, 0, ring) + line_flux(112, 128, 3, ring)
             + line_flux(128, 199, 0, ring))
    gds = write(tmp_path / 'line.gds',
                rect(0, -.5, 112, .5, 1), rect(128, -.5, 200, .5, 1),
                rect(112 - foot, -1, 128 + foot, 1, 2),
                rect(0, -.5, 2, .5, 3), rect(198, -.5, 200, .5, 4),
                rect(80, 10, 120, 40, 5))
    M = {}
    for contact in ('edge', 'foot'):
        _, sols, res = solve(gds, tmp_path, seg_len=0.5, seg_max=1.5,
                             fine_radius=1000., bridge_contact=contact)
        M[contact] = res['M'][0, 0]
        if contact == 'edge':                   # contacts sorted by x, upward positive
            assert sols[0].info['contact_currents'] == pytest.approx([1e-3, -1e-3])
    assert M['edge'] == pytest.approx(exact, rel=0.012)
    assert M['foot'] < (1 - 0.018 * foot) * exact       # the defect of 1.0.0


# ------------------------- a bridge at height 0 is a film without the opening
SLOTS = {
    'closed slot': rect(-3, -20, 3, 20, 1),
    'slot end under the bridge': rect(-3, -31, 3, 1, 1),
    'hole wholly under the bridge': rect(-3, -1.5, 3, 1.5, 1),
    'tilted slot': gdstk.Polygon([(-9, -31), (-3, -31), (8, 31), (2, 31)], layer=1),
}


@pytest.mark.parametrize('slot', list(SLOTS))
def test_bridge_at_height_zero(tmp_path, slot):
    """Energy and flux of a bridge at z = 0 against the film with the slot filled."""
    film = rect(-40, -30, 40, 30, 1)
    strap = rect(-15, -4, 15, 4, 2)
    cut = gdstk.boolean(film, SLOTS[slot], 'not', layer=1)
    filled = gdstk.boolean(cut, strap, 'or', layer=1)
    pads = [rect(-40, -30, -38, 30, 3), rect(38, -30, 40, 30, 4),
            rect(6, 33, 30, 45, 5)]
    # a nearly perfect conductor: the flux and the energy are magnetic
    kw = dict(seg_len=0.8, seg_max=2.5, fine_radius=1000., thickness=None,
              lambda_L=None, L_square=1.2566e-15, bridge_height=0.0)
    _, s0, r0 = solve(write(tmp_path / 'a.gds', filled, pads), tmp_path, **kw)
    _, s1, r1 = solve(write(tmp_path / 'b.gds', cut, strap, pads), tmp_path, **kw)
    assert s1[0].energy == pytest.approx(s0[0].energy, rel=1e-3)
    assert r1['M'][0, 0] == pytest.approx(r0['M'][0, 0], rel=1e-2)


# ------------ three sheets on one line: a junction goes on under the bridge
FILM = (-20, -10, 20, 10)
KINETIC = {     # opening of the film, junction, bridge
    'junction and bridge as wide as the film': ((-2, -10, 2, 10), (-3, -10, 3, 10),
                                                (-9, -10, 9, 10)),
    'bridge narrower than the junction': ((-2, -10, 2, 10), (-3, -10, 3, 10),
                                          (-9, -4, 9, 4)),
    'bridge wider than the film': ((-2, -10, 2, 10), (-3, -10, 3, 10),
                                   (-9, -14, 9, 14)),
    'junction narrower than the bridge': ((-2, -10, 2, 10), (-3, -1, 3, 1),
                                          (-9, -5, 9, 5)),
    'junction in a closed slot': ((-2, -8, 2, 8), (-3, -1, 3, 1), (-9, -5, 9, 5)),
    'junction drawn on the metal': (None, (-2, -10, 2, 10), (-9, -10, 9, 10)),
    'no junction': ((-2, -8, 2, 8), None, (-9, -5, 9, 5)),
}


def potential_solve(model):
    """Energy (J) of the kinetic limit, from the potential of the glued sheets."""
    asm = model['assembly']
    f = sum(solver._node_loads(asm, t.nodes, t.current) for t in model['terminals'])
    g = np.arange(asm.n_nodes)
    for c in model['contacts']:
        g[c.nodes_b] = c.nodes_a
    n, g = np.unique(g, return_inverse=True)
    T = g[asm.triangles]
    S = np.einsum('tid,tjd,t->tij', asm.grad, asm.grad, asm.area / asm.tri_Lambda)
    S = sp.csr_matrix((S.ravel(), (np.repeat(T, 3, axis=1).ravel(),
                                   np.tile(T, 3).ravel())), shape=(len(n), len(n)))
    F = np.bincount(g, f, len(n))
    return 0.5 * MU0 * F[1:] @ spla.spsolve(S[1:, 1:].tocsc(), F[1:])


@pytest.mark.parametrize('name', list(KINETIC))
def test_kinetic_limit_with_a_junction_under_the_bridge(tmp_path, name):
    """The energy tends from above to the one of the potential solve."""
    cut, jn, strap = KINETIC[name]
    film = rect(*FILM, 1)
    if cut:
        film = gdstk.boolean(film, rect(*cut, 1), 'not', layer=1)
    L = MU0 * 1e5                              # Lambda = 10 cm: no magnetic energy
    gds = write(tmp_path / 'k.gds', film, *([rect(*jn, 6)] if jn else []),
                rect(*strap, 2), rect(-20, -10, -18, 10, 3), rect(18, -10, 20, 10, 4),
                rect(5, 13, 15, 25, 5))
    gap = []
    for seg in (2.0, 1.0):
        m, sols, _ = solve(gds, tmp_path, seg_len=seg, seg_max=1.5 * seg,
                           fine_radius=1000., thickness=None, lambda_L=None,
                           L_square=L, bridge_height=1.0,
                           junction_default=dict(LJ_H=0.6 * L))
        gap.append(sols[0].energy / potential_solve(m) - 1)
        assert len(m['contacts']) == 2
    assert 0 < gap[1] < 0.6 * gap[0] < 0.006
    if name in ('junction and bridge as wide as the film', 'junction drawn on the metal'):
        # F = 4/20, so Lambda_J = 3 Lambda: the junction carries one quarter
        K = sols[0].K
        assert solver.junction_currents(m['assembly'], K, m['junctions']) == \
            pytest.approx([0.25e-3], rel=1e-4)


# ------------------------------------------------- consistency of the solvers
@pytest.fixture(scope='module')
def two_bridges(tmp_path_factory):
    """A film with a closed slot, crossed by two bridges in parallel."""
    film = gdstk.boolean(rect(-40, -30, 40, 30, 1), rect(-3, -20, 3, 20, 1),
                         'not', layer=1)
    return write(tmp_path_factory.mktemp('gds') / 'two.gds', film,
                 rect(-14, -3, 14, 3, 2), rect(-12, 8, 12, 14, 2),
                 rect(-40, -30, -38, 30, 3), rect(38, -30, 40, 30, 4),
                 rect(6, 33, 30, 45, 5))


@pytest.mark.parametrize('pillars', [False, True])
def test_dense_against_fast(two_bridges, tmp_path, pillars):
    kw = dict(seg_len=2., seg_max=6., pillars=pillars, pillar_side=2.)
    _, s0, r0 = solve(two_bridges, tmp_path, dense=True, **kw)
    _, s1, r1 = solve(two_bridges, tmp_path, **kw)
    assert s1[0].energy == pytest.approx(s0[0].energy, rel=2e-3)
    assert r1['M'][0, 0] == pytest.approx(r0['M'][0, 0], rel=2e-3)
    I0, I1 = (s[0].info['contact_currents'] for s in (s0, s1))
    assert I1 == pytest.approx(I0, abs=2e-3 * np.abs(I0).max())
    assert I0[:2].sum() == pytest.approx(0, abs=1e-9)


def test_applied_field_does_not_depend_on_the_gauge(two_bridges):
    m = geometry.build_model(two_bridges, seg_len=2., seg_max=6., thickness=0.1,
                             lambda_L=0.09, pillars=False, verbose=False)
    asm, K = m['assembly'], []
    for center in ((0., 0.), (500., -300.)):
        drive = core.external_field_drive(asm, 1e-18, center=center,
                                          contacts=m['contacts'])
        K.append(solver.solve_currents(asm, [], m['contacts'], drive=drive,
                                       verbose=False).K)
    assert np.abs(K[1] - K[0]).max() < 1e-9 * np.abs(K[0]).max()


# ------------------------------------------------------------------- geometry
def test_the_two_sheets_share_their_nodes_along_a_contact(two_bridges):
    m = geometry.build_model(two_bridges, seg_len=2., seg_max=6., thickness=0.1,
                             lambda_L=0.09, pillars=False, verbose=False)
    asm = m['assembly']
    assert len(m['contacts']) == 4
    for c in m['contacts']:
        assert np.array_equal(asm.points[c.nodes_a, :2], asm.points[c.nodes_b, :2])
        assert c.weights.sum() == pytest.approx(6.0)         # width of the bridges
        assert abs(c.center[0]) == pytest.approx(3.0)        # edges of the slot


def model_of(gds, **kw):
    opts = dict(thickness=0.1, lambda_L=0.09, pillars=False, verbose=False)
    opts.update(kw)
    return geometry.build_model(gds, **opts)


def test_a_source_on_a_contact_line_does_not_change_its_current(tmp_path):
    gds = write(tmp_path / 'pad.gds', rect(0, -.5, 60, .5, 1), rect(80, -.5, 140, .5, 1),
                rect(48, -.5, 92, .5, 2), rect(54, -.5, 61, .5, 3),
                rect(139, -.5, 140, .5, 4))
    _, sols, _ = solve(gds, tmp_path, seg_len=0.5, seg_max=1.5)
    assert sols[0].info['contact_currents'] == pytest.approx([1e-3, -1e-3], rel=1e-6)


def test_a_narrow_opening_is_kept_at_a_coarse_mesh(tmp_path, capsys):
    gds = write(tmp_path / 'n.gds', rect(-30, -10, -.15, 10, 1), rect(.15, -10, 30, 10, 1),
                rect(-10, -3, 10, 3, 2), rect(-30, -10, -28, 10, 3), rect(28, -10, 30, 10, 4))
    assert len(model_of(gds, seg_len=5.)['contacts']) == 2
    gds = write(tmp_path / 'm.gds', gdstk.boolean(
        rect(-30, -10, 30, 10, 1), rect(-.15, -5, .15, 5, 1), 'not', layer=1),
        rect(-10, -3, 10, 3, 2), rect(-30, -10, -28, 10, 3), rect(28, -10, 30, 10, 4))
    capsys.readouterr()
    assert len(model_of(gds, seg_len=5., min_seg=0.2)['contacts']) == 0
    assert 'the bridge is ignored' in capsys.readouterr().out


def test_the_strip_beside_a_line_does_not_depend_on_the_mesh(tmp_path):
    """A bridge a little wider than the line has the same raised part at any mesh."""
    gds = write(tmp_path / 's.gds', rect(0, -.5, 60, .5, 1), rect(80, -.5, 140, .5, 1),
                rect(30, -.54, 110, .54, 2), rect(0, -.5, 1, .5, 3),
                rect(139, -.5, 140, .5, 4))
    for seg in (0.5, 1.0, 4.0):
        asm = model_of(gds, seg_len=seg)['assembly']
        assert asm.area[asm.tri_offset[1]:].sum() == pytest.approx(20 * 1.08 + 60 * .08)


def test_mesh_under_and_along_a_long_bridge(tmp_path):
    gds = write(tmp_path / 'l.gds', rect(0, -5, 20, 5, 1), rect(420, -5, 440, 5, 1),
                rect(9.7, -2, 430, 2, 2), rect(0, -5, 1, 5, 3), rect(439, -5, 440, 5, 4),
                rect(30, 4, 50, 20, 5))
    m = model_of(gds, seg_len=0.5, fine_radius=50.)
    asm = m['assembly']
    n = asm.tri_offset[1]
    # two equal sheets in parallel on the exact area of the two feet
    both = 2 * (asm.area[:n] * (1 - asm.tri_Lambda[:n] / m['Lambda'])).sum()
    assert both == pytest.approx((10.3 + 10) * 4)
    # the free edge of the bridge is fine in the region of interest, coarse outside
    V = asm.points[asm.node_offset[1]:]
    x = np.sort(V[np.abs(V[:, 1] - 2) < 1e-6, 0])
    assert np.diff(x[(x >= 20) & (x <= 95)]).max() < 0.51
    assert 2.0 < np.diff(x).max() < 2.51


def test_pillars_closer_than_their_side_keep_a_positive_energy():
    centers = [(0., 0.), (2., 0.), (0., 40.), (0., 40.)]
    r = geometry._GMD_SQUARE_SHELL * 30.
    L = geometry.pillar_inductance_matrix(centers, 30., 100., min_dist=r)
    assert np.isfinite(L).all()
    assert np.linalg.eigvalsh(L).min() > -1e-3 * L[0, 0]


def test_unknown_contact(two_bridges):
    with pytest.raises(ValueError, match='bridge_contact'):
        geometry.build_model(two_bridges, seg_len=2., thickness=0.1, lambda_L=0.09,
                             bridge_contact='area', verbose=False)
