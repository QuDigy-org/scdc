"""Physical kernel of the DC current-density solver for thin superconducting films.

The model is the two-dimensional London model. Lengths are in um, currents in A,
fluxes in Wb and inductances in H.

The kernel depends on numpy and scipy only. It works on a triangular mesh that
is already built, so it can be tested independently of the chain
GDS -> polygons -> mesh.

Formulation
-----------
Each film is treated as a current sheet K (A/um) at altitude z_s. The total
energy is

    E[K] = (mu0*Lambda/2) * Int |K|^2 dA
         + (mu0/(8*pi)) * IntInt K(r).K(r') / |r-r'| dA dA'

The first term is the kinetic energy of the Cooper pairs
(Lambda = lambda*coth(d/lambda), with the thin limit Lambda = lambda^2/d), the
second one is the magnetic energy of the radiated field.

In the established DC regime E = 0 in the superconductor, so the network is
purely inductive. If the circuit is cooled in zero field and the current is then
ramped from 0 to I, the final distribution is the unique minimum of E under the
constraints of current conservation, of injection at the terminals and of
fluxoid quantisation (n = 0 by default in each hole).

Stationarity of E gives the London equation integrated over the thickness

    mu0 * Lambda * K(r) + A(r) = - (hbar/(2e)) * grad(theta)

and the fluxoid condition Int_C (mu0*Lambda*K + A).dl = n*Phi0 around each hole.

Discretisation
--------------
K is constant on each triangle and written as
K = K_seed + sum(alpha_b * F_b) + z x grad(g), where

- K_seed is any admissible distribution (obtained from an auxiliary resistive
  problem) that carries the injection at the terminals,
- F_b are the loop fields of the airbridges, which carry the vertical transfer
  of current between sheets,
- g is a nodal P1 stream function, constant on each contour of each sheet (one
  free constant per hole, fixed to 0 on the outer contour of each connected
  component).

The minimum of E is then the solution of a dense linear system of size
(number of degrees of freedom of g) + (number of bridge loops).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.sparse.csgraph  # noqa: F401

# ----------------------------------------------------------------------
# Constantes (longueurs en micron)
# ----------------------------------------------------------------------
MU0 = 4.0e-13 * np.pi          # H/um   (4*pi*1e-7 H/m)
PHI0 = 2.067833848e-15         # Wb


def sheet_inductance_to_Lambda(L_square: float) -> float:
    """Convert a kinetic sheet inductance into the effective penetration depth.

    L_square = mu0 * Lambda, hence Lambda = L_square / mu0. For a thin film
    L_square = mu0 * lambda^2 / d = hbar * R_square / (pi * Delta).

    Args:
        L_square: Kinetic inductance per square, in H (not pH).

    Returns:
        Lambda, in um.
    """
    return float(L_square) / MU0


# constantes Josephson
HBAR = 1.054571817e-34
E_CHARGE = 1.602176634e-19
H_PLANCK = 6.62607015e-34


def josephson_inductance(EJ_GHz=None, EJ_J=None, Ic_A=None, LJ_H=None,
                         Rn_Ohm=None, Delta_ueV=None):
    """Compute the linear Josephson inductance L_J = Phi0 / (2 pi I_c).

    One input is enough (Rn_Ohm needs Delta_ueV with it). If several are given,
    the first of LJ_H, Ic_A, EJ_J, EJ_GHz, Rn_Ohm is used and the others are
    ignored without a message. The conversions are

        E_J = Phi0 I_c / (2 pi),   E_J [GHz] = E_J / h * 1e-9
        L_J = (Phi0 / 2 pi)^2 / E_J
        Ambegaokar-Baratoff at T = 0: I_c R_n = pi Delta / (2 e)

    Args:
        EJ_GHz: Josephson energy E_J / h, in GHz.
        EJ_J: Josephson energy, in J.
        Ic_A: Critical current, in A.
        LJ_H: Josephson inductance, in H.
        Rn_Ohm: Normal-state resistance, in ohm.
        Delta_ueV: Superconducting gap, in micro-eV (used with Rn_Ohm).

    Returns:
        Tuple (L_J in H, I_c in A, E_J in J).

    Raises:
        ValueError: If no input is given, or if Rn_Ohm is given without Delta_ueV.
    """
    phi0_2pi = PHI0 / (2 * np.pi)
    if LJ_H is not None:
        LJ = float(LJ_H)
        Ic = phi0_2pi / LJ
    elif Ic_A is not None:
        Ic = float(Ic_A)
        LJ = phi0_2pi / Ic
    elif EJ_J is not None or EJ_GHz is not None:
        EJ = float(EJ_J) if EJ_J is not None else float(EJ_GHz) * 1e9 * H_PLANCK
        LJ = phi0_2pi ** 2 / EJ
        Ic = phi0_2pi / LJ
    elif Rn_Ohm is not None:
        if Delta_ueV is None:
            raise ValueError("Delta_ueV is required together with Rn_Ohm")
        Ic = np.pi * float(Delta_ueV) * 1e-6 * E_CHARGE / (2 * E_CHARGE) / float(Rn_Ohm)
        LJ = phi0_2pi / Ic
    else:
        raise ValueError("give EJ_GHz, EJ_J, Ic_A, LJ_H or (Rn_Ohm, Delta_ueV)")
    return LJ, Ic, phi0_2pi * Ic


def effective_penetration_depth(lambda_L: float, thickness: float) -> float:
    """Compute the effective penetration depth Lambda = lambda * coth(d/lambda).

    For d << lambda, Lambda tends to lambda^2/d; for d >> lambda, to lambda. The
    corresponding Pearl length is 2*Lambda. Below d/lambda = 1e-6 the thin limit is
    returned.

    Args:
        lambda_L: London penetration depth lambda, in um (not zero).
        thickness: Film thickness d, in um (not zero).

    Returns:
        Lambda, in um.
    """
    x = thickness / lambda_L
    if x < 1e-6:
        return lambda_L / x
    return lambda_L / np.tanh(x)


# ----------------------------------------------------------------------
# Structures de maillage
# ----------------------------------------------------------------------
class Sheet:
    """A flat superconducting sheet meshed with triangles.

    Attributes:
        points: (N, 2) node coordinates, in um.
        triangles: (M, 3) node indices.
        z: Altitude of the sheet, in um.
        Lambda: (M,) effective penetration depth of each triangle, in um.
        name: Identifier.
    """

    def __init__(self, points, triangles, z=0.0, Lambda=0.1, name="sheet"):
        """Store the mesh of the sheet.

        Args:
            points: (N, 2) node coordinates, in um.
            triangles: (M, 3) node indices.
            z: Altitude, in um.
            Lambda: Effective penetration depth, in um. A scalar (homogeneous sheet) or
                one value per triangle (junctions, different materials).
            name: Identifier.

        Raises:
            ValueError: If Lambda is an array whose size is not the number of triangles.
        """
        self.points = np.asarray(points, dtype=float)
        self.triangles = np.asarray(triangles, dtype=int)
        self.z = float(z)
        Lambda = np.asarray(Lambda, dtype=float)
        # scalaire (feuille homogene) ou tableau par triangle (jonctions,
        # materiaux differents)
        if Lambda.ndim == 0:
            self.Lambda = np.full(len(self.triangles), float(Lambda))
        else:
            if len(Lambda) != len(self.triangles):
                raise ValueError("Lambda must be a scalar or an array of size n_tri")
            self.Lambda = Lambda
        self.name = name


class Assembly:
    """Concatenation of several sheets, with their geometric operators.

    Nodes and triangles are numbered globally, sheet after sheet. Sheets share no
    node: they are connected only through the contacts given to the solvers.

    Attributes:
        points: (n_nodes, 2) coordinates, um.
        triangles: (n_tri, 3) node indices, reoriented counter-clockwise.
        tri_z: (n_tri,) altitude, um.
        tri_Lambda: (n_tri,) penetration depth, um. A copy of the sheet values; it
            may be modified in place (junction inductances).
        area: (n_tri,) triangle area, um^2.
        centroid: (n_tri, 2), um.
        grad: (n_tri, 3, 2) gradients of the P1 shape functions, 1/um.
        node_area: (n_nodes,) one third of the area of the adjacent triangles, um^2.
        quad: (n_tri, 3, 2) quadrature points, um.
        h_tri: (n_tri,) triangle size sqrt(area), um.
        node_offset, tri_offset: First global index of each sheet.
        node_sheet, tri_sheet: Sheet index of each node and triangle.
    """

    def __init__(self, sheets):
        """Assemble the sheets.

        Args:
            sheets: Iterable of Sheet. A zero-area triangle gives a division by zero.
        """
        self.sheets = list(sheets)
        self._build()

    # ---------------- construction ----------------
    def _build(self):
        """Concatenate the sheets and compute the geometric quantities of the triangles."""
        pts, tris, zs, lam = [], [], [], []
        self.node_offset, self.tri_offset, self.node_sheet, self.tri_sheet = [], [], [], []
        n0 = t0 = 0
        for si, s in enumerate(self.sheets):
            self.node_offset.append(n0)
            self.tri_offset.append(t0)
            pts.append(s.points)
            tris.append(s.triangles + n0)
            zs.append(np.full(len(s.triangles), s.z))
            lam.append(s.Lambda)
            self.node_sheet.append(np.full(len(s.points), si))
            self.tri_sheet.append(np.full(len(s.triangles), si))
            n0 += len(s.points)
            t0 += len(s.triangles)
        self.points = np.vstack(pts)
        self.triangles = np.vstack(tris)
        self.tri_z = np.concatenate(zs)
        self.tri_Lambda = np.concatenate(lam)
        self.node_sheet = np.concatenate(self.node_sheet)
        self.tri_sheet = np.concatenate(self.tri_sheet)
        self.n_nodes = len(self.points)
        self.n_tri = len(self.triangles)

        p = self.points[self.triangles]          # (M,3,2)
        x0, y0 = p[:, 0, 0], p[:, 0, 1]
        x1, y1 = p[:, 1, 0], p[:, 1, 1]
        x2, y2 = p[:, 2, 0], p[:, 2, 1]
        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)   # 2*aire signee
        # orientation directe imposee
        flip = area2 < 0
        if np.any(flip):
            self.triangles[flip] = self.triangles[flip][:, [0, 2, 1]]
            p = self.points[self.triangles]
            x0, y0 = p[:, 0, 0], p[:, 0, 1]
            x1, y1 = p[:, 1, 0], p[:, 1, 1]
            x2, y2 = p[:, 2, 0], p[:, 2, 1]
            area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        self.area = 0.5 * area2
        self.centroid = p.mean(axis=1)

        # gradients des fonctions de forme P1 : (M,3,2)
        g = np.empty((self.n_tri, 3, 2))
        g[:, 0, 0] = (y1 - y2); g[:, 0, 1] = (x2 - x1)
        g[:, 1, 0] = (y2 - y0); g[:, 1, 1] = (x0 - x2)
        g[:, 2, 0] = (y0 - y1); g[:, 2, 1] = (x1 - x0)
        self.grad = g / area2[:, None, None]

        # aire nodale forfaitaire (pour repartir les injections)
        self.node_area = np.zeros(self.n_nodes)
        np.add.at(self.node_area, self.triangles.ravel(),
                  np.repeat(self.area / 3.0, 3))

        # points de quadrature a 3 points (barycentriques 2/3,1/6,1/6)
        bary = np.array([[2 / 3, 1 / 6, 1 / 6],
                         [1 / 6, 2 / 3, 1 / 6],
                         [1 / 6, 1 / 6, 2 / 3]])
        self.quad = np.einsum('qk,mkd->mqd', bary, p)          # (M,3,2)
        self.h_tri = np.sqrt(self.area)

    # ---------------- topologie ----------------
    def boundary_loops(self):
        """Find the contours of the mesh, i.e. the chains of edges used by one triangle.

        The chaining keeps one outgoing boundary edge per node, so a mesh in which two
        boundaries touch at a single node is not handled. Chains of fewer than three
        nodes are dropped.

        Returns:
            Tuple (loops, node_loop): loops is a list of ordered lists of node indices,
            node_loop an (n_nodes,) array giving the loop of each node, -1 for a node on
            no contour.
        """
        e = np.vstack([self.triangles[:, [0, 1]],
                       self.triangles[:, [1, 2]],
                       self.triangles[:, [2, 0]]])
        key = np.sort(e, axis=1)
        uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True,
                                   return_counts=True)
        bmask = cnt[inv] == 1
        bedges = e[bmask]                     # orientees (bord a gauche)
        nxt = {int(a): int(b) for a, b in bedges}
        node_loop = np.full(self.n_nodes, -1, dtype=int)
        loops = []
        visited = set()
        for a in nxt:
            if a in visited:
                continue
            loop, cur = [], a
            while cur not in visited:
                visited.add(cur)
                loop.append(cur)
                cur = nxt.get(cur, None)
                if cur is None:
                    break
            if len(loop) >= 3:
                for n in loop:
                    node_loop[n] = len(loops)
                loops.append(loop)
        return loops, node_loop

    def components(self):
        """Find the connected components of the mesh.

        Returns:
            Tuple (ncomp, labels): number of components and (n_nodes,) label of each
            node.
        """
        i = np.concatenate([self.triangles[:, 0], self.triangles[:, 1],
                            self.triangles[:, 2]])
        j = np.concatenate([self.triangles[:, 1], self.triangles[:, 2],
                            self.triangles[:, 0]])
        A = sp.coo_matrix((np.ones(len(i)), (i, j)),
                          shape=(self.n_nodes, self.n_nodes))
        ncomp, labels = sp.csgraph.connected_components(A, directed=False)
        return ncomp, labels

    def stiffness(self):
        """Build the P1 stiffness matrix Int grad(phi_i).grad(phi_j) dA.

        Returns:
            Sparse CSR matrix (n_nodes, n_nodes), dimensionless.
        """
        rows, cols, vals = [], [], []
        for a in range(3):
            for b in range(3):
                rows.append(self.triangles[:, a])
                cols.append(self.triangles[:, b])
                vals.append(np.einsum('md,md->m', self.grad[:, a],
                                      self.grad[:, b]) * self.area)
        return sp.coo_matrix((np.concatenate(vals),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.n_nodes, self.n_nodes)).tocsr()


# ----------------------------------------------------------------------
# Probleme resistif auxiliaire (construction des champs admissibles)
# ----------------------------------------------------------------------
def resistive_field(asm: Assembly, loads, merge_groups=None, K_stiff=None):
    """Compute a conservative current field carrying given nodal loads.

    It solves the resistive problem of unit sheet conductance, with the merged
    nodes at the same potential and one node per connected piece pinned to V = 0.

    Args:
        asm: Assembly.
        loads: (n_nodes,) current injected at each node, in A. The sum must be zero
            on each connected piece of the network after merging.
        merge_groups: Lists of nodes forced to the same potential (perfect contacts
            between sheets). Each group is assumed disjoint from the others: groups
            that share a node are not merged transitively.
        K_stiff: Stiffness matrix, to avoid rebuilding it.

    Returns:
        (n_tri, 2) sheet current K in A/um such that, weakly,
        Int grad(phi_i).K dA = -loads_i.

    Raises:
        ValueError: If the loads do not balance on a piece of metal that has no DC
            connection to the rest.
    """
    n = asm.n_nodes
    S = asm.stiffness() if K_stiff is None else K_stiff

    # application noeud -> ddl apres fusion
    dof = np.arange(n)
    if merge_groups:
        for grp in merge_groups:
            if len(grp) > 1:
                dof[np.asarray(grp, dtype=int)] = int(min(grp))
    uniq, dof = np.unique(dof, return_inverse=True)
    ndof = len(uniq)
    R = sp.coo_matrix((np.ones(n), (np.arange(n), dof)),
                      shape=(n, ndof)).tocsr()

    Sm = (R.T @ S @ R).tocsr()
    fm = R.T @ np.asarray(loads, dtype=float)

    # une contrainte de jauge par composante connexe du graphe fusionne
    ncomp, lab = sp.csgraph.connected_components(Sm, directed=False)
    resid = np.zeros(ncomp)
    np.add.at(resid, lab, fm)
    if np.max(np.abs(resid)) > 1e-9 * max(1.0, np.max(np.abs(fm))):
        bad = np.where(np.abs(resid) > 1e-9 * max(1.0, np.max(np.abs(fm))))[0]
        raise ValueError("unbalanced loads on a piece of metal not connected "
                         f"in DC to the rest (components {bad.tolist()}, "
                         f"residuals {resid[bad]}). A terminal lies on a piece "
                         "without return path, use solver.build_terminal_sets "
                         "to restrict the returns to the connected pads")

    Sm = Sm.tolil()
    pins = []
    for c in range(ncomp):
        k = int(np.argmax(lab == c))
        pins.append(k)
    for k in pins:
        Sm.rows[k] = [k]
        Sm.data[k] = [1.0]
        fm[k] = 0.0
    Sm = Sm.tocsc()
    Vm = spla.spsolve(Sm, fm)
    V = R @ Vm

    K = -np.einsum('mkd,mk->md', asm.grad, V[asm.triangles])
    return K


# ----------------------------------------------------------------------
# Noyau magnetique
# ----------------------------------------------------------------------
def _pair_kernel(asm: Assembly, rows):
    """Compute the block G[rows, :] of the kernel IntInt dA dA' / |r-r'| in 3D.

    Three-point quadrature per triangle off the diagonal; on the diagonal, the
    analytic value of the disk of equal area, (16*pi/3) a^3 with a = sqrt(A/pi)
    (the mean inverse distance between two points of a disk is 16/(3*pi*a)).
    The factor mu0/(4*pi) is not included.

    Args:
        asm: Assembly.
        rows: Triangle indices of the rows.

    Returns:
        Dense array (len(rows), n_tri), in um^3.
    """
    qi = asm.quad[rows]                     # (n,3,2)
    zi = asm.tri_z[rows]
    ai = asm.area[rows]
    qj = asm.quad                           # (M,3,2)
    zj = asm.tri_z
    aj = asm.area

    acc = np.zeros((len(rows), asm.n_tri))
    dz = zi[:, None] - zj[None, :]
    dz2 = dz * dz
    for p in range(3):
        for q in range(3):
            dx = qi[:, p, 0][:, None] - qj[None, :, q, 0]
            dy = qi[:, p, 1][:, None] - qj[None, :, q, 1]
            d2 = dx * dx + dy * dy + dz2
            np.maximum(d2, 1e-24, out=d2)
            acc += 1.0 / np.sqrt(d2)
    G = (ai[:, None] * aj[None, :]) * (acc / 9.0)

    # diagonale
    diag = (16.0 * np.pi / 3.0) * (asm.area[rows] / np.pi) ** 1.5
    G[np.arange(len(rows)), rows] = diag
    return G


def assemble_reduced_system(asm: Assembly, C, B, kseed, chunk=192,
                            progress=False):
    """Assemble the reduced quadratic form of the energy (dense).

    The energy is E(x) = const + b.x + x.H.x/2 with K = kseed + C g + B alpha and
    x = (g, alpha).

    Args:
        asm: Assembly.
        C: Pair (Cx, Cy) of sparse (n_tri, ndof) matrices, the z x grad(g) part.
        B: (n_tri, 2, nloop) bridge loop fields, in A/um per A.
        kseed: (n_tri, 2) seed field, in A/um.
        chunk: Number of kernel rows computed at once (memory against speed).
        progress: Print the progress.

    Returns:
        Tuple (H, b) of sizes (ndof+nloop, ndof+nloop) and (ndof+nloop,). H is
        symmetrised. Memory and time grow as ndof^2 and n_tri^2.
    """
    ndof = C[0].shape[1]
    nloop = B.shape[2] if B is not None and B.size else 0
    ntot = ndof + nloop
    H = np.zeros((ntot, ntot))
    b = np.zeros(ntot)

    Cx, Cy = C[0].tocsr(), C[1].tocsr()
    Bx = B[:, 0, :] if nloop else np.zeros((asm.n_tri, 0))
    By = B[:, 1, :] if nloop else np.zeros((asm.n_tri, 0))

    # --- terme cinetique (diagonal en triangles) ---
    w = MU0 * asm.tri_Lambda * asm.area
    Wx = sp.diags(w) @ Cx
    Wy = sp.diags(w) @ Cy
    H[:ndof, :ndof] += (Cx.T @ Wx + Cy.T @ Wy).toarray()
    if nloop:
        Hdl = Bx.T @ Wx + By.T @ Wy           # (nloop, ndof)
        H[ndof:, :ndof] += Hdl
        H[:ndof, ndof:] += Hdl.T
        H[ndof:, ndof:] += (Bx * w[:, None]).T @ Bx + (By * w[:, None]).T @ By
    b[:ndof] += Cx.T @ (w * kseed[:, 0]) + Cy.T @ (w * kseed[:, 1])
    if nloop:
        b[ndof:] += Bx.T @ (w * kseed[:, 0]) + By.T @ (w * kseed[:, 1])

    # --- terme magnetique (dense) ---
    c = MU0 / (4.0 * np.pi)
    nT = asm.n_tri
    for s in range(0, nT, chunk):
        rows = np.arange(s, min(s + chunk, nT))
        G = _pair_kernel(asm, rows) * c
        GCx = G @ Cx          # (n, ndof) dense
        GCy = G @ Cy
        H[:ndof, :ndof] += Cx[rows].T @ GCx + Cy[rows].T @ GCy
        b[:ndof] += Cx[rows].T @ (G @ kseed[:, 0]) + \
                    Cy[rows].T @ (G @ kseed[:, 1])
        if nloop:
            GBx, GBy = G @ Bx, G @ By
            Hdl = Bx[rows].T @ GCx + By[rows].T @ GCy
            H[ndof:, :ndof] += Hdl
            H[:ndof, ndof:] += (Cx[rows].T @ GBx + Cy[rows].T @ GBy)
            H[ndof:, ndof:] += Bx[rows].T @ GBx + By[rows].T @ GBy
            b[ndof:] += Bx[rows].T @ (G @ kseed[:, 0]) + \
                        By[rows].T @ (G @ kseed[:, 1])
        if progress and (s // chunk) % 10 == 0:
            print(f"    kernel {s}/{nT}", flush=True)

    H = 0.5 * (H + H.T)
    return H, b


# ----------------------------------------------------------------------
# Operateur z x grad(g) et reduction des degres de liberte
# ----------------------------------------------------------------------
def stream_operator(asm: Assembly, node_dof, ndof):
    """Build the sparse matrices Cx, Cy such that K = [Cx, Cy] @ g_dof.

    K = z x grad(g) = (-dg/dy, dg/dx). g is then in A and K in A/um.

    Args:
        asm: Assembly.
        node_dof: (n_nodes,) degree of freedom of each node, -1 where g = 0.
        ndof: Number of degrees of freedom.

    Returns:
        Tuple (Cx, Cy) of CSR matrices (n_tri, ndof), in 1/um.
    """
    rows = np.repeat(np.arange(asm.n_tri), 3)
    cols = node_dof[asm.triangles].ravel()
    gx = asm.grad[:, :, 0].ravel()
    gy = asm.grad[:, :, 1].ravel()
    keep = cols >= 0
    Cx = sp.coo_matrix((-gy[keep], (rows[keep], cols[keep])),
                       shape=(asm.n_tri, ndof)).tocsr()
    Cy = sp.coo_matrix((gx[keep], (rows[keep], cols[keep])),
                       shape=(asm.n_tri, ndof)).tocsr()
    return Cx, Cy


def build_dof_map(asm: Assembly):
    """Number the degrees of freedom of the stream function.

    Interior nodes have one degree of freedom each. Each contour has a single
    shared one (g is constant on a boundary). The outer contour of each connected
    component (the contour of largest area) is eliminated (g = 0).

    Args:
        asm: Assembly. Every node must belong to a triangle, else the reduced
            system is singular.

    Returns:
        Tuple (node_dof, ndof, hole_dofs, loops). hole_dofs is a list of
        (degree of freedom, contour index) for the holes, used to impose the number
        of fluxoids. The contour index is the position in loops, which depends on
        the mesh.
    """
    loops, node_loop = asm.boundary_loops()
    ncomp, lab = asm.components()

    # aire algebrique de chaque contour -> identification du bord exterieur
    loop_area, loop_comp = [], []
    for lp in loops:
        p = asm.points[lp]
        a = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                         - np.roll(p[:, 0], -1) * p[:, 1])
        loop_area.append(a)
        loop_comp.append(lab[lp[0]])
    loop_area = np.array(loop_area)
    loop_comp = np.array(loop_comp)

    outer = set()
    for c in range(ncomp):
        idx = np.where(loop_comp == c)[0]
        if len(idx):
            outer.add(int(idx[np.argmax(np.abs(loop_area[idx]))]))

    node_dof = np.full(asm.n_nodes, -1, dtype=int)
    counter = 0
    loop_dof = {}
    for li in range(len(loops)):
        if li in outer:
            continue
        loop_dof[li] = counter
        counter += 1
    for n in range(asm.n_nodes):
        li = node_loop[n]
        if li < 0:
            node_dof[n] = counter
            counter += 1
        elif li in loop_dof:
            node_dof[n] = loop_dof[li]
        else:
            node_dof[n] = -1                 # jauge g = 0
    hole_dofs = [(loop_dof[li], li) for li in loop_dof]
    return node_dof, counter, hole_dofs, loops


# ----------------------------------------------------------------------
# Potentiel vecteur et flux
# ----------------------------------------------------------------------
def vector_potential(asm: Assembly, K, pts, z=0.0, near=3.0):
    """Compute A(r) = (mu0/4pi) * Sum_T A_T * K_T / |r - r_T|.

    Triangles closer than near*h_T to a point are treated with the three-point
    quadrature, the others with their centroid. Bridge pillars are not included
    (their current is vertical).

    Args:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        pts: (P, 2) evaluation points, in um.
        z: Altitude of the points, in um, a scalar or (P,).
        near: Refinement distance, in units of the triangle size.

    Returns:
        (P, 2) in-plane vector potential, in Wb/um.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    if z.size == 1:
        z = np.full(len(pts), z[0])
    out = np.zeros((len(pts), 2))
    c = MU0 / (4.0 * np.pi)
    KA = K * asm.area[:, None]

    block = max(1, int(4e6 / max(asm.n_tri, 1)))
    for s in range(0, len(pts), block):
        P = pts[s:s + block]
        Z = z[s:s + block]
        dx = P[:, None, 0] - asm.centroid[None, :, 0]
        dy = P[:, None, 1] - asm.centroid[None, :, 1]
        dz = Z[:, None] - asm.tri_z[None, :]
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        inv = 1.0 / np.maximum(d, 1e-9)
        # raffinement au voisinage
        close = d < near * asm.h_tri[None, :]
        if np.any(close):
            ii, jj = np.nonzero(close)
            qx = asm.quad[jj, :, 0]
            qy = asm.quad[jj, :, 1]
            ddx = P[ii, 0][:, None] - qx
            ddy = P[ii, 1][:, None] - qy
            ddz = (Z[ii] - asm.tri_z[jj])[:, None]
            dd = np.sqrt(ddx ** 2 + ddy ** 2 + ddz ** 2)
            inv[ii, jj] = np.mean(1.0 / np.maximum(dd, 1e-9), axis=1)
        out[s:s + block, 0] = c * (inv @ KA[:, 0])
        out[s:s + block, 1] = c * (inv @ KA[:, 1])
    return out


def uniform_field_vector_potential(pts, Bz, center=(0.0, 0.0)):
    """Vector potential of a uniform field B_ext = Bz z, in the symmetric gauge.

        A_ext(r) = (Bz / 2) z x (r - r_c) = (Bz / 2) (-(y - y_c), x - x_c, 0)

    A_ext has no z component, so it does not couple to the vertical pillar
    currents, and curl A_ext = Bz z. The response of the film does not depend on
    r_c (gauge invariance, see external_field_drive).

    Args:
        pts: (P, 2) points, in um.
        Bz: Field, in Wb/um^2, i.e. tesla * 1e-12.
        center: Gauge centre r_c, in um.

    Returns:
        (P, 2) vector potential, in Wb/um.
    """
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    cx, cy = float(center[0]), float(center[1])
    return 0.5 * float(Bz) * np.column_stack([-(p[:, 1] - cy), p[:, 0] - cx])


def external_field_drive(asm: Assembly, Bz, center=None, contacts=()):
    """Linear term of the energy in a uniform perpendicular field.

    In the field B_ext = Bz z the functional minimised becomes

        G[K] = E[K] + Int K . A_ext dA ,

    whose stationarity gives mu0 Lambda K + A_K + A_ext = -(hbar/2e) grad theta,
    and whose fluxoid condition around each hole contains A_ext. With K constant
    per triangle and A_ext linear, the integral is exactly
    Sum_T A_T K_T . A_ext(c_T), c_T being the centroid. The returned array
    a (n_tri, 2), a_T = A_T A_ext(c_T) in Wb.um, is that coefficient.

    Gauge. Changing r_c adds grad(chi) to A_ext with chi(x, y) independent of z.
    For K = z x grad(g) with g constant on each contour,
    Int (z x grad g).grad(chi) dA = Sum_contours g_c Oint grad(chi).dl = 0.
    A bridge loop closes through vertical pillars, along which d chi/dz = 0.

    Contacts (bridge feet). On the mesh, the current of pillar k leaves the plane
    at the centroid p_k of the contact nodes of the plane and enters the bridge at
    the centroid b_k of the contact nodes of the bridge. On a contact line the two
    are the same point. When a foot is one node (Contact without weights), the
    centroids are weighted by the node areas (solver._node_loads) and p_k != b_k in
    general. The loop is closed exactly by the straight segment p_k -> b_k carried
    by the upward pillar current I_k = D_k . K (solver.contact_current_operator),
    which adds the term

        Sum_k I_k A_ext((p_k + b_k)/2) . (b_k - p_k)

    to G. For a uniform field chi is linear, the weak form of the loop fields is
    exact on linear functions, and the total is then exactly independent of r_c.
    Without this term a bridge far from r_c would receive a spurious drive
    proportional to abs(r_c - p_k) * abs(b_k - p_k).

    Args:
        asm: Assembly.
        Bz: Field, in Wb/um^2 (tesla * 1e-12).
        center: Gauge centre r_c, in um. Default: centre of the bounding box.
        contacts: Sequence of solver.Contact (bridge feet).

    Returns:
        (n_tri, 2) array a_T, in Wb.um, to pass as `drive` to the solvers.
    """
    if center is None:
        lo, hi = asm.points.min(axis=0), asm.points.max(axis=0)
        center = 0.5 * (lo + hi)
    A = uniform_field_vector_potential(asm.centroid, Bz, center)
    a = asm.area[:, None] * A
    if contacts:
        try:
            from .solver import contact_current_operator
        except ImportError:
            from solver import contact_current_operator
        Dx, Dy = contact_current_operator(asm, contacts)
        c = np.zeros(len(contacts))
        for k, ct in enumerate(contacts):
            weights = getattr(ct, 'weights', None)

            def cen(nd):
                """Centroid of a set of nodes, weighted as the loads of the contact.

                Args:
                    nd: Node indices.

                Returns:
                    (2,) position, in um.
                """
                w = asm.node_area[nd] if weights is None else weights
                return (w[:, None] * asm.points[nd]).sum(axis=0) / w.sum()
            p, b = cen(ct.nodes_a), cen(ct.nodes_b)
            Am = uniform_field_vector_potential(0.5 * (p + b), Bz, center)[0]
            c[k] = float(Am @ (b - p))
        a[:, 0] += Dx.T @ c
        a[:, 1] += Dy.T @ c
    return a


def magnetic_moment_z(asm: Assembly, K, center=(0.0, 0.0)):
    """Compute m_z = (1/2) Int (r - r_c) x K . z dA.

    The result is independent of r_c when the net current injected into the film is
    zero, which is the case in the field response. Int K . A_ext dA = Bz m_z, so at
    the minimum of G (linear response, no injection) Bz m_z = -2 E.

    Args:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        center: r_c, in um.

    Returns:
        m_z, in A.um^2 (1e-12 A.m^2). Pillar closure segments are not included.
    """
    c = asm.centroid - np.asarray(center, dtype=float)[None, :]
    return 0.5 * float(np.sum(asm.area * (c[:, 0] * K[:, 1] - c[:, 1] * K[:, 0])))


def flux_through_polygon(asm: Assembly, K, ring, z=0.0, seg=None):
    """Compute the flux Phi = contour integral of A.dl over a closed polygon.

    The sign follows the orientation of the ring (counter-clockwise gives the flux
    along +z). Only one ring is integrated: holes must be subtracted by the caller.

    Args:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        ring: (N, 2) polygon vertices, in um, closed or not.
        z: Altitude of the polygon, in um.
        seg: Largest length of an integration segment, in um. Default: median
            triangle size.

    Returns:
        Flux, in Wb.
    """
    ring = np.asarray(ring, dtype=float)
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    P = np.vstack([ring, ring[:1]])
    if seg is None:
        seg = float(np.median(asm.h_tri))
    mids, tans = [], []
    for a, b in zip(P[:-1], P[1:]):
        L = np.linalg.norm(b - a)
        n = max(1, int(np.ceil(L / seg)))
        t = (np.arange(n) + 0.5) / n
        mids.append(a + t[:, None] * (b - a))
        tans.append(np.tile((b - a) / n, (n, 1)))
    mids = np.vstack(mids)
    tans = np.vstack(tans)
    A = vector_potential(asm, K, mids, z=z)
    return float(np.sum(A * tans))
