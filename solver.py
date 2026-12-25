"""Assembly of the complete physical problem and its dense resolution.

Lengths are in um, currents in A, fluxes in Wb, inductances in H and energies
in J. The iterative (FFT) solver is in fast.py.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

try:
    from .core import (Assembly, MU0, PHI0, resistive_field, stream_operator,
                       build_dof_map, assemble_reduced_system,
                       vector_potential, flux_through_polygon)
except ImportError:                      # fichiers a plat, sans package
    from core import (Assembly, MU0, PHI0, resistive_field, stream_operator,
                      build_dof_map, assemble_reduced_system,
                      vector_potential, flux_through_polygon)


class Contact:
    """Perfect vertical contact between two sheets (airbridge foot, via).

    Without weights, the two node sets are areas and the contact is one single
    node of the network: a current crosses the whole area at no energy cost, so
    the planar current inside the area is lost.

    With weights, the contact is a line: nodes_a[i] and nodes_b[i] are the same
    point of the plane, on the edge of each sheet. The current that climbs at each
    point of the line is then an unknown of the problem (see current_basis).

    Attributes:
        nodes_a: Global node indices of the lower sheet.
        nodes_b: Global node indices of the upper sheet.
        name: Identifier.
        weights: Share of each node in the current of the loop fields, or None.
        free: Positions, in nodes_a, of the nodes where the stream function
            passes from one sheet to the other.
        beyond: Triangles of the lower sheet on the other side of the line, when
            this sheet goes on under the bridge (a junction).
    """

    def __init__(self, nodes_a, nodes_b, name="", weights=None, free=(), beyond=()):
        """Store the two node sets of the contact.

        Args:
            nodes_a: Global node indices of the lower sheet.
            nodes_b: Global node indices of the upper sheet.
            name: Identifier.
            weights: Length of line carried by each node, for a line contact.
            free: Positions of the nodes of the line that get an unknown: all but
                the two ends of an open line, all but one of a closed line.
            beyond: Global indices of the triangles of the lower sheet that touch
                the line from the side of the raised part.

        Raises:
            ValueError: If the two sides of a line contact do not match.
        """
        self.nodes_a = np.asarray(nodes_a, dtype=int)
        self.nodes_b = np.asarray(nodes_b, dtype=int)
        self.name = name
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        self.free = np.asarray(free, dtype=int)
        self.beyond = np.asarray(beyond, dtype=int)
        if self.weights is not None and not (
                len(self.nodes_a) == len(self.nodes_b) == len(self.weights)):
            raise ValueError("a line contact needs one node of each sheet and "
                             "one weight per point")


class Terminal:
    """Terminal where current is injected into, or extracted from, the film.

    Attributes:
        nodes: Global node indices covered by the contact pad.
        current: Algebraic current injected into the film, in A.
        name: Identifier.
    """

    def __init__(self, nodes, current, name=""):
        """Store the nodes and the current of the terminal.

        Args:
            nodes: Global node indices covered by the contact pad.
            current: Current injected into the film, in A (negative if extracted).
            name: Identifier.
        """
        self.nodes = np.asarray(nodes, dtype=int)
        self.current = float(current)
        self.name = name


# ----------------------------------------------------------------------
def dc_clusters(asm: Assembly, contacts=()):
    """Label the galvanic (DC) cluster of every node.

    Two nodes belong to the same cluster when a path joins them through the
    triangles of any sheet or through a vertical contact (bridge foot). For
    contacts that share no node this is the same merging as in resistive_field, so
    the clusters are the connected pieces on which the loads must balance.

    Args:
        asm: Assembly.
        contacts: Sequence of Contact.

    Returns:
        (n_nodes,) array of cluster labels.
    """
    from scipy.sparse.csgraph import connected_components
    ncomp, lab = asm.components()
    u, v = [], []
    for c in contacts:
        nd = np.concatenate([c.nodes_a, c.nodes_b])
        if len(nd) > 1:
            u.append(np.full(len(nd) - 1, lab[nd[0]]))
            v.append(lab[nd[1:]])
    if not u:
        return lab
    u, v = np.concatenate(u), np.concatenate(v)
    A = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(ncomp, ncomp))
    _, clab = connected_components(A, directed=False)
    return clab[lab]


def build_terminal_sets(asm: Assembly, source_nodes, ground_nodes, current,
                        conductances=None, contacts=(), source_names=None,
                        verbose=True):
    """Build one terminal set per injection polygon, with its own ground returns.

    The returns are restricted to the pads connected in DC to the polygon. In the
    DC regime the film is equipotential on each galvanic cluster. The pads k of the
    cluster C that contains source j are all at the potential V_C, hence
    I_k = G_k V_C and

        I_k = I G_k / sum_{l in C} G_l    for k in C,
        I_k = 0                           otherwise.

    A pad lying on a cluster without injection carries no net DC current. If a pad
    overlaps several clusters, only its part on the cluster of the source is used.

    Args:
        asm: Assembly.
        source_nodes: One array of global node indices per injection polygon.
        ground_nodes: One array of global node indices per ground pad.
        current: Injected current I, in A.
        conductances: 1/R_k of the pads (only their ratios matter). Default: all
            equal.
        contacts: Sequence of Contact.
        source_names: Names of the sources, default S0, S1, ...
        verbose: Print warnings about split or unconnected pads.

    Returns:
        Tuple (terminal_sets, shares): terminal_sets[j] is a list of Terminal (the
        source first, then its returns) and shares an (n_sources, n_ground) array of
        the fraction of I returned by each pad.

    Raises:
        ValueError: If the number of conductances is wrong, if a source overlaps
            several disconnected pieces of metal, or if no ground pad is connected
            to a source.
    """
    ng = len(ground_nodes)
    G = np.ones(ng) if conductances is None else \
        np.asarray(conductances, dtype=float)
    if len(G) != ng:
        raise ValueError("one conductance per ground pad is required")
    names = list(source_names) if source_names is not None else \
        [f"S{j}" for j in range(len(source_nodes))]
    clus = dc_clusters(asm, contacts)
    gcl = [np.unique(clus[np.asarray(n, dtype=int)]) for n in ground_nodes]
    if verbose:
        for k, c in enumerate(gcl):
            if len(c) > 1:
                print(f"  warning: ground pad gnd{k} overlaps {len(c)} pieces "
                      "of metal that are not connected in DC, each source "
                      "uses only the part on its own piece")
    terminal_sets = []
    shares = np.zeros((len(source_nodes), ng))
    for j, (nd, nm) in enumerate(zip(source_nodes, names)):
        nd = np.asarray(nd, dtype=int)
        cs = np.unique(clus[nd])
        if len(cs) != 1:
            raise ValueError(f"injection polygon '{nm}' overlaps {len(cs)} "
                             "pieces of metal that are not connected in DC, "
                             "the split of the injected current between them "
                             "is undefined")
        c = cs[0]
        sel = [k for k in range(ng) if np.any(gcl[k] == c)]
        if not sel:
            raise ValueError(f"no ground pad is connected in DC to injection "
                             f"polygon '{nm}', the current has no return path")
        sel = np.array(sel, dtype=int)
        shares[j, sel] = G[sel] / G[sel].sum()
        terms = [Terminal(nd, current, nm)]
        for k in sel:
            gk = np.asarray(ground_nodes[k], dtype=int)
            terms.append(Terminal(gk[clus[gk] == c], -current * shares[j, k],
                                  f"gnd{k}"))
        terminal_sets.append(terms)
        if verbose and len(sel) < ng:
            off = [f"gnd{k}" for k in range(ng) if k not in sel]
            print(f"  source {nm}: {len(sel)} ground pad(s) connected in DC, "
                  f"no return current through {', '.join(off)}")
    return terminal_sets, shares


# ----------------------------------------------------------------------
def contact_current_operator(asm: Assembly, contacts):
    """Build the operator giving the upward current of each contact from K.

        I_k = Dx[k] . K_x + Dy[k] . K_y = Sum_{i in nodes_a} Int grad(phi_i).K dA

    This is the weak divergence of K on the lower sheet, summed over the nodes of
    the contact. The field z x grad(g) being divergence free and tangent to the edges,
    this functional depends only on the seed and on the loop fields, and is exactly
    +-1 on the loop field of a cycle through the contact. A terminal that covers
    nodes of nodes_a adds its injected current to the value.

    For a line contact the sum is taken on the upper sheet, with the opposite sign.
    The value is the same, and a terminal on the film does not change it.

    Args:
        asm: Assembly.
        contacts: Sequence of Contact.

    Returns:
        Tuple (Dx, Dy) of sparse matrices (n_contacts, n_tri), in um.
    """
    rows, cols, vx, vy = [], [], [], []
    for k, c in enumerate(contacts):
        mask = np.zeros(asm.n_nodes, dtype=bool)
        side, sign = (c.nodes_a, 1.0) if c.weights is None else (c.nodes_b, -1.0)
        mask[side] = True
        for a in range(3):
            t = np.where(mask[asm.triangles[:, a]])[0]
            rows.append(np.full(len(t), k))
            cols.append(t)
            vx.append(sign * asm.grad[t, a, 0] * asm.area[t])
            vy.append(sign * asm.grad[t, a, 1] * asm.area[t])
    n = len(contacts)
    if n == 0:
        z = sp.csr_matrix((0, asm.n_tri))
        return z, z
    r, c_ = np.concatenate(rows), np.concatenate(cols)
    Dx = sp.coo_matrix((np.concatenate(vx), (r, c_)), shape=(n, asm.n_tri)).tocsr()
    Dy = sp.coo_matrix((np.concatenate(vy), (r, c_)), shape=(n, asm.n_tri)).tocsr()
    return Dx, Dy


def contact_currents(asm: Assembly, K, contacts):
    """Compute the upward current of each pillar for a current distribution.

    Args:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        contacts: Sequence of Contact.

    Returns:
        (n_contacts,) currents, in A.
    """
    Dx, Dy = contact_current_operator(asm, contacts)
    return Dx @ K[:, 0] + Dy @ K[:, 1]


def _pillar_block(pillar_L, contacts):
    """Validate the pillar inductance matrix.

    Args:
        pillar_L: (n_contacts, n_contacts) matrix in H, or None.
        contacts: Sequence of Contact.

    Returns:
        The matrix as an array, or None when the pillar term is absent (no matrix,
        no contact or all zeros).

    Raises:
        ValueError: If the shape is wrong.
    """
    if pillar_L is None or len(contacts) == 0:
        return None
    L = np.asarray(pillar_L, dtype=float)
    if L.shape != (len(contacts), len(contacts)):
        raise ValueError("pillar_L must be (n_contacts, n_contacts)")
    if not np.any(L):
        return None
    return L


# ----------------------------------------------------------------------
def _node_loads(asm: Assembly, nodes, total, profile="uniform"):
    """Distribute a total current over a set of nodes.

    Args:
        asm: Assembly.
        nodes: Global node indices.
        total: Total current, in A.
        profile: "uniform" weights each node by its area (uniform current density);
            any other value gives the same current to each node.

    Returns:
        (n_nodes,) nodal loads, in A.

    Raises:
        ValueError: If the node set is empty.
    """
    f = np.zeros(asm.n_nodes)
    if len(nodes) == 0:
        raise ValueError("empty terminal, no mesh node inside the contact region")
    if profile == "uniform":
        w = asm.node_area[nodes]
    else:
        w = np.ones(len(nodes))
    f[nodes] = total * w / w.sum()
    return f


def _contact_loads(asm: Assembly, contact, nodes, total):
    """Distribute the current of a contact over the nodes of one of its sides.

    Args:
        asm: Assembly.
        contact: Contact.
        nodes: contact.nodes_a or contact.nodes_b.
        total: Total current, in A.

    Returns:
        (n_nodes,) nodal loads, in A: by length along a line contact, by node area
        over an area contact.
    """
    if contact.weights is None:
        return _node_loads(asm, nodes, total, "uniform")
    f = np.zeros(asm.n_nodes)
    f[nodes] = total * contact.weights / contact.weights.sum()
    return f


def merge_groups(contacts):
    """List the nodes that the contacts hold at the same potential.

    Args:
        contacts: Sequence of Contact.

    Returns:
        List of node arrays: one group for an area contact, one pair of nodes per
        point for a line contact. One group for a whole line would let the current
        slide along it at no energy cost.
    """
    out = []
    for c in contacts:
        if c.weights is None:
            out.append(np.concatenate([c.nodes_a, c.nodes_b]))
        else:
            out.extend(np.column_stack([c.nodes_a, c.nodes_b]))
    return out


def current_basis(asm: Assembly, contacts=()):
    """Build the stream-function unknowns, line contacts included.

    Each interior node of a line contact gets one unknown h. It adds the same hat
    function to the stream function of the two sheets, so the current that leaves
    the lower sheet at a point of the line enters the upper sheet at the same
    point: the two sheets behave as one film folded along the line.

    Where a junction continues the lower sheet under the bridge, three sheets meet
    on the line. The hat function is then left out of the triangles of the
    junction (Contact.beyond), and the ordinary unknown of the node carries the
    current that enters the junction.

    Args:
        asm: Assembly.
        contacts: Sequence of Contact.

    Returns:
        Tuple (node_dof, ndof, hole_dofs, loops, Cx, Cy), as build_dof_map and
        stream_operator. The unknowns of the line contacts come last.
    """
    node_dof, ndof, hole_dofs, loops = build_dof_map(asm)
    Cx, Cy = stream_operator(asm, node_dof, ndof)
    pairs = [np.column_stack([c.nodes_a[c.free], c.nodes_b[c.free]])
             for c in contacts if len(c.free)]
    if pairs:
        pairs = np.vstack(pairs)
        n = len(pairs)
        P = sp.csr_matrix((np.ones(2 * n), (pairs.T.ravel(), np.tile(np.arange(n), 2))),
                          shape=(asm.n_nodes, n))
        Fx, Fy = stream_operator(asm, np.arange(asm.n_nodes), asm.n_nodes)
        keep = np.ones(asm.n_tri)
        for c in contacts:
            keep[c.beyond] = 0.0
        Fx, Fy = sp.diags(keep) @ Fx, sp.diags(keep) @ Fy
        Cx = sp.hstack([Cx, Fx @ P]).tocsr()
        Cy = sp.hstack([Cy, Fy @ P]).tocsr()
        ndof += n
    return node_dof, ndof, hole_dofs, loops, Cx, Cy


def _fundamental_cycles(n_patch, edges):
    """Find the fundamental cycles of a multigraph.

    Args:
        n_patch: Number of vertices.
        edges: List of (u, v).

    Returns:
        List of cycles, each a list of (edge index, sign), the sign being +1 when
        the edge is followed from u to v.
    """
    parent = list(range(n_patch))

    def find(a):
        """Root of vertex a in the union-find forest, with path halving.

        Args:
            a: Vertex index.

        Returns:
            Index of the root.
        """
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree, extra = [], []
    for k, (u, v) in enumerate(edges):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            tree.append(k)
        else:
            extra.append(k)

    # adjacence de l'arbre couvrant
    adj = {i: [] for i in range(n_patch)}
    for k in tree:
        u, v = edges[k]
        adj[u].append((v, k, +1))
        adj[v].append((u, k, -1))

    def path(u, v):
        """Find the path from u to v in the spanning forest.

        Args:
            u: Start vertex.
            v: End vertex.

        Returns:
            List of (edge index, sign), or None if u and v are not connected.
        """
        prev = {u: None}
        stack = [u]
        while stack:
            a = stack.pop()
            if a == v:
                break
            for b, k, s in adj[a]:
                if b not in prev:
                    prev[b] = (a, k, s)
                    stack.append(b)
        if v not in prev:
            return None
        out, cur = [], v
        while prev[cur] is not None:
            a, k, s = prev[cur]
            out.append((k, s))
            cur = a
        return out[::-1]

    cycles = []
    for k in extra:
        u, v = edges[k]
        p = path(v, u)
        if p is None:
            continue
        cycles.append([(k, +1)] + p)
    return cycles


# ----------------------------------------------------------------------
class Solution:
    """Result of a solve.

    Attributes:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        energy: Energy in J. From solve_currents_fast it is the self energy
            (kinetic + magnetic + pillars). From solve_currents it lacks the
            constant term of the seed field; use total_energy instead.
        info: Dictionary of solver data (node_dof, loops, hole_dofs, g, alpha,
            kseed, cycles, fluxoids, and, when relevant, contact_currents and
            drive_energy).
    """
    def __init__(self, asm, K, energy, info):
        """Store the result of a solve.

        Args:
            asm: Assembly.
            K: (n_tri, 2) sheet current, in A/um.
            energy: Energy, in J.
            info: Dictionary of solver data.
        """
        self.asm = asm
        self.K = K
        self.energy = energy
        self.info = info

    def sheet_current_magnitude(self):
        """Magnitude of the sheet current on each triangle.

        Returns:
            (n_tri,) values of the norm of K, in A/um.
        """
        return np.linalg.norm(self.K, axis=1)

    def current_density(self, thickness):
        """Compute the current density averaged over the thickness, J = K / d.

        Args:
            thickness: Film thickness d, in um.

        Returns:
            (n_tri, 2) current density, in A/um^2.
        """
        return self.K / thickness


def solve_currents(asm: Assembly, terminals, contacts=(), fluxoid=None,
                   terminal_profile="uniform", chunk=192, pillar_L=None,
                   drive=None, verbose=True):
    """Minimise the energy under the constraints, with a dense direct solve.

    Memory grows as the square of the number of unknowns: small meshes only.

    Args:
        asm: Assembly.
        terminals: List of Terminal whose currents sum to zero. May be empty.
        contacts: Sequence of Contact.
        fluxoid: Dictionary {contour index of a hole: n} imposing
            Int (mu0*Lambda*K + A).dl = n*Phi0. Default n = 0 everywhere (zero-field
            cooldown, no trapped flux). The contour of a hole runs clockwise: n = +1
            gives a flux along -z.
        terminal_profile: Current profile of the terminals, see _node_loads.
        chunk: Number of kernel rows computed at once.
        pillar_L: (n_contacts, n_contacts) self and mutual inductances of the
            vertical pillars, in H. Adds (1/2) I^T L I to the energy, I_k being the
            current in contact k.
        drive: (n_tri, 2) linear term a_T of the energy, G = E + Sum_T a_T.K_T, in
            Wb.um, see core.external_field_drive (uniform applied field). The work
            term Sum a.K is stored in info['drive_energy'].
        verbose: Print the problem size and the progress.

    Returns:
        Solution. Its energy attribute omits the constant energy of the seed field,
        so it is not the total energy: call total_energy on Solution.K.

    Raises:
        ValueError: If the terminal currents do not sum to zero, if pillar_L has a
            wrong shape, or from resistive_field.
    """
    # ------------------------------------------------- champ d'amorcage
    loads = np.zeros(asm.n_nodes)
    for t in terminals:
        loads += _node_loads(asm, t.nodes, t.current, terminal_profile)
    if abs(loads.sum()) > 1e-12 * max(1.0, np.abs(loads).sum()):
        raise ValueError("terminal currents do not sum to zero")

    merge = merge_groups(contacts)
    S = asm.stiffness()
    if np.any(loads):
        kseed = resistive_field(asm, loads, merge_groups=merge, K_stiff=S)
    else:
        kseed = np.zeros((asm.n_tri, 2))     # no injection (field response)

    # ------------------------------------------------- boucles de ponts
    ncomp, lab = asm.components()
    edges = [(int(lab[c.nodes_a[0]]), int(lab[c.nodes_b[0]])) for c in contacts]
    cycles = _fundamental_cycles(ncomp, edges) if contacts else []
    B = np.zeros((asm.n_tri, 2, len(cycles)))
    for ci, cyc in enumerate(cycles):
        f = np.zeros(asm.n_nodes)
        for k, s in cyc:
            c = contacts[k]
            f -= _contact_loads(asm, c, c.nodes_a, s)
            f += _contact_loads(asm, c, c.nodes_b, s)
        B[:, :, ci] = resistive_field(asm, f, merge_groups=None, K_stiff=S)

    # ------------------------------------------------- degres de liberte
    node_dof, ndof, hole_dofs, loops, Cx, Cy = current_basis(asm, contacts)
    if verbose:
        print(f"  {asm.n_tri} triangles, {ndof} stream-function dofs, "
              f"{len(hole_dofs)} holes, {len(cycles)} bridge loop(s)")

    H, b = assemble_reduced_system(asm, (Cx, Cy), B, kseed, chunk=chunk,
                                   progress=verbose)

    # ------------------------------------------------- piliers
    # I = I_seed + R x,  E_pil = (1/2) I^T L I  ->  H += R^T L R, b += R^T L I_seed
    Lp = _pillar_block(pillar_L, contacts)
    if Lp is not None:
        Dx, Dy = contact_current_operator(asm, contacts)
        R = np.hstack([(Dx @ Cx + Dy @ Cy).toarray(),
                       Dx @ B[:, 0, :] + Dy @ B[:, 1, :]])   # (n_contacts, ntot)
        Iseed = Dx @ kseed[:, 0] + Dy @ kseed[:, 1]
        H += R.T @ Lp @ R
        b += R.T @ (Lp @ Iseed)

    # linear term of an applied field, G = E + a.K, K = kseed + C g + B alpha
    if drive is not None:
        drive = np.asarray(drive, dtype=float)
        b[:ndof] += Cx.T @ drive[:, 0] + Cy.T @ drive[:, 1]
        if len(cycles):
            b[ndof:] += np.einsum('mdc,md->c', B, drive)

    rhs = -b
    if fluxoid:
        for dofi, loopi in hole_dofs:
            n = fluxoid.get(loopi, 0)
            if n:
                rhs[dofi] += n * PHI0

    x = np.linalg.solve(H, rhs)
    g = x[:ndof]
    alpha = x[ndof:]

    K = kseed + np.column_stack([Cx @ g, Cy @ g])
    if len(cycles):
        K += np.einsum('mdc,c->md', B, alpha)

    energy = 0.5 * x @ H @ x + b @ x
    # energie absolue (avec le terme constant du seed)
    info = dict(node_dof=node_dof, loops=loops, hole_dofs=hole_dofs,
                g=g, alpha=alpha, kseed=kseed, cycles=cycles,
                fluxoids=(H @ x + b))
    if drive is not None:
        info['drive_energy'] = float(np.sum(drive * K))
        # self energy (kinetic + magnetic + pillars), without the work term
        energy = energy - float(np.sum(drive * (K - kseed)))
    if contacts:
        info['contact_currents'] = contact_currents(asm, K, contacts)
    return Solution(asm, K, energy, info)


# ----------------------------------------------------------------------
def total_energy(asm: Assembly, K, chunk=192, contacts=(), pillar_L=None):
    """Compute the exact total energy E = E_kin + E_mag + E_pillars.

    The magnetic term is evaluated with the dense kernel, so the time grows as
    n_tri^2.

    Args:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        chunk: Number of kernel rows computed at once.
        contacts: Sequence of Contact.
        pillar_L: Pillar inductance matrix, in H, or None.

    Returns:
        Energy, in J.
    """
    try:
        from .core import _pair_kernel
    except ImportError:
        from core import _pair_kernel
    E = 0.5 * np.sum(MU0 * asm.tri_Lambda * asm.area
                     * np.sum(K ** 2, axis=1))
    c = MU0 / (8.0 * np.pi)
    acc = 0.0
    for s in range(0, asm.n_tri, chunk):
        rows = np.arange(s, min(s + chunk, asm.n_tri))
        G = _pair_kernel(asm, rows)
        acc += np.sum((G @ K[:, 0]) * K[rows, 0] + (G @ K[:, 1]) * K[rows, 1])
    E += c * acc
    Lp = _pillar_block(pillar_L, contacts)
    if Lp is not None:
        I = contact_currents(asm, K, contacts)
        E += 0.5 * I @ Lp @ I
    return E


def mutual_inductances(asm: Assembly, K, rings, current, z=0.0, seg=None):
    """Compute M = Phi / I for a list of contours.

    Args:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        rings: List of (N, 2) polygons, in um, counter-clockwise for a flux along
            +z. Holes are not handled.
        current: Injected current I, in A (not zero).
        z: Altitude of the contours, in um.
        seg: Integration segment length, in um.

    Returns:
        Array of mutual inductances, in H.
    """
    out = []
    for r in rings:
        phi = flux_through_polygon(asm, K, r, z=z, seg=seg)
        out.append(phi / current)
    return np.array(out)


# ----------------------------------------------------------------------
def junction_currents(asm, K, junctions):
    """Compute the current through each junction, I_J = Int_J K.grad(V) dA.

    V is the Laplace potential of unit difference between the two contacts.

    Args:
        asm: Assembly.
        K: (n_tri, 2) sheet current, in A/um.
        junctions: List of dictionaries with 'tri' (triangle indices of the patch)
            and 'gradV' ((n, 2) gradient on these triangles, 1/um).

    Returns:
        (n_junctions,) currents, in A.
    """
    out = []
    for jn in junctions:
        t = jn['tri']
        out.append(np.sum(np.einsum('md,md->m', K[t], jn['gradV']) * asm.area[t]))
    return np.array(out)
