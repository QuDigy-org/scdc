"""GDS reading, polygon booleans and triangle meshing.

The module turns a GDS file into the dictionary that run.solve_model
computes: the meshed metal and airbridge sheets, the junction patches, the
bridge pillars, the injection and ground terminals and the flux surfaces.
All lengths are in um.

Optional dependencies, needed for this layer only:

    gdstk     GDSII reading
    shapely   polygon booleans
    triangle  Shewchuk's mesher (Triangle)
"""

from __future__ import annotations

import numpy as np

try:
    from .core import Assembly, Sheet, effective_penetration_depth
    from .solver import Contact, Terminal, build_terminal_sets
except ImportError:
    from core import Assembly, Sheet, effective_penetration_depth
    from solver import Contact, Terminal, build_terminal_sets


# ----------------------------------------------------------------------
def read_gds_layers(path, layers, cell=None, scale=1.0):
    """Return the merged geometry of the requested layers of a GDS file.

    All polygons of a layer, at every depth of the cell hierarchy and for
    every datatype, are merged into one shapely geometry: polygons that
    overlap or share an edge become one. Invalid polygons are repaired with
    a zero-width buffer.

    Args:
        path: Path of the GDS file.
        layers: Iterable of GDS layer numbers.
        cell: Name of the cell to read. None takes the first top-level cell.
        scale: Factor that converts GDS user units to um.

    Returns:
        Dictionary {layer: shapely geometry, or None if the layer is empty},
        coordinates in um.

    Raises:
        ValueError: If cell is None and the file has no top-level cell.
        KeyError: If cell names a cell that is not in the file.
    """
    import gdstk
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    lib = gdstk.read_gds(path)
    if cell is None:
        cells = lib.top_level()
        if not cells:
            raise ValueError("no top-level cell in the GDS")
        c = cells[0]
    else:
        c = {x.name: x for x in lib.cells}[cell]

    polys = c.get_polygons(depth=None)
    out = {}
    for lay in layers:
        geoms = []
        for p in polys:
            if p.layer != lay:
                continue
            pts = np.asarray(p.points) * scale
            if len(pts) < 3:
                continue
            g = Polygon(pts)
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty:
                geoms.append(g)
        out[lay] = unary_union(geoms) if geoms else None
    return out


def read_gds_labels(path, layer, cell=None, scale=1.0):
    """Return the text labels of one layer.

    Args:
        path: Path of the GDS file.
        layer: GDS layer number.
        cell: Name of the cell to read. None takes the first top-level cell.
        scale: Factor that converts GDS user units to um.

    Returns:
        List of tuples (x, y, text), x and y in um.
    """
    import gdstk
    lib = gdstk.read_gds(path)
    c = lib.top_level()[0] if cell is None else {x.name: x for x in lib.cells}[cell]
    out = []
    for lab in c.get_labels(depth=None):
        if lab.layer == layer:
            out.append((lab.origin[0] * scale, lab.origin[1] * scale, lab.text))
    return out


def _label_names(polys, labels, prefix):
    """Name each polygon from a GDS label lying inside it.

    A polygon without a label is named prefix followed by its index. A name
    that is used twice gets a numeric suffix (name_1, name_2, ...). If
    several labels lie in one polygon, the first one found is used.

    Args:
        polys: List of shapely polygons, coordinates in um.
        labels: List of tuples (x, y, text), x and y in um.
        prefix: Prefix of the default names, "S" for sources, "L" for flux
            surfaces.

    Returns:
        List of names, one per polygon, in the order of polys.
    """
    from shapely.geometry import Point
    names, seen = [], {}
    for k, p in enumerate(polys):
        name = None
        for (x, y, text) in labels:
            if p.buffer(1e-9).contains(Point(x, y)):
                name = text.strip()
                break
        if not name:
            name = f"{prefix}{k}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        names.append(name)
    return names


def _sort_polygons(polys):
    """Sort polygons by centroid x, then y.

    The GDS order is lost in the boolean union, so this gives a
    deterministic order.

    Args:
        polys: List of shapely polygons, coordinates in um.

    Returns:
        New sorted list.
    """
    key = [(round(p.centroid.x, 6), round(p.centroid.y, 6)) for p in polys]
    order = sorted(range(len(polys)), key=lambda k: key[k])
    return [polys[k] for k in order]


_UNITS = {'ghz': 1e9, 'mhz': 1e6, 'khz': 1e3, 'hz': 1.0,
          'ua': 1e-6, 'na': 1e-9, 'ma': 1e-3, 'a': 1.0,
          'nh': 1e-9, 'ph': 1e-12, 'uh': 1e-6, 'h': 1.0,
          'kohm': 1e3, 'ohm': 1.0, 'mohm': 1e6,
          'uev': 1e-6, 'mev': 1e-3, 'ev': 1.0, 'k': 1.0}


def _parse_junction_text(text):
    """Read the junction parameters from the text of a GDS label.

    The text holds one or several items "name=value unit", for example
    "EJ=25GHz", "Ic=30uA", "LJ=5nH" or "Rn=8kOhm Delta=180ueV". Names and
    units are case insensitive, so "mOhm" is read as megaohm. Unknown names
    are ignored. A value without unit is taken in the unit of the returned
    key (GHz, uA, nH, Ohm, ueV).

    Args:
        text: Text of the label.

    Returns:
        Dictionary with a subset of the keys EJ_GHz (GHz), Ic_uA (uA),
        LJ_nH (nH), Rn_Ohm (Ohm) and Delta_ueV (ueV).

    Raises:
        ValueError: If a matched value is not a number.
    """
    import re
    out = {}
    for key, val, unit in re.findall(
            r"([A-Za-z]+)\s*=\s*([0-9.eE+-]+)\s*([A-Za-z]*)", text):
        k, u = key.lower(), unit.lower()
        v = float(val)
        f = _UNITS.get(u, 1.0)
        if k == 'ej':
            out['EJ_GHz'] = v * f / 1e9 if u.endswith('hz') else v
        elif k == 'ic':
            out['Ic_uA'] = v * f * 1e6 if u.endswith('a') else v
        elif k == 'lj':
            out['LJ_nH'] = v * f * 1e9 if u.endswith('h') else v
        elif k == 'rn':
            out['Rn_Ohm'] = v * f
        elif k == 'delta':
            out['Delta_ueV'] = v * f * 1e6 if u.endswith('ev') else v
    return out


def _norm_params(p):
    """Convert user parameters into arguments of josephson_inductance.

    Args:
        p: Dictionary with any of the keys EJ_GHz (GHz), EJ_J (J), Ic_uA
            (uA), Ic_A (A), LJ_nH (nH), LJ_H (H), Rn_Ohm (Ohm) and Delta_ueV
            (ueV). Other keys are dropped. Ic_A and LJ_H take precedence over
            Ic_uA and LJ_nH.

    Returns:
        Dictionary of keyword arguments in the units of
        core.josephson_inductance (GHz, J, A, H, Ohm, ueV).
    """
    q = {}
    if 'EJ_GHz' in p: q['EJ_GHz'] = float(p['EJ_GHz'])
    if 'EJ_J' in p: q['EJ_J'] = float(p['EJ_J'])
    if 'Ic_uA' in p: q['Ic_A'] = float(p['Ic_uA']) * 1e-6
    if 'Ic_A' in p: q['Ic_A'] = float(p['Ic_A'])
    if 'LJ_nH' in p: q['LJ_H'] = float(p['LJ_nH']) * 1e-9
    if 'LJ_H' in p: q['LJ_H'] = float(p['LJ_H'])
    if 'Rn_Ohm' in p: q['Rn_Ohm'] = float(p['Rn_Ohm'])
    if 'Delta_ueV' in p: q['Delta_ueV'] = float(p['Delta_ueV'])
    return q


def _as_polygon_list(geom):
    """Return the non-empty polygons of a shapely geometry.

    Args:
        geom: Polygon, MultiPolygon, GeometryCollection or None.

    Returns:
        List of shapely polygons. Lines, points and nested collections are
        dropped.
    """
    from shapely.geometry import Polygon, MultiPolygon, GeometryCollection
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
    return []


def _rings(geom):
    """Return all contours, exterior and interior, of a geometry.

    Args:
        geom: Shapely geometry or None, coordinates in um.

    Returns:
        List of (N, 2) arrays without the repeated closing point.
    """
    out = []
    for p in _as_polygon_list(geom):
        out.append(np.asarray(p.exterior.coords)[:-1])
        for r in p.interiors:
            out.append(np.asarray(r.coords)[:-1])
    return out


def _pslg(rings, tol=1e-9):
    """Build a planar straight-line graph from closed contours.

    build_model does not use this function, triangulate uses _pslg_lines.

    Args:
        rings: Iterable of (N, 2) arrays in um. Rings with fewer than 3
            points are skipped.
        tol: Vertices closer than about this distance (um) are merged.

    Returns:
        Tuple (vertices, segments): a (V, 2) array in um and an (S, 2) array
        of vertex indices.
    """
    verts, segs = [], []
    for r in rings:
        r = np.asarray(r, dtype=float)
        if len(r) > 1 and np.allclose(r[0], r[-1]):
            r = r[:-1]
        if len(r) < 3:
            continue
        n0, m = len(verts), len(r)
        verts.extend(r.tolist())
        segs.extend([[n0 + i, n0 + (i + 1) % m] for i in range(m)])
    V = np.array(verts, dtype=float)
    S = np.array(segs, dtype=int)
    # fusion des sommets confondus
    key = np.round(V / max(tol, 1e-12)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True,
                              return_inverse=True)
    inv = inv.ravel()
    V2 = V[first]
    S2 = inv[S]
    S2 = S2[S2[:, 0] != S2[:, 1]]
    S2 = np.unique(np.sort(S2, axis=1), axis=0)
    return V2, S2


def _hole_points(geom):
    """Return one point inside each real hole of a geometry.

    Triangle uses these points to leave the holes unmeshed.

    Args:
        geom: Shapely geometry, coordinates in um.

    Returns:
        (H, 2) array in um, H = 0 if there is no hole.
    """
    from shapely.geometry import Polygon
    pts = []
    for p in _as_polygon_list(geom):
        for r in p.interiors:
            h = Polygon(r).difference(geom)
            if h.is_empty:
                continue
            for q in _as_polygon_list(h):
                c = q.representative_point()
                pts.append([c.x, c.y])
    return np.array(pts) if pts else np.zeros((0, 2))


def _densify_lines(lines, spacing):
    """Subdivide every edge of polylines at a local spacing.

    Args:
        lines: List of (N, 2) arrays in um, open or closed polylines.
        spacing: Function that takes points (N, 2) and returns the wanted
            segment length (um) at each of them. It is evaluated at the edge
            midpoints.

    Returns:
        List of subdivided (M, 2) arrays. Zero-length edges are removed.
    """
    out = []
    for r in lines:
        r = np.asarray(r, dtype=float)
        if len(r) < 2:
            continue
        a, b = r[:-1], r[1:]
        L = np.linalg.norm(b - a, axis=1)
        keep = L > 0
        a, b, L = a[keep], b[keep], L[keep]
        if len(a) == 0:
            continue
        s = spacing(0.5 * (a + b))
        n = np.maximum(1, np.ceil(L / s)).astype(int)
        pts = []
        for ai, bi, ni in zip(a, b, n):
            t = np.arange(ni) / ni
            pts.append(ai + t[:, None] * (bi - ai))
        pts.append(b[-1:])
        out.append(np.vstack(pts))
    return out


def _noded_linework(geom, extra_rings, grid=1e-4):
    """Build the noded linework of all contours with GEOS.

    The metal contours and the imposed contours (contacts, feet, junctions)
    are gathered into one set of lines and noded: every intersection becomes
    a vertex and collinear overlaps are merged. Coordinates are rounded on a
    grid before the second noding.

    Args:
        geom: Shapely geometry whose contours are used, coordinates in um.
        extra_rings: Iterable of (N, 2) contours to add, in um.
        grid: Rounding grid (um).

    Returns:
        List of open polylines, each an (N, 2) array in um.
    """
    import shapely
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import unary_union
    lines = []
    for r in _rings(geom) + [np.asarray(x, dtype=float) for x in extra_rings]:
        if len(r) >= 3:
            lines.append(LineString(np.vstack([r, r[:1]])))
    ml = unary_union(lines)
    ml = shapely.set_precision(ml, grid)
    ml = unary_union(ml)                      # re-nodage apres arrondi
    if isinstance(ml, LineString):
        geoms = [ml]
    else:
        geoms = [x for x in getattr(ml, 'geoms', []) if isinstance(x, LineString)]
    return [np.asarray(x.coords) for x in geoms if len(x.coords) >= 2]


def _pslg_lines(lines, tol=1e-7):
    """Build a planar straight-line graph from open polylines.

    Args:
        lines: List of (N, 2) arrays in um.
        tol: Vertices closer than about this distance (um) are merged.

    Returns:
        Tuple (vertices, segments): a (V, 2) array in um and an (S, 2) array
        of vertex indices, without empty or duplicate segments.
    """
    verts, segs = [], []
    for r in lines:
        n0, m = len(verts), len(r)
        verts.extend(r.tolist())
        segs.extend([[n0 + i, n0 + i + 1] for i in range(m - 1)])
    V = np.array(verts, dtype=float)
    S = np.array(segs, dtype=int)
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True,
                              return_inverse=True)
    inv = inv.ravel()
    V2 = V[first]
    S2 = inv[S]
    S2 = S2[S2[:, 0] != S2[:, 1]]
    S2 = np.unique(np.sort(S2, axis=1), axis=0)
    return V2, S2


def triangulate(geom, seg_len, extra_rings=(), min_angle=28.0, quiet=True,
                refine=(), spacing=None, seg_max=None, seg_far=None,
                keep_boundary=False):
    """Mesh a shapely geometry with Triangle, with grading.

    Args:
        geom: Shapely geometry to mesh, coordinates in um.
        seg_len: Reference length of the boundary segments (um).
        extra_rings: Contours (N, 2) in um that must appear as mesh edges.
        min_angle: Minimum triangle angle asked from Triangle (degrees).
        quiet: If True, Triangle prints nothing.
        refine: List of tuples (x, y, seg_local), in um, that impose a mesh
            size in the closed region containing (x, y). Ignored when seg_max is
            set, which is always the case from build_model.
        spacing: Function that takes points (N, 2) and returns the local
            spacing (um) of the boundary points. None uses seg_len
            everywhere. The mesh is fine on the edges and Triangle lets it
            grow towards the interior.
        seg_max: Maximum size of the interior triangles (um), None for no
            limit.
        seg_far: Coarsest spacing reached by spacing (um), used by the first
            subdivision pass. None takes the maximum of spacing over the edge
            midpoints.
        keep_boundary: If True, Triangle adds no vertex on the outer boundary.

    Returns:
        Tuple (vertices, triangles): a (V, 2) array in um and a (T, 3) array
        of vertex indices.

    Raises:
        RuntimeError: If Triangle fails. The segment graph is then saved in
            scdc_pslg_debug.npz in the working directory.
    """
    import triangle as tr
    if spacing is None:
        spacing = lambda p: np.full(len(p), seg_len)
    lines = _noded_linework(geom, extra_rings)

    # ---- passe 1 : subdivision uniforme a l'espacement grossier, pour que
    # le test d'appartenance a la zone fine soit fait par morceaux sur les
    # longues aretes
    if seg_far is None:
        mids = np.vstack([0.5 * (r[:-1] + r[1:]) for r in lines if len(r) > 1])
        seg_far = float(np.max(spacing(mids)))
    seg_far = max(float(seg_far), float(seg_len))
    lines = _densify_lines(lines, lambda p: np.full(len(p), seg_far))
    # ---- passe 2 : espacement local (seg_len dans la zone d'interet)
    lines = _densify_lines(lines, spacing)

    V, S = _pslg_lines(lines)
    H = _hole_points(geom)
    A = dict(vertices=V, segments=S)
    if len(H):
        A['holes'] = H
    flags = f"pq{min_angle:g}"
    if seg_max:
        flags += f"a{np.sqrt(3.0) / 4.0 * seg_max ** 2:.10g}"
    if refine:
        A['regions'] = np.array([[x, y, 1.0, np.sqrt(3.0) / 4.0 * s ** 2]
                                 for (x, y, s) in refine], dtype=float)
        flags += "a" if not seg_max else ""
        flags += "A"
    if keep_boundary:
        flags += "Y"
    if quiet:
        flags += "Q"
    try:
        out = tr.triangulate(A, flags)
    except RuntimeError as e:
        np.savez("scdc_pslg_debug.npz", vertices=V, segments=S, holes=H)
        raise RuntimeError(
            "Triangle failed. The segment graph is saved in "
            "scdc_pslg_debug.npz for diagnosis. Usual causes are invalid GDS "
            "polygons (self-intersection), or contact contours crossing with "
            "vertices closer than 1e-4 um") from e
    return (np.asarray(out['vertices'], dtype=float),
            np.asarray(out['triangles'], dtype=int))


# In build_model, pass seg_far explicitly to the metal call (optional, the
# function recovers it from `spacing` otherwise):
#
#     Vm, Tm = triangulate(metal, seg_len, extra_rings=extra, refine=refine,
#                          spacing=spacing, seg_max=seg_max, seg_far=seg_far)



def contains_mask(geom, pts):
    """Tell which points lie inside a geometry.

    Args:
        geom: Shapely geometry, coordinates in um.
        pts: (N, 2) array in um.

    Returns:
        Boolean array of length N. Points on the boundary are outside.
    """
    import shapely
    return np.asarray(shapely.contains_xy(geom, pts[:, 0], pts[:, 1]))


# ----------------------------------------------------------------------
# Pieds des ponts et piliers
# ----------------------------------------------------------------------
def _select_feet(parts, mode="ends"):
    """Choose the feet of a bridge among its overlaps with the metal.

    With mode "ends" a bridge rests on its two ends only: the two connected
    components whose centroids are furthest apart are kept, which removes the
    conductors that are merely flown over (centre conductor of a CPW, crossed
    tracks). With mode "all" every component is a foot (multiple vias).

    Args:
        parts: List of shapely polygons, the components of bridge and metal
            overlap, coordinates in um.
        mode: "ends" or "all". Any other value behaves as "ends".

    Returns:
        Tuple (kept, dropped) of lists of polygons.
    """
    if mode == "all" or len(parts) <= 2:
        return list(parts), []
    c = np.array([p.centroid.coords[0] for p in parts])
    d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    i, j = np.unravel_index(int(np.argmax(d)), d.shape)
    keep = [parts[i], parts[j]]
    drop = [p for k, p in enumerate(parts) if k not in (i, j)]
    return keep, drop


def _raised_parts(bridge, feet, width):
    """Return the parts of a bridge that do not lie on its feet.

    Args:
        bridge: Shapely polygon of the bridge (um).
        feet: List of shapely polygons, the feet of this bridge.
        width: Parts, or arms of a part, narrower than this width (um) are
            dropped: they come from a small misalignment of two contours.

    Returns:
        List of polygons.
    """
    from shapely.ops import unary_union
    out = []
    e = 0.5 * width
    for p in _as_polygon_list(bridge.difference(unary_union(feet))):
        q = p.buffer(-e, join_style=2)
        if q.is_empty:
            continue
        q = q.buffer(e, join_style=2)
        # a spike has no area but it has a length
        same = p.area - q.area < e * e and p.length - q.length < e
        out += [p] if same else _as_polygon_list(q)
    return out


def _edit_rings(geom, func):
    """Apply a function to every ring of a polygon or multipolygon.

    Args:
        geom: Shapely polygon or multipolygon.
        func: Function (N, 2) array -> (M, 2) array, rings without repeated end.

    Returns:
        Polygon or multipolygon.
    """
    from shapely.geometry import MultiPolygon, Polygon
    out = []
    for p in _as_polygon_list(geom):
        r = [func(np.asarray(x.coords)[:-1]) for x in [p.exterior, *p.interiors]]
        out.append(Polygon(r[0], r[1:]))
    return out[0] if len(out) == 1 else MultiPolygon(out)


def _insert_vertices(ring, pts, tol):
    """Insert the points that lie on a ring as vertices of this ring.

    Args:
        ring: (N, 2) vertices of a closed ring, without repeated end.
        pts: (P, 2) points.
        tol: Largest distance (um) from a point to the ring. A point closer than
            tol to a vertex is not inserted.

    Returns:
        (M, 2) array.
    """
    new = {}
    a, d = ring, np.roll(ring, -1, axis=0) - ring
    L2 = np.maximum((d ** 2).sum(axis=1), 1e-300)
    for p in np.atleast_2d(pts):
        if np.min(((ring - p) ** 2).sum(axis=1)) < tol ** 2:
            continue
        t = np.clip(((p - a) * d).sum(axis=1) / L2, 0.0, 1.0)
        h2 = ((a + t[:, None] * d - p) ** 2).sum(axis=1)
        k = int(np.argmin(h2))
        if h2[k] < tol ** 2:
            new.setdefault(k, []).append((t[k], p))
    if not new:
        return ring
    out = []
    for k in range(len(ring)):
        out.append(ring[k])
        out += [p for _, p in sorted(new.get(k, []), key=lambda x: x[0])]
    return np.array(out)


def _align_to_metal(parts, metal, tol):
    """Give the raised parts and the metal the same vertices where they meet.

    A corner of a raised part that lies on the edge of the metal is moved to the
    nearest vertex of the metal within tol, or else becomes a vertex of the
    metal.

    Args:
        parts: List of polygons, the raised parts of the bridges (um).
        metal: List of polygons or multipolygons (um): the film, then the
            junctions, whose contours lie inside the film.
        tol: Distance (um).

    Returns:
        Tuple (parts, metal) of lists.
    """
    from scipy.spatial import cKDTree
    if not parts:
        return parts, metal
    V = np.vstack([r for g in metal for r in _rings(g)])
    tree = cKDTree(V)

    def snap(ring):
        """Move the vertices of a ring to the vertices of the metal within tol."""
        d, k = tree.query(ring)
        q = np.where((d < tol)[:, None], V[k], ring)
        keep = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1) > 0
        return q[keep]

    parts = [_edit_rings(p, snap) for p in parts]
    P = np.vstack([r for p in parts for r in _rings(p)])
    P = np.unique(P[tree.query(P)[0] > 0], axis=0)

    def insert(ring):
        """Insert in a ring of the metal the corners that lie on it."""
        lo, hi = ring.min(axis=0) - tol, ring.max(axis=0) + tol
        near = P[np.all((P >= lo) & (P <= hi), axis=1)]
        return _insert_vertices(ring, near, min(tol, 1e-3)) if len(near) else ring

    return parts, [_edit_rings(g, insert) for g in metal]


def _covered_fraction(geom, V, T):
    """Return the fraction of the area of each triangle that a geometry covers.

    Args:
        geom: Polygon or multipolygon (um).
        V: (N, 2) mesh vertices (um).
        T: (M, 3) mesh triangles.

    Returns:
        (M,) array between 0 and 1.
    """
    import shapely
    tri = shapely.polygons(V[T])
    shapely.prepare(geom)
    out = shapely.contains(geom, tri).astype(float)
    k = np.where((out == 0) & shapely.intersects(geom, tri))[0]
    out[k] = shapely.area(shapely.intersection(tri[k], geom)) / shapely.area(tri[k])
    return out


def _lift_lines(part, foot, V, edges, tol=1e-3):
    """Find the lines of the film mesh along which a raised part leaves its foot.

    Args:
        part: Polygon of the raised part (um).
        foot: Polygon of the foot (um).
        V: (N, 2) vertices of the film mesh (um).
        edges: Tuple (e, inside) of the boundary edges of the film mesh without
            its junctions: (E, 2) node indices and (E, 2) points just inside the
            film, one per edge.
        tol: Distance (um) under which an edge lies on the contour of the part.

    Returns:
        List of (nodes, closed): node indices in order along each line, and True
        for a closed line, whose first node is not repeated.
    """
    import shapely
    e, inside = edges
    x0, y0, x1, y1 = part.bounds
    p, q = V[e[:, 0]], V[e[:, 1]]
    m = 0.5 * (p + q)
    k = np.where((m[:, 0] > x0 - tol) & (m[:, 0] < x1 + tol)
                 & (m[:, 1] > y0 - tol) & (m[:, 1] < y1 + tol))[0]
    for pts in (m, p, q):
        k = k[shapely.distance(part.boundary, shapely.points(pts[k])) < tol]
    k = k[shapely.distance(foot, shapely.points(inside[k])) < tol]
    nxt = {}
    for a, b in e[k]:
        nxt.setdefault(int(a), []).append(int(b))
        nxt.setdefault(int(b), []).append(int(a))
    lines, seen = [], set()
    # the ends of the open lines first, then what is left is closed
    for start in sorted(nxt, key=lambda n: len(nxt[n])):
        if start in seen:
            continue
        line, cur = [start], start
        seen.add(start)
        while True:
            step = [n for n in nxt[cur] if n not in seen]
            if not step:
                break
            cur = step[0]
            seen.add(cur)
            line.append(cur)
        lines.append((np.array(line), len(line) > 2 and start in nxt[cur]))
    return lines


def _mesh_raised_part(part, lines, seg_len, spacing, seg_far, tol=1e-3):
    """Mesh the raised part of a bridge with the nodes of the film on its feet.

    Args:
        part: Polygon of the raised part (um).
        lines: List of (points, closed), the nodes of the film mesh in order along
            each contact line (um). They become nodes of the part, and the
            contact lines get no other node.
        seg_len: Reference length of the boundary segments (um).
        spacing: Function giving the local length of the boundary segments (um).
        seg_far: Longest boundary segment of the film (um). The long edges are
            first cut at this length, so that the local length is read along them.
        tol: Distance (um) under which two points are the same.

    Returns:
        Tuple (vertices, triangles, match): the mesh, and the index of the node of
        the part at each point of the lines, one line after the other.

    Raises:
        RuntimeError: If a node of the film has no node of the part at its place.
    """
    from scipy.spatial import cKDTree
    if not lines:
        V, T = triangulate(part, seg_len, spacing=spacing)
        return V, T, np.zeros(0, dtype=int)
    on = np.vstack([q for q, _ in lines])
    middles = cKDTree(np.vstack([0.5 * (q + np.roll(q, -1, axis=0))[:len(q) - (not closed)]
                                 for q, closed in lines]))
    part = _edit_rings(part, lambda r: _insert_vertices(r, on, tol))

    def local(p):
        """Spacing of the boundary, infinite between two nodes of a contact line."""
        s = np.array(spacing(p), dtype=float)
        s[middles.query(p)[0] < tol] = np.inf
        return s

    def coarse(p):
        """Longest segment of the film, infinite on a contact line."""
        return np.where(middles.query(p)[0] < tol, np.inf, seg_far)

    part = _edit_rings(part, lambda r: _densify_lines(
        [np.vstack([r, r[:1]])], coarse)[0][:-1])
    V, T = triangulate(part, seg_len, spacing=local, seg_far=None,
                       keep_boundary=True)
    d, match = cKDTree(V).query(on)
    if np.max(d) > tol:
        raise RuntimeError("a bridge and the film do not share their nodes at "
                           f"({on[np.argmax(d)][0]:.3f}, {on[np.argmax(d)][1]:.3f})"
                           " um, use bridge_contact='foot' or change --seg")
    V[match] = on
    return V, T, match


# distance moyenne geometrique du contour d'un carre de cote a avec lui-meme
# (quadrature numerique, le courant supraconducteur circule en surface).
# Pour la section pleine on aurait 0.44705 a (Rosa).
_GMD_SQUARE_SHELL = 0.5823


def pillar_self_inductance(side, height, lambda_L=None, mu0=4.0e-13 * np.pi):
    """Return the self-inductance of a straight square pillar.

    Magnetic part, formula of a straight conductor with R the geometric mean
    distance of the contour of the section (Rosa 1908, Grover 1946), the
    current flowing on the surface so that there is no internal term:

        L = (mu0 h / 2 pi) [ln(2h/R) - 1 + R/h],   R = 0.5823 a

    valid for h >> a, the relative error being O((a/h)^2). Kinetic part, a
    Meissner layer of thickness lambda_L on the perimeter 4a (valid for
    a >> lambda_L):

        L_kin = mu0 lambda_L h / (4 a)

    The function does not check h >> a.

    Args:
        side: Side a of the square section (um).
        height: Length h of the pillar (um).
        lambda_L: London penetration depth (um). None or 0 drops the kinetic
            part.
        mu0: Vacuum permeability in H/um.

    Returns:
        Inductance in H.
    """
    R = _GMD_SQUARE_SHELL * side
    Lm = mu0 * height / (2 * np.pi) * (np.log(2 * height / R) - 1.0 + R / height)
    Lk = 0.0 if not lambda_L else mu0 * lambda_L * height / (4 * side)
    return Lm + Lk


def pillar_mutual_inductance(dist, height, mu0=4.0e-13 * np.pi):
    """Return the mutual inductance of two parallel pillars.

    Grover filament formula for two pillars of the same length h whose axes
    are a distance d apart, currents counted in the same direction:

        M = (mu0 h / 2 pi) [ln(h/d + sqrt(1 + h^2/d^2))
                            - sqrt(1 + d^2/h^2) + d/h]

    The axis distance replaces the geometric mean distance between the two
    sections, which is exact to O((a/d)^2).

    Args:
        dist: Axis distance d (um), scalar or array, not zero.
        height: Length h of the pillars (um).
        mu0: Vacuum permeability in H/um.

    Returns:
        Mutual inductance in H, same shape as dist.
    """
    d = np.asarray(dist, dtype=float)
    r = height / d
    return mu0 * height / (2 * np.pi) * (np.log(r + np.sqrt(1 + r * r))
                                         - np.sqrt(1 + 1 / (r * r)) + 1 / r)


def pillar_inductance_matrix(centers, side, height, lambda_L=None, min_dist=0.0):
    """Return the matrix of the pillar self and mutual inductances.

    The pillar energy is (1/2) I^T L I, I_k being the current flowing up
    pillar k. Vertical currents do not couple to the horizontal sheets (the
    product J.J' of the Neumann kernel is zero) and produce no B_z, so the
    pillars enter the problem through this matrix only.

    Args:
        centers: (n, 2) positions of the pillar axes (um).
        side: Side of the square section (um).
        height: Pillar height (um).
        lambda_L: London penetration depth (um), None for no kinetic term.
        min_dist: Smallest distance (um) used in the mutual inductances. The
            geometric mean distance of the section keeps the mutual inductance
            of two overlapping pillars below their self-inductance.

    Returns:
        (n, n) array in H.
    """
    centers = np.atleast_2d(np.asarray(centers, dtype=float))
    n = len(centers)
    L = np.zeros((n, n))
    if n == 0:
        return L
    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    off = ~np.eye(n, dtype=bool)
    L[off] = pillar_mutual_inductance(np.maximum(d[off], min_dist), height)
    L[np.diag_indices(n)] = pillar_self_inductance(side, height, lambda_L)
    return L


# ----------------------------------------------------------------------
def _junction_geometry_factor(jn, V, T, verbose=True):
    """Solve Laplace's equation in a junction patch.

    The patch nodes shared with triangles outside the patch are grouped by
    connectivity along the patch boundary. The two largest groups are the
    electrodes A (V = 0) and B (V = 1). Then

        G = Int |grad V|^2 dA,   F = L / L_square = 1/G,
        I_J = Int K.grad V dA    (exact for K conservative in the patch).

    The entries F, gradV ((n_tri_patch, 2) array in 1/um) and contacts (node
    indices of A and B) are stored in jn.

    Args:
        jn: Junction dictionary with the keys index and tri (indices of its
            triangles).
        V: (N, 2) mesh vertices (um).
        T: (M, 3) mesh triangles.
        verbose: If True, print a warning when the patch touches more than two
            metal regions.

    Raises:
        ValueError: If the patch has no triangle or a single contact region.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    tri = T[jn['tri']]
    if len(tri) == 0:
        raise ValueError(f"junction {jn['index']}: no triangle, mesh too "
                         "coarse or patch outside the metal")
    nodes = np.unique(tri)
    in_patch = np.zeros(len(V), bool)
    in_patch[nodes] = True
    tri_in = np.zeros(len(T), bool)
    tri_in[jn['tri']] = True
    # noeuds de contact : appartenant a un triangle hors patch
    outside = T[~tri_in]
    touched = np.zeros(len(V), bool)
    touched[np.unique(outside)] = True
    contact = nodes[touched[nodes]]
    # regroupement par connexite via les aretes du patch entre noeuds de contact
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    cmask = np.zeros(len(V), bool)
    cmask[contact] = True
    e = e[cmask[e[:, 0]] & cmask[e[:, 1]]]
    loc = -np.ones(len(V), int)
    loc[contact] = np.arange(len(contact))
    A = sp.coo_matrix((np.ones(len(e)), (loc[e[:, 0]], loc[e[:, 1]])),
                      shape=(len(contact), len(contact)))
    ng, lab = sp.csgraph.connected_components(A, directed=False)
    sizes = np.bincount(lab)
    order = np.argsort(-sizes)
    if ng < 2:
        raise ValueError(f"junction {jn['index']}: a single contact region, "
                         "the patch must connect two electrodes")
    if ng > 2 and verbose:
        print(f"  warning: junction {jn['index']} touches {ng} metal regions, "
              f"the two largest are taken as electrodes")
    A_nodes = contact[lab == order[0]]
    B_nodes = contact[lab == order[1]]
    # tri A/B par position pour un signe reproductible (A = plus a gauche/bas)
    if V[A_nodes].mean(axis=0).sum() > V[B_nodes].mean(axis=0).sum():
        A_nodes, B_nodes = B_nodes, A_nodes

    # rigidite locale
    p = V[tri]
    x0, y0 = p[:, 0, 0], p[:, 0, 1]
    x1, y1 = p[:, 1, 0], p[:, 1, 1]
    x2, y2 = p[:, 2, 0], p[:, 2, 1]
    a2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    grad = np.empty((len(tri), 3, 2))
    grad[:, 0, 0] = y1 - y2; grad[:, 0, 1] = x2 - x1
    grad[:, 1, 0] = y2 - y0; grad[:, 1, 1] = x0 - x2
    grad[:, 2, 0] = y0 - y1; grad[:, 2, 1] = x1 - x0
    grad /= a2[:, None, None]
    area = 0.5 * np.abs(a2)
    nl = -np.ones(len(V), int)
    nl[nodes] = np.arange(len(nodes))
    rows, cols, vals = [], [], []
    for i in range(3):
        for j in range(3):
            rows.append(nl[tri[:, i]]); cols.append(nl[tri[:, j]])
            vals.append(np.einsum('md,md->m', grad[:, i], grad[:, j]) * area)
    S = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows),
                                              np.concatenate(cols))),
                      shape=(len(nodes), len(nodes))).tolil()
    Vn = np.zeros(len(nodes))
    fixed = np.zeros(len(nodes), bool)
    fixed[nl[A_nodes]] = True
    fixed[nl[B_nodes]] = True
    Vn[nl[B_nodes]] = 1.0
    S = S.tocsr()
    free = ~fixed
    rhs = -S[free][:, fixed] @ Vn[fixed]
    Vn[free] = spla.spsolve(S[free][:, free].tocsc(), rhs) if free.any() else 0
    gV = np.einsum('mkd,mk->md', grad, Vn[nl[tri]])
    G = np.sum(area * np.sum(gV ** 2, axis=1))
    jn['F'] = 1.0 / G
    jn['gradV'] = gV
    jn['contacts'] = (A_nodes, B_nodes)


# ----------------------------------------------------------------------
# Airbridges as exact rectangles
# ----------------------------------------------------------------------
def _rectify_bridges(bridges, snap_deg=0.5, iou_warn=0.95, verbose=True):
    """Replace each layer-2 polygon by its closest rectangle.

    The closest rectangle minimises the area of the symmetric difference with
    the polygon, see rectfit.py (moment tensor and minimum-area bounding
    rectangle for the orientation, then each edge placed where half of its
    length lies inside the polygon). A rectangle tilted by at most snap_deg
    with respect to the x or y axis is made exactly axis-aligned, its centre
    and sides being kept.

    Args:
        bridges: List of shapely polygons, coordinates in um.
        snap_deg: Largest tilt that is snapped to the axes (degrees).
        iou_warn: A warning is printed below this intersection over union.
        verbose: If True, print warnings and a summary.

    Returns:
        Tuple (rectangles, fits): shapely polygons and the dictionaries of
        rectfit.fit_rectangle, each with an added key index.
    """
    from shapely.geometry import Polygon
    from scipy.spatial import cKDTree
    try:
        from .rectfit import fit_rectangle, rect_overlap_area
    except ImportError:
        from rectfit import fit_rectangle, rect_overlap_area
    rects, fits = [], []
    for bi, b in enumerate(bridges):
        rings = [np.asarray(b.exterior.coords)] + \
                [np.asarray(r.coords) for r in b.interiors]
        f = fit_rectangle(rings, snap_deg=snap_deg)
        f['index'] = bi
        fits.append(f)
        rects.append(Polygon(f['corners']))
        if verbose and f['iou'] < iou_warn:
            print(f"  warning: bridge {bi} at ({f['center'][0]:.1f}, "
                  f"{f['center'][1]:.1f}) is not close to a rectangle, "
                  f"IoU = {f['iou']:.4f}, largest vertex deviation "
                  f"{f['dmax']:.3g} um, check it or use --bridge-shape exact")
        if verbose and f['n_holes']:
            print(f"  warning: bridge {bi} has {f['n_holes']} hole(s), "
                  "filled by the rectangle")
    if len(fits) > 1:
        cen = np.array([f['center'] for f in fits])
        rmax = max(np.hypot(f['length'], f['width']) for f in fits)
        for i, j in sorted(cKDTree(cen).query_pairs(rmax)):
            a = rect_overlap_area(fits[i], fits[j])
            if a > 0 and verbose:
                print(f"  warning: the rectangles of bridges {i} and {j} "
                      f"overlap ({a:.3g} um2), their sheets are meshed "
                      "separately")
    if verbose and fits:
        nv = np.array([f['n_vertices'] for f in fits])
        iou = np.array([f['iou'] for f in fits])
        dm = np.array([f['dmax'] for f in fits])
        tilt = np.array([abs(f['angle'] - 90.0 * np.round(f['angle'] / 90.0))
                         for f in fits])
        nsnap = sum(f['snapped'] for f in fits)
        print(f"  layer 2: {len(fits)} polygon(s) replaced by their closest "
              f"rectangle, {nv.min()} to {nv.max()} vertices, IoU >= "
              f"{iou.min():.6f}, vertex deviation <= {dm.max():.3g} um, "
              f"{nsnap} snapped to the axes (tilt <= {snap_deg:g} deg)")
        tl = tilt > 1e-9
        if tl.any():
            print(f"  layer 2: {int(tl.sum())} rectangle(s) remain tilted "
                  f"with respect to the axes, {tilt[tl].min():.3g} to "
                  f"{tilt[tl].max():.3g} deg (--bridge-snap-angle to align "
                  "them)")
    return rects, fits

def build_model(gds_path, *,
                bridge_shape="rect", bridge_snap_angle=0.5,
                seg_len, thickness=None, lambda_L=None,
                L_square=None, seg_far=None, fine_radius=None, seg_max=None,
                layer_metal=1, layer_bridge=2, layer_source=3,
                layer_ground=4, layer_loop=5, layer_junction=6,
                junction_default=None, junction_file=None, min_seg=None,
                pad_tol=None, bridge_height=3.0, bridge_thickness=None,
                bridge_lambda=None, bridge_L_square=None,
                bridge_feet="ends", bridge_contact="edge",
                pillar_side=30.0, pillar_height=None,
                pillar_lambda=None, pillars=True,
                cell=None, scale=1.0,
                current=1e-3, ground_resistances=None, require_sources=True,
                verbose=True):
    """Build the assembly, terminals and contacts of a problem from a GDS.

    Layer 3 may hold several injection polygons. Each gives one terminal set
    (terminal_sets[j]: injection of current in polygon j, returns through the
    layer-4 polygons connected to it in DC), computed as if it were alone.
    The polygons of layers 3 and 5 are named by a GDS label placed inside
    them, otherwise S0, S1, ... and L0, L1, ... in order of increasing
    centroid x, then y. The polygons of one layer that overlap or touch are
    merged before anything else.

    Layer 1 is described either by (thickness, lambda_L) or by L_square, which
    takes precedence. Junctions (layer 6) are rectangles. Each receives an
    inductance from, in order of priority, (1) a GDS label inside the
    rectangle ("EJ=25GHz", "Ic=30uA", "LJ=5nH", "Rn=8kOhm Delta=180ueV"),
    (2) the JSON file junction_file, a list of objects {"x", "y", and one of
    EJ_GHz, Ic_uA, LJ_nH, Rn_Ohm with Delta_ueV} applied to the rectangle
    containing (x, y), (3) junction_default.

    Graded mesh: the edges are cut at seg_len within fine_radius of the
    layer-5 surfaces and of the junctions, and at seg_far beyond; if there is
    neither, seg_len is used everywhere. Interior triangles are capped at
    seg_max.

    Bridges (layer 2): the polygon is the top view of the bridge. Its feet are
    the connected components of bridge and metal overlap selected by
    bridge_feet. With bridge_contact "edge" a foot lies on the film: the film
    carries the current under the foot, with the sheet inductance of the two
    layers in parallel, and only the part of the bridge that is not on a foot is
    a sheet at bridge_height. The current climbs along the edge of the film under
    the bridge, and its distribution along this edge is part of the solution.
    With "foot" (behaviour until version 1.0.0) the whole foot is one node of the
    network: the current jumps from one side of the foot to the other and the
    field of this length is missing. Each contact is a vertical pillar of square
    section pillar_side and height pillar_height, whose self and mutual
    inductances are returned in pillar_L. With bridge_shape "rect" each
    polygon is first replaced by its closest rectangle (rectfit.py).

    Args:
        gds_path: Path of the GDS file.
        bridge_shape: "rect" or "exact" (polygons as drawn).
        bridge_snap_angle: Tilt (degrees) below which a bridge rectangle is
            made axis-aligned.
        seg_len: Edge segment length near the region of interest (um).
        thickness: Thickness of the layer-1 film (um).
        lambda_L: London penetration depth of layer 1 (um).
        L_square: Sheet inductance of layer 1 (H per square).
        seg_far: Edge segment length far from the region of interest (um),
            None for 5*seg_len.
        fine_radius: Radius of the region of interest (um), None for
            200*seg_len/1.5.
        seg_max: Maximum size of the interior triangles (um), None for
            30*seg_len.
        layer_metal: GDS layer of the film.
        layer_bridge: GDS layer of the airbridges.
        layer_source: GDS layer of the injection polygons.
        layer_ground: GDS layer of the ground returns.
        layer_loop: GDS layer of the flux surfaces.
        layer_junction: GDS layer of the junctions.
        junction_default: Junction parameters used when no label and no file
            entry apply, for example {"EJ_GHz": 20}.
        junction_file: Path of the JSON junction file.
        min_seg: Tolerance (um) of the Douglas-Peucker simplification of the
            layer-1 contours, applied before noding; the neighbourhood of the
            junctions is kept exact. None keeps the contours as drawn.
        pad_tol: Tolerance (um) of the simplification of the layer-3 and
            layer-4 polygons, applied before their intersection with the
            metal, so that a contact contour that follows a metal edge is that
            edge exactly. None keeps the pads as drawn.
        bridge_height: Height of the bridge sheets above the plane (um).
        bridge_thickness: Film thickness of the bridges (um), None for
            thickness.
        bridge_lambda: London depth of the bridges (um), None for lambda_L.
        bridge_L_square: Sheet inductance of the bridges (H per square). If it,
            bridge_thickness and bridge_lambda are all None, the bridges take
            the Lambda of layer 1.
        bridge_feet: "ends" (two furthest overlaps) or "all".
        bridge_contact: "edge" (the current climbs along the edge of the film
            under the bridge) or "foot" (the whole foot is one node).
        pillar_side: Side of the square pillar section (um).
        pillar_height: Pillar height (um), None for bridge_height.
        pillar_lambda: London depth of the pillar kinetic term (um), None for
            bridge_lambda, then lambda_L.
        pillars: False removes the pillar inductance.
        cell: Cell to read, None for the first top-level cell.
        scale: Factor that converts GDS user units to um.
        current: Injected current (A).
        ground_resistances: Resistance (Ohm) of each layer-4 polygon, in the
            order of increasing centroid x, then y. None for 0.01 Ohm each.
        require_sources: If False (applied-field computation, run.py --Bext),
            layers 3 and 4 may both be empty and terminal_sets is then empty.
            A layer-3 polygon still requires a layer-4 polygon.
        verbose: If True, print progress and warnings.

    Returns:
        Dictionary with the keys assembly, bridge_fits (None in exact mode or
        without bridge), bridge_shape, terminals (first terminal set),
        terminal_sets, sources, source_names, loop_names, contacts, pillar_L
        (H), current (A), rings (flux surfaces), metal, Lambda (um),
        ground_share, ground_shares, src_contacts, gnd_contacts, bridges,
        junctions and overlays.

    Raises:
        ValueError: If Lambda is not defined, a required layer is empty,
            bridge_shape or bridge_contact is unknown, an injection polygon does
            not overlap the metal or holds no mesh node, a junction has no
            parameters or a single electrode, the number of resistances is wrong
            or a source has no return path.
        RuntimeError: If Triangle fails.
    """
    import json
    from shapely.ops import unary_union
    from shapely.geometry import Point, LineString
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    seg_far = seg_far or 5.0 * seg_len
    seg_max = seg_max or 30.0 * seg_len
    fine_radius = 200.0 * seg_len / 1.5 if fine_radius is None else fine_radius
    try:
        from .core import sheet_inductance_to_Lambda, josephson_inductance, MU0
    except ImportError:
        from core import sheet_inductance_to_Lambda, josephson_inductance, MU0

    layers = [layer_metal, layer_bridge, layer_source, layer_ground,
              layer_loop, layer_junction]
    geo = read_gds_layers(gds_path, layers, cell=cell, scale=scale)
    labels = read_gds_labels(gds_path, layer_junction, cell=cell, scale=scale)
    src_labels = read_gds_labels(gds_path, layer_source, cell=cell, scale=scale)
    loop_labels = read_gds_labels(gds_path, layer_loop, cell=cell, scale=scale)

    if L_square is not None:
        Lam = sheet_inductance_to_Lambda(L_square)
    elif thickness is not None and lambda_L is not None:
        Lam = effective_penetration_depth(lambda_L, thickness)
    else:
        raise ValueError("give L_square, or thickness and lambda_L")

    import shapely
    metal = geo[layer_metal]
    # arrondi sur grille + reparation : les trous en "trou de serrure"
    # deviennent de vrais anneaux interieurs
    metal = shapely.set_precision(metal, 1e-4).buffer(0)
    metal = unary_union(_as_polygon_list(metal))
    if min_seg:
        # simplification de Douglas-Peucker du metal, hors voisinage des
        # jonctions (patchs de l'ordre du micron) qui reste exact. Les deux
        # morceaux sont decoupes par le meme polygone de protection, donc
        # leur frontiere commune est identique et l'union est propre.
        simp = metal.simplify(min_seg, preserve_topology=True).buffer(0)
        jr = _as_polygon_list(geo[layer_junction])
        if jr:
            protect = unary_union(jr).buffer(seg_len + 5.0 * min_seg)
            simp = unary_union(_as_polygon_list(simp.difference(protect))
                               + _as_polygon_list(metal.intersection(protect)))
        metal = unary_union(_as_polygon_list(simp.buffer(0)))
        if verbose:
            n0 = sum(len(r) for r in _rings(metal))
            print(f"  contours simplified to {min_seg} um, {n0} vertices")
    electrodes = metal
    if metal is None:
        raise ValueError(f"layer {layer_metal} is empty, no metal to mesh")
    src_geo = geo[layer_source]
    gnd_geo = geo[layer_ground]
    brg_geo = geo[layer_bridge]
    loop_geo = geo[layer_loop]

    src_regions = _sort_polygons(_as_polygon_list(src_geo))
    gnd_regions = _sort_polygons(_as_polygon_list(gnd_geo))
    bridges = _as_polygon_list(brg_geo)
    if bridge_shape not in ("rect", "exact"):
        raise ValueError("bridge_shape must be 'rect' or 'exact'")
    if bridge_contact not in ("edge", "foot"):
        raise ValueError("bridge_contact must be 'edge' or 'foot'")
    bridge_fits = None
    if bridges and bridge_shape == "rect":
        bridges, bridge_fits = _rectify_bridges(
            bridges, snap_deg=bridge_snap_angle, verbose=verbose)
    loops = _sort_polygons(_as_polygon_list(loop_geo))
    if not src_regions and require_sources:
        raise ValueError(f"layer {layer_source} is empty, at least one "
                         "injection polygon (disk, rectangle ...) is required "
                         "unless an applied field is given (--Bext)")
    if not gnd_regions and src_regions:
        raise ValueError(f"layer {layer_ground} is empty")
    source_names = _label_names(src_regions, src_labels, "S")
    loop_names = _label_names(loops, loop_labels, "L")
    if verbose:
        print(f"  {len(src_regions)} injection polygon(s) in layer "
              f"{layer_source}" + (f": {', '.join(source_names)}"
                                   if source_names else ""))
        if loops:
            print(f"  {len(loops)} flux surface(s) in layer {layer_loop}: "
                  f"{', '.join(loop_names)}")

    # effective contact regions (intersection with the metal). The pad
    # polygons are simplified first, the metal edge then bounds the contact
    # exactly where the pad overhangs it.
    def _simplify_pad(p, tol):
        """Simplify one pad polygon before its intersection with the metal.

        Args:
            p: Shapely polygon (um).
            tol: Simplification tolerance (um), None or 0 for no change.

        Returns:
            Simplified geometry, or p if the result would be empty.
        """
        if not tol:
            return p
        q = unary_union(_as_polygon_list(
            p.simplify(tol, preserve_topology=True).buffer(0)))
        return p if q.is_empty else q

    if pad_tol and verbose:
        n_before = sum(len(r) for g in src_regions + gnd_regions
                       for r in _rings(g))
    src_s = [_simplify_pad(s_, pad_tol) for s_ in src_regions]
    gnd_s = [_simplify_pad(g, pad_tol) for g in gnd_regions]
    if pad_tol and verbose:
        n_after = sum(len(r) for g in src_s + gnd_s for r in _rings(g))
        print(f"  layer-{layer_source} and layer-{layer_ground} contours "
              f"simplified to {pad_tol} um, {n_before} -> {n_after} vertices")
    src_c = [s_.intersection(metal) for s_ in src_s]
    for nm, c_ in zip(source_names, src_c):
        if c_.is_empty:
            raise ValueError(f"injection polygon '{nm}' does not overlap the "
                             f"metal of layer {layer_metal}")
    gnd_c = [g.intersection(metal) for g in gnd_s]
    # sorted like layers 3 and 5 (centroid x, then y), so that junction k
    # designates the same rectangle from one run to the next
    junction_rects = _sort_polygons(_as_polygon_list(geo[layer_junction]))
    junctions = []
    landing = metal      # where a bridge can have a foot
    for k, rect in enumerate(junction_rects):
        # zone active : ce qui depasse des electrodes, sinon le rectangle
        active = rect.difference(electrodes)
        if active.is_empty or active.area < 1e-6 * rect.area:
            active = rect
            if bridge_contact == "edge":     # a junction drawn on the metal
                landing = landing.difference(rect)
        active = unary_union(_as_polygon_list(active))
        junctions.append(dict(index=k, geom=active, rect=rect, params=None))

    feet = []            # (indice_du_pont, geometrie du pied)
    for bi, b in enumerate(bridges):
        parts = _as_polygon_list(b.intersection(landing))
        keep, drop = _select_feet(parts, bridge_feet)
        if drop and verbose:
            xy = ", ".join(f"({p.centroid.x:.1f}, {p.centroid.y:.1f})"
                           for p in drop)
            print(f"  bridge {bi}: {len(parts)} overlap regions, "
                  f"{len(drop)} flown over without contact at {xy}")
        if len(keep) < 2 - (bridge_contact == "edge") and verbose:
            print(f"  warning: bridge {bi} has only {len(keep)} foot/feet")
        for f in keep:
            feet.append((bi, f))

    # raised parts: what is left of a bridge once its feet lie on the film
    raised = []          # (bridge index, polygon)
    if bridge_contact == "edge":
        # a strip that comes from the rounding or from the simplification of the
        # contours; this width does not depend on the mesh
        thin = max(0.01, 2.0 * (min_seg or 0.0))
        for bi, b in enumerate(bridges):
            fs = [f for j, f in feet if j == bi]
            parts = _raised_parts(b, fs, thin) if fs else [b]
            if not parts:
                left = b.difference(unary_union(fs)).area
                if left > 1e-2 * thin * b.length:
                    print(f"  warning: the opening of the film under bridge {bi} "
                          f"is narrower than {thin:g} um, the bridge is ignored")
                elif verbose:
                    print(f"  bridge {bi} lies on the film everywhere, it has no "
                          "raised part")
            elif len(fs) == 1 and verbose:
                print(f"  bridge {bi} has only 1 foot: the current printed for "
                      "its contact is the net one, 0 if it returns by the same "
                      "foot")
            raised += [(bi, p) for p in parts]

    # ---------------------------------------------------------- jonctions
    # parametres : labels, fichier, defaut
    for jn in junctions:
        for (x, y, text) in labels:
            if jn['rect'].buffer(1e-9).contains(Point(x, y)):
                jn['params'] = _parse_junction_text(text)
                break
    if junction_file:
        with open(junction_file) as f:
            entries = json.load(f)
        if isinstance(entries, dict):
            entries = entries.get("junctions", [])
        for e in entries:
            for jn in junctions:
                if jn['params'] is None and \
                        jn['rect'].buffer(1e-9).contains(Point(e['x'], e['y'])):
                    jn['params'] = {k: v for k, v in e.items()
                                    if k not in ('x', 'y')}
    for jn in junctions:
        if jn['params'] is None:
            if junction_default is None:
                b = jn['rect'].bounds
                raise ValueError(
                    f"junction {jn['index']} at x [{b[0]:.3f}, {b[2]:.3f}] "
                    f"y [{b[1]:.3f}, {b[3]:.3f}] um has no parameters (no "
                    f"layer-{layer_junction} TEXT label inside it, no "
                    "junction_file entry, no --EJ/--Ic/--LJ default)")
            jn['params'] = dict(junction_default)
        LJ, Ic, EJ = josephson_inductance(**_norm_params(jn['params']))
        jn.update(LJ=LJ, Ic=Ic, EJ=EJ, LJ0=LJ)

    if junctions:
        metal = unary_union([metal] + [jn['geom'] for jn in junctions])
    if raised:
        parts, (metal, *geoms) = _align_to_metal(
            [p for _, p in raised], [metal] + [jn['geom'] for jn in junctions],
            min(0.01 * seg_len, 0.05))
        raised = [(bi, p) for (bi, _), p in zip(raised, parts)]
        for jn, g in zip(junctions, geoms):
            jn['geom'] = g

    extra = []
    for s_ in src_c:
        extra += _rings(s_)
    for g_ in gnd_c:
        extra += _rings(g_)
    if bridge_contact == "foot":
        for _, f in feet:
            extra += _rings(f)
    refine = []
    for jn in junctions:
        extra += _rings(jn['geom'])
        c = jn['geom'].representative_point()
        refine.append((c.x, c.y, min(seg_len, np.sqrt(jn['geom'].area) / 4)))

    # zone d'interet : layer 5 et jonctions, bords fins a moins de fine_radius
    roi_parts = loops + [jn['geom'] for jn in junctions]
    if roi_parts:
        roi = unary_union(roi_parts).buffer(fine_radius)
        def spacing(p):
            """Return the local boundary spacing of the graded mesh.

            Args:
                p: (N, 2) points (um).

            Returns:
                Array (um): seg_len inside the region of interest, seg_far outside.
            """
            m = contains_mask(roi, p)
            return np.where(m, seg_len, seg_far)
    else:
        spacing = lambda p: np.full(len(p), seg_len)

    if verbose:
        print(f"  meshing the metal (layer {layer_metal}): edges at {seg_len} um "
              f"near the region of interest, {seg_far} um elsewhere, interior "
              f"up to {seg_max} um ...")
    Vm, Tm = triangulate(metal, seg_len, extra_rings=extra, refine=refine,
                         spacing=spacing, seg_max=seg_max)
    Lam_tri = np.full(len(Tm), Lam)
    cent = Vm[Tm].mean(axis=1)
    if bridge_L_square is not None:
        Lam_b = sheet_inductance_to_Lambda(bridge_L_square)
    elif bridge_thickness is not None or bridge_lambda is not None:
        bt = thickness if bridge_thickness is None else bridge_thickness
        bl = lambda_L if bridge_lambda is None else bridge_lambda
        Lam_b = effective_penetration_depth(bl, bt)
    else:
        Lam_b = Lam
    if bridge_contact == "edge" and feet and Lam + Lam_b > 0:
        # two layers in contact: their sheet inductances are in parallel, on the
        # part of the triangle that the foot covers
        cover = _covered_fraction(unary_union([f for _, f in feet]), Vm, Tm)
        Lam_tri *= 1.0 - cover * Lam / (Lam + Lam_b)
    if verbose:
        h = np.sqrt(0.5 * np.abs(np.cross(Vm[Tm[:, 1]] - Vm[Tm[:, 0]],
                                          Vm[Tm[:, 2]] - Vm[Tm[:, 0]])))
        print(f"  {len(Tm)} triangles, sizes {h.min():.3g} to {h.max():.3g} um, "
              f"median {np.median(h):.3g} um")

    # ----------------------------------------- facteur geometrique des jonctions
    for jn in junctions:
        m = contains_mask(jn['geom'].buffer(1e-9), cent)
        jn['tri'] = np.where(m)[0]
        _junction_geometry_factor(jn, Vm, Tm, verbose)
        jn['Lambda'] = jn['LJ'] / (MU0 * jn['F'])
        Lam_tri[m] = jn['Lambda']
        if verbose:
            cx, cy = jn['rect'].centroid.coords[0]
            print(f"  junction {jn['index']} at ({cx:.1f}, {cy:.1f}): "
                  f"L_J = {jn['LJ']*1e9:.4g} nH, "
                  f"I_c = {jn['Ic']*1e6:.4g} uA, "
                  f"E_J/h = {jn['EJ']/6.62607015e-34/1e9:.4g} GHz, "
                  f"F = L/L_square = {jn['F']:.4g}, "
                  f"Lambda_J = {jn['Lambda']:.3g} um")
    sheets = [Sheet(Vm, Tm, z=0.0, Lambda=Lam_tri, name="metal")]

    # ponts
    lines = []           # (bridge, sheet, film nodes, strap nodes, closed)
    in_junction = np.zeros(len(Tm), dtype=bool)
    for jn in junctions:
        in_junction[jn['tri']] = True
    if raised:
        # edge of the electrodes: a junction can go on under the bridge
        Te, ce = Tm[~in_junction], cent[~in_junction]
        E = np.sort(np.vstack([Te[:, [0, 1]], Te[:, [1, 2]], Te[:, [2, 0]]]), axis=1)
        E, first, count = np.unique(E, axis=0, return_index=True, return_counts=True)
        E, first = E[count == 1], first[count == 1]
        mid = 0.5 * (Vm[E[:, 0]] + Vm[E[:, 1]])
        edges = E, mid + 0.05 * (ce[first % len(Te)] - mid)
    for bi, p in raised:
        found = [ln for j, f in feet if j == bi
                 for ln in _lift_lines(p, f, Vm, edges)]
        Vb, Tb, match = _mesh_raised_part(p, [(Vm[ln], cl) for ln, cl in found],
                                          seg_len, spacing,
                                          seg_far if roi_parts else seg_len)
        if verbose:
            print(f"  meshing bridge {bi}: raised part of {p.area:.4g} um2, "
                  f"{len(found)} contact line(s), {len(Tb)} triangles")
        n0 = 0
        for ln, closed in found:
            lines.append((bi, len(sheets), ln, match[n0:n0 + len(ln)], closed))
            n0 += len(ln)
        sheets.append(Sheet(Vb, Tb, z=bridge_height, Lambda=Lam_b,
                            name=f"bridge{bi}"))
    # sorted by bridge, then by x and y of the middle of the line
    lines.sort(key=lambda ln: (ln[0], *np.round(Vm[ln[2]].mean(axis=0), 3)))
    if raised:
        for bi in range(len(bridges)):
            if any(j == bi for j, _ in feet) and \
                    any(j == bi for j, _ in raised) and \
                    not any(ln[0] == bi for ln in lines):
                print(f"  warning: no contact line found for bridge {bi}, "
                      "it is not connected to the film")
    bridge_sheet_index = {}
    for bi, b in enumerate(bridges if bridge_contact == "foot" else []):
        rings_b = [f for (j, f) in feet if j == bi]
        if verbose:
            print(f"  meshing bridge {bi} ({len(rings_b)} foot/feet) ...")
        er = []
        for f in rings_b:
            er += _rings(f)
        Vb, Tb = triangulate(b, seg_len, extra_rings=er)
        bridge_sheet_index[bi] = len(sheets)
        sheets.append(Sheet(Vb, Tb, z=bridge_height, Lambda=Lam_b,
                            name=f"bridge{bi}"))

    asm = Assembly(sheets)
    off = asm.node_offset

    def nodes_in(geom, sheet_idx):
        """Return the global indices of the mesh nodes of a sheet inside a geometry.

        Args:
            geom: Shapely geometry (um), enlarged by seg_len * 1e-6.
            sheet_idx: Index of the sheet in the assembly.

        Returns:
            Integer array of global node indices.
        """
        s = asm.sheets[sheet_idx]
        m = contains_mask(geom.buffer(seg_len * 1e-6), s.points)
        return np.where(m)[0] + off[sheet_idx]

    # contacts verticaux
    contacts = []
    pillar_centers = []
    for bi, si, ln, match, closed in lines:
        P = Vm[ln]
        step = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
        if not closed:
            step[-1] = 0.0
        w = 0.5 * (step + np.roll(step, 1))
        beyond = np.where(in_junction & np.isin(Tm, ln).any(axis=1))[0]
        c = Contact(ln + off[0], match + off[si], f"bridge{bi}", weights=w,
                    free=np.arange(1, len(ln) if closed else len(ln) - 1),
                    beyond=beyond)
        c.center = (w[:, None] * P).sum(axis=0) / w.sum()
        c.bridge = bi
        contacts.append(c)
        pillar_centers.append(c.center)
    for bi, f in feet if bridge_contact == "foot" else []:
        si = bridge_sheet_index[bi]
        na, nb = nodes_in(f, 0), nodes_in(f, si)
        if len(na) == 0 or len(nb) == 0:
            print(f"  warning: foot of bridge {bi} not resolved by the mesh")
            continue
        c = Contact(na, nb, f"bridge{bi}")
        c.center = np.array(f.centroid.coords[0])
        c.bridge = bi
        contacts.append(c)
        pillar_centers.append(c.center)

    # piliers : parallelepipedes de base carree pillar_side, hauteur
    # pillar_height, axe au centre de la ligne de contact (ou du pied)
    if pillars and contacts:
        ph = bridge_height if pillar_height is None else float(pillar_height)
        if pillar_lambda is None:
            pillar_lambda = lambda_L if bridge_lambda is None else bridge_lambda
        # two contact lines of one foot can be closer than the pillar side
        pillar_L = pillar_inductance_matrix(
            np.array(pillar_centers), pillar_side, ph, pillar_lambda,
            min_dist=_GMD_SQUARE_SHELL * pillar_side if bridge_contact == "edge" else 0.0)
        if verbose:
            print(f"  pillars: {len(contacts)}, side {pillar_side:g} um, "
                  f"height {ph:g} um, self inductance = "
                  f"{pillar_L[0, 0]*1e12:.2f} pH, max mutual = "
                  f"{(pillar_L[~np.eye(len(contacts), dtype=bool)].max()*1e12 if len(contacts) > 1 else 0):.2f} pH")
            if abs(ph - bridge_height) > 1e-9:
                print(f"  warning: pillar height {ph:g} um differs from the "
                      f"bridge altitude {bridge_height:g} um")
    else:
        pillar_L = np.zeros((len(contacts), len(contacts)))

    # terminaux, construits apres les contacts car les ponts participent a
    # la connexite DC
    if ground_resistances is None:
        ground_resistances = [0.01] * len(gnd_c)
    ground_resistances = np.asarray(ground_resistances, dtype=float)
    if len(ground_resistances) != len(gnd_c):
        raise ValueError("number of resistances differs from the number of "
                         f"polygons in layer {layer_ground}")
    gcond = 1.0 / ground_resistances
    # parts de reference si tous les plots etaient relies a la source, les
    # parts effectives par source sont dans ground_shares
    gshare = gcond / gcond.sum() if len(gcond) else np.zeros(0)
    gnd_nodes = [nodes_in(g, 0) for g in gnd_c]
    for k, nd in enumerate(gnd_nodes):
        if len(nd) == 0 and verbose:
            print(f"  warning: ground polygon gnd{k} contains no mesh node "
                  f"of layer {layer_metal}, it carries no current")
    sources, src_nodes = [], []
    for nm, c_, reg in zip(source_names, src_c, src_regions):
        nodes = nodes_in(c_, 0)
        if len(nodes) == 0:
            raise ValueError(f"injection polygon '{nm}' contains no mesh node, "
                             "refine the mesh (--seg) or enlarge the polygon")
        sources.append(dict(name=nm, geom=c_, rect=reg, nodes=nodes,
                            centroid=np.array(reg.centroid.coords[0]),
                            area=reg.area))
        src_nodes.append(nodes)
    terminal_sets, gshares = build_terminal_sets(
        asm, src_nodes, gnd_nodes, current, conductances=gcond,
        contacts=contacts, source_names=source_names, verbose=verbose)
    terminals = terminal_sets[0] if terminal_sets else []

    rings = []
    for nm, p in zip(loop_names, loops):
        rings.append(dict(name=nm,
                          exterior=np.asarray(p.exterior.coords)[:-1],
                          interiors=[np.asarray(r.coords)[:-1]
                                     for r in p.interiors],
                          area=p.area,
                          centroid=np.array(p.centroid.coords[0])))

    # contours a superposer sur les figures (listes de tableaux (N,2))
    overlays = dict(
        source=[r.tolist() for s_ in src_c for r in _rings(s_)],
        ground=[r.tolist() for g in gnd_c for r in _rings(g)],
        bridge=[np.asarray(b.exterior.coords)[:-1].tolist() for b in bridges],
        loop=[r['exterior'].tolist() for r in rings],
        junction=[r.tolist() for jn in junctions for r in _rings(jn['geom'])],
        metal=[r.tolist() for r in _rings(metal)],
    )

    return dict(assembly=asm,
                bridge_fits=bridge_fits, bridge_shape=bridge_shape,
                terminals=terminals, terminal_sets=terminal_sets,
                sources=sources, source_names=source_names,
                loop_names=loop_names, contacts=contacts,
                pillar_L=pillar_L, current=current,
                rings=rings, metal=metal, Lambda=Lam, ground_share=gshare,
                ground_shares=gshares,
                src_contacts=src_c, gnd_contacts=gnd_c, bridges=bridges,
                junctions=junctions, overlays=overlays)
