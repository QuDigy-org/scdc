# User guide

This guide goes from the installation to a checked result. The numbers that it
quotes were obtained with version 2.0.0 on the GDS written by
`make_example_gds.py`, unless said otherwise.

## 1. Installation

```bash
pip install numpy scipy matplotlib shapely gdstk triangle
```

`triangle` is the Python interface to the mesher of Shewchuk. It is needed to
read a GDS; if you get `No module named 'triangle'`, install it in the same
environment as the rest. The solvers (`core.py`, `solver.py`) and
`validation.py` need only numpy and scipy. `scikit-sparse` is optional and
speeds up the preconditioner. `mlx` and `torch` are optional GPU backends.

The `.py` files are at the root of the repository. There are two ways to run
them:

```bash
# from the folder of the repository
python run.py device.gds --seg 1.0 --Lsq 0.14

# from the parent folder, if the folder of the repository is named scdc
python -m scdc.run device.gds --seg 1.0 --Lsq 0.14
```

`python run.py --version` prints the version.

## 2. The layer convention

The GDS layer number gives the role of a polygon. The datatype is not used.

| Layer | Content | Role |
|---|---|---|
| 1 | All metal of the chip | Superconducting film in the plane $z = 0$ |
| 2 | Top view of the airbridges | Sheets at the height $z = h$ (`--bridge-height`) |
| 3 | Disks, rectangles or other polygons | Current injection, one computation per polygon |
| 4 | Polygons | Returns to ground |
| 5 | Surfaces | Where the flux $\Phi$ is computed |
| 6 | Rectangles | Josephson junctions |

Layers 1, 3, 4 and 5 are needed to compute $M$. With `--Bext` only layer 1 is
needed. The layer numbers can be changed with `--layer-metal`,
`--layer-bridge`, `--layer-source`, `--layer-ground`, `--layer-loop` and
`--layer-junction`.

A **GDS label** (a TEXT object) placed inside a polygon of layer 3 or 5, on the
same layer, gives its name. Without a label the names are `S0`, `S1`, ... for
the injection points and `L0`, `L1`, ... for the surfaces, in the order of
increasing centroid $x$, then $y$.

### One example

`make_example_gds.py` writes a 200 µm × 120 µm ground plane with a coplanar
waveguide (two slots), two airbridges, two injection points (`IN_A`, `IN_B`),
three ground returns, three surfaces (one of them without a label, so it is
named `L0`) and one junction in a cut of the centre conductor.

```bash
python make_example_gds.py example.gds
python run.py example.gds --Lsq 0.14 --seg 0.45 --no-pillars --current 1e-6 --out result
```

The run takes well under a minute on a laptop and prints, among other things:

```text
  mutual-inductance matrix M = Phi/I (pH), rows = surfaces, columns = sources
                        IN_A          IN_B
  L0                -0.04197      -0.01873
  HOLE               0.00968       0.01216
  BRIDGE_AREA       -0.23639      -0.65044
```

These values are **not converged** yet: the next sections show how to check and
correct this.

!!! warning "Do not use `--seg 1.5` on this example"
    With `--seg 1.5` the run stops with `junction 0: a single contact region`.
    The junction is 1 µm long, shorter than the segments, so that no mesh node
    separates its two electrodes. See [Junctions](#6-junctions).

## 3. Preparing a GDS

**Units.** The program takes the coordinates of the GDS as micrometres. If the
GDS is in another unit, give the factor to micrometres with `--scale`. For a GDS
whose coordinates are in metres, use `--scale 1e6`. The coordinates of
`--junction-file` are always in micrometres.

**Metal is drawn as metal.** Layer 1 is the superconducting film itself. Many
fabrication files are drawn the other way round: a layer holds the areas where
the metal is *removed*. Convert such a file before you use it:

```python
import gdstk

chip = gdstk.rectangle((0, 0), (200, 60))
removed = [gdstk.rectangle((10, 34), (190, 40)),
           gdstk.rectangle((10, 20), (190, 26))]
metal = gdstk.boolean(chip, removed, "not", precision=1e-4, layer=1)

lib = gdstk.Library(unit=1e-6, precision=1e-9)
cell = lib.new_cell("TOP")
cell.add(*metal)
cell.add(gdstk.ellipse((15, 30), 3, layer=3))     # injection on the centre strip
cell.add(gdstk.ellipse((185, 30), 3, layer=4))    # return to ground
cell.add(gdstk.rectangle((60, 40), (140, 48), layer=5),
         gdstk.Label("SIDE", (100, 44), layer=5))
lib.write_gds("line.gds")
```

```bash
python run.py line.gds --Lsq 0.14 --seg 1.0 --out line
```

This small case gives $M = -0.176$ pH for `SIDE` (5 087 triangles).

**Cell.** The first top-level cell is read, with all its references. Choose
another cell with `--cell`.

**One layer is one union.** All polygons of a layer are merged before use. Two
polygons of layer 5 (or 3, 4, 6) that overlap or share an edge become **one**
surface (one injection point, and so on), with one name.

**Surfaces.** The flux is computed on the contour of each layer-5 polygon, the
normal being $+z$. Holes in a polygon are taken out.

**Pads.** The polygons of layers 3 and 4 act only where they overlap the metal.
`--pad-tol` simplifies finely drawn pads, and `--min-seg` simplifies the contours
of the metal (tolerances in µm).

## 4. The film

Give one of the two:

- `--Lsq`, the kinetic inductance per square in **pH**. This is usually the
  measured quantity.
- `--thickness` and `--lambda-london`, both in µm. The program uses
  $\Lambda = \lambda \coth(d/\lambda)$ and $L_\square = \mu_0 \Lambda$.

If `--Lsq` is given, it is used. The thickness is then only used to convert the
sheet current $K$ into a current density $J = K/d$ in the viewer.

## 5. The mesh and its convergence

The mesh is fine on the edges, where the current concentrates, and coarse
elsewhere. Four options control it.

| Option | Meaning | Default |
|---|---|---|
| `--seg` | Length of the edge segments in the region of interest (µm) | required |
| `--seg-far` | Length of the edge segments elsewhere | $5 \times$ `seg` |
| `--fine-radius` | The region of interest is this far around the surfaces of layer 5 and the junctions | $200 \times$ `seg` $/ 1.5$ |
| `--seg-max` | Largest size of the triangles inside the metal | $30 \times$ `seg` |

Without any layer-5 polygon and junction, all edges are meshed at `--seg`. The
injection pads do not count in the region of interest. `--mesh-only` stops after
the meshing and prints size statistics, without solving: use it to size a run.

### Limit the interior triangles

The default `--seg-max` of $30 \times$ `seg` lets the triangles inside the metal
grow large. This is too coarse for the metal under an airbridge a few µm high,
where the current varies on the scale of the height. Set `--seg-max` to a few µm
there. On the example, at `--seg 0.45`:

| Surface, source `IN_A` | `--seg-max` default (13.5 µm) | `--seg-max 3` |
|---|---|---|
| `L0` | −0.0420 pH | 0.0357 pH |
| `HOLE` | 0.00968 pH | 0.00995 pH |
| `BRIDGE_AREA` | −0.236 pH | −0.242 pH |

### Check the convergence

`converge.py` runs `run.py` for several values of `--seg` with the other mesh
parameters fixed, then extrapolates $M$ to `seg` $\to 0$. Give `--grid`, so that
the grid of the fast solver is the same for all runs. It passes all other
options to `run.py`.

```bash
python converge.py example.gds --seg 0.45,0.3,0.2 --seg-max 3 --grid 1 \
    --Lsq 0.14 --no-pillars --no-plot --out conv
```

Do not give `--current` here: the table of $L = 2E/I^2$ of the convergence
report assumes $I = 1$ mA. $M$ does not depend on the current, as long as
`--nonlinear` is off. The junction of the example then carries more than its
critical current, and `run.py` prints a warning, see [Junctions](#6-junctions).

The result, in pH (columns: the three meshes and the extrapolation):

| Surface, source | 0.45 µm | 0.3 µm | 0.2 µm | $M(\infty)$ |
|---|---|---|---|---|
| `L0`, `IN_A` | −0.0024 | 0.0192 | −0.0124 | −0.0755 |
| `HOLE`, `IN_A` | 0.0112 | 0.0106 | 0.0110 | 0.0117 |
| `HOLE`, `IN_B` | 0.0154 | 0.0137 | 0.0144 | 0.0158 |
| `BRIDGE_AREA`, `IN_A` | −0.236 | −0.237 | −0.239 | −0.244 |
| `BRIDGE_AREA`, `IN_B` | −0.661 | −0.662 | −0.664 | −0.670 |

`BRIDGE_AREA` changes by about 1 % between the two finest meshes, `HOLE` by 3 to 5 %.
`L0` lies entirely on continuous metal: its true flux is close to zero, and what
you see is the discretisation noise, about $10^{-2}$ pH here. A relative change
means nothing for such a term, nor does its extrapolation. The noise comes from the
interior triangles: with `--seg-max 1` it is about $10^{-3}$ pH.

The extrapolation uses the order 1 unless it can fit one (see the `p` column of
`conv_convergence.md`). Judge the result from the change between the two finest
meshes, not from the extrapolation alone.

## 6. Junctions

Each rectangle of layer 6 is a junction, a linear inductance
$L_J = \Phi_0 / (2\pi I_c)$. It closes a cut of the metal and has to be the only
connection between its two sides: a patch narrower than the track is shorted by
the metal around it.

Its parameters come from, in this order:

1. a GDS TEXT inside the rectangle, on layer 6: `EJ=20GHz`, `Ic=40nA`,
   `LJ=8nH` or `Rn=8kOhm Delta=180ueV` (a text converted into polygons does not
   work);
2. `--junction-file`, a JSON list such as
   `[{"x": 100.5, "y": 60, "EJ_GHz": 20}]`, with the keys `EJ_GHz`, `Ic_uA`,
   `LJ_nH`, or `Rn_Ohm` and `Delta_ueV`;
3. the default of the command line, `--EJ` (GHz), `--Ic` (µA) or `--LJ` (nH).

`--nonlinear` iterates $L_J(I) = L_{J0} / \sqrt{1 - (I/I_c)^2}$. The report gives
$I_J$, $I_J/I_c$ and the phase of each junction. If $\lvert I_J \rvert \ge I_c$,
a warning says that no static solution exists: lower `--current` or `--Bext`.

!!! warning "`--nonlinear` is not the solution for a static bias"
    $L_{J0} / \sqrt{1 - x^2}$, with $x = I_J/I_c$, is the inductance seen by a
    small signal around the bias. The flux across a junction that carries a
    constant current needs $L_{J0} \arcsin(x) / x$. For a static bias the option
    gives an $I_J$ that is too low (9 % at $x = 0.58$, 13 % at $x = 0.80$ in
    [example 7](examples.md)), and it can report that no static solution exists
    when there is one. The iteration also stops after 20 steps without a message.
    Example 7 shows the corrected iteration in Python. For $I_J \ll I_c$ the
    linear model is enough.

!!! warning "Mesh of a short junction"
    The mesh needs nodes between the two electrodes. If the run stops with
    `a single contact region`, reduce `--seg` well below the length of the
    rectangle along the current, or draw a longer rectangle. In the current
    version the local refinement inside the rectangle has no effect. On the
    example (1 µm long rectangle), `--seg 0.45` runs and `--seg 0.6` fails; a
    4 µm long rectangle runs at `--seg 1.5`. Some other mesh options can still
    fail at a small `--seg`, so check each new combination.

## 7. Airbridges and pillars

A polygon of layer 2 is the top view of a bridge. It is a sheet at the height
`--bridge-height` (default 3 µm), and its feet are the areas where it overlaps
the metal of layer 1. Draw the feet with the size that they have on the chip, and
inside the metal: a strip of the bridge that goes beyond the edge of the metal is a
sheet at the height of the bridge, also beside a foot. On a line 1 µm wide with a
bridge 1.2 µm wide, 30 µm feet and a height of 10 µm, the two strips take a third of
the current and a mutual inductance is 6 % low (0.7 % at a height of 3 µm).

- `--bridge-feet ends` (default): only the two overlap areas furthest apart are
  feet. The bridge flies over the others, for example the centre conductor of a
  waveguide. `all` makes each overlap area a contact.
- `--bridge-shape rect` (default) replaces each polygon by its closest rectangle.
  `exact` keeps the polygon. `--bridge-snap-angle` (default 0.5°) aligns a
  slightly tilted rectangle with the axes; 0 disables it.
- The bridge film is that of layer 1, unless you give `--bridge-Lsq` (pH), or
  `--bridge-thickness` and `--bridge-lambda`. With `--Lsq` for layer 1, give
  **both** `--bridge-thickness` and `--bridge-lambda`, or `--bridge-Lsq`.

`--bridge-contact` chooses the model of a foot:

- `edge` (default): the foot lies on the film. The film carries the current under
  the foot, and the current climbs along the edge of the film under the bridge.
- `foot`: the whole foot is one node of the model, as until version 1.0.0. **No
  current is computed under a foot**, and its flux is missing. In
  [example 9](examples.md#9-a-line-through-an-airbridge-with-large-feet) a mutual
  inductance is 46 % low with 22 µm feet, against 0.7 % with `edge`. Use it only to
  reproduce an older result.

If the slot is narrower than the bridge, the two feet are one region. The program
prints that the bridge has only one foot. The result is valid with `edge`, but the
current printed for the contact is the net one (example 6).

A bridge can pass over a junction, also when the junction starts at the edge of a
foot: the current then divides between the two.

With `edge`, a part of a bridge narrower than 0.01 µm (or twice `--min-seg`, if this
is larger) is ignored, because the rounding of the contours gives such strips. The
program prints a warning when the whole opening under a bridge is that narrow.

Each contact has a vertical **pillar** of square base
`--pillar-side` (default 30 µm) and height `--pillar-height` (default the bridge
height), with self and mutual inductances.

!!! warning "Low airbridges: use `--no-pillars`"
    The pillar formulas hold only if the height is much larger than the side.
    With the default side of 30 µm and a 3 µm bridge they are outside their
    validity: the program computes a self inductance of 2.25 pH from them,
    which is not a physical value for such a contact. Use `--no-pillars`
    (perfect vertical contacts) for low airbridges. Keep the pillars for tall
    structures such as wire bonds (a 200 µm pillar of side 30 µm: 89 pH).

The report gives the current of each contact, upward positive.

## 8. Ground returns

Each polygon of layer 4 is a return to ground through a resistance, 0.01 Ω by
default. Only the pads connected in DC to the injection point carry current,
through metal or bridges. The current splits as the conductances:

$$
I_k = I \, \frac{1/R_k}{\sum_{l \in C} 1/R_l} \quad (k \in C),
$$

where $C$ is the set of pads on the same piece of metal as the source. With equal
resistances, the value of $R$ does not matter. For unequal ones, give
`--ground-resistances r0,r1,...` (Ω), one for each layer-4 polygon in the order
of increasing centroid $x$, then $y$. The report prints the shares.

The program stops if no pad is connected to a source, or if a source overlaps two
pieces of metal that are not connected.

## 9. Uniform field

`--Bext B` applies a field of `B` µT along $+z$, in a computation of its own,
without injected current. Layers 3 and 4 may then be empty; if they are not, $M$
is computed too.

```bash
python run.py example.gds --Lsq 0.14 --seg 0.45 --seg-max 3 --no-pillars --Bext 10 --out field
```

The result is the **flux concentration** $C = \Phi / (A B)$ of each surface, of
net area $A$. $C = 1$ without superconductor, $C < 1$ where metal screens the
field, $C > 1$ where the expelled flux is pushed. A hole inside a closed loop of
metal keeps no flux, $C \approx 0$. The effective area of a surface is $C A$.

## 10. Reading the report

`<out>_report.md` holds, in this order:

1. **Program and invocation**: version, fingerprint of the sources, git commit,
   the command you typed and the same command with every option written out.
2. **Matrix M** (pH), rows = surfaces, columns = injection points. The sign
   follows the normal $+z$ (counter-clockwise).
3. **Eigenvalues of $M^{-1}$** (mA/$\Phi_0$): the current, along each
   eigen-direction, that produces one flux quantum. They exist only if $M$ is
   square and regular; otherwise the report gives the inverses of the singular
   values. They can be complex, since $M$ is not symmetric in general.
4. **Applied field** (with `--Bext`): $\Phi$, concentration, magnetic moment and
   the check $B m_z / (-2E) = 1$.
5. **Model parameters**, the bridge rectangles, the **mesh**, the **injection
   points** (energy, $L = 2E/I^2$, iterations, residual).
6. **Flux surfaces**, **pillar currents**, **junctions**, **output files** and,
   in an appendix, the value and origin of **every option**.

Read the warnings of the console too: some (a bridge that is ignored or not
connected, pads without mesh node) appear only there.

Look at a current map in a window, or write images:

```bash
python viewer.py result_solution.npz
python viewer.py result_solution.npz --png zoom.png --map 1 --log
```

In the window: `i` / `I` next or previous map, `l` linear or logarithmic scale,
`S` streamlines of the visible area, `q` arrows, `c` clear, mouse wheel to zoom,
left click to print $K$ and $J$ at a point.

## 11. From Python

Run from the folder of the repository (or use `from scdc.run import run`).

```python
from run import run

model, sols, res = run("example.gds", seg_len=0.45, seg_max=3,
                       L_square=0.14e-12,      # henry per square
                       current=1e-6, pillars=False, Bext=10.0,
                       out_prefix="api", plot=False, verbose=False)

print(res["M"] * 1e12)                 # pH, shape (n_surfaces, n_sources)
print(res["L_eff"] * 1e12)             # pH, one per source
print(res["field"]["concentration"])   # one per surface, with Bext only
J = sols[0].current_density(0.18)      # A/um^2 for a film 0.18 um thick
```

The names of the arguments differ from the command line: `seg_len` for `--seg`,
`lambda_L` for `--lambda-london`, `L_square` in **henry** for `--Lsq`,
`pillars=False` for `--no-pillars`, `out_prefix` for `--out`,
`log_color` for `--log`, `plot=False` for `--no-plot`,
`junction_default=dict(EJ_GHz=20)` (or `Ic_uA`, `LJ_nH`) for `--EJ`, `--Ic`,
`--LJ`, and `bridge_L_square` in **henry** for `--bridge-Lsq`. The other options
keep their name with underscores.

A non-zero trapped flux in a hole is not an argument of `run`. It exists only in
the solvers, `solver.solve_currents` and `fast.solve_currents_fast`
(`fluxoid={hole_index: n}`). `run.solve_model` accepts a model built by hand,
without GDS. See the [API reference](api_reference/run.md).

## 12. All options of `run.py`

| Option | Default | Effect |
|---|---|---|
| `gds` | required | Input file |
| `--seg` | required | Edge segment length in the region of interest (µm) |
| `--seg-far` | 5 × seg | Edge segment length elsewhere (µm) |
| `--fine-radius` | 200 × seg / 1.5 | Extent of the region of interest (µm) |
| `--seg-max` | 30 × seg | Largest interior triangle (µm) |
| `--thickness` | none | Film thickness (µm) |
| `--lambda-london` | none | London depth (µm) |
| `--Lsq` | none | Sheet inductance (pH/square) |
| `--current` | 1e-3 | Injected current (A) |
| `--Bext` | none | Uniform field along $+z$ (µT) |
| `--out` | `scdc` | Prefix of the output files |
| `--EJ`, `--Ic`, `--LJ` | none | Default junction: GHz, µA, nH |
| `--junction-file` | none | JSON file of junction parameters |
| `--nonlinear` | off | Iterate the small-signal $L_J(I)$; not valid for a static bias (section 6) |
| `--bridge-height` | 3.0 | Height of the bridges (µm) |
| `--bridge-Lsq` | none | Sheet inductance of the bridges (pH/square) |
| `--bridge-thickness`, `--bridge-lambda` | as layer 1 | Bridge film (µm) |
| `--bridge-feet` | `ends` | `ends` or `all` |
| `--bridge-contact` | `edge` | `edge` (the film carries the current under a foot) or `foot` (a foot is one node) |
| `--bridge-shape` | `rect` | `rect` or `exact` |
| `--bridge-snap-angle` | 0.5 | Alignment of tilted bridges (degrees) |
| `--pillar-side` | 30.0 | Side of the pillar base (µm) |
| `--pillar-height` | bridge height | Pillar height (µm) |
| `--pillar-lambda` | as bridges | London depth of the pillars (µm) |
| `--no-pillars` | off | Perfect vertical contacts |
| `--loop-z` | 0.0 | Height of the layer-5 surfaces (µm) |
| `--ground-resistances` | 0.01 Ω each | Comma-separated list (Ω) |
| `--layer-metal`, `--layer-bridge`, `--layer-source` | 1, 2, 3 | Layer numbers |
| `--layer-ground`, `--layer-loop`, `--layer-junction` | 4, 5, 6 | Layer numbers |
| `--cell` | first top-level cell | Cell to read |
| `--scale` | 1.0 | Factor to micrometres |
| `--min-seg` | none | Simplification of the metal contours (µm) |
| `--pad-tol` | none | Simplification of the pads (µm) |
| `--mesh-only` | off | Stop after the mesh and print statistics |
| `--no-plot` | off | No PNG |
| `--show` | off | Open the interactive window at the end |
| `--log` | off | Logarithmic colour scale |
| `--dense` | off | Direct dense solver, small meshes only (checks) |
| `--backend` | `auto` | `numpy`, `mlx`, `torch` or `auto` |
| `--near-cells` | 4 | Radius of the exact near field, in grid cells |
| `--near-hmax` | none | Cap on the triangle size in that radius (µm), limits memory |
| `--grid` | median triangle size | Grid spacing of the fast solver (µm) |
| `--version` | | Print the version |

## Traps

| Symptom or risk | Cause | What to do |
|---|---|---|
| Fewer surfaces (or sources) than drawn | Overlapping polygons of one layer are merged | Leave a gap between them |
| Flux under a low airbridge changes with `--seg-max` | Default interior triangles, up to 30 × seg, are too coarse | Set `--seg-max` to a few µm and check the convergence |
| Bridge result different from version 1.0.0 | A foot was one node: no current under it | Keep `edge`; `--bridge-contact foot` gives the old value |
| Pillar inductance that looks wrong | Formula valid for height ≫ side; default side 30 µm | `--no-pillars` for low airbridges |
| Empty result, huge chip, or meshing that never ends | GDS not in µm | `--scale` (metres: `--scale 1e6`) |
| Current in the slots instead of the metal | Layer 1 drawn as "metal removed" | Draw the metal, see [Preparing a GDS](#3-preparing-a-gds) |
| `a single contact region` | Junction shorter than the mesh segments | Reduce `--seg` or lengthen the rectangle |
| `no ground pad is connected in DC` | A cut or a missing bridge between source and returns | Check the metal and layer 4 |
| Error with `--Lsq` and `--bridge-lambda` | No thickness for the bridge film | Give `--bridge-thickness` too, or `--bridge-Lsq` |
| `SCDC_BACKEND` has no effect | `run.py` always passes `--backend` (default `auto`) | Use `--backend` |
| $L$ wrong in the convergence report | Its table assumes 1 mA | Do not give `--current` to `converge.py` |
| `Triangle failed` | Invalid polygons or vertices closer than $10^{-4}$ µm | Look at `scdc_pslg_debug.npz`, clean the GDS, `--min-seg` |
