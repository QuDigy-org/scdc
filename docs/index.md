# scdc

scdc computes where a direct current flows in the thin superconducting films of
a chip, and how much magnetic flux that current puts through the places you
choose (loops of SQUIDs, holes, slots). You draw the chip in a GDS file, and the
program returns current maps, a matrix of mutual inductances and a report.

It solves the two-dimensional London model: the films are infinitely thin sheets
with a kinetic inductance, and the current takes the distribution of minimum
(kinetic plus magnetic) energy. See [Theory](theory.md).

## What goes in

- **A GDS file** with one layer for each role (see the
  [layer convention](user_guide.md#2-the-layer-convention)): the metal, the
  airbridges, the places where the current enters, the places where it returns
  to ground, the surfaces whose flux you want, and, if needed, Josephson
  junctions.
- **The film**: its sheet inductance, or its thickness and London penetration
  depth.
- **A mesh size**, and optionally a current or a uniform magnetic field.

Lengths are in micrometres, currents in amperes, fluxes in webers.

## What comes out

With `--out result`:

| File | Content |
|---|---|
| `result_report.md` | Program version and command, matrix $M$, parameters, mesh, energies, fluxes, pillar and junction currents, value of every option |
| `result_mutual.csv` | $M_{ij} = \Phi_i / I_j$ in pH, one row per surface, one column per injection point |
| `result_current_<k>_<name>.png` | Map of the sheet current with streamlines, one per injection point |
| `result_solution.npz` | Mesh, current on each triangle, $M$, fluxes, names |
| `result_field.csv`, `result_current_Bext.png` | With `--Bext` only: flux concentration and screening currents |

## Which question, which output

| Question | What scdc gives | Option or function |
|---|---|---|
| How much flux does this flux line put into this SQUID loop? | Mutual inductance $M_{ij}$ (pH) | Layer 3 on the line, layer 5 on the loop |
| What current gives one flux quantum? | $\Phi_0 / M$; for a square matrix, the eigenvalues of $M^{-1}$ in mA/$\Phi_0$ | Report, `res["inv_eigenvalues"]` |
| How large is the crosstalk between several lines and loops? | The off-diagonal terms of $M$ | Several polygons on layers 3 and 5 |
| What is the inductance of the current path? | $L = 2E/I^2$ for each injection point | Report, `res["L_eff"]` |
| Where does the return current flow, where does it crowd? | Current maps, value of the current density at a point | `result_current_*.png`, `viewer.py` |
| How much current goes through each airbridge? | Current of each bridge contact | Layer 2, report section on pillar currents |
| What is the flux concentration of a loop in a uniform field? | $\Phi / (A B_\mathrm{ext})$ for each surface | `--Bext` |
| What current goes through a junction? | $I_J$, $I_J / I_c$, phase | Layer 6, `--EJ`, `--Ic`, `--LJ`; read the [warning on `--nonlinear`](user_guide.md#6-junctions) for a static bias |
| Is the result converged with the mesh? | $M$ for several mesh sizes and an extrapolation | `converge.py` |

## What scdc does not compute

- **Heat.** No Joule power, no temperature rise, in the chip, the bonds or the
  wiring.
- **Resistive parts.** The films are perfect superconductors. The 0.01 Ω of the
  ground returns only decides how the current splits between them.
- **Frequency effects.** No capacitance, no resonance, no S-parameters, no
  dynamics of the junctions.
- **Critical current and vortices.** The film has no maximum current density,
  and no vortex can be placed in the metal.
- **Field-cooled state.** The circuit is cooled in zero field. The command line
  keeps zero trapped flux in every hole.
- **Dielectrics.** The substrate does not enter a static magnetic problem, and
  scdc computes no electric quantity.
- **Thickness effects.** The current is uniform across the thickness, see the
  [validity limits](theory.md#validity-limits).

## Where to go next

- [User guide](user_guide.md): install, prepare a GDS, run, read the report.
- [Examples](examples.md): small cases with figures.
- [Theory](theory.md): the model, the method, the validation and the limits.
- [API reference](api_reference/run.md).
