# Theory

This page states the model that scdc solves, how it is discretised and where it
stops being valid. Lengths are in µm in the code; the formulas below hold in any
consistent unit system.

## Current sheets and energy

Each superconducting film of thickness $d$ and London depth $\lambda$ is replaced
by a sheet at the height $z_s$ that carries a sheet current
$\mathbf{K}(\mathbf{r})$ (current per unit width). Its energy has a kinetic part,
local, and a magnetic part, that couples all pairs of points:

$$
E[\mathbf{K}] = \frac{\mu_0 \Lambda}{2} \int \lvert \mathbf{K} \rvert^2 \, \mathrm{d}A
+ \frac{\mu_0}{8\pi} \iint
\frac{\mathbf{K}(\mathbf{r}) \cdot \mathbf{K}(\mathbf{r}')}{\lvert \mathbf{r} - \mathbf{r}' \rvert}
\, \mathrm{d}A \, \mathrm{d}A' .
$$

The film enters only through the effective penetration depth

$$
\Lambda = \lambda \coth\frac{d}{\lambda}
\;\longrightarrow\;
\begin{cases}
\lambda^2/d & (d \ll \lambda), \\
\lambda & (d \gg \lambda),
\end{cases}
$$

which is what makes this a two-dimensional London model. The corresponding Pearl
length is $2\Lambda$. The kinetic inductance per square is
$L_\square = \mu_0 \Lambda$, that is $\mu_0 \lambda^2 / d$ for a thin film, or
$\hbar R_\square / (\pi \Delta)$ for a dirty one with normal sheet resistance
$R_\square$ and gap $\Delta$. Since $L_\square$ is usually what one measures, it
can be given directly (`--Lsq`).

What decides the shape of the current is the ratio of $\Lambda$ to the width $W$
of a track. For $\Lambda \gg W$ the kinetic term dominates and the current is
uniform. For $\Lambda \ll W$ the magnetic term dominates, the current piles up on
the edges, as $1/\sqrt{s}$ at a distance $s$ from an edge, and the interior of a
wide plane carries very little.

## Why a minimisation

In a steady DC state, $\partial(\Lambda \mathbf{J})/\partial t = \mathbf{E} = 0$
in a superconductor. Every film is therefore equipotential and the network is
purely inductive. Two consequences follow.

**The split between the ground returns is fixed.** A *galvanic cluster* is a set
of metal pieces joined by metal or by bridge feet. All returns of the cluster $C$
of the source sit at one potential $V_C$, so that $I_k = V_C / R_k$, hence

$$
I_k = I \, \frac{1/R_k}{\sum_{l \in C} 1/R_l} \quad (k \in C), \qquad
I_k = 0 \quad (k \notin C).
$$

With identical resistances the shares are exactly equal, $I/N_C$ with $N_C$ the
number of pads of the cluster, and their value does not matter. A piece of metal
without a DC path to the source gets no net current but still carries screening
currents, which the model computes. A source that overlaps two disjoint pieces
has an undefined split and is refused; a return pad that overlaps two pieces
contributes, for each source, only on the cluster of that source.

**The distribution inside the metal depends on history.** DC laws alone do not
fix it, because any trapped flux could stay. For a circuit cooled in zero field
and then fed with a current ramped from 0 to $I$, the state reached is the unique
minimum of $E$ under current conservation, injection at the terminals and
fluxoid quantisation with $n = 0$ in every hole. That is the state computed.

Stationarity of $E$ gives the London equation integrated over the thickness,

$$
\mu_0 \Lambda \mathbf{K} + \mathbf{A} = -\frac{\hbar}{2e} \nabla\theta ,
$$

with $\mathbf{A}$ the vector potential and $\theta$ the phase of the condensate,
and, around each hole $C_k$,

$$
\oint_{C_k} (\mu_0 \Lambda \mathbf{K} + \mathbf{A}) \cdot \mathrm{d}\boldsymbol{\ell}
= n_k \Phi_0, \qquad \Phi_0 = \frac{h}{2e}, \quad n_k = 0 \text{ by default.}
$$

The low-level solvers accept `fluxoid={hole_index: n}` to impose trapped flux. The
contour $C_k$ of a hole runs clockwise, so $n_k = +1$ gives a clockwise current and
a flux along $-z$.

## Mutual inductances

Each injection polygon $j$ is treated alone, with the current $I$ in it and all
other injection polygons being plain metal. With $\Phi_i^{(j)}$ the flux through
surface $i$,

$$
M_{ij} = \frac{\Phi_i^{(j)}}{I} .
$$

For a square, regular $M$, the eigenvalues $\lambda_k$ of $M^{-1}$ give the
currents $\lambda_k \Phi_0$ that produce one flux quantum along each
eigen-direction. $M$ need not be symmetric (surfaces and sources are different
objects), so that $\lambda_k$ can be complex.

## Discretisation

The metal is cut into triangles, with $\mathbf{K}$ constant on each, written as

$$
\mathbf{K} = \mathbf{K}_\mathrm{seed} + \sum_b \alpha_b \mathbf{F}_b + \hat{\mathbf{z}} \times \nabla g .
$$

- $\mathbf{K}_\mathrm{seed}$ is any conservative current that carries the
  injection, taken from an auxiliary resistive problem
  $\nabla \cdot (\sigma \nabla V) = 0$.
- The $\mathbf{F}_b$ are loop fields of the airbridges, one per independent cycle
  of the graph whose vertices are the connected pieces of metal and of bridges
  and whose edges are the contacts. A bridge that joins two points of the same plane
  adds a degree of freedom; a bridge that is the only path between two planes
  does not.
- $g$ is a stream function, linear on each triangle (P1), constant along each
  boundary contour, with one free constant per hole and $g = 0$ on the outer
  contour of each connected piece. Its term has zero divergence by construction.
  Along a contact line of a bridge, $g$ has more unknowns, shared by the film and the
  bridge: see [Airbridges](#airbridges-feet-and-pillars).

The energy is then a quadratic form in $(g, \alpha)$, and its minimum solves a
linear system of size (number of degrees of freedom of $g$) + (number of loops).

The interaction of two triangles,
$G_{TT'} = \int_T \int_{T'} \mathrm{d}A \, \mathrm{d}A' / \lvert \mathbf{r} - \mathbf{r}' \rvert$,
is computed with a three-point quadrature on each. The self term takes the exact
value of a disk of the same area $A$ and radius $a = \sqrt{A/\pi}$,

$$
\iint \frac{\mathrm{d}A \, \mathrm{d}A'}{\lvert \mathbf{r} - \mathbf{r}' \rvert}
= \frac{16\pi}{3} a^3 ,
$$

which follows from the mean inverse distance
$\langle 1/r \rangle = 16/(3\pi a)$ between two points of a disk.

### Graded mesh

The current is concentrated on the edges, so that this is where resolution
matters. Edges are cut at `seg` near the surfaces of interest, at `seg_far`
farther away, and the triangles grow toward the interior up to `seg_max`. On a
10 mm chip, the metal can have more than a metre of perimeter, and a uniform
mesh of 1.5 µm would exceed $10^8$ triangles.

### Fast solver

The dense system grows as the square of the number of triangles. By default the
program uses a precorrected FFT (Phillips and White), well suited to flat
sheets:

1. the sources $A_T \mathbf{K}_T$ are projected on a regular grid (sparse
   operator $S$), the $1/r$ interaction on the grid is a convolution computed by
   FFT, and $S^\mathsf{T}$ brings the potential back: the far field is
   $S K S^\mathsf{T}$, symmetric;
2. for pairs of triangles closer than `near_cells` times the larger of the grid
   spacing and the triangle sizes, the grid value is replaced by the exact one (a
   sparse correction);
3. the energy is minimised by conjugate gradient, preconditioned by a sparse
   factorisation of the local part of the operator.

The cost of an iteration grows as $N \log N$ and the memory as $N$. The README of
the project reports 10 to 40 iterations, 7 s for 30 000 triangles and 30 s for
120 000 on a laptop, where the dense matrix would need 115 GB, and a deviation
of 0.04 % in energy from the dense solver on a mesh whose element sizes differ by
a factor 21.

## Josephson junctions

For $I \ll I_c$ a junction is a linear inductance

$$
L_J = \frac{\Phi_0}{2\pi I_c} = \frac{(\Phi_0 / 2\pi)^2}{E_J}, \qquad
E_J = \frac{\Phi_0 I_c}{2\pi} .
$$

A rectangle of length $\ell$ along the current and width $w$, of sheet
inductance $L_\square^J$, has $L = L_\square^J \ell / w$ if its current is
uniform, which holds when the kinetic term dominates. It therefore receives its
own penetration depth

$$
\Lambda_J = \frac{L_J \, w}{\mu_0 \, \ell} .
$$

Real patches are not always clean rectangles. The code takes as active zone the
part of the polygon that sticks out of the metal (the whole polygon if it lies on
metal), finds the two largest contact zones with the outside metal (electrodes A
and B) and solves Laplace's equation in the patch with $V = 0$ on A and $V = 1$
on B:

$$
G = \int \lvert \nabla V \rvert^2 \, \mathrm{d}A, \qquad
F = \frac{L}{L_\square} = \frac{1}{G}, \qquad
\Lambda_J = \frac{L_J}{\mu_0 F}, \qquad
I_J = \int_J \mathbf{K} \cdot \nabla V \, \mathrm{d}A .
$$

For a rectangle this gives back $F = \ell / w$, and $I_J$ is exact for any
conservative current in the patch. A patch that touches more than two zones of
metal gives a warning. A patch narrower than the track is shorted by the film
around it, as a real inductance in parallel with a superconductor would be.

$I_c$ can be given through the normal resistance by the Ambegaokar–Baratoff
relation at zero temperature, $I_c R_n = \pi \Delta / (2e)$. With the nonlinear
option, $L_J(I) = L_{J0} / \sqrt{1 - (I/I_c)^2}$ is iterated on the current of
each junction. This is the inductance seen by a small signal around a bias. The
phase of a junction that carries a constant current is $\varphi = \arcsin(I/I_c)$,
which needs $L_J = L_{J0} \arcsin(x)/x$ with $x = I/I_c$. The option is therefore
not exact for a static bias: see [example 7](examples.md) for the size of the
error and for a corrected iteration.

**Validity.** $I_J$ small compared with $I_c$, no DC voltage across the junction.
The junction has no capacitance and no dynamics, which is consistent with a
static computation.

## Airbridges, feet and pillars

The feet of a bridge are its overlaps with the metal. By default only the two
overlaps furthest apart are feet, so that a bridge flies over what lies between
them.

### Contact along the edge of the film (default)

A foot lies on the film (`--bridge-contact edge`):

- under a foot the two layers are one conductor. The film of layer 1 carries the
  current, with the two sheet inductances in parallel,
  $\Lambda = \Lambda_1 \Lambda_b / (\Lambda_1 + \Lambda_b)$;
- the part of the bridge that is not on a foot is a sheet at the height $h$;
- the two sheets meet along the **contact line**, the edge of the film under the
  bridge. The mesh of the raised part has the same nodes as the film on this line.

The current that climbs at each point of the line is an unknown. Each interior
node $n$ of a contact line adds one term to $\mathbf{K}$,

$$
\mathbf{K}_n = h_n \, \hat{\mathbf{z}} \times \nabla \left( \varphi_n^\mathrm{film} + \varphi_n^\mathrm{bridge} \right),
$$

with $\varphi_n$ the hat function of the node in each sheet and $h_n$ the unknown. The
current that leaves the film through a segment of the line is the difference of
$h$ between its two ends, and the same current enters the bridge through the same
segment: the two sheets behave as one film folded along the line. In the auxiliary
problem of $\mathbf{K}_\mathrm{seed}$ the two nodes of each point have one
potential, point by point. The current climbs a height $h$ without a field of its
own, except the lumped inductance of the pillars below.

**Over a junction.** A junction that starts at the edge of a foot goes on under the
bridge, so three sheets meet on the contact line: the film, the junction and the
bridge. The hat function $\varphi_n^\mathrm{film}$ is then restricted to the film, without
the triangles of the junction. The ordinary unknown of the node carries the current
that enters the junction, and $h_n$ the current that climbs.

A bridge at $h = 0$ is the same problem as a film without the opening. The tests
compare the two on slots of several shapes: the energy agrees within 0.1 %. When the
kinetic energy dominates, the solution can also be compared with a solve for the
potential on the glued sheets, junctions included: the energy tends to the same value
from above, with a difference of 0.1 to 0.5 % for segments of 1 µm on a film 20 µm wide.

### A foot as one node

With `--bridge-contact foot`, the only model until version 1.0.0, the whole bridge
is a sheet at the height $h$, and all the mesh nodes of a foot (film and bridge)
are one single node of the current problem: the current crosses the area of a foot
at no energy cost, as in a perfect short. $\mathbf{K}_\mathrm{seed}$ vanishes inside
a foot (all its nodes are at one potential) and $\hat{\mathbf{z}} \times \nabla g$ adds
no net current through a section of a line. Where a bridge is the only path, the
current between the two edges of a foot is therefore absent, and so is its flux.
[Example 9](examples.md#9-a-line-through-an-airbridge-with-large-feet) compares the
two models with the exact flux.

### Rectangle fit

Each bridge polygon $P$ is replaced by default by the rectangle $R$ of smallest
symmetric difference,

$$
\lvert P \,\triangle\, R \rvert = \lvert P \rvert + \lvert R \rvert - 2 \lvert P \cap R \rvert .
$$

Two orientations are tried, the principal axes of the second-moment tensor of $P$
(exact for a shape with two orthogonal mirror axes) and the minimum-area
bounding rectangle (rotating calipers, which also works for square-like shapes).
The first rectangle is centred on the centroid with sides
$\sqrt{12 \sigma_u^2}$ and $\sqrt{12 \sigma_v^2}$, then each edge is moved, at
fixed orientation, to the minimum of $\lvert P \triangle R \rvert$. Since

$$
\frac{\partial \lvert P \triangle R \rvert}{\partial u_1} = (v_1 - v_0) - 2 \ell(u_1),
$$

where $\ell(u)$ is the length of the segment $\{u\} \times [v_0, v_1]$ inside $P$,
each optimal edge has half of its length inside $P$. For a rectangle whose corners
are rounded or chamfered by up to a quarter of the shorter side, the result is the
unrounded rectangle.

### Pillar inductance

A vertical current makes no $B_z$ and does not couple to the horizontal sheets
(the product $\mathbf{J} \cdot \mathbf{J}'$ of the Neumann kernel is zero). The
pillars therefore enter only through their own inductance matrix $L_p$, with the
energy

$$
E_p = \tfrac{1}{2} \mathbf{I}^\mathsf{T} L_p \mathbf{I},
$$

$I_k$ being the current flowing up pillar $k$. For a pillar of square base of
side $a$, height $h$, London depth $\lambda$, with the geometric mean distance of
the square contour $R = 0.5823\,a$ (Rosa 1908, Grover 1946),

$$
L = \frac{\mu_0 h}{2\pi} \left[ \ln\frac{2h}{R} - 1 + \frac{R}{h} \right]
+ \frac{\mu_0 \lambda h}{4a} ,
$$

and between two parallel pillars whose axes are a distance $D$ apart,

$$
M = \frac{\mu_0 h}{2\pi} \left[ \ln\!\left( \frac{h}{D} + \sqrt{1 + \frac{h^2}{D^2}} \right)
- \sqrt{1 + \frac{D^2}{h^2}} + \frac{D}{h} \right] .
$$

For $a = 30$ µm, $h = 200$ µm and $\lambda = 0.09$ µm, $L = 88.9$ pH and
$M(100\ \mu\text{m}) = 33.0$ pH, so that the go-and-return path of a bridge has
$L_1 + L_2 - 2M = 111.8$ pH.

**Validity.** $h \gg a$ and $D \gg a$; the relative errors are of order
$(a/h)^2$ and $(a/D)^2$. A low airbridge ($h = 3$ µm with $a = 30$ µm) is far
outside this range: use `--no-pillars`.

The current $I_k$ is the discrete divergence of $\mathbf{K}$ summed over the nodes
of the contact, a linear function of $\mathbf{K}$, so that the term stays quadratic
(of rank equal to the number of contacts). There is one pillar per contact line, at
its middle. Two lines of one foot can be closer than the side $a$: $D$ is then
replaced by the mean distance $0.5823\,a$ of the section, so that $M$ stays below $L$.

## Flux

The flux is obtained from Stokes' theorem,

$$
\Phi = \oint_{\partial S} \mathbf{A} \cdot \mathrm{d}\boldsymbol{\ell}, \qquad
\mathbf{A}(\mathbf{r}) = \frac{\mu_0}{4\pi} \sum_T \frac{A_T \mathbf{K}_T}{\lvert \mathbf{r} - \mathbf{r}_T \rvert}
$$

(with a finer quadrature for nearby triangles), rather than from
$\int_S B_z \, \mathrm{d}A$: $\mathbf{A}$ of a current sheet is continuous
everywhere, whereas $B_z$ is not in the plane of the film. A surface may therefore
lie in the plane of the metal. The normal is $+\hat{\mathbf{z}}$; the outer contour
is traversed counter-clockwise and the holes clockwise.

## Applied perpendicular field

A uniform field $B \hat{\mathbf{z}}$ is computed on its own, without injected
current (no DC current can be sustained through the resistances of the pads).
The functional minimised is the energy plus the work of the applied potential,

$$
G[\mathbf{K}] = E[\mathbf{K}] + \int \mathbf{K} \cdot \mathbf{A}_\mathrm{ext} \, \mathrm{d}A,
\qquad
\mathbf{A}_\mathrm{ext} = \frac{B}{2} \, \hat{\mathbf{z}} \times (\mathbf{r} - \mathbf{r}_c),
$$

whose stationarity reads
$\mu_0 \Lambda \mathbf{K} + \mathbf{A}_K + \mathbf{A}_\mathrm{ext} = -(\hbar/2e) \nabla\theta$,
with $n = 0$ in every hole for the fluxoid including $\mathbf{A}_\mathrm{ext}$.
This is the state of a circuit cooled in zero field, to which $B$ is then applied.
A field-cooled state, with trapped flux, is not computed.

Because $\mathbf{A}_\mathrm{ext}$ is linear, the integral is exactly
$\sum_T A_T \mathbf{K}_T \cdot \mathbf{A}_\mathrm{ext}(\mathbf{c}_T)$ with
$\mathbf{c}_T$ the centroid. It has no $z$ component and does not act on the
pillars. The result does not depend on $\mathbf{r}_c$: for
$\mathbf{K} = \hat{\mathbf{z}} \times \nabla g$,
$\int (\hat{\mathbf{z}} \times \nabla g) \cdot \nabla\chi \, \mathrm{d}A = \sum_c g_c \oint \nabla\chi \cdot \mathrm{d}\boldsymbol{\ell} = 0$.
For a bridge loop, the current of foot $k$ leaves the plane at the barycentre
$\mathbf{p}_k$ of the contact nodes of the plane and enters the bridge at the
barycentre $\mathbf{b}_k$ of those of the bridge. On a contact line they are the same
point. For a foot that is one node they differ on a mesh, so the loop is closed by the
segment between them, which adds

$$
\sum_k I_k \, \mathbf{A}_\mathrm{ext}\!\left( \tfrac{\mathbf{p}_k + \mathbf{b}_k}{2} \right) \cdot (\mathbf{b}_k - \mathbf{p}_k)
$$

to $G$. Without it, a bridge at a distance $D$ from $\mathbf{r}_c$ would receive a
spurious drive proportional to $D \, \lvert \mathbf{b}_k - \mathbf{p}_k \rvert$.

For a surface $S$ of net area $A$,

$$
\Phi = A B + \oint_{\partial S} \mathbf{A}_K \cdot \mathrm{d}\boldsymbol{\ell},
\qquad C = \frac{\Phi}{A B} .
$$

The report also gives the magnetic moment
$m_z = \frac{1}{2} \int (\mathbf{r} \times \mathbf{K}) \cdot \hat{\mathbf{z}} \, \mathrm{d}A$
(including the closure of the bridge loops) and checks $B m_z / (-2E) = 1$, which
holds at the minimum of a quadratic $G$ without injection (not printed with the
nonlinear junctions).

## Validation

`python validation.py` compares the solver with analytical results (no GDS or
mesher needed).

| Test | Result |
|---|---|
| Mutual inductance annular sheet / coaxial loop against Maxwell's formula | 0.001 % to 0.006 % |
| Current conservation across a cut | 1.000000 mA for 1 mA imposed |
| Profile $(I/\pi)/\sqrt{(W/2)^2 - y^2}$ of a track, $\Lambda \to 0$ | RMS deviation 1.6 % |
| Kinetic inductance of a track, large $\Lambda$, against $\mu_0 \Lambda \ell / W$ | 2 % |
| Fluxoid $n = 1$ in a ring, $2E = \Phi_0 I$ | exact to $10^{-6}$ |
| Junction patch of 0.5 and 5 nH in a track | deviation $2 \times 10^{-5}$ |
| Fast solver against dense assembly | 0.1 % on $E$, $\sim 10^{-3}$ on $\mathbf{K}$ |
| Ring 6–10 µm, $L = \Phi_0/I = 23.1$ pH against $\mu_0 R [\ln(8R/a) - 2] \approx 21.7$ pH | consistent |
| Disk in a field, $\Lambda \gg R$, $m = -\pi B R^4 / (8 \mu_0 \Lambda)$, two gauge centres | 0.99981 at $\Lambda/R = 5000$ |
| Disk in a field, $\Lambda \ll R$, $m = -8 B R^3 / (3 \mu_0)$ (Clem and Sanchez) | 0.903 at $\Lambda/R = 0.01$, 0.973 at 0.002 |
| Ring, reciprocity between the field response and the $n = 1$ state | exact |
| Bridge loop with pillars in a field: fast against dense, gauge centre moved | $2 \times 10^{-3}$, $10^{-12}$ |

`python -m pytest tests` checks the contact of the bridges (it needs `pytest`, gdstk,
shapely and triangle):

| Test | Limit of the test |
|---|---|
| Line through a bridge with feet of 5 and 22 µm, $M$ against the exact flux | 1.2 % |
| Bridge at $h = 0$ against the film without the opening, four shapes: energy, $M$ | 0.1 %, 1 % |
| Kinetic limit against a solve for the potential, bridge over a junction, seven shapes: energy | 0.6 % |
| Two bridges in parallel, fast against dense, with and without pillars | 0.2 % |
| Bridge loops in a field, gauge centre moved | $10^{-9}$ |

## Validity limits

The model solves the two-dimensional London problem. These are the usual causes
of disagreement with an experiment.

1. **Sheet model.** $d$ must be small compared with the lateral dimensions. For
   $d \gtrsim \lambda$ the current is not uniform across the thickness,
   $\lambda \coth(d/\lambda)$ is only a first correction, and a volume extraction
   (FastHenry, TetraHenry) is more faithful.
2. **Value of $\lambda$.** For a dirty film the relevant value is
   $\lambda_\mathrm{eff} = \lambda_L \sqrt{1 + \xi_0 / \ell}$ and depends on
   deposition, temperature and field. It is often the first source of error on
   the kinetic inductance, 10 % to 30 %.
3. **Real geometry.** An under- or over-etch of some tens of nanometres changes
   the edge current, and so the inductance, as soon as $\Lambda \ll W$.
4. **Airbridges.** They are flat sheets at one height, joined to the film along the
   edge of the film. The curvature of the bridge, the slope of its ends and the
   contact resistance are neglected. With `--bridge-contact foot` the current
   distribution over the foot is lost too, and a mutual inductance can be wrong by
   tens of percent
   ([example 9](examples.md#9-a-line-through-an-airbridge-with-large-feet)).
5. **Injection contacts.** The current profile inside the pads of layers 3 and 4
   comes from the resistive seed and is not relaxed. This changes the crowding in
   the pad, and very little the far field (see Khapaev and Kupriyanov).
6. **Vortices.** Trapped flux can be imposed in the holes of the layout, not at
   arbitrary places in the metal.
7. **Nonlinearity of the film.** $\Lambda(J)$ grows when $J$ approaches the
   critical density $J_c$; this is not included. At 1 mA in a track some µm wide
   the correction is generally below 1 %, but it dominates in constrictions.
8. **Chip edges and surroundings.** A finite ground plane, the package and
   couplings outside the layout are not described.

## References

- J. Pearl, *Current distribution in superconducting films carrying quantized
  fluxoids*, [Appl. Phys. Lett. **5**, 65 (1964)](https://doi.org/10.1063/1.1754056).
- E. H. Brandt and M. Indenbom, *Type-II-superconductor strip with current in a
  perpendicular magnetic field*,
  [Phys. Rev. B **48**, 12893 (1993)](https://doi.org/10.1103/PhysRevB.48.12893).
- R. Meservey and P. M. Tedrow, *Measurements of the kinetic inductance of
  superconducting linear structures*,
  [J. Appl. Phys. **40**, 2028 (1969)](https://doi.org/10.1063/1.1657905).
- J. R. Clem and A. Sanchez, *Hysteretic ac losses and susceptibility of thin
  superconducting disks*,
  [Phys. Rev. B **50**, 9355 (1994)](https://doi.org/10.1103/PhysRevB.50.9355).
- J. R. Clem and K. K. Berggren, *Geometry-dependent critical currents in
  superconducting nanocircuits*,
  [Phys. Rev. B **84**, 174510 (2011)](https://arxiv.org/abs/1109.4881).
- L. Bishop-Van Horn and K. A. Moler, *SuperScreen*,
  [Comput. Phys. Commun. **280**, 108464 (2022)](https://arxiv.org/abs/2203.13388).
- M. M. Khapaev, *Inductance extraction of multilayer finite-thickness
  superconductor circuits*, IEEE Trans. Microw. Theory Tech. **49**, 217 (2001).
- M. M. Khapaev, A. Yu. Kidiyarova-Shevchenko, P. Magnelind, M. Yu. Kupriyanov,
  *3D-MLSI*,
  [IEEE Trans. Appl. Supercond. **11**, 1090 (2001)](https://ieeexplore.ieee.org/document/919537/).
- M. M. Khapaev and M. Yu. Kupriyanov, *Inductance extraction of superconductor
  structures with internal current sources*,
  [arXiv:1412.3231](https://arxiv.org/abs/1412.3231).
- M. Kamon, M. J. Tsuk, J. K. White, *FastHenry, a multipole-accelerated 3-D
  inductance extraction program*,
  [IEEE Trans. Microw. Theory Tech. **42**, 1750 (1994)](https://doi.org/10.1109/22.310584).
- J. R. Phillips and J. K. White, *A precorrected-FFT method for electrostatic
  analysis of complicated 3-D structures*,
  [IEEE Trans. Comput.-Aided Des. **16**, 1059 (1997)](https://doi.org/10.1109/43.662670).
