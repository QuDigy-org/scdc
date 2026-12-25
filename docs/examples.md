# Examples

Nine small cases. Each one is a single script that draws a GDS, solves it, compares a
number with a known answer and saves one figure. Read them in order: the first three show
what the program computes, the next five show what you can use it for, and the last one
shows a drawing that gives a wrong result and how to draw it.

| # | Question | Script | Main number |
|---|---|---|---|
| 1 | Where does the current flow in a strip? | [ex1_strip.py](examples/ex1_strip.py) | edge crowding, $\Lambda/W$ |
| 2 | What is the inductance of a ring? | [ex2_ring.py](examples/ex2_ring.py) | $L = \Phi_0/I$ |
| 3 | What flux does a line put in a loop? | [ex3_line_loop.py](examples/ex3_line_loop.py) | $M$ in pH |
| 4 | Two lines, two loops: how much crosstalk? | [ex4_two_lines.py](examples/ex4_two_lines.py) | $2\times2$ matrix $M$ |
| 5 | How does a current return through a ground plane? | [ex5_ground_slot.py](examples/ex5_ground_slot.py) | current per path |
| 6 | Which share of the current takes an airbridge? | [ex6_airbridge.py](examples/ex6_airbridge.py) | share of $I$ |
| 7 | What does a current line do to a SQUID? | [ex7_squid.py](examples/ex7_squid.py) | $I_J/I_c$, phase |
| 8 | What does a uniform field do? | [ex8_field.py](examples/ex8_field.py) | flux concentration |
| 9 | Is $M$ right through a bridge with large feet? | [ex9_bridge_feet.py](examples/ex9_bridge_feet.py) | $M$ against the overlap |

## Before you start

The program computes **static** currents in thin superconducting films: no frequency, no
capacitance, no resistance inside the film. A film is described by one length, the
effective penetration depth

$$\Lambda = \lambda \coth(d/\lambda), \qquad L_\square = \mu_0 \Lambda ,$$

with $d$ the thickness, $\lambda$ the London length and $L_\square$ the kinetic inductance
per square. The current is a sheet current $K$, in A per µm of width.

The layers of the GDS are:

| layer | meaning |
|---|---|
| 1 | superconducting film |
| 2 | airbridges, seen from above |
| 3 | pad where the current enters, one computation per polygon |
| 4 | pads where it leaves to ground |
| 5 | surface where the flux is computed (no metal) |
| 6 | Josephson junction |

Install the dependencies (`pip install numpy scipy matplotlib shapely gdstk triangle`), then
run any script from the folder of the repository:

```bash
python docs/examples/ex1_strip.py
python docs/examples/ex1_strip.py work      # also keeps the GDS and the reports in work/
```

Each script prints lines of the form `expected / obtained / difference`. The run times given
below were measured on a laptop with 3 threads.

---

## 1. Current in a straight strip

**Question.** A current goes through a straight superconducting strip: is it uniform across
the width?

**Setup.** Strip $100 \times 10$ µm, 1 mA in at one end (layer 3), out at the other (layer 4).
Three films: $\Lambda = 0.1$, $1$ and $10$ µm, so $\Lambda/W = 0.01$, $0.1$ and $1$.

```bash
python docs/examples/ex1_strip.py      # about 7 s
```

![Current profile across a strip for three penetration depths](images/ex1_strip.png)

**Known answer.** For an infinite strip the London equation is one-dimensional,

$$\mu_0 \Lambda K(y) - \frac{\mu_0}{2\pi} \int_{-W/2}^{W/2} K(y') \ln \lvert y - y' \rvert\, dy' = \text{const},
\qquad \int K\, dy = I .$$

The script solves it on its own, with numpy only. When $\Lambda \to 0$ the solution is

$$K(y) = \frac{I/\pi}{\sqrt{(W/2)^2 - y^2}} .$$

**Result.** $K$ is given in units of the uniform value $I/W$.

| quantity | $\Lambda/W$ | expected | obtained | difference |
|---|---|---|---|---|
| $K$ at the centre | 0.01 | 0.6786 | 0.6827 | +0.6 % |
| $K$ at the centre | 0.1 | 0.833 | 0.834 | +0.2 % |
| $K$ at the centre | 1 | 0.972 | 0.972 | +0.02 % |
| $K$ at the centre, $\Lambda = 1$ nm | $10^{-4}$ | $2/\pi$ (0.6377 over $\lvert y \rvert < 0.5$ µm) | 0.6466 | +1.4 % |
| $K$ in the last 0.25 µm | 0.01 | 2.79 | 2.51 | -10 % |
| current through a cross-section | all | 1 mA | 0.999 to 1.000 mA | below 0.1 % |

The last mesh cell at an edge is the weak point: $K$ diverges there and the mesh averages it.

**What to remember.** When $\Lambda$ is much smaller than the width, the current flows on the
edges, so the edges of your drawing, and the fineness of the mesh there, set the result. In a
very thin or disordered film ($\Lambda \gtrsim W$) the current is uniform.

---

## 2. A ring with one trapped flux quantum

**Question.** What current circulates in a superconducting ring that holds one flux quantum,
and what is its inductance?

**Setup.** Flat ring, mean radius $R = 10$ µm, width $w = 2$ µm, London length 90 nm,
thickness from 500 nm down to 2 nm. No GDS here: a trapped fluxoid is set with the library
function `solve_currents(..., fluxoid={hole: n})`, on a mesh built in the script.

```bash
python docs/examples/ex2_ring.py       # about 40 s
```

![Current in a ring, its radial profile and its inductance against film thickness](images/ex2_ring.png)

**Known answer.** The quantity that is quantised is not the flux but the *fluxoid*,

$$\oint \left( \mu_0 \Lambda \mathbf{K} + \mathbf{A} \right) \cdot d\mathbf{l} = \Phi_0 ,
\qquad L = \frac{\Phi_0}{I} .$$

A narrow ring in a thick film has $L \to \mu_0 R \left[ \ln(32R/w) - 2 \right]$. A very thin
film adds the kinetic inductance $L_k = 2\pi \mu_0 \Lambda / \ln(r_\text{out}/r_\text{in})$.

**Result.**

| quantity | expected | obtained | difference |
|---|---|---|---|
| $L$, limit $\Lambda \to 0$ | 38.64 pH | 38.66 pH | +0.03 % |
| $L$, limit $\Lambda = 100$ µm | 3975 pH | 3976 pH | +0.02 % |
| flux + kinetic term, $d = 100$ nm | 1 $\Phi_0$ | 0.993 $\Phi_0$ | -0.7 % |
| energy, $2E / (\Phi_0 I)$ | 1 | 1.000000 | 0 |

| thickness $d$ | $\Lambda$ | $I$ | $L$ | kinetic share |
|---|---|---|---|---|
| 500 nm | 0.09 µm | 48.3 µA | 42.8 pH | 9 % |
| 100 nm | 0.11 µm | 47.3 µA | 43.8 pH | 11 % |
| 10 nm | 0.81 µm | 28.8 µA | 71.9 pH | 45 % |
| 2 nm | 4.05 µm | 10.4 µA | 199 pH | 80 % |

**Sign.** The package orders the contour of a hole clockwise: `fluxoid={hole: 1}` gives a
*clockwise* current and a flux along $-z$. Use $n = -1$ for $+\Phi_0$ along $+z$.

**What to remember.** The inductance of a superconducting loop is magnetic plus kinetic. In a
thin film the kinetic part dominates and follows the thickness and the material, not only the
drawing.

---

## 3. A line next to a square loop

**Question.** How much flux does a current line put into a loop at a distance $d$?

**Setup.** Line $200 \times 4$ µm, square loop of side 20 µm drawn on layer 5 (a contour, no
metal), $d$ measured from the axis of the line to the near side of the loop. One solution of
the line gives $M = \Phi/I$ for any contour, so the script scans $d$ without solving again.

```bash
python docs/examples/ex3_line_loop.py  # about 5 s
```

The same GDS with the command line:

```bash
python docs/examples/ex3_line_loop.py work
python run.py work/line_loop.gds --thickness 0.1 --lambda-london 0.09 --seg 0.5 \
              --seg-max 2 --fine-radius 1000 --out work/cli
```

![Mutual inductance between a line and a square loop against distance](images/ex3_line_loop.png)

**Known answer.** For an infinite thin wire and a loop of side $a$ across and $b$ along,

$$M_\infty = \frac{\mu_0 b}{2\pi} \ln \frac{d + a}{d} .$$

The film differs for two reasons. The line is **finite** (198 µm between the pads), which
lowers $M$ far from the line. The line has a **width**, with the current on its edges, which
raises $M$ close to it. The script computes both effects with the Biot-Savart law.

| $d$ | infinite wire | finite strip (expected) | obtained | difference |
|---|---|---|---|---|
| 3 µm | 8.15 pH | 8.63 pH | 8.51 pH | -1.4 % |
| 5 µm | 6.44 pH | 6.54 pH | 6.51 pH | -0.5 % |
| 10 µm | 4.39 pH | 4.35 pH | 4.34 pH | -0.2 % |
| 20 µm | 2.77 pH | 2.67 pH | 2.66 pH | -0.07 % |
| 40 µm | 1.62 pH | 1.45 pH | 1.45 pH | -0.05 % |

A loop mirrored to the other side of the line gives $-M$ (-6.5085 against -6.5082 pH).

**What to remember.** The sign of $M$ is the sign of the flux along $+z$. The computed circuit
is only what is drawn: the current enters at one pad and leaves at the other, and **the wires
that close the circuit outside the film are not in the model**.

---

## 4. Two lines, two loops, crosstalk

**Question.** Each line should control its own loop: how much does it also move the other one,
and which currents remove that?

**Setup.** Two lines $150 \times 4$ µm, axes at $y = \pm 8$ µm, one 16 µm loop outside each.
Line 1 is fed from the right and line 2 from the left, so both diagonal terms are positive.

```bash
python docs/examples/ex4_two_lines.py  # about 6 s
```

![Two lines and two loops: matrix M, crosstalk and compensated currents](images/ex4_two_lines.png)

**Known answer.** With $M_{ij} = \Phi_i / I_j$, the currents for chosen fluxes are

$$\mathbf{I} = M^{-1} \boldsymbol{\Phi} .$$

The drawing is unchanged by a rotation of 180 degrees, so $M_{11} = M_{22}$ and
$M_{12} = M_{21}$.

**Result.**

$$M = \begin{pmatrix} 5.258 & -1.825 \\ -1.825 & 5.256 \end{pmatrix} \text{pH},
\qquad \lvert M_{12}/M_{11} \rvert = 34.7\ \% .$$

For one flux quantum in loop 1 only: $I_1 = 0.447$ mA and $I_2 = 0.155$ mA (without crosstalk,
$I_1$ would be 0.393 mA).

| quantity | expected | obtained | difference |
|---|---|---|---|
| $M_{22} = M_{11}$ | 5.2577 pH | 5.2556 pH | -0.04 % |
| $M_{11}$, line 2 removed from the drawing | 5.309 pH | 5.264 pH | -0.9 % |
| $M_{12}$, line 1 removed from the drawing | -1.768 pH | -1.766 pH | +0.1 % |
| flux in loop 1, both currents solved together | 1 $\Phi_0$ | 1.00000 $\Phi_0$ | 0 |
| flux in loop 2, both currents solved together | 0 | $5 \times 10^{-12}\ \Phi_0$ | 0 |

With line 1 present, $M_{12}$ is 3.3 % larger than without it: a passive superconductor
between a line and a loop carries screening currents and changes $M$.

**What to remember.** The crosstalk is corrected by driving the lines together with $M^{-1}$.
The columns of `M` follow the **positions** of the layer-3 pads ($x$, then $y$), not their
names: reorder them with `res['source_names']`.

---

## 5. Return through a ground plane with a slot

**Question.** A current enters a ground plane and leaves through two ground pads: where does
it go, and who decides?

**Setup.** Plane $100 \times 60$ µm with a slot $50 \times 6$ µm, injection above the slot,
two pads below it. Three cases: equal resistances to ground, `ground_resistances=[0.01, 0.03]`
(the order is the $x$ of the pads), left pad only.

```bash
python docs/examples/ex5_ground_slot.py   # 10 to 30 s
```

![Current in a ground plane with a slot for three choices of the ground resistances](images/ex5_ground_slot.png)

**Known answer.** In DC the film is at one potential, so each pad receives

$$I_k = I\, \frac{1/R_k}{\sum_l 1/R_l} ,$$

whatever the inductance of the path. The path *inside* the film is inductive.

| case | left / right pad (expected) | obtained | left / right of the slot (result) | sum of the two sides |
|---|---|---|---|---|
| equal $R$ | 0.50 / 0.50 mA | 0.50000 / 0.50000 | 0.499 / 0.499 mA | 0.998 mA |
| $R_\text{right} = 3 R_\text{left}$ | 0.75 / 0.25 mA | 0.75000 / 0.25000 | 0.577 / 0.421 mA | 0.998 mA |
| left pad only | 1 / 0 mA | 1.00000 / 0.00000 | 0.655 / 0.343 mA | 0.998 mA |

Two more checks: with equal $R$ the two sides are equal by symmetry, and the case 3:1 is
exactly $\tfrac34$ (left pad only) $+ \tfrac14$ (right pad only), to $3 \times 10^{-10}$.

**What to remember.** Only the **ratio** of the ground resistances matters, and it sets the
current in each pad. The geometry then sets the path: even when all the current leaves on the
left, a third of it passes to the right of the slot.

---

## 6. An airbridge over a slot

**Question.** A bridge crosses a slot in a strip: how much of the current uses the bridge?

**Setup.** Strip $60 \times 20$ µm with a slot 6 µm long and $s$ high; bridge $18 \times 4$ µm,
3 µm above the film, its feet on both sides. $s = 20$ µm cuts the strip. The pillars are
switched off (`pillars=False`, or `--no-pillars`).

```bash
python docs/examples/ex6_airbridge.py    # about 11 s
```

![Share of the current in an airbridge against the height of the slot](images/ex6_airbridge.png)

**Known answer.** With the strip cut, the bridge carries all the current. On a section between
the two feet, the current in the film plus the current in the bridge is $I$. There is no closed
formula for the share when the slot is partial.

| slot $s$ | 4.5 µm | 8 µm | 12 µm | 16 µm | 19 µm | 20 µm |
|---|---|---|---|---|---|---|
| share of the bridge | 35 % | 41 % | 47 % | 55 % | 67 % | 100 % (expected 100 %) |
| film + bridge (expected 1) | 0.9998 | 0.9998 | 1.0001 | 1.0000 | 1.0000 | 1.0000 |

**Four traps.**

- A foot is one single node of the model: the current crosses the whole area of the foot at no
  energy cost, as in a perfect short. The sum above therefore holds between the feet, not on a
  section through a foot. Do not draw a large foot with its full contact area: draw a short
  overlap ([section 9](#9-a-line-through-an-airbridge-with-large-feet)).
- The share depends on that overlap. At $s = 12$ µm it is 47 % with the 6 µm feet of the table,
  **38 % with feet of 1 µm** and 36 % with 0.5 µm (bridge drawn shorter, same slot). No closed
  formula gives the right value, so read the shares of the partial slots as uncertain by about
  10 points (tested at $s = 12$ µm only). The mesh counts for less: with segments of 0.25 µm in
  place of 0.5 µm, 47 % becomes 45 %.
- The pillar formula of the package needs a height much larger than the side of the pillar.
  With the default side of 30 µm and a height of 3 µm the share at $s = 12$ µm is **28 %
  instead of 47 %**. Use `pillars=False` for a low bridge.
- A foot is a separate region where the bridge overlaps the metal. If the slot is smaller
  than the bridge width, the overlap is one region and the program warns "only 1 foot". This
  single foot is still a perfect short of the film below it, so the result is not physical.
  With $s = 3$ µm only 0.14 mA of the 1 mA stays in the film in the middle of the slot. Do not
  use such a run.

**What to remember.** A bridge is one path among others: the current splits by inductance.
Even two strips 0.5 µm wide beside the slot still take a third of the current.

---

## 7. A DC SQUID next to a current line

**Question.** A line passes near a loop with two Josephson junctions: what current and what
phase does each junction see?

**Setup.** Square loop, mean side 12 µm, arms 2 µm, 3 µm from a line 4 µm wide. Each junction
is a layer-6 rectangle over a 1 µm gap, with the label `LJ=1nH` ($I_c = 0.329$ µA).

```bash
python docs/examples/ex7_squid.py       # about 55 s
```

![Current of the two junctions of a SQUID against the current in the line, three models](images/ex7_squid.png)

**Known answer.** The loop is not connected to anything, so one current circulates in it. For
linear junctions

$$I_J = \frac{\Phi_\text{ext}}{L_\text{loop} + 2 L_J} .$$

For a static junction, $I_J = I_c \sin\varphi$, and flux quantisation gives, with
$x = I_J/I_c$,

$$2 \arcsin x + \frac{2\pi L_\text{loop} I_c}{\Phi_0}\, x = \frac{2\pi \Phi_\text{ext}}{\Phi_0} .$$

**Result, linear model** (line current 0.1 mA).

| quantity | expected | obtained | difference |
|---|---|---|---|
| $\lvert I_J \rvert$, junction 1 = junction 0 | 127.98 nA | 127.98 nA | 0 |
| $I_J$ at $L_J = 4$ nH, from a fit at 1 and 2 nH | 32.314 nA | 32.314 nA | 0 |
| $M$ line to loop, against the mean contour | 2.68 pH | 2.59 pH | -3 % |

The fit gives $L_\text{loop} = 26.6$ pH. The two junction currents are printed with opposite
signs because their reference directions are opposite around the loop. The current
circulates clockwise: it opposes the flux of the line.

**Result, three junction models** ($I_J/I_c$).

| line current | static (reference) | linear | `nonlinear=True` | corrected $L_J$ |
|---|---|---|---|---|
| 0.08 mA | 0.306 | 0.311 | 0.297 | 0.306 |
| 0.16 mA | 0.583 | 0.622 (+7 %) | 0.529 (-9 %) | 0.584 (+0.1 %) |
| 0.24 mA | 0.805 | 0.933 (+16 %) | 0.701 (-13 %) | 0.805 |
| 0.28 mA | 0.887 | 1.089 | 1.088 (not converged) | 0.887 |

At 0.16 mA the two phases are $\mp 0.62$ rad.

!!! warning "The `nonlinear` option is not the static solution"
    `nonlinear=True` (`--nonlinear`) uses $L_J = L_{J0}/\sqrt{1-x^2}$. This is the inductance
    seen by a **small** signal around a bias. A static bias needs

    $$L_J = L_{J0}\, \frac{\arcsin x}{x} ,$$

    because the flux across the junction is $\Phi_0 \varphi / 2\pi$ with $\varphi = \arcsin x$.
    The script obtains the static answer by setting this value in the junction patches and
    iterating. Near $I_c$ the loop of the option also stops after 20 iterations without a
    warning when it has not converged.

**What to remember.** Below $x \approx 0.3$ the linear model is good to 2 %. Above it, correct
$L_J$ with $\arcsin(x)/x$. Draw the junction gap at least three mesh segments long, else the
program stops with "a single contact region".

---

## 8. A uniform perpendicular field

**Question.** In a field perpendicular to the chip, which films screen it and which focus it?

**Setup.** Outer radius $b = 25$ µm, field 10 µT, zero-field cooling: a full disk, a washer
with a hole of radius $a = 5$ µm, and the same washer cut by a slit 1 µm wide. No current is
injected, layers 3 and 4 are empty.

```bash
python docs/examples/ex8_field.py       # about 10 s
python docs/examples/ex8_field.py work
python run.py work/closed.gds --thickness 0.1 --lambda-london 0.09 --seg 0.5 \
              --seg-max 1.8 --fine-radius 1000 --Bext 10 --out work/cli
```

![Screening currents of a disk, a washer and a slit washer, and the flux concentration](images/ex8_field.png)

The program reports $C = \Phi / (A B)$ for each layer-5 surface of area $A$: $C = 1$ without
superconductor.

**Known answers.** A thin disk with $\Lambda \ll b$ carries

$$K(r) = -\frac{4B}{\pi \mu_0} \frac{r}{\sqrt{b^2 - r^2}} , \qquad m = -\frac{8 B b^3}{3 \mu_0} .$$

A washer with a slit is the loop of a SQUID whose junctions close the slit. The junctions see
the fluxoid across the gap, and reciprocity gives it from a second computation, where a
current $I$ is fed through two pads on the two sides of the slit and $m$ is its magnetic
moment:

$$\Phi_\text{gap} = \int_\text{film} \mu_0 \Lambda \mathbf{K} \cdot d\mathbf{l} + \oint \mathbf{A} \cdot d\mathbf{l} = B\, \frac{m}{I} = B A_\text{eff} .$$

For a square washer Ketchen's estimate is $A_\text{eff} \approx d D$ (hole side times outer
side); the script applies it to the diameters.

| quantity | expected | obtained | difference |
|---|---|---|---|
| disk, moment $m$ | $-3.32 \times 10^{-13}$ A·m² | $-3.13 \times 10^{-13}$ | 6 % weaker |
| disk, $K$ at $r = b/2$ | -5.85 µA/µm | -5.94 µA/µm | 1.5 % |
| closed washer, $C$ of the hole | 0 | 0.04 (kinetic inductance) | |
| closed washer, $m/I$ against $(8/\pi)ab$, leading order in $a/b$ | 318 µm² | 363 µm² | +14 % |
| slit washer, reciprocity: $\Phi_\text{gap}/B$ against $m/I$ | 499.7 µm² | 497.8 µm² | -0.4 % |
| slit washer, $m/I$ against $dD$ | 500 µm² | 499.7 µm² | -0.05 % |

The junctions see $C = 6.3$, that is 2.4 $\Phi_0$ at 10 µT.

**A trap.** The flux through the **hole circle** of the slit washer, drawn as a layer-5
surface, gives $C = 3.0$: half of what the junctions see. The flux in the slit and the kinetic
term are missing.

**What to remember.** A closed superconducting loop keeps the flux it was cooled with; a slit
washer focuses the field into its hole and slit. To get the field sensitivity of a SQUID,
compute the fluxoid at the junctions, or feed a current there and take $m/I$.

---

## 9. A line through an airbridge with large feet

**Question.** A line crosses a cut through an airbridge whose feet rest on 22 µm of the film.
Is the mutual inductance right?

**Setup.** Line 1 µm wide from $x = 0$ to 200 µm, cut between $x = 112$ and 128 µm. Bridge
2 µm wide, 3 µm above the film. Rectangle $40 \times 30$ µm (layer 5), from $x = 80$ to 120
µm, 10 µm from the axis of the line. The overlap of each foot goes from 22 µm down to 1 µm by
drawing a shorter bridge: the line and the inner edges of the feet do not move.
`pillars=False`, mesh segments of 0.25 µm.

```bash
python docs/examples/ex9_bridge_feet.py    # about 11 s
```

![Mutual inductance of a line through an airbridge against the overlap of its feet](images/ex9_bridge_feet.png)

**Known answer.** A straight segment of the line, from $x_0$ to $x_1$ at $y = 0$ and height
$z$, has the vector potential

$$A_x = \frac{\mu_0 I}{4\pi} \left[ \operatorname{asinh} \frac{x_1 - x}{\rho}
- \operatorname{asinh} \frac{x_0 - x}{\rho} \right], \qquad \rho = \sqrt{y^2 + z^2},$$

and the flux is $\oint \mathbf{A} \cdot d\mathbf{l}$ around the rectangle. The vertical pieces
give no flux through a horizontal rectangle. The line is taken as a filament between the
centres of the two pads ($x = 1$ and 199 µm). Three paths are computed:

- **drawing**: the current is in the strap over its whole drawn length, at $z = 3$ µm;
- **device**: a real foot rests on the film and the two are one conductor, so the current
  climbs where the strap leaves the film ($x = 112$ and 128 µm). This is the reference for the
  real bridge with 22 µm feet: **10.73 pH**, whatever the length of the feet;
- **no current over the feet**: the film up to the outer edge of the foot, then the strap
  between the inner edges, and nothing in between.

**Result.**

| overlap of each foot | exact, drawing | exact, no current over the feet | SCDC | SCDC against drawing | SCDC against device |
|---|---|---|---|---|---|
| 22 µm | 10.560 pH | 5.788 pH | 5.802 pH | -45 % | -46 % |
| 10 µm | 10.650 pH | 8.370 pH | 8.386 pH | -21 % | -22 % |
| 5 µm | 10.689 pH | 9.536 pH | 9.552 pH | -11 % | -11 % |
| 2 µm | 10.713 pH | 10.249 pH | 10.265 pH | -4.2 % | -4.3 % |
| 1 µm | 10.720 pH | 10.488 pH | 10.504 pH | -2.0 % | -2.1 % |

SCDC agrees with "no current over the feet" within 0.25 %. The computed current through a
section of the line is 1 mA on the film and in the strap, and zero under the feet. This
follows from the model: a foot is one single node, so no current needs to cross it. With mesh
segments of 0.5 µm, the values at 22 and 1 µm change by less than 0.1 %.

**What to remember.** Where a bridge is the only path, SCDC does not carry the current across
its feet, and the flux of those pieces of line is missing from $M$. Draw each foot with a
**short overlap, about 1 µm**, and keep its inner edge where the real one is: here $M$ is then
2 % low, against 46 % with the full 22 µm. The overlap must still be several mesh segments
long. Tested on one geometry: one bridge, a narrow line, no second path in parallel. The share
of a current between a bridge and a film beside it keeps changing below 1 µm (section 6).

---

## Traps met in these examples

| trap | consequence | what to do |
|---|---|---|
| default pillars with a low bridge | wrong current share (28 % for 47 %) | `pillars=False`, `--no-pillars` |
| slot narrower than the bridge | one foot, which shorts the film below it: result not physical | the two feet must be separate regions |
| large bridge foot drawn with its full area | no current under the foot, $M$ too low (-46 % with 22 µm feet) | overlap of about 1 µm, inner edge unchanged (example 9) |
| junction gap shorter than about three mesh segments | error "a single contact region" | longer gap or smaller `--seg` |
| `nonlinear` used for a static bias | $I_J$ too low by 9 to 13 % | $L_J = L_{J0} \arcsin(x)/x$ (example 7) |
| `fluxoid={hole: 1}` | clockwise current, flux along $-z$ | use $-1$ for $+z$ |
| columns of `M` ordered by pad position | names swapped if you assume label order | use `res['source_names']` |
| two layer-5 polygons that overlap | merged into one surface | keep them apart, or compute contours with `run.surface_fluxes` |
| no return wire in the model | $M$ of the drawn film only | draw the return path, or know that it is missing |

## Where the reference formulas come from

The checks above use textbook or classical results: the London equation of a thin strip and
its $\Lambda \to 0$ profile, the inductance of a narrow flat ring, the Biot-Savart field of a
straight segment, the screening currents of a thin superconducting disk, reciprocity between
a field response and a current-fed loop, the static DC SQUID equation, and Ketchen's
effective area of a washer (M. B. Ketchen et al., 1985). The code of the comparisons is in
the scripts, so each formula can be read where it is used.
