# Living paint

Living paint names a region of behaviour, as watercolour does: a paint whose pigment makes more of itself from food,
in a film that dries to a glass and can be woken. In goo it is three descriptions (food, body, waste) under laws
every substance has. Nothing in the engine may know that a substance is alive, and the claim is mechanistic only:
nothing says goo models any organism.

It is built in the Rust goo and nowhere else (`docs/RUST.md`). The Python is a feature reference: it is read to see
what a law was meant to do, never run as an oracle and never extended. This file is the plan and the record.

Status (2026-11-27): **R0 is accepted. R1 is in, awaiting acceptance: the first of living paint's laws in Rust.**

## 1. What the Rust has, and what living paint needs of it

```text
needs                                   in the Rust today                                       so
a law written once, kernels from it     goo-law: mixing among liquids, a pair term, particles   body and water demix by the pair term as it is
substances diffusing                    goo-world: explicit, in activities, guarded twice       an absent substance needs no rule; body enters a cell as any liquid does
drying                                  goo-world: exchange with the air, implicit              a film dries, and vapour condenses on one
a glass                                 goo-substance: the mixture's, from every liquid (R1)    a body has to say it is a glass-former, and hold little water (R4)
reactions                               none                                                    R2
an interface between demixed liquids    none: a demixed pattern is the grid's                   R3
food, body, waste                       none: water, gum arabic, rutile, hematite               R4
strata, retirement, dissolution         none: a panel is one film                               R7
acts, a journal, replay                 none: a scene is Rust code                              designed in docs/SURFACE.md, not yet argued
flow                                    none, owed (docs/RUST.md)                               living paint does not wait for it; what it leaves out is said at R5
a picture                               goo-light and goo-substance's look, in a window         a sheet needs an image written to a file: R0
```

Two things the Rust already settles that the first plan had as work: a substance entering a cell that has none of
it (diffusion is written in activities at each face), and a binder that mixes (gum arabic has a molecule).

## 2. Checkpoints

Each ends in one sheet, made by Rust and kept in `docs/living/`. A checkpoint is accepted when its tests pass
under `cargo xtask ci` and the sheet has been looked at. On a sheet a *look* comes from goo-light and is the only
thing that counts as a picture; a *map* is a plot of amounts and says so. Every sheet prints its panel, its cell,
what was conserved and to what, and its wall time on the machine it was made on.

```text
R0  Ground                  a way to write a sheet from Rust; the build service run on this machine; one sheet of what
                            the Rust does today (a wash drying, two liquids meeting, pigment in them)
R1  Glass                   glass as a property of the mixture, in goo-substance; a film rich in a second liquid vitrifies
R2  Reactions               a reaction as a law: formation energies in the stored energy, a rate with orders, smooth through
                            equilibrium, limited by encounter; a step for a cell, implicit, as the exchange is
R3  Interface               two liquids that demix: first the grid's pattern, then a wall energy on faces and a pattern
                            that is the film's at three cells. Gate Q2
R4  Three substances        food, body and waste, each number with its source, and how light meets them; the map: body
                            and water's phase diagram with the glass line and the threshold on it. Gate Q3
R5  Lives or dies           a soup in a food solution, nothing fed: V1 to V4. And what a step costs: gate Q1
R6  One drop                the steady drop, from seeds a tenfold range apart, at three cells: V5, V6
R7  Strata                  a film that is a glass retires to a stratum and stays the same tiles; a liquid over a
                            stratum takes it up again: V7, V8
R8  Fed from below          food laid, dried and retired; a soup over it: the tone scale, the line widths, a ground eaten
R9  The drying question     a soup below threshold when wet, dried at three rates: V9
R10 A picture               the whole recipe; at the size the budget allows
```

Gates, where the plan can turn:

```text
Q2  after R3   does a demixing pattern converge at a practical cell?              no: drops are not modelled; R6 is dropped
                                                                                  and R8 keeps the haze and the sheet
Q3  after R4   is there a composition that lives when wet and is a glass dry?     no: the descriptions change before any run
Q1  after R5   can a picture a couple of centimetres across be grown in a time    no: the step's cost is worked on before R8
               worth waiting?
```

The obligations V1 to V9 are in `SPEC.md` §6. That contract was written for the Python and is owed a rewriting for
the Rust (`docs/RUST.md`); its clauses for living paint say what must be true and stand as they are, except that
"bit-identical to goo before the work" (V1) now means: a panel with no living substance on it steps to the same
bits with these laws present as without them.

### R0: the ground

`crates/goo-sheet` writes a sheet: one HTML file holding its pictures (PNGs written by hand, in base 64), its
charts and its tables, from the standard library alone. `crates/goo-living` holds each checkpoint's program:

```sh
cargo run --release -p goo-living --bin r00     # out/living/r00.html, and its looks as PNG files beside it
```

The sheet is `docs/living/r00.png` (the page as a browser draws it). It shows the window's seventh scene without a
window: a red earth wash on paper with thicker strokes and a ring of white, drying at half humidity, on 192 x 192
cells of 0.25 mm. Measured 2026-11-27 on this branch at `10ed6b8`, on four threads of a shared Linux machine:

```text
the camera's readings       the wash 175 147 146 as laid, 171 143 140 dry; a stroke 90 59 53, then 83 62 60; the ring
                            249 250 251, then 247 249 250: the window's own check prints the same numbers
the water                   1.24 % of what was laid is left after 900 s; at 240 s the wash holds 15 % water and the
                            strokes 87 %
everything else             gum arabic, rutile and hematite each changed by under 6e-15 of itself
a step                      11 ms: 300 ns a cell (exchange, then diffusion), none of 450 shortened
a look                      6 ms as laid (343 cells worked), 174 ms dry (13,392)
the bits                    the same on one thread and on four
the build service           cargo xtask ci passes here; three benchmarks ran over budgets set on another machine, on a
                            busy one, and were noted, not failed
```

The first draft of this sheet said under its second look that the thin wash had dried, at 120 s. The map beside it
showed it had not. Every caption is now worked from the cells it describes.

The journal was asked about at R0's acceptance, and the lead's answer (2026-11-27) is a journal with an MCP on it,
designed before it is built and fully expressive as early as it can be. The design is `docs/SURFACE.md`: a
position, not yet argued. It proposes two checkpoints of its own, J0 and J1, before R2. Until it is settled the
plan below stands, and what was recommended first is kept for the record: the acts R7 and R8 need (lay,
dry, retire, spray) are written as functions that return receipts, and the journal that names them comes just
before R10, so that the picture is made from one.

### R1: glass

Glass is now the mixture's (`Paste::liquid_viscosity` in `crates/goo-substance/src/paste.rs`). A liquid says one
more thing of itself, `plasticises`: how strongly it softens a glass-former, against the solvent that
glass-former's `glass` was measured with; 1 if it says nothing, 0 if it only dilutes. Count each liquid's share for
how it softens (a solvent as 1, a glass-former b as -k_b, with k_b = s_b / (1 - s_b) and s_b its glass
composition), and call the sum D. The mixture is a glass where D is not above nothing, and above it each
glass-former carries exp(k_b y_b / D). The line D = 0 is straight in the shares, as Fox's rule and Gordon and
Taylor's both are at one temperature; a liquid's number is then its T / T_g - 1 over the solvent's. Those two rules
are named from memory and were not read for this: the form is `assumed`. The library's substances gained no
number.

```sh
cargo run --release -p goo-living --bin r01     # out/living/r01.html
```

The sheet is `docs/living/r01.png`. Its second liquid is no substance (`goo_living::second`: every number a guess,
no pair term). Measured 2026-11-27 on this branch, on four threads of a shared Linux machine:

```text
one binder among liquids that   41,929 compositions of water and gum arabic, with and without a third liquid that
say nothing                     says nothing: every viscosity the bits the old rule gave. R0's wash after twenty
                                steps: b59024710c0d5a33, as at R0. A step of it: 11.3 ms (11 at R0)
the rule as stated              four kinds of second liquid, named in four orders: 53,428 compositions flow and 13,540
                                are glasses as D says; the viscosity's logarithm is the rule's to 9e-11
a dry film (NEGATIVE.md 1)      gum arabic holding 0.10 to 0.94 of a liquid that does not soften it: a glass at every
                                share. Taken for solvent it was 3.9e3 Pa s at 0.25 and 0.10 Pa s at 0.94
a film dried at half humidity   a glass only where the second liquid is under 0.04 of what does not evaporate if it
                                is taken for solvent; under 0.152 if it does not soften; at every share if it is a
                                glass-former below 0.4 of solvent
one cell, 30 um, gum and        a glass after 662 s if the second liquid is a glass-former (gum arabic alone: 684 s);
second liquid six parts each    never under the other two readings: 2.87 and 6.24 Pa s at the end
a wash graded in the second     4.69 %, 17.5 % and 100 % of the cells a glass after 900 s under the three readings; no
liquid, 192 x 192 cells         cell's look more than 1 of 255 apart between them
```

Three things the sheet found that the plan has to carry:

- **Water held is the mixing law's, and it decides.** The stand-in holds 0.237 of water at half humidity on its own
  (gum arabic 0.159), because nothing in its description keeps water out, and that water softens the film whatever
  the liquid says of glass. A body that is to set when dry has to hold little water at the air's humidity as well
  as being a glass-former. Both go into R4's table, and gate Q3 is asked of the two together.
- **On a panel the rule changes which cells are a glass and almost nothing else.** A cell of thin wash beside a
  thick stroke gave up 44 % of its second liquid to the stroke under all three readings, within 0.53 of a point:
  it moved while the wash was wet, before any reading called it set. Where the rule will be seen is R7 (what
  retires) and waking, not in a wash drying.
- **A glass here is where the viscosity is without bound.** Beside that line is a band past 1e8 Pa s where nothing
  moves in a painting's time, and the rule does not call it a glass (a stroke's cell at 1e29 Pa s is "flowing").
  R7 needs a test for retiring that is about what can still move, not about the word.

## 3. Decisions the plan stands on

```text
where the food lives        an underpainting, fed by dissolution (R7), not a field on the ground
drops                       derive the interface term (Q2 decides whether they stay)
the rate law                smooth through equilibrium, for every reaction
the glass rule              a mixture rule from each liquid's own description
a reaction's energy         a formation free energy for each substance; a reaction's is their sum
what body is                a liquid with a molecule: a particle has no pair term and cannot demix
an interface's energy       the pair's tension times the film's thickness, for each length of wall
waste                       volatile first
whether a dry film rots     decay written as needing water, so the water's activity and the encounter limit decide
turnover                    read from what the reactions booked
```

## 4. What was learned before the move

The first two checkpoints and one of performance were done against the Python, between commits `63281f9` and
`dda4a31` of this branch. Their code is gone from the tree; their sheets are `docs/living/c00.png`, `c01.png` and
`p01.png`. What they found that does not depend on the language:

- **A cell is at most half the interface's width.** A toy of the prototype's laws (a regular solution with a wall
  energy, growth that needs food and two bodies, first-order decay, food fed from below; its constants the
  prototype's ratios with a feeding length of 1 mm) gave a maze locked to the grid, with fractions outside 0 to 1,
  when a cell was as wide as its interface. At half that width and at a quarter the pattern was the same in all but
  2.5 % of cells: a sheet where food is rich, nothing where it is poor, dots and a labyrinth between.
- **A picture takes about 5,000 steps** of a first-order step: the pattern settles in 14 h of the film's time, and
  the longest step that moves under 1 % of cells is 10 s.
- **The film has to stay wet for half a day** at strokes a millimetre wide, and a paste dries in twenty minutes at
  50 % humidity. The time goes as the square of the stroke's width. The recipe needs humid air, finer strokes or
  faster chemistry, and R4's table is where that is chosen.
- **A binder's glass rule calls every other liquid its solvent** (`docs/NEGATIVE.md` 1), in the Python and in the
  Rust alike, until R1.
- **For flow, when it is built:** a block of thickness, mass and pressure for each cell smooths the fourth-order
  system for several densities; a multigrid whose levels live on the active cells' own box, in absolute
  coordinates, gives a window the panel's bits; a cell's coefficients packed side by side made the smoother six
  times faster than a separate array for each; and the systems of steps in which a cell gives all it holds are
  where a preconditioner that ignores that constraint fails (28 of 68 fell back to a factorisation).

What does not carry over: every time measured there. They were the Python's.
