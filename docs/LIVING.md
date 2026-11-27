# Living paint

Owner: living paint (SPEC §13). Contract: SPEC §6 (reactions, interfaces, V1 to V9), §4.3 (glass), §3 (the `reaction`
account). Studies: `studies/living/`. Tests: `tests/living/`, and the referee's in `tests/contract/`. Sheets:
`out/living/` while a checkpoint is open, `docs/living/` once it is accepted.

Living paint names a region of behaviour, as watercolour does: a paint whose pigment makes more of itself from food,
in a film that dries to a glass and can be woken. In goo it is three descriptions (food, body, waste) under laws
every substance has. Nothing in the kernel may know that a substance is alive, and the claim is mechanistic only
(SPEC §11). The behaviour was first seen in a prototype outside goo, on a lattice with guessed constants; goo owes
that prototype no agreement, and every disagreement goes in `docs/NEGATIVE.md` with its cause.

Status: **C0 is accepted (2026-11-27). C1 is in, awaiting acceptance at gate Q1. Nothing else is built.**

## 1. Checkpoints

The work runs as fifteen checkpoints. Each ends in one sheet, a PNG written by `studies/living/cNN_*.py`. A
checkpoint is accepted when its named tests pass and the sheet has been looked at. On a sheet, a *look* comes from
`goo.light` and is the only thing that counts as a picture; a *map* is a plot of the world's arrays made by the
study, and is labelled as one. Every sheet prints its grid, its worst closure residuals, its flags and its wall time,
and every checkpoint reruns C0's scenes and says whether their digests still match.

```text
     checkpoint                    owner                     adds                                                      state
C0   Baseline                      lead                      the contract amended; five scenes and their digests       accepted
C1   Budget                        performance               a reacting, demixing step in bench/; what a picture costs   in
C2   Glass rule                    substance                 glass as a property of the mixture (SPEC §4.3)
C3   Reactions in the step         substance, dynamics       formation free energies; a smooth rate law; cure as a term of F and Ψ*
C4   Dissolution                   dynamics, journal         the top stratum's mixing energy in F; stratum to liquid
C5   Demixing without loss         dynamics                  an entering liquid's potential; the sign of transport dissipation
C6   Interface                     dynamics                  the gradient term: tension times thickness per length of wall
C7   Orders, the encounter limit   substance, dynamics       kinetic orders; chemical rate in series with encounter rate
C8   Three substances, the map     substance, light, lab     food, body, waste; the phase diagram with glass and threshold drawn on it
C9   Lives or dies                 dynamics, observers       a soup on an inert ground; a cover sensor (V1 to V4)
C10  One drop                      dynamics                  the steady drop; refinement (V5, V6)
C11  Fed from an underpainting     ports, journal, dynamics  food paint dried and retired, soup sprayed over; tone scale, line widths
C12  Dried, fixed, woken           dynamics, journal         air, settle, flood water (V7, V8)
C13  The drying question           lab, referee              a soup below threshold dried at three rates (V9)
C14  A picture                     journal, performance      the whole recipe as one journal, replayed bit for bit
```

C2 to C7 are laws goo owes every substance and use only what the library holds today. Nothing is called living
before C9.

Three checkpoints are gates, where the plan can turn:

```text
Q1  after C1   can a picture a couple of centimetres across be grown in a time worth waiting?   no: performance work
                                                                                               (docs/PERFORMANCE.md) moves ahead of C9
Q2  after C6   does a demixing pattern converge at a practical cell size?                       no: drops are not modelled; C10 is
                                                                                               dropped and C11 keeps the haze and the sheet
Q3  after C8   is there a composition that lives when wet and is a glass when dry?              no: the descriptions change before
                                                                                               any world run
```

C13 is not a gate: either answer passes, and an unrecorded one does not.

## 2. Decisions the plan stands on

Assumed when C0 was written; changing one changes what is built.

```text
where the food lives        an underpainting, fed by dissolution (not a field on the ground)
drops                       derive the interface term (Q2 decides whether they stay)
the rate law                smooth through equilibrium, for every reaction; it changes cure too
the glass rule              a mixture rule from each liquid's own description, derived by the substance owner
a reaction's energy         a formation free energy per substance; a typed dG that is derivable is refused
what body is                a liquid with a molar mass (a particle has no concave mixing term and cannot demix)
an interface's energy       the pair's tension times the film's thickness, per length of wall; a through-thickness
                            domain's excess pressure is tension over radius, not twice that
waste                       volatile first; left in the film is a second description
whether a dry film rots     decay written as needing water, so water's activity and the encounter limit decide
the prototype               a source of numbers quoted here; nothing in goo imports it
turnover                    read from the matter ledger
```

## 3. C0: the baseline

`studies/living/baseline.py` holds five scenes goo could already run, each an `initial` and a list of acts.
`studies/living/c00_baseline.py` runs them through the journal, looks at each as laid and at its end, and writes the
sheet; with `--record` it writes `docs/living/baseline.json`: for each scene the world's digest (every array, the
ledgers' balances, the environment, the clock) and one digest of all its receipts. `tests/contract/test_V1_baseline.py`
compares every scene with the record on both.

```text
scene     what it is                        world digest (16)    may change
paste     a gum and rutile paste, drying    b9c21527b4b8b56c     never
meeting   two paints meeting wet            9621f4c7627394d8     never
tilt      a wet film on a tilt              c076b1715fcb611e     never
strata    a pour over dried strata          5dd2cb0a7b1c3740     at C4: a gum stratum lies under water, and dissolution will lift it
oil       an oil film in air                2e185694bfe526e4     at C3: linseed oil lies in air that holds oxygen, and cure will run
```

Recorded 2026-11-27 on `163e0e5`, Linux x86_64, Python 3.13.18, numpy 2.5.3, scipy 1.18.1, numba 0.68.1. A digest
holds on one machine and one numba (`docs/HANDOFF.md`); in another environment the test checks that each scene
runs, closes its ledgers and repeats itself, and skips the comparison. A scene's digest is recorded again only at
the checkpoint named for it, with the cause written here.

The sheet is `docs/living/c00.png`. What it shows that is worth knowing before the work starts:

- The oil film does nothing in ten minutes of air: its step is a rest step. Cure is not yet a term of the step.
- In `meeting` the ultramarine film shows a radial gradient after 20 s and the hematite film does not. Not
  investigated; recorded so that it is not later taken for an effect of this work.
- Every scene's receipts carry `out_of_domain` and `bounds_collapsed` flags. In the world's receipts they say that a
  film's drying rim is already a glass, that gum arabic gives no surface tension for sorption, that Stokes-Einstein
  was used for molecules, and that the yield stress's Hamaker bounds were collapsed at mid. Every look is out of
  domain for independent scattering above 10 % particles. They are today's flags, not new ones.

## 4. C1: the budget

`bench/living_step.py` holds a toy reacting, demixing step and the measurements; `studies/living/c01_budget.py` draws
the sheet (`out/living/c01.png`) from what the bench wrote to `out/bench/`. The toy is not goo's laws: two fields
(body, food) on a periodic grid, a regular solution with a gradient term, growth that needs food and two bodies, first
order decay, food fed from the ground. Its constants are the prototype's ratios with one length and one time chosen
in SI, all guessed: a feeding length of 1 mm, food diffusing at 5e-10 m²/s, body at a tenth of that, an interface
0.1 mm wide. They give a turnover of 2.8 h, a feed time of 33 min and a growth time of about 2 min.

Measured 2026-11-27 on the machine of `docs/living/baseline.json`:

```text
the grid      on a 12.8 mm square after 28 h, the ground's food rising from 0.02 at two edges to 0.30 along the middle:
              cell 0.1 mm     body from -0.28 to 1.44, dense cover 0.455: a maze locked to the grid, not a film
              cell 0.05 mm    body from 0.02 to 0.97, dense cover 0.654
              cell 0.025 mm   body from 0.02 to 0.97, dense cover 0.658; differs from 0.05 mm in 2.5 % of cells
              so a cell is at most half the interface's width
the step      against a run at 5 s, the share of cells in the other phase after 16.7 h:
              320 s 15.6 %, 160 s 11.4 %, 80 s 7.0 %, 40 s 4.3 %, 20 s 2.4 %, 10 s 0.7 %  (first order in dt)
world time    the dense cover is within 1 % of its end after 13.9 h
steps         5,000 at 10 s
the toy       one step: 0.937 ms at 16,384, 4.03 ms at 65,536, 23 ms at 262,144, 123 ms at 1,048,576 cells
goo today     one step on a film wet and uneven in every cell (a flooded paint with a second sprayed over it, sealed
              ground, 95 % humidity, through the journal; no reaction, no interface term):
              0.054 s at 1,024 cells, 0.119 at 2,304, 0.256 at 4,096, 0.594 at 9,216, 1.37 at 16,384: cost ~ cells^1.16
              at 9,216 cells: flow 64 % (its sparse factorisations 50 %), diffusion 31 %, exchange 4 %
              the iterative solver: 0.217 s at 1,024, 0.807 at 2,304, 2.23 at 4,096: four to nine times slower
```

The budget, at a 0.05 mm cell and 5,000 steps. goo's column is extended beyond 16,384 cells by its fitted power law,
and is a lower bound: a living step adds a reaction and an interface term.

```text
picture         cells         goo today    the toy's floor
1 cm square        40,000     4.9 h        13 s
2 cm square       160,000     24.5 h       1 min
4 cm square       640,000     5 days       6 min
8 cm square     2,560,000     25 days      28 min
16 cm square   10,240,000     0.3 years    2.4 h
```

What it says:

- **The obligations fit; a picture does not.** A 96 x 96 panel at this cell is 4.8 mm across and costs about 50
  minutes a run, enough for C9 to C12. A picture of 2 cm costs a day and one of 4 cm five days.
- **The floor is three orders of magnitude below.** The toy's step conserves matter and proves nothing about energy,
  so goo's step cannot be that cheap, but most of the gap is solver work: half of goo's step is sparse
  factorisation in the flow substep, which stage 3 of `docs/PERFORMANCE.md` (multigrid flow) replaces.
- **The iterative solver is not a shortcut today** (`docs/NEGATIVE.md`).
- **The film must stay wet for half a day.** With strokes a millimetre wide the pattern takes 14 h to settle, and
  the baseline's paste dries in 20 minutes at 50 % humidity. World time goes as the square of the stroke's width:
  strokes of 0.3 mm settle in about 75 minutes. The recipe needs humid air, finer strokes or faster chemistry, and
  C8's table of constants is where that is chosen.
- **A cell is set by the interface, not by the stroke.** Ten cells to a stroke, as the prototype had, leaves this
  toy's interface one cell wide, and its pattern is then the grid's.
