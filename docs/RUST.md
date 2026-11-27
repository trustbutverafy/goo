# The Rust goo: where it stands

Checkpoint of 2026-11-17, on branch `rust`. goo is being replaced by a Rust implementation (decided 2026-11-16:
`docs/RUST-BRIEF.md` §3). The Python on this branch is untouched and is the measuring stick while it exists; the
Rust owes it no bits and has already left it in places, listed below. Numbers here were measured on the Intel
i9-9880H Mac (8 cores, AVX2), mostly while it was busy with other work: treat timings as within a factor of 1.5.

Read first: `docs/rust/position.html` (the design position: light theme, open in a browser), then each crate's
own opening comment, which says what it promises, what it costs and what it does not do.

## Build, check, look

```sh
cargo xtask ci              # format, lint, tests, the same tests built for this CPU, the window, then benchmarks against budgets
cargo xtask ci --no-bench   # the same without the benchmarks
cargo xtask spike NAME      # build and run spikes/NAME.rs for the baseline and for this CPU; output kept in out/build/spikes/
cd view && cargo run --release        # the window; -- 1 to -- 8 opens on a scene
view/target/release/goo-view --check  # every scene to its end without a window, and whether its amounts stayed sound
```

One build-service run at a time (a lock); the machine's load is recorded beside every timing, and a missed budget
on a busy machine is a note, not a failure. Results are in `out/build/` (git-ignored).

## What there is, bottom up

| crate | what it holds | what was shown |
|---|---|---|
| `goo-core` | cells worked in fixed chunks by any number of threads; sums in a fixed order; a digest | the same bits on 1, 8, 16 threads |
| `goo-law` | a law written once as a function over a kind of number: its value, its exact derivatives (dual numbers), and the source of its fast kernel (`kernels.rs`, written by `goo-law-write`, checked in); goo's own `ln` and `exp` | written kernels at hand-written speed (about 10 ns a cell for three substances, AVX2); the same bits one cell at a time and four; the Python's real-paste potentials to 2e-15 |
| `goo-world` | a panel as immutable 64 x 64 tiles; exchange of a volatile with the air (implicit, in activities); diffusion of liquids and particles (explicit, activity form at each face, guarded) | a drying cell closer to the law than the Python (8e-4 against 2e-3 of the water); a panel that is its rows to the bit; no entry rule, floor or mask; faces four cells at a time |
| `goo-substance` | water, gum arabic, rutile, hematite: each number with its source; a paste's mixing parameters, viscosity and mobilities; optical constants, Mie, and what light meets in a cell; the look | 79 of the Python library's numbers to 1e-11 (with gum arabic as the Python has it); Mie to 6e-15 |
| `goo-light` | every layer one kind of operator on a beam and N diffuse directions; one product; a slab from its modes; a surface, a ground, a ledger, a camera | one direction is Kubelka and Munk to 3e-14; the product a monoid; the ledger closes to 1e-13 |
| `goo-sheet` | a sheet of pictures, charts and tables as one HTML file, from the standard library alone: a PNG written by hand, a line chart, a map with axes, tables | the format's own check values; a sheet opens in a browser in light and dark, at a phone's width |
| `goo-living` | living paint's checkpoints (`docs/LIVING.md`): programs that run a piece of goo and write its sheet to `out/living/` | R0: scene 7 without a window, the camera's readings the window's to the digit. R1: glass as the mixture's, read three ways |
| `xtask` | the build service | |
| `view/` | a GPUI window (a leaf outside the workspace) with eight scenes | |
| `spikes/` | throwaway single files, each a question answered with numbers, the answer in its header | |

Speed, at a megapixel, for a cell and a step: the bench paste's quiet step (exchange and diffusion) is about 0.5 s
on one thread and 65 to 70 ms on sixteen, where the Python takes 8.5 to 9.3 s on this machine. Light costs, for one
cell and one band with four diffuse directions, about 0.47 us for a paint's modes, 0.19 for a slab and 0.13 for a
product: a look of a megapixel in 18 bands from nothing is about 16 s on one thread.

## Decided (by Vera), with dates

- 2026-11-16: Rust replaces goo entirely; no bit-identity with Python; the Python ends committed to history, then
  deleted. A build service, a minimal core, small steps. Design before code.
- 2026-11-16: the one fixed commitment is the impossible metamaterial: physical simulation at the bottom, nothing
  expressed except through it. And: a serious computing library first. The two are one thing.
- 2026-11-17: an impossible substance needs its own admissibility condition, and `negative_friction` is ordinary
  friction plus a motor paid from a reservoir (`spikes/impossible.rs`). Not yet written into the contract.
- 2026-11-17: a particle moves against the solution it is in, as a body, driven by the potential of exchanging
  particle for solution (`spikes/particles.rs`).
- 2026-11-17: gum arabic has a molecule (2.5e5 g/mol, hydrodynamic radius 15 nm; cited, not checked).
- 2026-11-17: light follows several directions from the first rung; gain is the first impossibility in light;
  single precision in light is deferred.
- 2026-11-17: the camera keeps its analytic observer and a 6504 K black body for daylight for now. The CIE's own
  tables are CC BY-SA 4.0 and are not in this repository.

## Where it has left the Python, on purpose

- An absent substance is a share of zero, never a potential of minus infinity: diffusion is written in activities
  at each face, so entry needs no rule (R6), no one-molecule floor (R7) and no mask.
- Particles in a solution of two liquids. The Python has no rule for this and its older one sweeps pigment out of a
  cell where a gum wash meets water (its own engine, real substances: a cell emptied of rutile in 800 s).
- Gum arabic's molecule: in the Python it has no entropy and no mobility, so a gum wash never mixes with water.
- Light in a beam and several diffuse directions. Two fluxes are right for a thick white and out by 0.03 to 0.07 of
  reflectance for a coloured body, a glaze or a thin wash (`spikes/light.rs`). The Python's pictures also leave out
  the surface's reflection, any viewing angle, and the illuminant.
- Crowded pigment scatters less, by hard spheres' structure factor (the Python only flags it).
- Glass is the mixture's (2026-11-27, living paint's R1). The Python takes every liquid but the binder for its solvent, so
  a binder holding a quarter of anything else never sets (`docs/NEGATIVE.md` 1). Here each liquid says how it softens a
  glass-former or that it is one; one binder among liquids that say nothing is worked to the same bits as before.

## Assumed, and stand-ins, as of this checkpoint

Each is marked where it lives in the code. The camera's observer (an analytic fit, within one just-noticeable step
of the CIE's table) and daylight (a black body; up to 5.5 CIELAB units from D65 for a violet). How rough a surface
of exposed pigment is. The host of an underbound film as one effective index of binder and air. Crowding beyond
half the film's volume (read as half). Each size of a crowded population taken as if all were its size. No cell
shades another; once-scattered light ignores its compass bearing. Mobilities are the Python's maps (they slow
water's molecules by the liquid's whole viscosity, which overdoes it in a polymer solution). 20 C only.

## Owed

- Speed: listed with its measured costs in `crates/goo-world/src/lib.rs`. Also: a paint's modes worked once for a
  composition and not once for a cell; stacks that have not changed kept; the pigments' tables kept on disk (they
  take 4 to 6 s a pigment and make the test stages slow).
- Flow (multigrid; its physics settled first), then ports, the journal and replay, and an app. The painter's surface
  (worlds by name, acts, looks, clocks, and an MCP that carries them) is designed in `docs/SURFACE.md`, a position not
  yet argued; it puts the ports that need no flow, and the journal, before flow.
- The contract (`SPEC.md`) rewritten for the Rust, with the two decisions above that are not yet in it.
- Light: sources (glow), then gain, which needs absolute units, a nonlinear solve and a law that drains a
  reservoir; thin-film interference; light bleeding sideways; cast shadows; the surface of an underbound film.
- The CIE's D65 as a separately licensed file, when a blue or violet pigment or a release makes it matter.
- A quiet machine for every timing above.

## Comparing with the Python

`compare/` holds the scripts that ask the Python engine for the numbers the Rust tests read; see its README.
