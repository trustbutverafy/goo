# Negative results

What goo was found not to do, or to do wrongly, each with its cause. A result here is not tuned away: it is fixed by
a law for every substance, or it stays and goo says it does not model the thing.

An entry gives what was expected, what was measured (where, when, on which commit), the cause, to the line if
known, and where it stands. The Rust goo is the only goo (`docs/RUST.md`); results about the Python are kept below
the line as a record of what its laws did, since it is the reference those laws are read from.

## Open

### 1. A binder carrying a second liquid never becomes a glass

- **Expected.** A dry gum arabic film is a glass whatever else it holds that cannot plasticise it.
- **Measured** in the Rust (2026-11-27, `bad6f2d`, `Paste::liquid_viscosity` on dry films of gum arabic and a
  stand-in second liquid of 0.05 Pa s that does not evaporate and says nothing about a glass): with the second
  liquid at a share of 0.10 and 0.19 of the liquids the film is a glass; at 0.25 its viscosity is 3.9e3 Pa s, at
  0.50 it is 22 Pa s, at 0.94 it is 0.10 Pa s. The Python gave the same numbers with linseed oil as the second
  liquid (`163e0e5`).
- **Cause.** A binder's solvent is taken as one minus the binder's share of the liquids, whatever the other liquids
  are. Gum arabic's glass composition is 0.19.
- **Stands.** Open: checkpoint R1 of `docs/LIVING.md`. It matters to living paint because a pigment that demixes
  must be a liquid (a particle has no pair term), and a film rich in it would never stop moving.

## Of the Python, for the record

- Its `iterative` solver was four to nine times slower than its `exact` one on a film wet and uneven in every cell
  (0.217, 0.807 and 2.23 s a step at 1,024, 2,304 and 4,096 cells against 0.054, 0.119 and 0.256): its
  preconditioner was an incomplete factorisation nearly as costly as the full one. Measured 2026-11-27; a multigrid
  preconditioner on the pressure form made it 1.0 to 2.9 times faster than `exact` up to 65,536 cells (commit
  `9e44f5d`, since removed from the tree). What that taught about flow is in `docs/LIVING.md` §4.
- `docs/SUBSTANCES.md` §6: under its contract as written, no particle substance in its library is real.
- `docs/DYNAMICS.md` §4.2: three rules for a particle diffusing in a solution of two liquids were tried and each
  failed. The Rust has a rule (`spikes/particles.rs`).
- `docs/DYNAMICS.md` §4.2 and §5: for liquids with a concave interaction, an entering liquid's explicit potential
  was not the energy's derivative, and the sign of upwind transport's numerical dissipation was not established.
  The Rust's diffusion needs no entry rule; it has no flow yet.
- `docs/LAB.md` §8 and `docs/PORTS.md` §8: its lab's and its tools' known wrong results.
