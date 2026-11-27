# Negative results

What goo was found not to do, or to do wrongly, each with its cause. A result here is not tuned away: it is fixed by
a law for every substance, or it stays and goo says it does not model the thing.

An entry gives what was expected, what was measured (where, when, on which commit), the cause, to the line if
known, and where it stands. The Rust goo is the only goo (`docs/RUST.md`); results about the Python are kept below
the line as a record of what its laws did, since it is the reference those laws are read from.

## Open

### 2. A liquid at 1e29 Pa s is not called a glass

- **Expected.** A film whose liquid is stiffer than the customary mark for a glass (1e12 Pa s: recalled, not
  looked up) is one.
- **Measured** (2026-11-27, the graded wash of checkpoint R1's sheet, its cells read out): a stroke's cell one column past
  the glass line holds a liquid of 1.1e29 Pa s and the cell two columns on 1.5e15, and neither is a glass by
  `Paste::liquid_viscosity`, which says infinite only where the rule's own viscosity is without bound or past
  e^690.
- **Cause.** The rule's glass is the composition where its viscosity diverges, as the binder's rule always had it.
  Nothing between there and a liquid is named.
- **Stands.** Open, and harmless while only mobilities read it: they are the viscosity's inverse and are nothing
  to 29 places. It matters at R7 of `docs/LIVING.md`, where a film that is a glass retires: that test has to be
  about what can still move in a painting's time.

## Closed

### 1. A binder carrying a second liquid never became a glass

- **Expected.** A dry gum arabic film is a glass whatever else it holds that cannot plasticise it.
- **Measured** in the Rust (2026-11-27, `bad6f2d`, `Paste::liquid_viscosity` on dry films of gum arabic and a
  stand-in second liquid of 0.05 Pa s that does not evaporate and says nothing about a glass): with the second
  liquid at a share of 0.10 and 0.19 of the liquids the film is a glass; at 0.25 its viscosity is 3.9e3 Pa s, at
  0.50 it is 22 Pa s, at 0.94 it is 0.10 Pa s. The Python gave the same numbers with linseed oil as the second
  liquid (`163e0e5`).
- **Cause.** A binder's solvent was taken as one minus the binder's share of the liquids, whatever the other
  liquids were. Gum arabic's glass composition is 0.19.
- **Closed** at checkpoint R1 of `docs/LIVING.md` (2026-11-27) by a law for every liquid: each says how it softens
  a glass-former (`Liquid::plasticises`) or that it is one (`Liquid::glass`), and the mixture is a glass on one
  side of a line straight in its shares. Dry gum arabic holding 0.10 to 0.94 of a liquid that does not soften it is
  a glass at every share. One binder among liquids that say nothing is worked to the same bits as before, so a
  liquid that says nothing is still taken for solvent: that is the description's default, and a substance that is
  no solvent has to say so.
- **What it did not close.** A film dried in air is a glass only if the water it then holds is little enough, and
  that is the mixing law's: a second liquid that holds water as an ideal one does keeps the film soft at half
  humidity above 0.152 of what does not evaporate, though it softens nothing itself. This is right, and it is
  living paint's gate Q3.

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
