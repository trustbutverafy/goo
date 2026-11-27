# Negative results

Owner: referee (SPEC §13). What goo was found not to do, or to do wrongly, each with its cause. A result here is
not tuned away (SPEC §0.3, §11): it is fixed by a law for every substance, or it stays and goo says it does not model
the thing.

An entry gives: what was expected and by whom; what was measured, where and when, on which commit; the cause, to the
line if known; and where it stands (open, with the checkpoint or stage that owes it; closed, with the commit).

## Open

### 1. A binder carrying a second liquid never becomes a glass

- **Expected.** A dry gum arabic film is a glass whatever else it holds that cannot plasticise it, so that
  `World.settle()` retires it by law.
- **Measured** (2026-11-27, `163e0e5`, `goo.substance.maps.viscosity` on uniform films, no water present): gum arabic
  with linseed oil at a volume fraction of 0.10 and 0.19 among the liquids is a glass (viscosity +inf); at 0.25 its
  viscosity is 3.9e3 Pa s, at 0.50 it is 22 Pa s, at 0.94 it is 0.10 Pa s. The map also marks the last three out of
  domain, because the pair separates by the regular solution.
- **Cause.** `maps._eta_liquids` takes a binder's solvent fraction as one minus the binder's share of the liquids:
  every other liquid counts as its solvent, whatever that liquid is. Gum arabic's glass composition is 0.194.
- **Stands.** Open. SPEC §4.3 now says glass is a property of the mixture; checkpoint C2 of `docs/LIVING.md` owes
  the rule. It matters to living paint because a pigment that demixes must be a liquid (a particle has no concave
  mixing term, `docs/SUBSTANCES.md` §3a), and a film rich in it would never retire.

### 2. The iterative solver is slower than the exact one on a film active in every cell

- **Expected.** SPEC §3's `iterative` solver exists so that large panels need no factorisation; on a wet, uneven film
  it should cost less than `exact`, or at least scale better.
- **Measured** (2026-11-27, `bench/living_step.py` `goo_step_cost`, a flooded gum-water paint with a second sprayed
  over it on a sealed ground, 20 s of world time): `exact` 0.054, 0.119 and 0.256 s a step at 1,024, 2,304 and 4,096
  cells; `iterative` 0.217, 0.807 and 2.23 s a step. Four to nine times slower, and growing faster with the panel.
  Five sizes up to 16,384 cells took `exact` 100 s in all; `iterative` had not finished them after 10 minutes, when it was stopped.
- **Cause.** Its preconditioner was an incomplete LU with a fill factor of 20 and a drop tolerance of 1e-5: nearly a
  factorisation, built for every system, with GMRES run on top of it (and a full factorisation after that when
  GMRES missed its tolerance).
- **Stands.** Closed for the flow substep by checkpoint P1 of `docs/LIVING.md` (2026-11-27): the incomplete LU is
  replaced by a multigrid cycle on the pressure form, and `iterative` is now 1.0 to 2.9 times faster than `exact`
  from 1,024 to 65,536 cells. A session can name its solver. What remains open is the solves in which a cell gives
  all it holds: 28 of 68 fell back to a factorisation.

## Recorded elsewhere, before this file existed

- `docs/SUBSTANCES.md` §6: under SPEC §4.2 as written no particle substance in the library is real.
- `docs/DYNAMICS.md` §4.2: three rules for a particle diffusing in a solution of two liquids were tried and each
  fails; a pigment in gum water still diffuses at the solution's molecular rate.
- `docs/DYNAMICS.md` §4.2 and §5: for liquids with a concave interaction, an entering liquid's explicit potential is
  not F's derivative, and the sign of upwind transport's numerical dissipation is not established.
- `docs/DYNAMICS.md` §6: an explicit local scheme gives O5 at once but O3 only under a step bound that capillarity
  makes useless.
- `docs/LAB.md` §8 and `docs/PORTS.md` §8: the lab's and the tools' known wrong results.
