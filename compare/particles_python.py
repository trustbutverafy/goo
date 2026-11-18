"""Scene B of spikes/particles.rs in the Python world: particles spread evenly at 5 %, two liquids meeting at a step
in composition. Does the liquids' mixing move the particles? The constitutive is the tests' analytic one (ideal mixing
of all three by their shares of everything) with the liquids' pair interaction; the particles are a population
(they have a morphology), so the engine uses its pair rule where the liquid is one substance and its older rule
where it is a solution. Prints; writes nothing."""
import warnings; warnings.simplefilter("ignore")
import sys, numpy as np
sys.path.insert(0, "tests/world")
from world_analytic import Analytic, Sub, flat_ground, _d
from goo.film import Environment
from goo.world import World, Mixing
from goo.units import um, mm

H, W, dx, h = 4, 64, 0.25 * mm, 20 * um
KT_V = {"a": 4.2e7, "b": 1.35e8, "p": 0.2865}; LAM = {"a": 5e-18, "b": 1e-17, "p": 5e-12}; B = 1.46e8

class Interacting(Analytic):
    def mixing(self, film, T):
        m = super().mixing(film, T).value
        qa, qb, qp = film.q; t = qa + qb + qp
        f = m.f + B * qa * qb / t
        d = -B * qa * qb / t ** 2
        mu = m.mu + np.stack([B * qb / t + d, B * qa / t + d, d])
        hess = m.hess.copy(); x = 2 * B * qa * qb / t ** 3
        hess[0, 0] += x - 2 * B * qb / t ** 2; hess[1, 1] += x - 2 * B * qa / t ** 2
        hess[0, 1] += x + B / t - B * (qa + qb) / t ** 2; hess[1, 0] = hess[0, 1]
        hess[0, 2] += x - B * qb / t ** 2; hess[2, 0] = hess[0, 2]
        hess[1, 2] += x - B * qa / t ** 2; hess[2, 1] = hess[1, 2]
        hess[2, 2] += x
        return _d(Mixing(f, mu, hess), "ideal mixing with a pair interaction between the liquids")

a, b, p = Sub("a", 1000.0), Sub("b", 1000.0), Sub("p", 1000.0)
p.morph = object()
for both in (True, False):
    q = np.zeros((3, H, W)); q[2] = 0.05 * h
    if not both:
        q[2, :, :W // 2] *= 1.1          # one liquid, a small step in the particles: the pair rule alone
    q[0, :, :W // 2] = 0.3 * 0.95 * h if both else 0.0
    q[1] = h - q[0] - q[2]               # the film is level, so nothing flows
    start = q[2, 0].copy()
    w = World(Interacting((a, b, p), kT_v=KT_V, Lam=LAM, k=None, wet=None, sorb=None), (a, b, p), flat_ground(H, W), dx, Environment(), q=q)
    flags = set()
    for n in range(int(sys.argv[1]) if len(sys.argv) > 1 else 400):
        flags |= {f.kind for f in w.step(2.0).flags}
    moved = np.abs(w.q[2, 0] / start - 1.0)
    print(("liquids meeting at a step" if both else "one liquid, particles stepped 10 %") +
          f": particles in a cell changed by {moved.max():.2e} of their amount at most (cell {moved.argmax()}); "
          f"particles by cell 28..36 over their start: " + " ".join(f"{v:.4f}" for v in (w.q[2, 0] / start)[28:37]) + f"; flags {sorted(flags)}")
