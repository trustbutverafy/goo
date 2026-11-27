"""Two liquids that interact, of unequal molecule size and mobility, one absent from half the row: the Python world's
diffusion on the scene its notes call an open defect (an entering liquid with an interaction). The constitutive is the
tests' analytic one with a pair interaction B q_a q_b / h added to its mixing. Writes out/law/python_diffuse_<dt>.txt."""
import warnings; warnings.simplefilter("ignore")
import sys, numpy as np
sys.path.insert(0, "tests/world")
from world_analytic import Analytic, Sub, flat_ground, _d
from goo.film import Environment
from goo.world import World, Mixing
from goo.units import um, mm

H, W, dx, h, x0 = 4, 64, 0.25 * mm, 20 * um, 0.3
KT_V = {"a": 4.2e7, "b": 1.35e8}; LAM = {"a": 5e-18, "b": 1e-17}; B = float(sys.argv[3]) if len(sys.argv) > 3 else 1.46e8

class Interacting(Analytic):
    def mixing(self, film, T):
        m = super().mixing(film, T).value
        qa, qb = film.q; t = qa + qb
        f = m.f + B * qa * qb / t
        mu = m.mu + np.stack([B * qb / t - B * qa * qb / t ** 2, B * qa / t - B * qa * qb / t ** 2])
        hess = m.hess.copy(); x = 2 * B * qa * qb / t ** 3
        hess[0, 0] += x - 2 * B * qb / t ** 2; hess[1, 1] += x - 2 * B * qa / t ** 2; hess[0, 1] += x; hess[1, 0] += x
        return _d(Mixing(f, mu, hess), "ideal mixing with a pair interaction")

a, b = Sub("a", 1000.0), Sub("b", 1000.0)
q = np.zeros((2, H, W)); q[0, :, :W // 2] = x0 * h; q[1] = h - q[0]
w = World(Interacting((a, b), kT_v=KT_V, Lam=LAM, k=None, wet=None, sorb=None), (a, b), flat_ground(H, W), dx, Environment(), q=q)
dt, steps = float(sys.argv[1]), int(sys.argv[2])
F0 = sum(w.F().values()); flags, D, Dn, least, pieces = set(), 0.0, 0.0, 1e300, 0.0
for n in range(steps):
    r = w.step(dt)
    flags |= {f.kind for f in r.flags}; D += r.report.get("D diffusion", 0.0); Dn += r.report.get("D_num time", 0.0)
    least = min(least, r.report.get("D_num time", 0.0)); pieces += r.report.get("pieces", 0.0)
with open(f"out/law/python_diffuse_{dt:g}_{steps}.txt", "w") as o:
    o.write(" ".join(repr(float(v)) for v in w.q[0, 0]) + "\n")
    o.write(" ".join(repr(float(v)) for v in [F0 - sum(w.F().values()), D, Dn, least, KT_V["a"], KT_V["b"], LAM["a"], LAM["b"], B, dt, steps]) + "\n")
print(f"dt {dt:g} x {steps}, B {B:g}: released {F0 - sum(w.F().values()):.4e} J, D diffusion {D:.4e}, D_num {Dn:.3e} (least {least:.1e}), pieces {pieces:.0f}, flags {sorted(flags)}; "
      f"a in cells 28..37 (um): " + " ".join(f"{v / um:.3f}" for v in w.q[0, 0, 28:38]))
