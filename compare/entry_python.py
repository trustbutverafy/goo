"""Entry of a substance into cells that hold none of it, by the Python world: a row of 64 cells of equal thickness,
substance a at share 0.3 in the left half and exactly absent from the right, ideal mixing, equal mobilities, no flow.
Writes the profile after each step and what the receipts book."""
import warnings; warnings.simplefilter("ignore")
import sys, time, json
import numpy as np
sys.path.insert(0, "tests/world")
from world_analytic import Analytic, Sub, flat_ground
from goo.film import Environment
from goo.world import World
from goo.units import um, mm

H, W, dx = 4, 64, 0.25 * mm
h, x0 = 20 * um, 0.3
KT_V, LAM = 1.35e8, 1e-17             # k_B T / v (J/m^3) and mobility (m^2/(Pa s)): D = LAM * KT_V = 1.35e-9 m^2/s
a, b = Sub("a", 1000.0), Sub("b", 1000.0)
q = np.zeros((2, H, W)); q[0, :, :W // 2] = x0 * h; q[1] = h - q[0]
con = Analytic((a, b), kT_v=KT_V, Lam=LAM, k=None, wet=None, sorb=None)
w = World(con, (a, b), flat_ground(H, W), dx, Environment(), q=q)
dt, steps = float(sys.argv[1]), int(sys.argv[2])
rows = []; t0 = time.perf_counter()
for n in range(steps):
    F0 = w.F(); r = w.step(dt); F1 = w.F()
    rep = r.report
    rows.append(dict(step=n + 1, a=[float(v) for v in w.q[0, 0]], dF=float(sum(F1.values()) - sum(F0.values())),
                     D=float(rep.get("D diffusion", 0.0)), Dnum=float(rep.get("D_num time", 0.0)), pieces=float(rep.get("pieces", 0)),
                     rays=float(rep.get("diffusion rays", 0)), fallbacks=float(rep.get("diffusion fallbacks", 0)),
                     flags=sorted({f.kind for f in r.flags}), matter=float(r.residual.get("matter", 0)), energy=float(r.residual.get("energy", 0))))
wall = time.perf_counter() - t0
json.dump(dict(H=H, W=W, dx=dx, h=h, x0=x0, kT_v=KT_V, Lam=LAM, dt=dt, wall=wall, rows=rows), open(f"out/law/entry_python_{dt:g}.json", "w"))
last = rows[-1]
open(f"out/law/entry_python_{dt:g}.txt", "w").write(" ".join(repr(v) for v in last["a"]) + f"\n{-sum(r['dF'] for r in rows)!r} {sum(r['D'] for r in rows)!r} {sum(r['Dnum'] for r in rows)!r}\n")
print(f"dt {dt:g} s x {steps}: wall {wall:.2f} s; pieces {sum(r['pieces'] for r in rows):.0f}, rays {sum(r['rays'] for r in rows):.0f}, Newton fallbacks {sum(r['fallbacks'] for r in rows):.0f}; "
      f"flags {sorted({k for r in rows for k in r['flags']})}; worst residual matter {max(r['matter'] for r in rows):.1e} energy {max(r['energy'] for r in rows):.1e}")
print(f"  energy released {-sum(r['dF'] for r in rows):.4e} J; booked to diffusion {sum(r['D'] for r in rows):.4e} J; numerical {sum(r['Dnum'] for r in rows):.4e} J (least in a step {min(r['Dnum'] for r in rows):.2e})")
print(f"  a after the last step, cells 28..39 (um): " + " ".join(f"{v / um:.4f}" for v in last['a'][28:40]))
print(f"  cells of the right half holding any a: {sum(1 for v in last['a'][W // 2:] if v > 0)} of {W // 2}; smallest positive amount {min(v for v in last['a'] if v > 0):.2e} m")
