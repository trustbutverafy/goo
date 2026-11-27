"""One cell of a real paste drying, by the Python world: water, gum arabic and rutile, 30 um, on a sealed ground under
air at 50 % humidity. Uniform, so nothing flows or diffuses: only the exchange with the air acts. Writes
out/law/python_dry.txt: the paste's parameters, the air's, then one row per step."""
import warnings; warnings.simplefilter("ignore")
import sys, numpy as np
from goo.units import k_B, um, mm
from goo.film import Ground, Environment, Film
from goo.substance import maps, library as L, _freeenergy as FE
from goo.world import World
subs = (L.WATER, L.GUM_ARABIC, L.RUTILE)
H = W = 4; dx = 0.25 * mm
h = 30 * um
q = np.stack([np.full((H, W), h * f) for f in (0.60, 0.05, 0.35)])
env = Environment(activity={"water": 0.5})
w = World(maps, subs, Ground(np.zeros((H, W)), L.CELLULOSE, 0.0, 5 * um, 400 * um), dx, env, q=q)
T = float(np.asarray(maps._env_T(env)))
ms = FE.MixSet.of(subs)
ent = ms.entry(2, np.array([T]))
ev = maps.evaporation(Film(subs, q), env)["water"]
rate = float(np.ravel(ev.rate.value)[0]) / L.WATER.rho                  # m/s per unit of activity difference
dt, steps = float(sys.argv[1]), int(sys.argv[2])
area = H * W * dx * dx
rows = []
for n in range(steps):
    r = w.step(dt)
    rep = r.report
    rows.append([w.t, float(w.q[0, 0, 0]), float(w.q[1, 0, 0]), float(w.q[2, 0, 0]), rep.get("D exchange", 0.0) / area, rep.get("D_num time", 0.0) / area,
                 float(np.ptp(w.q[0])), rep.get("pieces", 0.0)])
with open(f"out/law/python_dry_{dt:g}.txt", "w") as o:
    wr = lambda v: o.write(" ".join(repr(float(t)) for t in np.ravel(v)) + "\n")
    wr([k_B * T, dt, steps]); wr(ms.c[:2]); wr(np.asarray(ms.B)[0][:2]); wr(np.asarray(ms.B)[1][:2]); wr([ms.c[2]]); wr([ms.phim[2]]); wr(np.ravel(ent[0])[:1]); wr(np.ravel(ent[1])[:1]); wr([ms.Pi_e[2]])
    wr([rate, L.WATER.molecular_volume / (k_B * T), 0.5]); wr(q[:, 0, 0])
    for row in rows: wr(row)
last = rows[-1]
print(f"dt {dt:g} s x {steps}: T {T:.2f} K, rate {rate:.4e} m/s per unit activity; water {q[0,0,0]/um:.3f} -> {last[1]/um:.4f} um at t = {last[0]:.0f} s; "
      f"D exchange {sum(r[4] for r in rows):.4e} J/m^2, D_num {sum(r[5] for r in rows):.3e} (least {min(r[5] for r in rows):.1e}); "
      f"spread across cells {max(r[6] for r in rows):.1e} m; pieces {sum(r[7] for r in rows):.0f}")
