"""What the Python's library and maps give for water, gum arabic, rutile and hematite at 20 C: the mixing law's
parameters, and at a list of compositions the viscosities, the mobilities and the evaporation rate. Writes
out/law/python_substances.txt for crates/goo-substance's tests: a header row, then one row per composition."""
import warnings; warnings.simplefilter("ignore")
import numpy as np
from goo.units import k_B, um
from goo.film import Film, Environment
from goo.substance import maps, library as L, _freeenergy as FE
subs = (L.WATER, L.GUM_ARABIC, L.RUTILE, L.HEMATITE)
env = Environment(activity={"water": 0.5})
T = float(np.asarray(maps._env_T(env)))
ms = FE.MixSet.of(subs)
h = 30 * um
rows = []
for f in [(0.60, 0.05, 0.35, 0.0), (0.90, 0.05, 0.05, 0.0), (0.95, 0.0, 0.05, 0.0), (0.30, 0.20, 0.50, 0.0), (0.999, 0.0, 0.001, 0.0),
          (0.80, 0.20, 0.0, 0.0), (0.50, 0.10, 0.20, 0.20), (0.70, 0.02, 0.0, 0.28), (0.20, 0.30, 0.25, 0.25), (0.40, 0.02, 0.38, 0.20)]:
    q = np.array(f).reshape(4, 1, 1) * h
    film = Film(subs, q)
    eta = float(np.ravel(maps.viscosity(film).value)[0])
    eta_l = float(np.ravel(maps.viscosity(Film(subs, q * np.array([1, 1, 0, 0]).reshape(4, 1, 1))).value)[0])
    lam = np.ravel(maps.mobility(film).value)
    phim = float(np.ravel(maps.packing(film).value)[0])
    rows.append(list(f) + [eta_l, eta, phim] + [float(x) for x in lam])
ev = maps.evaporation(Film(subs, np.array((0.6, 0.05, 0.35, 0.0)).reshape(4, 1, 1) * h), env)["water"]
rate = float(np.ravel(ev.rate.value)[0]) / L.WATER.rho
head = [k_B * T, T, rate, L.WATER.molecular_volume / (k_B * T)]
head += [float(c) for c in ms.c] + [float(ms.B[0, 1])]
for i in (2, 3):
    xe, A = ms.entry(i, np.array([T]))
    head += [float(ms.phim[i]), float(np.ravel(xe)[0]), float(np.ravel(A)[0]), float(ms.Pi_e[i])]
head += [float(L.GA_CHI), float(L.GA_GLASS)]
with open("out/law/python_substances.txt", "w") as o:
    o.write(" ".join(repr(float(v)) for v in head) + "\n")
    for r in rows:
        o.write(" ".join(repr(float(v)) for v in r) + "\n")
print("kT, T, rate/rho, v_w/kT:", head[:4]); print("c:", head[4:8], "B water-gum:", head[8])
print("rutile phim, xe, A, Pi_e:", head[9:13]); print("hematite:", head[13:17]); print("chi, glass:", head[17:])
for r in rows: print(" ".join(f"{v:.4g}" for v in r))
