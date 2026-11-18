"""What the Python's maps give the bench paste's substances for mobility, diffusivity and molecular volume, at a few
compositions. Prints; writes nothing."""
import warnings; warnings.simplefilter("ignore")
import numpy as np
from goo.units import k_B, um
from goo.film import Film
from goo.substance import maps, library as L
subs = (L.WATER, L.GUM_ARABIC, L.RUTILE)
T = 293.15
print("molecular volumes (m^3):", [getattr(s, "molecular_volume", None) for s in subs])
print("kT/v (Pa):", [k_B * T / s.molecular_volume if np.isfinite(s.molecular_volume) else 0.0 for s in subs])
for f in [(0.60, 0.05, 0.35), (0.90, 0.05, 0.05), (0.95, 0.0, 0.05), (0.30, 0.20, 0.50), (0.999, 0.0, 0.001)]:
    h = 30 * um
    film = Film(subs, np.array(f).reshape(3, 1, 1) * h)
    lam = maps.mobility(film); D = maps.diffusivity(film)
    print(f"shares {f}: mobility {[float(x) for x in np.ravel(lam.value)]}  diffusivity {[float(x) for x in np.ravel(D.value)]}  map: {lam.map[:90]}")
