"""Scene B of spikes/particles.rs in the Python world with real substances and the real mixing energy: rutile spread
evenly at 5 % in a level film, gum arabic in the water of the left half only, no air to exchange with, sealed ground.
Does the liquids' mixing move the particles? Prints; writes nothing."""
import warnings; warnings.simplefilter("ignore")
import sys, numpy as np
from goo.units import um, mm
from goo.film import Ground, Environment
from goo.substance import maps, library as L
from goo.world import World
subs = (L.WATER, L.GUM_ARABIC, L.RUTILE)
H, W, dx, h = 4, 64, 0.25 * mm, 20 * um
q = np.zeros((3, H, W)); q[2] = 0.05 * h
q[1, :, :W // 2] = float(sys.argv[2]) * 0.95 * h
q[0] = h - q[1] - q[2]
w = World(maps, subs, Ground(np.zeros((H, W)), L.CELLULOSE, 0.0, 5 * um, 400 * um), dx, Environment(), q=q)
start = w.q.copy(); flags = set(); rep = {}
for n in range(int(sys.argv[1])):
    r = w.step(2.0)
    flags |= {f.kind for f in r.flags}
    for k, v in r.report.items():
        if isinstance(v, float): rep[k] = rep.get(k, 0.0) + v
moved = np.abs(w.q[2, 0] / start[2, 0] - 1.0)
hh = w.q.sum(0)[0]
print(f"after {w.t:.0f} s: rutile in a cell changed by {moved.max():.2e} of its amount at most (cell {moved.argmax()}); rutile by cell 28..36 over its start: "
      + " ".join(f"{v:.4f}" for v in (w.q[2, 0] / start[2, 0])[28:37])
      + f"; gum past the middle {w.q[1, 0, W // 2:].sum() / start[1, 0, 0]:.3f} cells' worth; thickness changed by {np.abs(hh / h - 1).max():.1e}; flags {sorted(flags)}")
print("   " + "; ".join(f"{k} {v:.3e}" for k, v in sorted(rep.items()) if k.startswith("D")))
