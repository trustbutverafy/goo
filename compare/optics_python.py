"""What the Python's optics give, for crates/goo-substance's tests. Writes out/law/python_optics.txt:
  rows "mie m_re m_im x q_ext q_sca g"          Mie efficiencies of single spheres
  rows "pop name n_host lam mu_a mu_s g"        a population's coefficients per unit volume fraction at one wavelength
  rows "liq name lam n k"                       a liquid's index at one wavelength
"""
import warnings; warnings.simplefilter("ignore")
import numpy as np
from goo.substance import mie, response, library as L
out = []
for m in [1.5 + 0j, 1.33 + 1e-4j, 2.7 / 1.33 + 0j, 2.9 / 1.5 + 0.02j, 3.0 + 0.5j, 1.05 + 0j, 0.75 + 0j, 2.0 + 2.0j]:
    for x in [0.01, 0.3, 1.0, 2.5, 5.0, 12.0, 40.0, 150.0]:
        qe, qs, qa, g = (float(np.ravel(v)[0]) for v in mie.sphere(m, x))
        out.append(f"mie {m.real!r} {m.imag!r} {x!r} {qe!r} {qs!r} {g!r}")
lam = np.array([385e-9, 415e-9, 455e-9, 505e-9, 555e-9, 595e-9, 645e-9, 735e-9])
hosts = np.array([1.0, 1.2, 1.333, 1.5, 1.7])
for s in (L.RUTILE, L.HEMATITE):
    mu_a, mu_s, g = response.cross_sections(s.eps, s.morph, lam, hosts)
    for i, h in enumerate(hosts):
        for j, l in enumerate(lam):
            out.append(f"pop {s.name} {float(h)!r} {float(l)!r} {float(mu_a[i, j])!r} {float(mu_s[i, j])!r} {float(g[i, j])!r}")
for s in (L.WATER, L.GUM_ARABIC):
    for l in lam:
        (_, m), = s.eps.parts(np.array([l]))
        out.append(f"liq {s.name} {float(l)!r} {float(m.real[0])!r} {float(m.imag[0])!r}")
open("out/law/python_optics.txt", "w").write("\n".join(out) + "\n")
print(len(out), "rows;", out[3]); print(out[70]); print(out[-1])
