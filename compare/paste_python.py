"""The Python engine's whole mixing energy and potentials for real pastes, for the Rust law to be checked against:
writes out/law/python_paste_<NL>_<NP>.txt (parameters, then one row per cell: amounts, f, potentials)."""
import warnings; warnings.simplefilter("ignore")
import numpy as np
from goo.units import k_B
from goo.substance import library as L, _freeenergy as FE
T = 293.15
for names in (["water", "gum_arabic", "rutile"], ["water", "gum_arabic", "rutile", "hematite"]):
    subs = tuple(L.BY_NAME[n] for n in names)
    ms = FE.MixSet.of(subs)
    part = np.asarray(ms.part, bool); liq, par = np.flatnonzero(~part), np.flatnonzero(part)
    NL, NP, N = liq.size, par.size, 600
    rng = np.random.default_rng(5)
    h = 30e-6 * (0.5 + rng.random(N))
    x = rng.random((NP, N)) ** 1.5 * (0.85 / NP)                   # particle fractions from dilute to past the entry point
    w = rng.random((NL, N)) + 0.02; w = w / w.sum(0) * (1 - x.sum(0))
    q = np.zeros((len(subs), N)); q[liq] = w * h; q[par] = x * h
    f, mu, _, fx, mux = FE.evaluate_reference(ms, q, np.full(N, T), need_hess=False)
    ent = [ms.entry(int(i), np.array([T])) for i in par]
    xe = [float(np.ravel(e[0])[0]) for e in ent]; A = [float(np.ravel(e[1])[0]) for e in ent]
    frac = q[par] / (q[par] + q[liq].sum(0))
    with open(f"out/law/python_paste_{NL}_{NP}.txt", "w") as o:
        w_ = lambda v: o.write(" ".join(repr(float(t)) for t in np.ravel(v)) + "\n")
        o.write(f"{NL} {NP} {N} {float(k_B * T)!r}\n")
        w_(ms.c[liq]); [w_(np.asarray(ms.B)[i][liq]) for i in liq]; w_(ms.c[par]); w_(ms.phim[par]); w_(xe); w_(A); w_(ms.Pi_e[par])
        for n in range(N):
            w_(list(q[liq, n]) + list(q[par, n]) + [f[n] + fx[n]] + list((mu + mux)[liq, n]) + list((mu + mux)[par, n]))
    print(names, "NL", NL, "NP", NP, "phim", ms.phim[par], "xe", xe, "cells past the entry point:", int((frac > np.array(xe)[:, None]).sum()), "of", NP * N)
