"""The flow substep's systems without a factorisation (goo/world/flowmg.py; SPEC §3, the `iterative` solver): the
multigrid-preconditioned solve gives the factorised answer to the solver's tolerance, for one density and for
several, and its preconditioner is the same in a window as on the panel, bit for bit (O5). Owner: dynamics."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from goo.world.grid import Grid
from goo.world.flowmg import Cycle, Solver
from goo.world.linsolve import RTOL


def problem(H, W, i0=0, j0=0, two=True, seed=0, cy=20, cx=22, r=13, rough=True):
    """The flow system of docs/DYNAMICS.md §4.1 on a disc of active cells centred at the absolute cell (cy, cx), written
    out independently of goo/world/flow.py: (I + c K H) dy = b with K = C M C^T over the faces between active cells and
    H the gravity block plus the capillary Laplacian. Every coefficient is a function of absolute position, so the
    same call on a window gives the same system."""
    G = Grid(H, W, 0.25e-3, i0, j0)
    inside = (G.IY - cy) ** 2 + (G.IX - cx) ** 2 <= r * r
    cells = np.flatnonzero(inside)
    n = cells.size
    pos = np.full(G.N, -1); pos[cells] = np.arange(n)
    free = inside[G.fL] & inside[G.fR]
    act = np.flatnonzero(free)

    def field(k, lo, hi):                      # a face quantity fixed by the absolute position of the face's left cell
        key = (G.IY[G.fL] * 7919 + G.IX[G.fL] * 104729 + G.isx * 15485863 + k * 32452843 + seed * 49979687) % 1000003
        return lo * (hi / lo) ** (key / 1000003.0)
    if rough:                                  # three decades of mobility, uncorrelated from face to face
        Ma = field(1, 1e-12, 1e-9)[act]
        rd = field(2, 1000.0, 1600.0)[act] if two else np.full(act.size, 1100.0)
    else:                                      # a film's: h^3 of a thickness that undulates, densities likewise
        fy, fx = G.IY[G.fL[act]].astype(float), G.IX[G.fL[act]].astype(float)
        Ma = 1e-10 * (1 + 0.6 * np.sin(fy / 4.0) * np.cos(fx / 5.0)) ** 3
        rd = 1300.0 + 300.0 * np.sin(fy / 6.0 + fx / 9.0) if two else np.full(act.size, 1100.0)
    capf = np.flatnonzero(inside[G.fL] | inside[G.fR])
    gv = np.full(capf.size, 0.06 / G.dx ** 2)
    gn, a, dt = 9.8, 1250.0, 0.5
    c = dt / G.dx ** 2
    iL, iR = pos[G.fL[act]], pos[G.fR[act]]
    na, one, ar = act.size, np.ones(act.size), np.arange(n)
    pL, pR = pos[G.fL[capf]], pos[G.fR[capf]]
    kL, kR, kB = pL >= 0, pR >= 0, (pL >= 0) & (pR >= 0)
    cr, cc, cv = [pL[kL], pR[kR], pL[kB], pR[kB]], [pL[kL], pR[kR], pR[kB], pL[kB]], [gv[kL], gv[kR], -gv[kB], -gv[kB]]
    if two:
        C = sp.csr_matrix((np.concatenate([one, -one, rd, -rd]),
                           (np.concatenate([iL, iR, n + iL, n + iR]), np.tile(np.arange(na), 4))), shape=(2 * n, na))
        Hm = sp.csr_matrix((np.concatenate([np.full(n, gn * a / 4), np.full(n, gn / 4), np.full(n, gn / 4),
                                            np.full(n, gn / (4 * a))] + cv),
                            (np.concatenate([ar, ar, n + ar, n + ar] + cr), np.concatenate([ar, n + ar, ar, n + ar] + cc))),
                           shape=(2 * n, 2 * n))
        alpha = (gn * a / 4, gn / 4, gn / (4 * a))
    else:
        C = sp.csr_matrix((np.concatenate([one, -one]), (np.concatenate([iL, iR]), np.tile(np.arange(na), 2))), shape=(n, na))
        Hm = sp.csr_matrix((np.concatenate([np.full(n, gn * (1100.0 + a) ** 2 / (4 * a))] + cv),
                            (np.concatenate([ar] + cr), np.concatenate([ar] + cc))), shape=(n, n))
        alpha = (gn * (1100.0 + a) ** 2 / (4 * a), 0.0, 0.0)
    A = sp.identity(C.shape[0], format="csr") + c * (C @ sp.diags(Ma) @ C.T @ Hm)
    key = (G.IY[cells] * 31 + G.IX[cells] * 17) % 101
    b = np.concatenate([1e-6 * np.sin(key), 1e-3 * np.cos(key)]) if two else 1e-6 * np.sin(key)
    return A, b, Cycle(G, cells, act, Ma, rd, capf, gv, c, alpha, two)


@pytest.mark.parametrize("two", [False, True], ids=["one density", "several densities"])
def test_the_multigrid_solve_is_the_factorised_one_to_the_tolerance(two):
    A, b, cyc = problem(48, 48, two=two)
    stats = {}
    x = Solver(A, cyc, stats).solve(b)
    ref = splu(A.tocsc()).solve(b)
    assert np.linalg.norm(A @ x - b) <= 10 * RTOL * np.linalg.norm(b)
    assert np.linalg.norm(x - ref) <= 1e-7 * np.linalg.norm(ref)
    assert stats.get("solver fallbacks", 0) == 0 and stats["flow multigrid solves"] == 1
    assert stats["solver iterations"] <= 60, stats            # a preconditioner, not a formality


@pytest.mark.parametrize("two", [False, True], ids=["one density", "several densities"])
def test_the_cycle_is_the_same_in_a_window_as_on_the_panel_bit_for_bit(two):
    """O5: the hierarchy lives on a box set by the active cells' absolute positions, whatever rectangle holds them."""
    _, b, panel = problem(48, 48, two=two)
    _, bw, window = problem(34, 37, i0=3, j0=5, two=two)          # the same cells, in a window with a margin of 3
    assert np.array_equal(b, bw)
    assert np.array_equal(panel(b), window(bw))


def test_the_cycle_alone_contracts_on_a_film():
    """On coefficients like a film's (mobility as the cube of an undulating thickness, several densities) the cycle
    contracts by itself: after its first application, which trades residual between the two equations (their units
    differ), eight cycles bring it down a hundredfold. GMRES accelerates the cycle and is not doing its work for it.
    On coefficients that jump by decades from face to face the cycle alone contracts only slowly, and the solve
    above still reaches its tolerance."""
    A, b, cyc = problem(48, 48, two=True, rough=False)
    x = np.zeros_like(b)
    hist = []
    for _ in range(8):
        x = x + cyc(b - A @ x)
        hist.append(float(np.linalg.norm(b - A @ x)))
    assert hist[-1] <= 1e-2 * hist[0], hist
