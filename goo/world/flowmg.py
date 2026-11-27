"""The flow substep's linear systems solved without a factorisation (docs/DYNAMICS.md §9a, docs/PERFORMANCE.md §2.2):
GMRES preconditioned by one V-cycle of geometric multigrid on the pressure (mixed) form.

The system of DYNAMICS.md §4.1 is (I + c K H) dy = b on the active cells, c = dt/dx², fourth order: K = C M Cᵀ is the
mobility Laplacian of the free faces and H the Hessian of the implicit energy, a constant block per cell plus the
capillary Laplacian. With the pressure w = H dy it is second order in (dy, w), and a block solve per cell is a
smoother for it. Per active cell i, with neighbours j across faces of mobility M, donor density ρ and capillary γ/dx²
G, and unknowns dh, dm (the changes of thickness and of mass per area) and w_A:

    dh_i + c Σ_j M  [(w_A,i − w_A,j) + ρ (w_B,i − w_B,j)] = b1_i
    dm_i + c Σ_j Mρ [(w_A,i − w_A,j) + ρ (w_B,i − w_B,j)] = b2_i
    w_A,i − (α_hh + Σ_j G) dh_i − α_hm dm_i + Σ_j G dh_j  = b3_i          w_B = α_hm dh + α_mm dm  (in the cell)

With one density the second equation is absent (α_hm = α_mm = 0, Mρ = 0) and this is the prototype of
bench/flow_mg.py. Inactive cells hold the identity.

The cycle: red-black block Gauss-Seidel, compiled (numba, no threads, fastmath off), coloured by the parity of a cell's
absolute row + column; bilinear
prolongation and averaging restriction; coarse levels rediscretised (a coarse face is the mean of the two fine faces
on it, c/4 a level); the coarsest level smoothed a fixed number of times. Every count is fixed. The box the levels
live on is the active cells' bounding box (with the cells their capillary faces touch) grown to multiples of 2^K in
absolute panel coordinates, K set by the box alone. So the preconditioner is a function of the system and the
absolute positions of its cells, the same in a window and on the panel (O5), and a fixed linear operator, as GMRES
needs. The answer is GMRES's, to the tolerance of goo.world.linsolve; a solve that misses it is factorised and
counted as a fallback, as before.
"""
import numpy as np
from numba import njit
from scipy.sparse.linalg import gmres, LinearOperator
from goo.world.linsolve import RTOL, SolveFailed, _splu, _finite

PRE = POST = 2          # smoothing sweeps before and after the coarse correction
COARSE_SWEEPS = 40      # sweeps on the coarsest level
COARSEST = 4            # a level is not coarsened below this many cells a side
MAX_LEVELS = 10
MG_RESTART, MG_RESTARTS = 40, 2      # GMRES's budget with this preconditioner, then a factorisation


def _nsum(Fx, Fy, shape):
    """The sum of a face quantity over the four faces of each cell."""
    s = np.zeros(shape)
    s[:, :-1] += Fx; s[:, 1:] += Fx
    s[:-1, :] += Fy; s[1:, :] += Fy
    return s


def _restrict(a):
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


# A level's coefficients are packed per cell, K[i, j, :], so that a cell's update reads one contiguous block:
#   0..3   a11, a12, a21, a22 of the cell's 2 x 2 solve, already divided by its determinant
#   4..7   d = α_hh + Σ G;  S0 = Σ M;  S1 = Σ Mρ;  S2 = Σ Mρ²
#   8..23  for the neighbours left, right, up, down: M, Mρ, Mρ², G of the face between (0 where there is none)
# and its unknowns likewise, U[i, j, :] = (dh, dm, w_A), with a ring of one cell around the box that stays zero.
NK = 24


@njit(cache=True, fastmath=False, nogil=True)
def _smooth(U, B, K, act, c, ahm, amm, par0, sweeps):
    """Red-black block Gauss-Seidel, in place on U [H+2, W+2, 3]: `sweeps` times, the cells of even absolute row +
    column, then the odd (par0: the parity of the box's absolute origin). An inactive cell takes its right-hand side
    B [H, W, 3] (the identity)."""
    H, W = act.shape
    for _ in range(sweeps):
        for colour in range(2):
            for i in range(H):
                for j in range((colour + par0 + i) % 2, W, 2):
                    if not act[i, j]:
                        U[i + 1, j + 1, 0] = B[i, j, 0]; U[i + 1, j + 1, 1] = B[i, j, 1]; U[i + 1, j + 1, 2] = B[i, j, 2]
                        continue
                    k = K[i, j]
                    nA0 = nA1 = nB1 = nB2 = nG = 0.0
                    for n in range(4):
                        if n == 0:
                            u = U[i + 1, j]
                        elif n == 1:
                            u = U[i + 1, j + 2]
                        elif n == 2:
                            u = U[i, j + 1]
                        else:
                            u = U[i + 2, j + 1]
                        o = 8 + 4 * n
                        wb = ahm * u[0] + amm * u[1]
                        nA0 += k[o] * u[2]; nA1 += k[o + 1] * u[2]
                        nB1 += k[o + 1] * wb; nB2 += k[o + 2] * wb; nG += k[o + 3] * u[0]
                    e3 = B[i, j, 2] - nG
                    r1 = B[i, j, 0] + c * (nA0 + nB1) - c * k[5] * e3
                    r2 = B[i, j, 1] + c * (nA1 + nB2) - c * k[6] * e3
                    hn = r1 * k[3] - k[1] * r2
                    mn = k[0] * r2 - k[2] * r1
                    U[i + 1, j + 1, 0] = hn; U[i + 1, j + 1, 1] = mn
                    U[i + 1, j + 1, 2] = e3 + k[4] * hn + ahm * mn


@njit(cache=True, fastmath=False, nogil=True)
def _residual(U, B, K, act, c, ahm, amm):
    H, W = act.shape
    R = np.empty((H, W, 3))
    for i in range(H):
        for j in range(W):
            h = U[i + 1, j + 1, 0]; m = U[i + 1, j + 1, 1]; w = U[i + 1, j + 1, 2]
            if not act[i, j]:
                R[i, j, 0] = B[i, j, 0] - h; R[i, j, 1] = B[i, j, 1] - m; R[i, j, 2] = B[i, j, 2] - w
                continue
            k = K[i, j]
            nA0 = nA1 = nB1 = nB2 = nG = 0.0
            for n in range(4):
                if n == 0:
                    u = U[i + 1, j]
                elif n == 1:
                    u = U[i + 1, j + 2]
                elif n == 2:
                    u = U[i, j + 1]
                else:
                    u = U[i + 2, j + 1]
                o = 8 + 4 * n
                wb = ahm * u[0] + amm * u[1]
                nA0 += k[o] * u[2]; nA1 += k[o + 1] * u[2]
                nB1 += k[o + 1] * wb; nB2 += k[o + 2] * wb; nG += k[o + 3] * u[0]
            wb = ahm * h + amm * m
            R[i, j, 0] = B[i, j, 0] - (h + c * (k[5] * w - nA0 + k[6] * wb - nB1))
            R[i, j, 1] = B[i, j, 1] - (m + c * (k[6] * w - nA1 + k[7] * wb - nB2))
            R[i, j, 2] = B[i, j, 2] - (w - k[4] * h - ahm * m + nG)
    return R


@njit(cache=True, fastmath=False, nogil=True)
def _restrict3(R):
    H, W = R.shape[0] // 2, R.shape[1] // 2
    out = np.empty((H, W, 3))
    for i in range(H):
        for j in range(W):
            for q in range(3):
                out[i, j, q] = 0.25 * (R[2 * i, 2 * j, q] + R[2 * i + 1, 2 * j, q] + R[2 * i, 2 * j + 1, q] + R[2 * i + 1, 2 * j + 1, q])
    return out


@njit(cache=True, fastmath=False, nogil=True)
def _add_prolonged(U, E):
    """U [2H+2, 2W+2, 3] += the bilinear, cell-centred (9, 3, 3, 1)/16 prolongation of E [H+2, W+2, 3], whose ring is
    zero (outside the box nothing is active)."""
    H, W = E.shape[0] - 2, E.shape[1] - 2
    for i in range(H):
        for j in range(W):
            for dy in range(2):
                sy = -1 if dy == 0 else 1
                for dx_ in range(2):
                    sx = -1 if dx_ == 0 else 1
                    for q in range(3):
                        U[2 * i + dy + 1, 2 * j + dx_ + 1, q] += (9 * E[i + 1, j + 1, q] + 3 * E[i + 1 + sy, j + 1, q]
                                                                  + 3 * E[i + 1, j + 1 + sx, q] + E[i + 1 + sy, j + 1 + sx, q]) / 16


class _Level:
    def __init__(self, M, G, act, c, al, y0, x0):
        """M: ((M0x, M0y), (M1x, M1y), (M2x, M2y)), the faces' M, Mρ, Mρ²; G: (Gx, Gy); act [H, W] bool;
        al = (α_hh, α_hm, α_mm); (y0, x0) the absolute origin of the level, in its own cells."""
        self.M, self.G, self.act, self.c, self.al, self.y0, self.x0 = M, G, np.ascontiguousarray(act), float(c), al, y0, x0
        sh = act.shape
        S0, S1, S2 = (_nsum(mx, my, sh) for mx, my in M)
        ahh, ahm, amm = al
        d = ahh + _nsum(G[0], G[1], sh)
        a11 = 1 + c * (S1 * ahm + S0 * d)
        a12 = c * (S1 * amm + S0 * ahm)
        a21 = c * (S2 * ahm + S1 * d)
        a22 = 1 + c * (S2 * amm + S1 * ahm)
        det = a11 * a22 - a12 * a21
        K = np.zeros(sh + (NK,))
        K[..., 0], K[..., 1], K[..., 2], K[..., 3] = a11 / det, a12 / det, a21 / det, a22 / det
        K[..., 4], K[..., 5], K[..., 6], K[..., 7] = d, S0, S1, S2
        for q, (fx, fy) in enumerate(M + (G,)):
            K[:, 1:, 8 + q] = fx; K[:, :-1, 12 + q] = fx          # left, right
            K[1:, :, 16 + q] = fy; K[:-1, :, 20 + q] = fy         # up, down
        self.K = K
        self.par0 = (y0 + x0) % 2

    def coarsen(self):
        M = tuple((0.5 * (mx[0::2, 1::2] + mx[1::2, 1::2]), 0.5 * (my[1::2, 0::2] + my[1::2, 1::2])) for mx, my in self.M)
        G = (0.125 * (self.G[0][0::2, 1::2] + self.G[0][1::2, 1::2]), 0.125 * (self.G[1][1::2, 0::2] + self.G[1][1::2, 1::2]))
        return _Level(M, G, _restrict(self.act.astype(np.float64)) > 0, self.c / 4, self.al, self.y0 // 2, self.x0 // 2)

    def residual(self, U, B):
        return _residual(U, B, self.K, self.act, self.c, self.al[1], self.al[2])

    def smooth(self, U, B, sweeps):
        """In place on U."""
        _smooth(U, B, self.K, self.act, self.c, self.al[1], self.al[2], self.par0, sweeps)


class Cycle:
    """One V-cycle for the flow system of the faces `act` (indices into the grid's faces) with mobilities `Ma` and
    donor densities `rd`, on the cells `cells`, with capillary faces `capf` of γ/dx² `gv`. `two`: the unknowns are
    (dh, dm) per cell (several densities); else dh alone, and α = (α_hh, 0, 0)."""

    def __init__(self, grid, cells, act, Ma, rd, capf, gv, c, alpha, two):
        self.two, self.n = bool(two), cells.size
        IY, IX = grid.IY, grid.IX
        fL, fR, nx = grid.fL, grid.fR, grid.nx
        touch = np.concatenate([cells, fL[capf], fR[capf]]) if capf.size else cells
        ty, tx = IY[touch], IX[touch]
        ey, ex = int(ty.max() - ty.min()) + 1, int(tx.max() - tx.min()) + 1
        K = 0
        while K < MAX_LEVELS and (min(ey, ex) >> (K + 1)) >= COARSEST:
            K += 1
        P = 1 << K
        y0, x0 = int(ty.min()) // P * P, int(tx.min()) // P * P
        Hb = -(-(int(ty.max()) + 1 - y0) // P) * P
        Wb = -(-(int(tx.max()) + 1 - x0) // P) * P
        sh = (Hb, Wb)
        self.cy, self.cx = IY[cells] - y0, IX[cells] - x0

        def faces(idx, vals):
            fx, fy = np.zeros((Hb, Wb - 1)), np.zeros((Hb - 1, Wb))
            isx = idx < nx
            ix_, iy_ = idx[isx], idx[~isx]
            fx[IY[fL[ix_]] - y0, IX[fL[ix_]] - x0] = vals[isx]
            fy[IY[fL[iy_]] - y0, IX[fL[iy_]] - x0] = vals[~isx]
            return fx, fy
        rd = np.asarray(rd, np.float64) if two else np.zeros(act.size)
        M = (faces(act, Ma), faces(act, Ma * rd), faces(act, Ma * rd * rd))
        G = faces(capf, gv) if capf.size else (np.zeros((Hb, Wb - 1)), np.zeros((Hb - 1, Wb)))
        a = np.zeros(sh, bool)
        a[self.cy, self.cx] = True
        self.levels = [_Level(M, G, a, c, alpha, y0, x0)]
        for _ in range(K):
            self.levels.append(self.levels[-1].coarsen())
        self.shape = sh

    def _v(self, k, B):
        """The cycle from zero on level k for the right-hand side B [H, W, 3]: U [H+2, W+2, 3]."""
        L = self.levels[k]
        U = np.zeros((B.shape[0] + 2, B.shape[1] + 2, 3))
        if k == len(self.levels) - 1:
            L.smooth(U, B, COARSE_SWEEPS)
            return U
        L.smooth(U, B, PRE)
        _add_prolonged(U, self._v(k + 1, _restrict3(L.residual(U, B))))
        L.smooth(U, B, POST)
        return U

    def __call__(self, r):
        """The cycle applied to a residual of the system [n] or [2n]: an approximate solution of the same shape."""
        n = self.n
        B = np.zeros(self.shape + (3,))
        B[self.cy, self.cx, 0] = r[:n]
        if self.two:
            B[self.cy, self.cx, 1] = r[n:]
        U = self._v(0, B)
        h = U[self.cy + 1, self.cx + 1, 0]
        return np.concatenate([h, U[self.cy + 1, self.cx + 1, 1]]) if self.two else h


class Solver:
    """solve(b) for the flow system A (assembled on the active cells in canonical order) by GMRES preconditioned by
    `cycle`, to linsolve's tolerance by its fixed rule; a miss is factorised and counted as a fallback."""

    mode = "iterative"

    def __init__(self, A, cycle, stats=None, constrained=False):
        self.constrained = bool(constrained)      # the system of a step in which some cell gives all it holds
        self.A = A.tocsr()
        if not np.all(np.isfinite(self.A.data)):
            raise SolveFailed("non-finite matrix")
        self.stats = stats if stats is not None else {}
        self.M = LinearOperator(self.A.shape, cycle)
        self.cycle, self.lu = cycle, None

    def solve(self, b):
        return _finite(self._solve(b))

    def _solve(self, b):
        if self.lu is not None:
            return self.lu.solve(b)
        nb = float(np.linalg.norm(b))
        if nb == 0.0:
            return np.zeros_like(b)
        count = [0]

        def cb(_):
            count[0] += 1
        x, _ = gmres(self.A, b, x0=self.cycle(b), rtol=RTOL, atol=0.0, restart=MG_RESTART, maxiter=MG_RESTARTS, M=self.M,
                     callback=cb, callback_type="pr_norm")
        res = float(np.linalg.norm(self.A @ x - b)) / nb
        self.stats["solver iterations"] = self.stats.get("solver iterations", 0) + count[0]
        self.stats["flow multigrid solves"] = self.stats.get("flow multigrid solves", 0) + 1
        if self.constrained:
            self.stats["flow constrained solves"] = self.stats.get("flow constrained solves", 0) + 1
        if not res <= 10 * RTOL:
            if self.constrained:
                self.stats["flow constrained fallbacks"] = self.stats.get("flow constrained fallbacks", 0) + 1
            self.lu = _splu(self.A.tocsc())
            self.stats["solver fallbacks"] = self.stats.get("solver fallbacks", 0) + 1
            x = self.lu.solve(b)
            res = float(np.linalg.norm(self.A @ x - b)) / nb
        self.stats["solver residual"] = max(self.stats.get("solver residual", 0.0), res)
        return x
