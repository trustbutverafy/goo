"""A reacting, demixing step: the toy behind living paint's budget (docs/LIVING.md, checkpoint C1). Owner: performance.

Not part of the package and not goo's laws. It answers two questions before any law is touched: how many steps does a
picture take, and what does the arithmetic of one step cost. goo's own cost per step is measured beside it
(`goo_step_cost`), on a film that is active in every cell.

The model is the prototype's, as docs/LIVING.md describes it, in SI. Two fields on a periodic grid of cells of side dx:
b, the volume fraction of body, and f, that of food, in a solvent that makes up the rest (waste leaves at once).

    body   db/dt = div( D_b [ (1 - 2 chi b (1 - b)) grad b  -  b (1 - b) w^2 grad lap b ] )  +  G  -  k_d b
    food   df/dt = D_f lap f  +  k_feed (F - f)  -  G                          G = k_g f b^2 (1 - b)

The first is a regular solution (interaction chi; it separates where 2 chi b (1 - b) > 1) with mobility D_b b (1 - b)
and a gradient term of width w: Cahn-Hilliard. Growth G needs food and two bodies; its factor (1 - b) stands in for
the room the food needs (the prototype's species share a cell's volume, which this toy's two fields do not), so body
cannot grow past the whole cell. Decay is first order. F(x, y) is the food an underpainting holds, reached at rate
k_feed. Every constant is a guess; what is kept from the prototype
is its ratios (PROTOTYPE below), with one length and one time chosen in SI.

The step. Reaction first, cell by cell and implicit in what is consumed, so that nothing goes negative: food
f' = f / (1 + dt k_g b^2 (1 - b)), body b' = (b + f - f') / (1 + dt k_d). Then transport: the fluxes above at the old state in
flux form on faces (mass is conserved to rounding), stabilised by a linear operator applied to the change of state and
solved with one FFT, (1 - dt D_b (a1 lap - a2 w^2 lap^2)) db = dt rhs, with the discrete Laplacian's own symbol; food's
diffusion and feed are linear and are solved exactly the same way. First order in dt, no stability bound in dx.
This is the cheapest step of its kind: goo's step must also conserve energy by construction (O3) and solve on a
panel with walls, so its cost is at least this.
"""
import time
import numpy as np

# The prototype's constants, in its own units (one cell, one time unit), as the implementation guide quotes them.
PROTOTYPE = dict(k_g=1.0, k_d=0.002, k_feed=0.01, D_f=1.0, D_b=0.1, chi=3.2, w=1.0)
# One length and one time in SI. Chosen so that the feeding length sqrt(D_f / k_feed), ten prototype cells, is 1 mm
# (a stroke about a millimetre wide) and food diffuses like a small molecule in water: guessed.
LENGTH = 0.1e-3            # m: one prototype cell
D_FOOD = 5e-10             # m^2/s
TIME = LENGTH ** 2 / D_FOOD / PROTOTYPE["D_f"]     # s: one prototype time unit (20 s)


def si():
    """The constants in SI: rates in 1/s, diffusivities in m^2/s, the interface's width in m."""
    p = PROTOTYPE
    return dict(k_g=p["k_g"] / TIME, k_d=p["k_d"] / TIME, k_feed=p["k_feed"] / TIME, D_f=p["D_f"] * LENGTH ** 2 / TIME,
                D_b=p["D_b"] * LENGTH ** 2 / TIME, chi=p["chi"], w=p["w"] * LENGTH)


def scales(c=None):
    """The lengths (m) and times (s) the constants imply: what a grid and a step have to resolve."""
    c = si() if c is None else c
    dense = 0.94                                         # the dense phase at chi = 3.2 (the binodal)
    return dict(feeding_length=np.sqrt(c["D_f"] / c["k_feed"]),            # how far food reaches: stroke width
                front_depth=np.sqrt(c["D_f"] / (c["k_g"] * dense ** 2)),    # how far food gets into dense body
                interface_width=c["w"],
                turnover=1 / c["k_d"],                                      # the body is replaced in this time
                feed_time=1 / c["k_feed"],
                growth_time=1 / (c["k_g"] * 0.2 * dense))                   # body doubling at food 0.2, dense


class Toy:
    def __init__(self, n, dx, F, b0, c=None, a1=None, a2=0.25):
        """n x n cells of side dx (m), periodic. F: the food map [n, n]. b0: the body laid [n, n]."""
        self.c = si() if c is None else dict(c)
        self.n, self.dx = int(n), float(dx)
        self.F = np.array(F, np.float64)
        self.b = np.array(b0, np.float64)
        self.f = self.F.copy()
        self.t, self.steps = 0.0, 0
        k = 2 * np.pi * np.fft.fftfreq(self.n)
        kr = 2 * np.pi * np.fft.rfftfreq(self.n)
        self.lap = ((2 * np.cos(k)[:, None] - 2) + (2 * np.cos(kr)[None, :] - 2)) / self.dx ** 2      # <= 0
        # the stabiliser: a1 at least half the largest |1 - 2 chi b (1 - b)| on [0, 1], a2 the largest b (1 - b)
        self.a1 = max(1.0, abs(1 - self.c["chi"] / 2)) / 2 + 0.5 if a1 is None else a1
        self.a2 = a2
        self.made = self.lost = self.fed = 0.0             # m^3 per m of depth: body made, body decayed, food fed in

    def _lap(self, u):
        return (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u) / self.dx ** 2

    def step(self, dt):
        c, dx, b, f = self.c, self.dx, self.b, self.f
        # reaction, cell by cell, implicit in the reactant
        f1 = f / (1 + dt * c["k_g"] * b * b * np.clip(1 - b, 0.0, None))
        grown = f - f1
        b1 = (b + grown) / (1 + dt * c["k_d"])
        self.made += grown.sum() * dx * dx
        self.lost += (b + grown - b1).sum() * dx * dx
        # body's transport: explicit fluxes on faces, a linear stabiliser on the change
        lb = self._lap(b1)
        rhs = np.zeros_like(b1)
        for ax in (0, 1):
            bn, ln = np.roll(b1, -1, ax), np.roll(lb, -1, ax)
            bm = 0.5 * (b1 + bn)
            m = bm * (1 - bm)
            flux = c["D_b"] * ((1 - 2 * c["chi"] * m) * (bn - b1) - m * c["w"] ** 2 * (ln - lb)) / dx
            rhs += (flux - np.roll(flux, 1, ax)) / dx
        den = 1 - dt * c["D_b"] * (self.a1 * self.lap - self.a2 * c["w"] ** 2 * self.lap ** 2)
        self.b = b1 + np.fft.irfft2(np.fft.rfft2(dt * rhs) / den, s=b1.shape)
        # food's transport and feed: linear, implicit
        den_f = 1 + dt * c["k_feed"] - dt * c["D_f"] * self.lap
        f2 = np.fft.irfft2(np.fft.rfft2(f1 + dt * c["k_feed"] * self.F) / den_f, s=f1.shape)
        self.fed += (f2 - f1).sum() * dx * dx
        self.f = f2
        self.t += dt
        self.steps += 1

    def run(self, duration, dt, every=None, on=None):
        """Advance by `duration` in steps of dt. on(self) every `every` seconds of world time."""
        end, mark = self.t + duration, self.t
        while self.t < end - 1e-9 * dt:
            self.step(min(dt, end - self.t))
            if on is not None and every is not None and self.t - mark >= every - 1e-9 * dt:
                mark = self.t
                on(self)
        return self

    def cover(self, level=0.5):
        """The share of cells whose body fraction is above `level`: the dense phase's area."""
        return float((self.b > level).mean())

    def books(self, b0_total):
        """Body's ledger: what is held now against what was laid, made and lost; the residual over the amount held."""
        held = self.b.sum() * self.dx ** 2
        return dict(held=held, made=self.made, lost=self.lost, residual=abs(held - (b0_total + self.made - self.lost)) / max(held, 1e-300))


def smooth_noise(n0, seed, cutoff=8):
    """Unit-variance noise on an n0 x n0 periodic grid with no structure finer than n0 / cutoff cells."""
    rng = np.random.default_rng(seed)
    a = np.fft.rfft2(rng.standard_normal((n0, n0)))
    ky, kx = np.fft.fftfreq(n0)[:, None] * n0, np.fft.rfftfreq(n0)[None, :] * n0
    a *= np.exp(-(kx ** 2 + ky ** 2) / (2 * (n0 / cutoff) ** 2))
    u = np.fft.irfft2(a, s=(n0, n0))
    return u / u.std()


def refine(u, r):
    """The same band-limited field on a grid r times finer (zero-padded spectrum): the same physical field."""
    if r == 1:
        return u.copy()
    n0 = u.shape[0]
    n = n0 * r
    a = np.fft.fft2(u)
    A = np.zeros((n, n), complex)
    h = n0 // 2
    A[:h, :h], A[:h, -h:], A[-h:, :h], A[-h:, -h:] = a[:h, :h], a[:h, -h:], a[-h:, :h], a[-h:, -h:]
    return np.fft.ifft2(A).real * r * r


def tone_ramp(n, lo=0.02, hi=0.30):
    """A food map that rises from `lo` at the left and right edges to `hi` along the middle column (periodic)."""
    x = (np.arange(n) + 0.5) / n
    return np.tile(lo + (hi - lo) * (1 - np.abs(2 * x - 1)), (n, 1))


def tone_scene(side_cells0=128, refinement=1, seed=3, soup=0.05, unevenness=0.3):
    """The tone ramp under a thin, uneven soup, on a square `side_cells0` prototype cells wide, at a grid `refinement`
    times finer than the prototype's. The soup's unevenness is band-limited, so every refinement lays the same film."""
    n = side_cells0 * refinement
    b0 = refine(soup * (1 + unevenness * smooth_noise(side_cells0, seed)), refinement)
    return Toy(n, LENGTH / refinement, tone_ramp(n), np.clip(b0, 1e-6, None))


def toy_step_cost(sizes=(128, 256, 512, 1024), reps=20):
    """Wall seconds for one toy step at each grid size: [(cells, s per step)]."""
    out = []
    for n in sizes:
        t = tone_scene(128, n // 128)
        t.step(TIME)
        t0 = time.perf_counter()
        for _ in range(reps):
            t.step(TIME)
        out.append((n * n, (time.perf_counter() - t0) / reps))
    return out


# ---------------------------------------------------------------------------------------------- the measurements
def block_mean(u, r):
    n = u.shape[0] // r
    return u.reshape(n, r, n, r).mean((1, 3))


def grid_study(duration=5000.0, dt=1.0, refinements=(1, 2, 4), every=250.0):
    """The tone scene at each refinement of the prototype's grid, for `duration` prototype time units in steps of dt.
    Returns per refinement: the final body field, cover against time, the extremes of b, wall seconds per step."""
    out = []
    for r in refinements:
        t = tone_scene(128, r)
        b0 = t.b.sum() * t.dx ** 2
        curve = [(0.0, t.cover())]
        w0 = time.perf_counter()
        t.run(duration * TIME, dt * TIME, every=every * TIME, on=lambda s: curve.append((s.t, s.cover())))
        wall = time.perf_counter() - w0
        out.append(dict(refinement=r, n=t.n, dx=t.dx, b=t.b.copy(), f=t.f.copy(), cover=curve, b_min=float(t.b.min()),
                        b_max=float(t.b.max()), steps=t.steps, wall_per_step=wall / t.steps, books=t.books(b0)["residual"]))
    return out


def dt_study(refinement=2, duration=3000.0, dts=(16.0, 8.0, 4.0, 2.0, 1.0, 0.5), reference=0.25):
    """The tone scene run to `duration` (prototype time units) at each step size. Against the run at `reference`:
    the share of cells whose phase (b above or below a half) differs, and the cover. [(dt, steps, mismatch, cover)]"""
    def final(dt):
        t = tone_scene(128, refinement).run(duration * TIME, dt * TIME)
        return t.b, t.steps
    ref, _ = final(reference)
    out = []
    for dt in dts:
        b, steps = final(dt)
        out.append((dt, steps, float(((b > 0.5) != (ref > 0.5)).mean()), float((b > 0.5).mean())))
    return out, float((ref > 0.5).mean())


SEALED = {"name": "calcite", "porosity": 0.0, "pore_radius": "1 um", "depth": "100 um"}
STATS = {}          # (solver, cells) -> the solver's counts in the last receipt of goo_step_cost


def goo_step_cost(sizes=(32, 48, 64, 96, 128), dx=0.05e-3, duration=20.0, seed=7, budget=600.0, solver=None):
    """What one step of goo's world costs today on a film that is wet and uneven in every cell: a gum-water paint
    flooded over a sealed panel, a second paint sprayed over all of it (droplets of 0.12 mm, journalled seed), then
    `duration` seconds of world time in humid air, through the journal. Not a living film: no reaction, no interface
    term, so a living step costs at least this. [(cells, steps, s per step)]; stops when a size takes over `budget` s.
    solver: "exact" (the reference) or "iterative", given to the session in its initial description."""
    import warnings
    from goo.journal import Session
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    return _goo_step_cost(Session, sizes, dx, duration, seed, budget, solver or "exact")


def _goo_step_cost(Session, sizes, dx, duration, seed, budget, label):
    out = []
    for n in sizes:
        s = Session(dict(size=[n, n], dx=f"{dx * 1e3:.6g} mm", ground=SEALED,
                         substances=["water", "gum_arabic", "hematite", "ultramarine"], air={"humidity": 0.95},
                         solver=label), keep=0, atomic=False)
        side = n * dx
        for a in [{"act": "paint", "name": "red", "recipe": {"water": 0.85, "gum_arabic": 0.10, "hematite": 0.05}},
                  {"act": "paint", "name": "blue", "recipe": {"water": 0.85, "gum_arabic": 0.10, "ultramarine": 0.05}},
                  {"act": "fill", "vessel": "cup", "paint": "red", "volume": "50 mL"},
                  {"act": "fill", "vessel": "gun", "paint": "blue", "volume": "50 mL"},
                  {"act": "hold", "region": "all"},
                  {"act": "flood", "vessel": "cup", "region": "all", "thickness": "20 um"},
                  {"act": "spray", "vessel": "gun", "path": {"points": [[side / 2, side / 2]], "units": "m"},
                   "flow": f"{10e-6 * side * side * 1e9:.6g} uL/s", "duration": "1 s",
                   "cone_radius": f"{side * 1e3:.6g} mm", "droplet_size": "0.12 mm", "seed": seed},
                  {"act": "release"}]:
            s.do(a)
        w0 = time.perf_counter()
        r = s.do({"act": "wait", "duration": f"{duration:g} s"})
        wall = time.perf_counter() - w0
        steps = int(r.report.get("steps", 0))
        out.append((n * n, steps, wall / max(steps, 1)))
        STATS[(label, n * n)] = {k: v for k, v in r.report.items() if k.startswith(("solver", "flow", "max solver"))}
        print(f"goo  {label:9s} {n:4d} x {n:<4d} {steps:4d} steps  {wall / max(steps, 1):8.3f} s a step  ({wall:.0f} s)", flush=True)
        if wall > budget:
            break
    return out


def goo_step_profile(n=96, duration=20.0):
    """Where goo's step spends its time on the film of `goo_step_cost`, as shares of the world's stepping time:
    the flow substep, the sparse factorisations inside it, the diffusion substep, the local (exchange) substep."""
    import cProfile
    import pstats
    goo_step_cost(sizes=(32,), duration=2.0)                    # compile and cache the kernels first
    pr = cProfile.Profile()
    pr.enable()
    goo_step_cost(sizes=(n,), duration=duration)
    pr.disable()
    cum = {}
    for (path, _, name), (_, _, _, ct, _) in pstats.Stats(pr).stats.items():
        key = (path.replace("\\", "/").rsplit("/", 1)[-1], name)
        cum[key] = cum.get(key, 0.0) + ct
    total = cum[("world.py", "_piece")]
    fac = sum(v for (f, name), v in cum.items() if "gstrf" in name)
    return dict(cells=n * n, flow=cum[("flow.py", "flow")] / total, factorisation=fac / total,
                diffusion=cum[("diffuse.py", "diffuse")] / total, local=cum[("local.py", "local")] / total)


def main(out_dir="out/bench"):
    import json
    import pathlib
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grids = grid_study()
    for g in grids:
        print(f"toy  refinement {g['refinement']}: {g['n']} x {g['n']}, b in [{g['b_min']:.3f}, {g['b_max']:.3f}], cover "
              f"{g['cover'][-1][1]:.4f}, {g['wall_per_step'] * 1e3:.1f} ms a step, books {g['books']:.1e}", flush=True)
    np.savez_compressed(out / "living_step_fields.npz", **{f"b{g['refinement']}": g["b"] for g in grids},
                        **{f"f{g['refinement']}": g["f"] for g in grids})
    fine, mid = grids[-1], grids[-2]
    ratio = fine["refinement"] // mid["refinement"]
    space = float(((block_mean(fine["b"], ratio) > 0.5) != (mid["b"] > 0.5)).mean())
    dts, ref_cover = dt_study()
    for row in dts:
        print("toy  dt %5.2f  %6d steps  phase mismatch %.4f  cover %.4f" % row, flush=True)
    toy = toy_step_cost()
    goo = goo_step_cost()
    goo_it = goo_step_cost(sizes=(32, 48, 64), solver="iterative", budget=120.0)
    rec = dict(goo_step_cost_iterative=goo_it, goo_profile=goo_step_profile(), si=si(), scales=scales(), length=LENGTH, time=TIME, prototype=PROTOTYPE,
               grids=[{k: v for k, v in g.items() if k not in ("b", "f")} for g in grids],
               space_mismatch=space, dt_study=dts, dt_reference_cover=ref_cover, toy_step_cost=toy, goo_step_cost=goo)
    (out / "living_step.json").write_text(json.dumps(rec, indent=1))
    print("written", out / "living_step.json")




def solver_study(out_dir="out/bench", sizes=(32, 48, 64, 96, 128, 256), duration=20.0, last_duration=5.0):
    """goo's step on the film of `goo_step_cost` under both solvers, to out/bench/flow_solver.json: seconds a step
    and the solver's counts at each size, and the look of one panel under each solver (their largest difference in
    8-bit sRGB). The largest size runs for `last_duration` seconds of world time."""
    import json
    import pathlib
    import warnings
    from goo.journal import Session
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    goo_step_cost(sizes=(32,), duration=2.0, solver="iterative")            # compile and cache the kernels first
    rec = {"sizes": list(sizes)}
    for solver in ("iterative", "exact"):
        rows = []
        for n in sizes:
            (cells, steps, sec), = goo_step_cost(sizes=(n,), duration=last_duration if n == sizes[-1] else duration,
                                                  solver=solver, budget=1e9)
            rows.append(dict(cells=cells, steps=steps, seconds=sec, **STATS[(solver, cells)]))
        rec[solver] = rows
    (pathlib.Path(out_dir) / "flow_solver.json").write_text(json.dumps(rec, indent=1))
    print("written", pathlib.Path(out_dir) / "flow_solver.json")
    return rec


def solver_looks(n=96, dx=0.05e-3, duration=20.0, seed=7, out_dir="out/bench"):
    """The film of `goo_step_cost` on n x n cells after `duration` seconds under each solver: the two looks (8-bit
    sRGB) to out/bench/flow_solver_looks.npz."""
    import pathlib
    import warnings
    from goo.journal import Session
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    imgs = {}
    for solver in ("exact", "iterative"):
        s = Session(dict(size=[n, n], dx=f"{dx * 1e3:.6g} mm", ground=SEALED,
                         substances=["water", "gum_arabic", "hematite", "ultramarine"], air={"humidity": 0.95},
                         solver=solver), keep=0, atomic=False)
        side = n * dx
        for a in [{"act": "paint", "name": "red", "recipe": {"water": 0.85, "gum_arabic": 0.10, "hematite": 0.05}},
                  {"act": "paint", "name": "blue", "recipe": {"water": 0.85, "gum_arabic": 0.10, "ultramarine": 0.05}},
                  {"act": "fill", "vessel": "cup", "paint": "red", "volume": "50 mL"},
                  {"act": "fill", "vessel": "gun", "paint": "blue", "volume": "50 mL"},
                  {"act": "hold", "region": "all"},
                  {"act": "flood", "vessel": "cup", "region": "all", "thickness": "20 um"},
                  {"act": "spray", "vessel": "gun", "path": {"points": [[side / 2, side / 2]], "units": "m"},
                   "flow": f"{10e-6 * side * side * 1e9:.6g} uL/s", "duration": "1 s",
                   "cone_radius": f"{side * 1e3:.6g} mm", "droplet_size": "0.12 mm", "seed": seed},
                  {"act": "release"}]:
            s.do(a)
        if solver == "exact":
            imgs["laid"] = s.look().image
        s.do({"act": "wait", "duration": f"{duration:g} s"})
        imgs[solver] = s.look().image
    np.savez_compressed(pathlib.Path(out_dir) / "flow_solver_looks.npz", **imgs)
    d = np.abs(imgs["exact"].astype(int) - imgs["iterative"].astype(int))
    print(f"looks under the two solvers differ by at most {int(d.max())} of 255 ({(d > 0).mean() * 100:.2f} % of values)")
    return imgs


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["solvers"]:
        solver_looks()
        solver_study()
    else:
        main()
