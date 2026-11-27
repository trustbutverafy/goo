"""Checkpoint C1 of living paint (docs/LIVING.md): the budget sheet.

    PYTHONPATH=. python bench/living_step.py            # the measurements (about a quarter of an hour): out/bench/
    PYTHONPATH=. python studies/living/c01_budget.py    # the sheet: out/living/c01.png, and the budget on stdout

Reads what bench/living_step.py measured: a toy reacting, demixing step (not goo's laws) at three grids and six step
sizes, the toy's cost per step, and the cost of a step of goo's own world today on a film that is wet and uneven in
every cell. From them: the cell a pattern needs, the steps a picture takes, and so the hours a picture of a given
size costs. Everything drawn from the toy is a map, not a look.
"""
import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "out" / "bench"
OUT = ROOT / "out" / "living"
INK, QUIET, RULE, GRID = "#191919", "#666666", "#d9d7cf", "#ececea"
TOY, GOO = "#257de0", "#f47230"                 # categorical slots 1 and 2 of the reference palette (validated)
SIDES_CM = (1, 2, 4, 8, 16)
TOL = 0.01                                      # a pattern is the same when under 1 % of its cells change phase


def fit(points):
    """Least squares of log(seconds per step) on log(cells): returns (function of cells, exponent)."""
    x, y = np.log([p[0] for p in points]), np.log([p[-1] for p in points])
    p, a = np.polyfit(x, y, 1)
    return (lambda n: float(np.exp(a) * n ** p)), float(p)


def budget(rec):
    """What the measurements say a picture costs: the cell, the steps, and hours by panel side."""
    grids = rec["grids"]
    ok = [g for g in grids if g["b_min"] >= 0 and g["b_max"] <= 1]          # the pattern stays a pattern of fractions
    cell = max(g["dx"] for g in ok)
    g = next(g for g in grids if g["dx"] == cell)
    final = g["cover"][-1][1]
    settle = next(t for t, c in g["cover"] if abs(c - final) <= TOL * final)   # s: cover within 1 % of its end
    dt = max((d for d, steps, miss, cover in rec["dt_study"] if miss <= TOL), default=min(d[0] for d in rec["dt_study"]))
    steps = int(np.ceil(settle / (dt * rec["time"])))
    goo, p_goo = fit(rec["goo_step_cost"])
    toy, p_toy = fit(rec["toy_step_cost"])
    rows = []
    for side in SIDES_CM:
        n = (side * 1e-2 / cell) ** 2
        rows.append(dict(side_cm=side, cells=n, goo_h=steps * goo(n) / 3600, toy_h=steps * toy(n) / 3600))
    return dict(cell=cell, settle=settle, dt=dt * rec["time"], steps=steps, rows=rows, goo=goo, toy=toy, p_goo=p_goo,
                p_toy=p_toy, measured_to=max(p[0] for p in rec["goo_step_cost"]))


def hours(h):
    if h < 1 / 60:
        return f"{h * 3600:.0f} s"
    if h < 1:
        return f"{h * 60:.0f} min"
    if h < 48:
        return f"{h:.1f} h"
    if h < 24 * 60:
        return f"{h / 24:.0f} days"
    return f"{h / 24 / 365:.1f} years"


def draw(rec, fields, B, path):
    Hin = 12.4
    fig = plt.figure(figsize=(11, Hin), facecolor="white")
    two = next(r for r in B["rows"] if r["side_cm"] == 2)
    fig.text(0.03, 1 - 0.42 / Hin, f"C1  Budget: a 2 cm picture costs goo about {hours(two['goo_h'])} today, against a floor of "
             f"{hours(two['toy_h'])}", fontsize=15, fontweight="bold", color=INK, va="center")
    fig.text(0.03, 1 - 0.82 / Hin, "A toy reacting, demixing step in SI (bench/living_step.py), and the cost of goo's own step. "
             "Everything from the toy is a map, not a look; its constants are guesses.", fontsize=9.5, color=QUIET, va="center")
    # ---- the pattern at three grids
    fig.text(0.03, 1 - 1.4 / Hin, "The same film at three grids: the pattern is the grid's until a cell is half the interface's width",
             fontsize=11.5, fontweight="bold", color=INK, va="center")
    side_mm = rec["grids"][0]["n"] * rec["grids"][0]["dx"] * 1e3
    for j, g in enumerate(rec["grids"]):
        ax = fig.add_axes([0.03 + 0.322 * j, 1 - 5.2 / Hin, 0.3, 3.3 / Hin])
        b = fields[f"b{g['refinement']}"]
        ax.imshow(1 - np.clip(b, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(RULE)
        inside = g["b_min"] >= 0 and g["b_max"] <= 1
        ax.set_title(f"cell {g['dx'] * 1e3:g} mm   ({g['n']} x {g['n']} cells)", fontsize=10, color=INK, loc="left", pad=5)
        ax.set_xlabel(f"body from {g['b_min']:.2f} to {g['b_max']:.2f}" + ("" if inside else ": outside 0 to 1, not a film")
                      + f"\ndense cover {g['cover'][-1][1]:.3f}", fontsize=8.5, color=QUIET, labelpad=5)
    fig.text(0.03, 1 - 6.2 / Hin, f"Maps of body (dark) after {rec['grids'][0]['cover'][-1][0] / 3600:.0f} h on a {side_mm:.1f} mm square. "
             "The ground holds food from 0.02 at the left and right edges to 0.30 along the middle, under a thin uneven soup.\n"
             f"The two finer grids differ in {rec['space_mismatch'] * 100:.1f} % of cells: where it is rich a sheet, where it is "
             "poor nothing, and dots, blobs and a labyrinth between.", fontsize=9, color=QUIET, va="center", linespacing=1.5)
    # ---- cost of a step
    ax = fig.add_axes([0.075, 1.15 / Hin, 0.44, 4.1 / Hin])
    series = [(rec["goo_step_cost"], GOO, "goo's step today", B["goo"], (0.5, 3.2)), (rec["toy_step_cost"], TOY, "the toy's step", B["toy"], (2.2, 0.28))]
    for pts, col, name, f, (kx, ky) in series:
        n = np.array([p[0] for p in pts]); sec = np.array([p[-1] for p in pts])
        xs = np.geomspace(n.min(), 2e7, 60)
        ax.plot(xs, [f(x) for x in xs], color=col, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.plot(n, sec, "o", color=col, ms=6.5, mec="white", mew=1.2, zorder=3)
        ax.text(n.max() * kx, sec.max() * ky, name, fontsize=9.5, color=INK, va="center", ha="right" if kx < 1 else "left")
    for r in B["rows"]:
        if r["side_cm"] in (2, 16):
            ax.axvline(r["cells"], color=RULE, lw=1, zorder=1)
            ax.text(r["cells"] * 0.86, 2.6e-4, f"{r['side_cm']} cm picture", fontsize=8.5, color=QUIET, va="bottom", ha="right", rotation=90)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(600, 2.2e7); ax.set_ylim(2e-4, 5e3)
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.minorticks_off()
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(RULE)
    ax.tick_params(colors=QUIET, labelsize=8.5, length=0)
    ax.set_xlabel("cells in the panel", fontsize=9, color=QUIET); ax.set_ylabel("seconds for one step", fontsize=9, color=QUIET)
    fig.text(0.03, 1 - 6.95 / Hin, "One step: measured (dots), extended as a power law (dashes)", fontsize=11.5, fontweight="bold",
             color=INK, va="center")
    # ---- the budget
    ax = fig.add_axes([0.585, 0.6 / Hin, 0.40, 4.85 / Hin]); ax.axis("off")
    fig.text(0.585, 1 - 6.95 / Hin, "What a picture costs", fontsize=11.5, fontweight="bold", color=INK, va="center")
    facts = [("cell", f"{B['cell'] * 1e3:g} mm, half the interface's width"),
             ("world time", f"{B['settle'] / 3600:.0f} h for the pattern to settle"),
             ("step", f"{B['dt']:.0f} s, the longest that moves under 1 % of cells"),
             ("steps", f"{B['steps']:,}")]
    y = 0.915
    for a_, b_ in facts:
        ax.text(0, y, a_, fontsize=9, color=QUIET, va="top", transform=ax.transAxes)
        ax.text(0.21, y, b_, fontsize=9, color=INK, va="top", transform=ax.transAxes)
        y -= 0.058
    y -= 0.03
    cols = (0.0, 0.28, 0.56, 0.80)
    for x, head in zip(cols, ("picture", "cells", "goo today", "the floor")):
        ax.text(x, y, head, fontsize=9, color=QUIET, va="top", transform=ax.transAxes)
    y -= 0.045
    ax.plot([0, 1], [y, y], color=RULE, lw=1, transform=ax.transAxes, clip_on=False)
    y -= 0.02
    for r in B["rows"]:
        beyond = r["cells"] > B["measured_to"]
        vals = (f"{r['side_cm']} cm square", f"{r['cells']:,.0f}", hours(r["goo_h"]) + (" *" if beyond else ""), hours(r["toy_h"]))
        for x, v in zip(cols, vals):
            ax.text(x, y, v, fontsize=9.5, color=INK, va="top", transform=ax.transAxes)
        y -= 0.062
    shares = rec.get("goo_profile")
    note = (f"* Beyond the largest panel goo's step was timed on ({B['measured_to']:,.0f} cells):\n"
            f"extended by its fitted power law, cost ~ cells^{B['p_goo']:.2f} (the toy: cells^{B['p_toy']:.2f}).\n"
            "goo's step here has no reaction and no interface term: a living step costs at\nleast this. "
            "The toy conserves matter but proves no energy inequality: goo's\nstep cannot be that cheap.")
    if shares:
        note += ("\n" + f"Where goo's step goes at {shares['cells']:,} cells: flow {shares['flow'] * 100:.0f} % (its sparse "
                 f"factorisation\n{shares['factorisation'] * 100:.0f} %), diffusion {shares['diffusion'] * 100:.0f} %, "
                 f"exchange {shares['local'] * 100:.0f} %.")
    ax.text(0, y - 0.02, note, fontsize=8.5, color=QUIET, va="top", transform=ax.transAxes, linespacing=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    rec = json.loads((BENCH / "living_step.json").read_text())
    fields = np.load(BENCH / "living_step_fields.npz")
    B = budget(rec)
    print(f"cell {B['cell'] * 1e3:g} mm; settles in {B['settle'] / 3600:.1f} h of world time; step {B['dt']:.0f} s; {B['steps']} steps; "
          f"goo cost ~ cells^{B['p_goo']:.2f}, toy ~ cells^{B['p_toy']:.2f}")
    for r in B["rows"]:
        print(f"  {r['side_cm']:3d} cm  {r['cells']:12,.0f} cells   goo today {hours(r['goo_h']):>10s}   toy {hours(r['toy_h']):>10s}")
    draw(rec, fields, B, OUT / "c01.png")
    print("sheet:", OUT / "c01.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
