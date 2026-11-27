"""Performance checkpoint P1 of living paint (docs/LIVING.md): the flow substep without a factorisation.

    PYTHONPATH=. python bench/living_step.py solvers    # the measurements (about a quarter of an hour): out/bench/
    PYTHONPATH=. python studies/living/p01_flow.py      # the sheet: out/living/p01.png

The film is C1's: a flooded paint with a second sprayed over it, wet and uneven in every cell, through the journal.
The pictures are looks. `exact` is the reference solver and is unchanged; `iterative` now solves the flow substep's
systems by GMRES preconditioned by multigrid on the pressure form (goo/world/flowmg.py).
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
EXACT, NOW, BEFORE = "#257de0", "#f47230", "#00b894"      # categorical slots 1 to 3 of the reference palette (validated)
PICTURE_CELLS, STEPS = 160_000, 5_000                      # C1's budget: a 2 cm picture at a 0.05 mm cell


def fit(rows):
    x, y = np.log([r["cells"] for r in rows]), np.log([r["seconds"] for r in rows])
    p, a = np.polyfit(x, y, 1)
    return (lambda n: float(np.exp(a) * n ** p)), float(p)


def hours(h):
    return f"{h * 60:.0f} min" if h < 1 else f"{h:.0f} h" if h < 48 else f"{h / 24:.1f} days"


def main():
    rec = json.loads((BENCH / "flow_solver.json").read_text())
    looks = np.load(BENCH / "flow_solver_looks.npz")
    before = json.loads((BENCH / "living_step.json").read_text()).get("goo_step_cost_iterative", [])
    ex, it = rec["exact"], rec["iterative"]
    fe, pe = fit(ex)
    fi, pi_ = fit(it)
    last = ex[-1]["seconds"] / it[-1]["seconds"]
    Hin = 12.6
    fig = plt.figure(figsize=(11, Hin), facecolor="white")
    fig.text(0.03, 1 - 0.42 / Hin, f"P1  The flow solve without a factorisation: {last:.1f} times faster at {ex[-1]['cells']:,} cells",
             fontsize=15, fontweight="bold", color=INK, va="center")
    fig.text(0.03, 1 - 0.82 / Hin, "goo's step on a film wet and uneven in every cell, under its two solvers. `exact` is the reference and "
             "is unchanged; `iterative` is new in the flow substep.", fontsize=9.5, color=QUIET, va="center")
    # ---- the looks
    fig.text(0.03, 1 - 1.4 / Hin, "The same picture under both solvers", fontsize=11.5, fontweight="bold", color=INK, va="center")
    d = np.abs(looks["exact"].astype(int) - looks["iterative"].astype(int))
    diff = 255 - np.clip(d.max(-1) * 64, 0, 255).astype(np.uint8)
    panels = [(looks["laid"], "as laid: a red film, blue sprayed over it"), (looks["exact"], "after 20 s, exact"),
              (looks["iterative"], "after 20 s, iterative"), (diff, f"their difference, x64 (largest: {int(d.max())} of 255)")]
    for j, (img, cap) in enumerate(panels):
        ax = fig.add_axes([0.03 + 0.2425 * j, 1 - 4.5 / Hin, 0.2275, 2.85 / Hin])
        ax.imshow(img, interpolation="nearest", cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(RULE)
        ax.set_xlabel(cap, fontsize=8.5, color=QUIET, labelpad=5)
    n = int(np.sqrt(ex[3]["cells"]))
    fig.text(0.03, 1 - 5.15 / Hin, f"Looks of a {n} x {n} panel of 0.05 mm cells (4.8 mm across) in 95 % humidity. The sprayed droplets level into "
             "the film; the solvers agree to the tolerance of the linear solves (1e-10).", fontsize=9, color=QUIET, va="center")
    # ---- cost of a step
    fig.text(0.03, 1 - 5.85 / Hin, "Seconds for one step", fontsize=11.5, fontweight="bold", color=INK, va="center")
    ax = fig.add_axes([0.075, 1.1 / Hin, 0.44, 5.2 / Hin])
    series = [(ex, EXACT, "exact (the reference)", (0.97, 1.75)), (it, NOW, "iterative, now", (1.25, 0.52))]
    for rows, col, name, (kx, ky) in series:
        x = np.array([r["cells"] for r in rows]); y = np.array([r["seconds"] for r in rows])
        ax.plot(x, y, "-", color=col, lw=2, zorder=2)
        ax.plot(x, y, "o", color=col, ms=6.5, mec="white", mew=1.2, zorder=3)
        ax.text(x[-1] * kx, y[-1] * ky, name, fontsize=9.5, color=INK, va="center", ha="right" if kx < 1 else "left")
    if before:
        x = np.array([b[0] for b in before]); y = np.array([b[-1] for b in before])
        ax.plot(x, y, "-", color=BEFORE, lw=2, zorder=2)
        ax.plot(x, y, "o", color=BEFORE, ms=6.5, mec="white", mew=1.2, zorder=3)
        ax.text(x[-1] * 1.25, y[-1], "iterative, before", fontsize=9.5, color=INK, va="center")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(700, 2.4e5); ax.set_ylim(0.02, 40)
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.minorticks_off()
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(RULE)
    ax.tick_params(colors=QUIET, labelsize=8.5, length=0)
    ax.set_xlabel("cells in the panel", fontsize=9, color=QUIET); ax.set_ylabel("seconds for one step", fontsize=9, color=QUIET)
    # ---- the table
    fig.text(0.585, 1 - 5.85 / Hin, "What the solver did", fontsize=11.5, fontweight="bold", color=INK, va="center")
    ax = fig.add_axes([0.585, 0.5 / Hin, 0.40, 5.95 / Hin]); ax.axis("off")
    cols = (0.0, 0.17, 0.34, 0.51, 0.64, 0.83)
    heads = ("cells", "exact", "iterative", "ratio", "its a solve", "fell back")
    y = 0.955
    for x, hd in zip(cols, heads):
        ax.text(x, y, hd, fontsize=9, color=QUIET, va="top", transform=ax.transAxes)
    y -= 0.04
    ax.plot([0, 1], [y, y], color=RULE, lw=1, transform=ax.transAxes, clip_on=False)
    y -= 0.018
    for a, b in zip(ex, it):
        solves = max(b.get("flow multigrid solves", 0.0), 1.0)
        vals = (f"{a['cells']:,}", f"{a['seconds']:.3g} s", f"{b['seconds']:.3g} s", f"{a['seconds'] / b['seconds']:.1f} x",
                f"{b.get('solver iterations', 0) / solves:.0f}", f"{b.get('solver fallbacks', 0):.0f} of {solves:.0f}")
        for x, v in zip(cols, vals):
            ax.text(x, y, v, fontsize=9.5, color=INK, va="top", transform=ax.transAxes)
        y -= 0.052
    cs = sum(b.get("flow constrained solves", 0) for b in it); cf = sum(b.get("flow constrained fallbacks", 0) for b in it)
    al = sum(b.get("flow multigrid solves", 0) for b in it); af = sum(b.get("solver fallbacks", 0) for b in it)
    te, ti = STEPS * fe(PICTURE_CELLS) / 3600, STEPS * fi(PICTURE_CELLS) / 3600
    note = (f"Its a solve: GMRES iterations, each one multigrid cycle. Fell back: solves that\nmissed 1e-10 in 80 iterations and "
            f"were factorised.\n"
            f"Of {al:.0f} solves, {cs:.0f} had a cell giving all it holds; {cf:.0f} of the {af:.0f} fallbacks are\namong those. "
            "That constrained system is the next thing to fix.\n\n"
            f"A 2 cm picture ({PICTURE_CELLS:,} cells, {STEPS:,} steps), by power laws through\nthese points: "
            f"exact {hours(te)} (cost ~ cells^{pe:.2f}), iterative {hours(ti)} (cells^{pi_:.2f}).\n"
            "C1 gave exact a day: it had timed no panel above 16,384 cells.")
    ax.text(0, y - 0.03, note, fontsize=8.5, color=QUIET, va="top", transform=ax.transAxes, linespacing=1.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "p01.png", dpi=170, facecolor="white")
    plt.close(fig)
    print(f"at {ex[-1]['cells']:,} cells: exact {ex[-1]['seconds']:.2f} s, iterative {it[-1]['seconds']:.2f} s ({last:.1f} x); "
          f"2 cm picture: exact {hours(te)}, iterative {hours(ti)}; exponents {pe:.2f}, {pi_:.2f}")
    print("sheet:", OUT / "p01.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
