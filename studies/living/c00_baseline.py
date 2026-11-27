"""Checkpoint C0 of living paint (docs/LIVING.md): the baseline sheet.

    PYTHONPATH=. python studies/living/c00_baseline.py            # run the scenes, compare with the record, draw the sheet
    PYTHONPATH=. python studies/living/c00_baseline.py --record   # and write docs/living/baseline.json

Runs the scenes of studies/living/baseline.py through the journal, looks at each as laid and at its end, and writes
out/living/c00.png: the looks, each scene's world digest, its worst closure residuals and its flags. The digests are
what obligation V1 means by "goo before this work"; every later checkpoint reruns this script and prints whether they
still match. A digest holds on one machine and one numba (docs/HANDOFF.md): the record carries its environment.
"""
import json
import pathlib
import subprocess
import sys
import textwrap
import time
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import baseline as B                                                    # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = pathlib.Path(__file__).resolve().parents[2]
RECORD = ROOT / "docs" / "living" / "baseline.json"
OUT = ROOT / "out" / "living"
INK, QUIET, RULE = "#1f1f1c", "#6b6a63", "#d9d7cf"
HOLD, MOVE = "#2f6f4f", "#9a5b13"


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def scene_result(scene):
    """Run one scene; returns its record and its two looks (as laid: before the first wait; at its end)."""
    t0 = time.perf_counter()
    laid = {}

    def on_entry(s, act, r):
        if act["act"] != "wait" and "after" not in laid:
            laid["image"], laid["t"] = s.look().image, s.time
        elif act["act"] == "wait":
            laid["after"] = True
    s, receipts = B.run(scene, on_entry)
    end = s.look()
    res, flags = B.worst(receipts)
    light = float(end.receipt.residual.get("light", 0.0))
    W, H, dx = s.size
    rec = dict(name=scene["name"], digest=s.digest(), receipts=B.receipts_digest(s), entries=len(s.entries), t=s.time, size=[W, H], dx=dx,
               residual=dict(matter=res["matter"], energy=res["energy"], light=light), flags=flags,
               changes_at=scene["changes_at"], wall=round(time.perf_counter() - t0, 1))
    return rec, laid["image"], end.image, laid["t"]


def draw(rows, env, verdict, path):
    n = len(rows)
    row, head, foot_h = 2.5, 1.25, 0.8                                  # inches: a scene's row, the heading, the footer
    Hin = n * row + head + foot_h
    fig = plt.figure(figsize=(11, Hin), facecolor="white")
    fig.text(0.03, 1 - 0.45 / Hin, "C0  Baseline: what \"unchanged\" means", fontsize=15, fontweight="bold", color=INK,
             va="center")
    fig.text(0.03, 1 - 0.85 / Hin, "Five scenes goo could already run, laid and run through the journal. Every picture is a "
             "look (goo.light); nothing here is new.", fontsize=9.5, color=QUIET, va="center")
    for k, (scene, rec, laid, end, t_laid) in enumerate(rows):
        y0 = (foot_h + (n - 1 - k) * row + 0.42) / Hin                  # the bottom of this row's pictures
        hh = (row - 0.62) / Hin
        for j, (img, cap) in enumerate(((laid, f"as laid, t = {t_laid:g} s"), (end, f"at the end, t = {rec['t']:g} s"))):
            ax = fig.add_axes([0.03 + 0.265 * j, y0, 0.25, hh])
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_anchor("W")
            for sp in ax.spines.values():
                sp.set_color(RULE)
            ax.set_xlabel(cap, fontsize=8.5, color=QUIET, labelpad=4)
        ax = fig.add_axes([0.57, y0 - 0.1 / Hin, 0.41, hh + 0.2 / Hin]); ax.axis("off")
        stays = rec["changes_at"] is None
        ax.text(0, 1.0, scene["title"], fontsize=11.5, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
        ax.text(0, 0.87, "must never change" if stays else f"expected to change at {rec['changes_at']}", fontsize=10,
                fontweight="bold", color=HOLD if stays else MOVE, va="top", transform=ax.transAxes)
        ax.text(0, 0.76, scene["why"], fontsize=8.5, color=QUIET, va="top", transform=ax.transAxes)
        fl = textwrap.fill(", ".join(f"{k_} x{v}" for k_, v in sorted(rec["flags"].items())) or "none", 46)
        W, H = rec["size"]
        lines = [("world digest", rec["digest"][:24] + " ..."),
                 ("receipts", rec["receipts"][:24] + " ..."),
                 ("against record", rec["match"]),
                 ("panel", f"{W} x {H} cells of {rec['dx'] * 1e3:g} mm; {rec['entries']} entries"),
                 ("residual", f"matter {rec['residual']['matter']:.1e}  energy {rec['residual']['energy']:.1e}\n"
                              f"light {rec['residual']['light']:.1e}"),
                 ("wall", f"{rec['wall']:g} s"),
                 ("flags", fl)]
        y = 0.64
        for a, b in lines:
            ax.text(0, y, a, fontsize=8.5, color=QUIET, va="top", transform=ax.transAxes)
            ax.text(0.24, y, b, fontsize=8.5, color=INK, va="top", transform=ax.transAxes, family="monospace",
                    linespacing=1.35)
            y -= 0.094 * (1 + b.count("\n"))
    foot = (f"goo {commit()}   {env['system']} {env['machine']}   python {env['python']}   numpy {env['numpy']}   "
            f"scipy {env['scipy']}   numba {env['numba']}\n{verdict}")
    fig.text(0.03, 0.4 / Hin, foot, fontsize=8.5, color=QUIET, va="center", family="monospace", linespacing=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def main(record=False):
    env = B.environment()
    old = json.loads(RECORD.read_text()) if RECORD.exists() else None
    same_env = old is not None and old["environment"] == env
    rows, recs = [], []
    for scene in B.SCENES:
        rec, laid, end, t_laid = scene_result(scene)
        was = None if old is None else old["scenes"].get(scene["name"])
        if was is None or "receipts" not in was:
            rec["match"] = "no record yet"
        elif not same_env:
            rec["match"] = "record is another machine's"
        else:
            same = was["digest"] == rec["digest"], was["receipts"] == rec["receipts"]
            rec["match"] = ("matches: arrays and receipts" if all(same) else "DIFFERS: arrays" if not same[0]
                            else "DIFFERS: receipts only")
        print(f"{rec['name']:8s} {rec['digest'][:16]}  {rec['match']:28s} residual {rec['residual']}  wall {rec['wall']} s",
              flush=True)
        rows.append((scene, rec, laid, end, t_laid)); recs.append(rec)
    differ = [r["name"] for r in recs if r["match"].startswith("DIFFERS")]
    if record:
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        RECORD.write_text(json.dumps(dict(
            environment=env, commit=commit(),
            scenes={r["name"]: dict(digest=r["digest"], receipts=r["receipts"], entries=r["entries"], t=r["t"],
                                   changes_at=r["changes_at"])
                    for r in recs}), indent=1) + "\n")
        for r in recs:
            r["match"] = "recorded now"
        verdict = f"recorded to {RECORD.relative_to(ROOT)}"
    elif old is None:
        verdict = "no record to compare with (run with --record)"
    elif not same_env:
        verdict = "the record was made in another environment: digests are not comparable (docs/HANDOFF.md)"
    else:
        verdict = "every scene matches the record, arrays and receipts" if not differ else "DIFFERS from the record: " + ", ".join(differ)
    draw(rows, env, verdict, OUT / "c00.png")
    print(verdict); print("sheet:", OUT / "c00.png")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main(record="--record" in sys.argv[1:]))
