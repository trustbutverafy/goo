"""The baseline scenes of living paint's checkpoint C0 (docs/LIVING.md): existing behaviour, laid and run through
the journal, whose world digests say what "unchanged" means for obligation V1 (SPEC §6).

Each scene is an `initial` and a list of acts (SPEC §9: a painting is a pure function of its journal), small enough
to run in seconds, and uses only what the library and the world had before the work began. `changes_at` names the
checkpoint at which a scene's digest is expected to change, with the law that changes it; None: it must never
change. Nothing here reads the world: a scene is known by its receipts, its digest and its looks.
"""
import hashlib
import platform
import numba
import numpy as np
import scipy
from goo.journal import Session

SEALED = {"name": "calcite", "porosity": 0.0, "pore_radius": "1 um", "depth": "100 um"}
PAPER = {"name": "paper"}
DX = "0.25 mm"


def _paints(*specs):
    """[(paint, vessel, recipe)] -> the acts that mix each paint and fill its vessel."""
    acts = []
    for name, vessel, recipe in specs:
        acts += [{"act": "paint", "name": name, "recipe": recipe},
                 {"act": "fill", "vessel": vessel, "paint": name, "volume": "5 mL"}]
    return acts


SCENES = [
    dict(name="paste", title="a gum and rutile paste, drying", changes_at=None,
         why="no oil, no stratum under a liquid, one liquid phase",
         initial=dict(size=[64, 48], dx=DX, ground=SEALED, substances=["water", "gum_arabic", "rutile"],
                      air={"humidity": 0.5}),
         acts=_paints(("white", "cup", {"water": 0.60, "gum_arabic": 0.15, "rutile": 0.25})) + [
             {"act": "flood", "vessel": "cup", "region": {"disc": [32, 24, 16]}, "thickness": "30 um"},
             {"act": "wait", "duration": "20 min"},
             {"act": "settle"}]),
    dict(name="meeting", title="two paints meeting wet", changes_at=None,
         why="no oil, no stratum under a liquid, one liquid phase",
         initial=dict(size=[80, 48], dx=DX, ground=SEALED,
                      substances=["water", "gum_arabic", "hematite", "ultramarine"], air={"humidity": 0.5}),
         acts=_paints(("red", "cup", {"water": 0.80, "gum_arabic": 0.15, "hematite": 0.05}),
                      ("blue", "jar", {"water": 0.80, "gum_arabic": 0.15, "ultramarine": 0.05})) + [
             {"act": "flood", "vessel": "cup", "region": {"disc": [26, 24, 15]}, "thickness": "20 um"},
             {"act": "flood", "vessel": "jar",
              "region": {"difference": [{"disc": [54, 24, 15]}, {"disc": [26, 24, 15]}]}, "thickness": "20 um"},
             {"act": "wait", "duration": "20 s"}]),
    dict(name="tilt", title="a wet film on a tilt", changes_at=None,
         why="no oil, no stratum under a liquid, one liquid phase",
         initial=dict(size=[64, 48], dx=DX, ground=SEALED, substances=["water", "gum_arabic", "hematite"],
                      air={"humidity": 0.5}),
         acts=_paints(("red", "cup", {"water": 0.80, "gum_arabic": 0.15, "hematite": 0.05})) + [
             {"act": "flood", "vessel": "cup", "region": {"disc": [24, 24, 12]}, "thickness": "40 um"},
             {"act": "tilt", "angle": "5 deg", "direction": "right"},
             {"act": "wait", "duration": "30 s"}]),
    dict(name="strata", title="a pour over dried strata", changes_at="C4",
         why="a gum stratum lies under water: dissolution will lift it",
         initial=dict(size=[80, 48], dx=DX, ground=PAPER, substances=["water", "gum_arabic", "hematite", "rutile"],
                      air={"humidity": 0.5}),
         acts=_paints(("ground white", "pot", {"gum_arabic": 0.70, "rutile": 0.30}),
                      ("red", "cup", {"water": 0.80, "gum_arabic": 0.15, "hematite": 0.05})) + [
             {"act": "hold", "region": "all"},
             {"act": "flood", "vessel": "pot", "region": {"disc": [40, 24, 20]}, "thickness": "5 um"},
             {"act": "settle", "force": True},
             {"act": "release"},
             {"act": "flood", "vessel": "cup", "region": {"disc": [48, 24, 14]}, "thickness": "20 um"},
             {"act": "wait", "duration": "30 s"}]),
    dict(name="oil", title="an oil film in air", changes_at="C3",
         why="linseed oil lies in air that holds oxygen: cure will run",
         initial=dict(size=[64, 48], dx=DX, ground=SEALED, substances=["linseed_oil", "linoxyn", "rutile"],
                      air={"humidity": 0.5, "activity": {"oxygen": 0.21}}),
         acts=_paints(("oil white", "cup", {"linseed_oil": 0.75, "rutile": 0.25})) + [
             {"act": "flood", "vessel": "cup", "region": {"disc": [32, 24, 16]}, "thickness": "40 um"},
             {"act": "wait", "duration": "10 min"}]),
]


def environment():
    """What bit-identity depends on (docs/HANDOFF.md: one machine, one numba): the key a recorded digest holds for."""
    return dict(machine=platform.machine(), system=platform.system(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__)


def run(scene, on_entry=None):
    """Lay and run a scene. Returns (session, receipts). on_entry(session, act, receipt) after each act."""
    s = Session(scene["initial"], keep=0)
    receipts = []
    for act in scene["acts"]:
        r = s.do(act)
        receipts.append(r)
        if on_entry is not None:
            on_entry(s, act, r)
    return s, receipts


def receipts_digest(session):
    """One digest of every receipt of the scene, in order: the journal keeps each receipt's own digest (its entries,
    flags and report), so two runs with equal values here gave equal receipts, act by act."""
    h = hashlib.sha256()
    for e in session.entries:
        h.update(e["receipt"].encode())
    return h.hexdigest()


def worst(receipts):
    """The worst matter and energy closure residuals over a scene's receipts, and its flag counts by kind."""
    res = {"matter": 0.0, "energy": 0.0}
    flags = {}
    for r in receipts:
        for k in res:
            res[k] = max(res[k], float(r.residual.get(k, 0.0)))
        for f in r.flags:
            flags[f.kind] = flags.get(f.kind, 0) + 1
    return res, flags
