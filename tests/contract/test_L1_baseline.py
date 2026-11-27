"""L1 (SPEC §6): with no living substance present and no reaction declaring an order, every array and every
receipt is as goo had them before the work. "Before the work" is the record docs/living/baseline.json: the
world digest and the digest of every receipt of each scene in studies/living/baseline.py, each a journal of ordinary
acts. Owner: referee.

A digest holds on one machine and one numba (docs/HANDOFF.md), so the comparison is made only where the record's
environment is this one; elsewhere each scene must still run, close its ledgers and repeat itself."""
import importlib.util
import json
import pathlib
import warnings
import pytest

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("living_baseline", ROOT / "studies" / "living" / "baseline.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
RECORD = json.loads((ROOT / "docs" / "living" / "baseline.json").read_text())


def test_L1_the_record_names_every_scene_and_when_it_may_change():
    assert set(RECORD["scenes"]) == {s["name"] for s in B.SCENES}
    for s in B.SCENES:
        assert RECORD["scenes"][s["name"]]["changes_at"] == s["changes_at"], s["name"]
        assert s["changes_at"] is None or s["why"], s["name"]          # a scene allowed to change says why


@pytest.mark.parametrize("scene", B.SCENES, ids=[s["name"] for s in B.SCENES])
def test_L1_baseline_scene_is_bit_identical_to_the_record(scene):
    s, receipts = B.run(scene)
    res, _ = B.worst(receipts)
    assert res["matter"] <= 1e-12 and res["energy"] <= 1e-9, res
    rec = RECORD["scenes"][scene["name"]]
    assert len(s.entries) == rec["entries"] and s.time == rec["t"]
    if RECORD["environment"] != B.environment():
        again, _ = B.run(scene)
        assert again.digest() == s.digest() and B.receipts_digest(again) == B.receipts_digest(s)
        pytest.skip("the record was made in another environment; bit-identity is promised on one machine only "
                    f"(docs/HANDOFF.md): {RECORD['environment']}")
    arrays, receipts_ = s.digest() == rec["digest"], B.receipts_digest(s) == rec["receipts"]
    assert arrays and receipts_, (
        f"arrays {'match' if arrays else 'differ'}, receipts {'match' if receipts_ else 'differ'}: "
        f"{scene['name']} differs from the record. If a law that every substance gained changed it (expected at "
        f"{scene['changes_at']}), record it again with studies/living/c00_baseline.py --record and write the cause in "
        "docs/LIVING.md; otherwise L1 is broken")
