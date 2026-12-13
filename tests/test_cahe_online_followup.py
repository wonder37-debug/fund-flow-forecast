import hashlib
import json
from decimal import Decimal

from experiments.cahe_online_followup import export
from experiments.stage4 import ROOT
from src.submission import read_sample


def test_online_ablation_and_unsubmitted_replay(tmp_path):
    ledger = json.loads((ROOT / "results/submissions/online_submissions.json").read_bytes(),
                        parse_float=Decimal)
    scores = {}
    for row in ledger["submissions"]:
        if row["id"] in {"cahe_joint_events", "cahe_flat_25", "cahe_rest_and_salary",
                          "cahe_purchase_huber_201409"}:
            assert row["online"]["status"] == "submitted"
            assert row["online"]["score_source"] == "user_reported"
            assert hashlib.sha256((ROOT / row["csv_path"]).read_bytes()).hexdigest() == row["csv_sha256"]
            scores[row["id"]] = row["online"]["score"]
    redeemed = scores["cahe_joint_events"] - scores["cahe_flat_25"]
    purchased = scores["cahe_rest_and_salary"] - scores["cahe_flat_25"]
    assert redeemed == Decimal("2.2269") and purchased == Decimal("0.2524")
    control = scores["cahe_purchase_huber_201409"] + redeemed
    derived = {r["id"]: r for r in ledger["derived_scores_without_submission"]}
    control_record = derived["cahe_calendar_redeem"]
    assert control_record["status"] == "not_submitted"
    assert control_record["theoretical_score"] == control
    assert "cahe_rest_salary_calendar_no25" not in derived
    winner, = (r for r in ledger["submissions"] if r["id"] == "cahe_rest_salary_calendar_no25")
    assert winner["prior_estimate"]["theoretical_score"] == control + purchased
    assert winner["online"]["score"] == Decimal("161.1203")
    assert winner["online"]["status"] == "submitted"
    assert winner["online"]["score_source"] == "user_reported"
    for record in (control_record, winner):
        path = ROOT / record["csv_path"]
        assert read_sample(path) == 30
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["csv_sha256"]
    replay = export(tmp_path / "replay")
    assert replay.read_bytes() == (ROOT / winner["csv_path"]).read_bytes()
