import json

import numpy as np
import pandas as pd
import pytest

from experiments import stage35_diagnostics as diagnostics
from experiments.stage35_report import draft_comparison
from src.evaluation import Fold
from src.submission import SUBMISSION_DATES


def test_probe_uses_neutral_calendar_factor_for_zero_weekday(monkeypatch):
    cutoff = pd.Timestamp("2014-04-30")
    past = pd.date_range(end=cutoff, periods=84)
    dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=2)
    daily = pd.DataFrame({"report_date": past, "redeem": np.where(past.dayofweek == 3, 0., 100.)})
    fold = Fold(cutoff, dates, "selection")
    route = pd.DataFrame({"report_date": dates, "purchase": 2., "redeem": 5.})
    monkeypatch.setattr(diagnostics, "_level_prediction", lambda *args, **kwargs: np.array([10., 10.]))
    with np.errstate(divide="raise", invalid="raise"):
        probes = dict(diagnostics._probes(daily, fold, {"route_special": route}, np.array([0., 150.])))
    np.testing.assert_array_equal(probes["redeem_level_28"]["redeem"], [10., 15.])


def test_reference_csvs_keep_ids_for_identical_protocol_windows(monkeypatch, tmp_path):
    cutoff = pd.Timestamp("2014-06-03")
    dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=2)
    fold = Fold(cutoff, dates, "selection")
    daily = pd.DataFrame({"report_date": [cutoff, *dates], "purchase": 10., "redeem": 20.})
    examples = pd.DataFrame({"report_date": [cutoff, *dates],
                             "origin": [cutoff - pd.Timedelta(days=1), cutoff, cutoff],
                             "stat_cal_workday_purchase": 10., "stat_cal_workday_redeem": 20.})
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"models": {"primary": "missing"}, "candidates": [
        {"id": "cal_workday", "stat": "cal_workday"}, {"id": "missing", "stat": "missing"}
    ]}), encoding="utf-8")
    monkeypatch.setattr(diagnostics, "STAGE3_FREEZE", freeze)
    monkeypatch.setattr(diagnostics, "read_daily", lambda *args: daily)
    monkeypatch.setattr(diagnostics, "feature_table", lambda *args: examples)
    monkeypatch.setattr(diagnostics, "_folds", lambda: {"month_window": fold, "fixed30_window": fold})

    output = tmp_path / "output"
    diagnostics.run_stage3_reference(tmp_path / "unused.parquet", output)
    for path in output.glob("*.csv"):
        table = pd.read_csv(path)
        assert "fold" in table, path.name
        if path.name != "feature_importance.csv":
            assert set(table["fold"]) == {"month_window", "fixed30_window"}, path.name
    predictions = pd.read_csv(output / "daily_predictions.csv")
    assert len(predictions) == 4
    assert not predictions.duplicated(["model", "fold", "report_date"]).any()


@pytest.mark.parametrize("models, labels", [
    (["phase3_backup_tree50"], ["Candidate B"]),
    (["phase3_backup_tree50", "phase3_backup_v1_shape"], ["Candidate B", "Candidate A"]),
])
def test_draft_comparison_labels_by_model_id(tmp_path, models, labels):
    content = "".join(f"{day:%Y%m%d},10,20\n" for day in SUBMISSION_DATES).encode("ascii")
    archive = tmp_path / "archive"
    originals = archive / "01_scored_submissions"
    originals.mkdir(parents=True)
    (originals / "v1_score_140.6838.csv").write_bytes(content)
    drafts = []
    for model in models:
        path = tmp_path / f"{model}.csv"
        path.write_bytes(content)
        drafts.append({"model": model, "file": path.name, "sha256": diagnostics.sha256(path)})
    (tmp_path / "manifest.json").write_text(json.dumps({"drafts": drafts}), encoding="utf-8")

    draft_comparison(archive, tmp_path)

    assert pd.read_csv(tmp_path / "draft_stats.csv")["candidate"].tolist() == labels
    comparison = pd.read_csv(tmp_path / "september_comparison.csv", header=[0, 1], index_col=0)
    assert comparison.columns.get_level_values(0).unique().tolist()[:len(labels)] == labels
    assert (tmp_path / "september_comparison.png").is_file()
