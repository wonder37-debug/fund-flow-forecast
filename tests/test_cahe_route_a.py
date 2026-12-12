import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_route_a import SCORED, score, select, summarize
from experiments.stage4 import ROOT, fold_windows
from src.models.cahe_route_a import ELIGIBLE, PRIMARY, TARGETS, combine, event_calendar, variants
from src.submission import SUBMISSION_DATES, read_sample

METRICS = ROOT / "results/metrics/cahe_route_a"


def inputs():
    history = pd.DataFrame(100, index=pd.date_range("2013-07-01", "2014-08-31"), columns=TARGETS)
    base = pd.DataFrame(200, index=SUBMISSION_DATES, columns=TARGETS)
    return history, base


def test_weekend_cap_and_calendar_boundaries():
    history, base = inputs()
    base["redeem"] = 90
    base.loc["2014-09-14", "purchase"] = 104
    bank = variants(history, base)
    pd.testing.assert_frame_equal(bank["baseline"], base)
    assert bank[PRIMARY].purchase.loc["2014-09-13"] == 190
    assert bank[PRIMARY].purchase.loc["2014-09-14"] == 102
    assert bank[PRIMARY].purchase.loc["2014-09-06"] == 200
    assert bank[PRIMARY].purchase.loc["2014-09-28"] == 200
    pd.testing.assert_series_equal(bank[PRIMARY].redeem, base.redeem)
    for method, days in [("makeup", [28]), ("holiday_end", [8]), ("recovery", [9]),
                         ("quarter_end", [29, 30]), ("workday_25", [25])]:
        changed = bank[method].ne(base).any(axis=1)
        assert base.index[changed].day.tolist() == days


def test_payday_fit_uses_completed_events_and_is_bounded():
    history, base = inputs()
    calendar = event_calendar()
    history.loc[calendar.loc[history.index, "pay_late_20"], "purchase"] = 200
    assert calendar.at[pd.Timestamp("2014-09-19"), "pay_early_20"]
    assert calendar.at[pd.Timestamp("2014-09-22"), "pay_late_20"]
    adjusted = variants(history, base)["pay_late_20"]
    expected = base.copy()
    expected.loc["2014-09-22", "purchase"] = 210
    pd.testing.assert_frame_equal(adjusted, expected)


def test_reject_overlap_gaps_and_invalid_amounts():
    history, base = inputs()
    for broken in (pd.concat([history, base.iloc[:1]]), history.iloc[:-1], history.drop(history.index[25])):
        with pytest.raises(ValueError, match="continuous"):
            variants(broken, base)
    for bad in (np.inf, -1, np.nan, 3.5):
        with pytest.raises(ValueError, match="amounts|cents"):
            variants(history, base.assign(redeem=bad))


def test_combination_is_cellwise_with_predefined_priority():
    _, base = inputs()
    bank = {"baseline": base, PRIMARY: base.assign(purchase=190), "makeup": base + 1}
    result = combine(bank, ["makeup", PRIMARY])
    pd.testing.assert_frame_equal(result, base.assign(purchase=190, redeem=201))


def test_control_cannot_advance_and_combination_must_beat_best():
    table = pd.DataFrame({"passed": False, "mean_delta": 1.}, index=[*ELIGIBLE, "flat_25", "combined"])
    table.loc["flat_25", "passed"] = True
    assert select(table) == (PRIMARY, [])
    table.loc[["pay_late", PRIMARY, "combined"], "passed"] = True
    assert select(table)[0] == PRIMARY
    table.at["combined", "mean_delta"] = 1.01
    assert select(table)[0] == "combined"


def test_overlapping_weeks_cannot_turn_one_successful_date_into_many():
    windows = {}
    for fold, (kind, dates) in fold_windows().items():
        actual = pd.DataFrame(100, index=dates[:30], columns=TARGETS)
        pred = actual.copy()
        if pd.Timestamp("2014-07-15") in pred.index:
            pred.loc["2014-07-15", "purchase"] = 120
        windows[fold] = (kind, actual, {"baseline": pred, PRIMARY: actual})
    _, _, summary = score(windows)
    row = summary.loc[PRIMARY]
    assert row.weekly_changed_dates == 1
    assert row.unique_trim == 0 and row.month_trim == 0
    assert not row.passed


def test_published_gate_and_input_coverage():
    detail = pd.read_csv(METRICS / "daily.csv", parse_dates=["date"])
    folds = pd.read_csv(METRICS / "folds.csv")
    for fold, (_, dates) in fold_windows().items():
        rows = detail[(detail.fold == fold) & (detail.method == "baseline")]
        assert pd.DatetimeIndex(rows.date).equals(dates[:30])
    result = summarize(folds, detail)
    assert select(result) == ("pay_late", ["pay_late"])
    assert result.at["pay_late", "weekly_wins"] == 7
    assert result.at["pay_late", "mean_delta"] == pytest.approx(.6046114839)
    assert result.at[PRIMARY, "failed"] == "bad unique_trim"
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(folds, detail.iloc[:-1])
    origins = pd.read_csv(METRICS / "rolling_origins.csv")
    stress = pd.read_csv(METRICS / "rolling_purchase.csv")
    assert len(origins) == 94 and origins.valid.sum() == 87
    assert set(stress.issue) == set(origins.loc[origins.valid, "issue"])
    assert stress.lead.between(1, 30).all()


def test_published_output_matches_frozen_baseline_and_fitted_rule():
    decision = json.loads((METRICS / "decision.json").read_text(encoding="utf8"))
    path = ROOT / "results/submissions/cahe_route_a" / decision["output"]
    assert decision["online_score"] is None and decision["status"] == "PASS"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == decision["output_sha256"]
    assert hashlib.sha256(SCORED.read_bytes()).hexdigest() == decision["baseline_sha256"]
    assert read_sample(path) == 30
    base = pd.read_csv(SCORED, header=None, index_col=0, names=["date", *TARGETS]).round().astype("int64")
    actual = pd.read_csv(path, header=None, index_col=0, names=["date", *TARGETS])
    base.index = actual.index = SUBMISSION_DATES
    history = pd.read_csv(ROOT / "results/eda/daily_activity.csv", parse_dates=["report_date"])
    expected = variants(history.set_index("report_date")[TARGETS], base)["pay_late"]
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.index[actual.purchase.ne(base.purchase)].day.tolist() == [15, 22, 25]
    pd.testing.assert_series_equal(actual.redeem, base.redeem)
