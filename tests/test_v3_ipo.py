import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.cahe_expert_causal import estimate_causal_ipo_multiplier
from src.models.chuanyu_reconstructed import R_COL
from src.models.v3_ipo import FIXED, GRID, HISTORY, calibrate, evidence, observed_peaks, surface, timing
from src.submission import SUBMISSION_DATES, read_sample

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics/v3_ipo"
FILES = ROOT / "results/submissions/v3_ipo"


def history():
    return pd.read_csv(ROOT / "results/eda/daily_activity.csv", index_col="report_date",
                       parse_dates=True).rename(columns={"redeem": R_COL})


def test_reference_grid_recovers_original_multiplier_and_rejects_bad_history():
    daily = history()
    assert len(GRID) == 8640
    for cutoff in pd.to_datetime(["2014-05-31", "2014-06-30", "2014-07-31", "2014-08-31"]):
        expected, _ = estimate_causal_ipo_multiplier(daily, cutoff=cutoff)
        values = surface(daily.loc[:cutoff, R_COL], HISTORY)
        assert values[FIXED] == pytest.approx(expected)
        np.testing.assert_array_equal(values, surface(daily.loc[:cutoff, R_COL], HISTORY[HISTORY <= cutoff]))
    with pytest.raises(ValueError):
        surface(daily[R_COL].iloc[::-1], HISTORY)
    with pytest.raises(ValueError):
        surface(daily[R_COL], HISTORY.append(HISTORY))
    with pytest.raises(ValueError):
        surface(daily[R_COL] * 0, HISTORY)


def test_upstream_v3_selection_contract():
    from experiments import cahe_expert_causal as legacy
    from inspect import signature

    arguments = set(signature(legacy.select_selective_ridge_alpha).parameters)
    required = {"daily", "mech", "archive", "raw", "choices", "protected_days"}
    assert arguments in (required, required | {"full_cal"})


def test_timing_excludes_unfinished_month_and_future_labels():
    dates = pd.date_range("2014-08-02", periods=30)
    assert timing(dates, HISTORY).equals(timing(dates, HISTORY[:3]))
    assert timing(dates, HISTORY).tolist() == [pd.Timestamp("2014-08-28")]
    assert timing(SUBMISSION_DATES, HISTORY).tolist() == [pd.Timestamp("2014-09-24")]
    assert timing(pd.date_range("2014-06-01", periods=30), HISTORY).empty


def test_issued_calibration_under_future_perturbation():
    daily = history()
    panels = {d: pd.DataFrame({"redeem": 250000000.}, index=pd.date_range(d, periods=30))
              for d in pd.date_range("2014-05-01", "2014-08-01", freq="MS")}
    issue = pd.Timestamp("2014-07-19")

    def learn():
        dates = observed_peaks(daily, panels, issue)
        records = evidence(daily, panels, issue, dates, issued=True)
        assert all(row["date"] < issue for row in records)
        return calibrate(surface(daily.loc[daily.index < issue, R_COL], dates), records)[0]

    original = learn()
    daily.loc[issue:, R_COL] *= 10
    panels[pd.Timestamp("2014-08-01")]["redeem"] *= 20
    assert original == learn()
    assert calibrate(np.ones(len(GRID)), [])[0]["squared"] == 1


def test_replay_issued_choices_from_raw_history_and_stored_base():
    daily = history()
    data = pd.read_csv(METRICS / "daily.csv", parse_dates=["date", "issue"])
    base = data.query("track=='course' and method=='history_off' and family=='month'")
    panels = {k: v.set_index("date") for k, v in base.groupby("issue")}
    issue = SUBMISSION_DATES[0]
    dates = observed_peaks(daily, panels, issue)
    assert dates.strftime("%m%d").tolist() == ["0528", "0625", "0721", "0827"]
    records = evidence(daily, panels, issue, dates, issued=True)
    assert [r["date"].strftime("%m%d") for r in records] == ["0625", "0730", "0827"]
    result, audit = calibrate(surface(daily[R_COL], dates), records)
    assert result["squared"] == 1.25
    assert next(r for r in audit if r["method"] == "squared")["ties"] == 276
    control = pd.read_csv(FILES / "course_history_off.csv", header=None, index_col=0)
    prediction = pd.read_csv(FILES / "course_issued_squared.csv", header=None, index_col=0)
    trigger = timing(SUBMISSION_DATES, dates).strftime("%Y%m%d").astype(int)
    control.loc[trigger, 2] = np.rint(control.loc[trigger, 2] * result["squared"]).astype(int)
    pd.testing.assert_frame_equal(prediction, control)


def test_submissions_and_frozen_isolation():
    records = pd.read_csv(METRICS / "manifest.csv")
    identical = records[records.scored_control]
    assert set(identical.method) == {"given_v3", "given_reliability"}
    assert identical.file.nunique() == identical.sha256.nunique() == 1
    scored, = identical[identical.method.eq("given_v3")].itertuples()
    path = FILES.parent / "cahe_expert_causal" / scored.file
    assert hashlib.sha256(path.read_bytes()).hexdigest() == scored.sha256
    original = pd.read_csv(path, index_col=0, header=None)
    assert set(records[~records.scored_control].file) == {p.name for p in FILES.glob("*.csv")}
    for row in records[~records.scored_control].itertuples():
        csv = FILES / row.file
        assert read_sample(csv) == 30
        assert hashlib.sha256(csv.read_bytes()).hexdigest() == row.sha256
        values = pd.read_csv(csv, index_col=0, header=None)
        if row.track == "frozen":
            changed = (values != original).stack()
            assert list(changed[changed].index) == [(20140924, 2)]


def test_all_archived_fold_metrics():
    daily = pd.read_csv(METRICS / "daily.csv", parse_dates=["date", "issue"])
    actual = history()
    folds = pd.read_csv(METRICS / "folds.csv", parse_dates=["issue"])
    keys = ["track", "method", "issue"]
    runs = daily[daily.family != "deploy"].copy()
    assert len(folds) == 121 * 11
    assert (runs.groupby(keys).size() == 30).all()
    assert not runs.duplicated(keys + ["date"]).any()
    assert (runs.date - runs.issue).dt.days.between(0, 29).all()
    truth = actual.loc[runs.date, ["purchase", R_COL]].to_numpy()
    np.testing.assert_array_equal(truth, runs[["actual_p", "actual_r"]])
    errors = np.abs(runs[["purchase", "redeem"]].to_numpy() / truth - 1)
    runs["points"] = np.where(errors <= .30, 10 * np.exp(-errors / .25), 0.) @ [.45, .55]
    np.testing.assert_allclose(runs.groupby(keys).points.sum(),
                               folds.set_index(keys, verify_integrity=True).sort_index().cliff, atol=1e-6)
