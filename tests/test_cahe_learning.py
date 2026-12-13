import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_learning import CONTROL, CONTROL_SHA, ROOT, read_forecast, windows
from experiments.coursework_cp import cp_base, preserve_total
from experiments.coursework_hybrid import read_history
from experiments.stage4 import summarize_fold
from src.models.cahe_learning import RULES, ForwardSearch, design, rule_bank, seasonal
from src.models.cahe_route_a import TARGETS
from src.models.cahe_shape import centered_blocks
from src.submission import SUBMISSION_DATES, read_sample

METRICS = ROOT / "results/metrics/cahe_learning"
FILES = ROOT / "results/submissions/cahe_learning"


def test_history_and_origin_guards(tmp_path):
    h = read_history(None)
    dates = SUBMISSION_DATES
    for invalid in [h.iloc[:-1], h.iloc[::-1], h * 0, h.rename(columns={"redeem": "r"}),
                    h.assign(purchase=np.nan)]:
        with pytest.raises(ValueError):
            seasonal(invalid, dates)
    with pytest.raises(ValueError):
        seasonal(h, dates[:-1])
    table = h.reset_index().set_axis(["report_date", "total_purchase_amt", "total_redeem_amt"], axis=1)
    path = tmp_path / "raw.csv"
    pd.concat([table, table]).to_csv(path, index=False, date_format="%Y%m%d")
    pd.testing.assert_frame_equal(read_history(path), h * 2)
    table.iloc[:-1].to_csv(path, index=False, date_format="%Y%m%d")
    with pytest.raises(ValueError):
        read_history(path)


def test_rule_grid_and_weekend_reference():
    history = read_history(None)
    base = seasonal(history, SUBMISSION_DATES)
    _, refs, cal = design(history, base)
    shift = rule_bank(history, base, refs, cal)
    assert shift.shape == (len(set(RULES)), 30, 2) == (3241, 30, 2)
    for n, stat, direction, share, cap in [(8, "median", "down", .5, .05),
                                           (16, "mean", "both", 1., .15)]:
        idx = RULES.index(("weekend", n, stat, direction, share, cap))
        expected = (refs[n, stat] / base.values - 1) * share
        expected = expected.clip(-cap, 0 if direction == "down" else cap)
        expected[~cal.is_regular_weekend] = 0
        np.testing.assert_allclose(shift[idx], expected)
    assert not shift[0].any()


def test_partial_labels_do_not_leak_into_training_or_selection():
    history = read_history(None)
    dates = pd.date_range("2014-05-01", periods=30)
    past = history.loc[history.index < dates[0]]
    base = seasonal(past, dates)
    issue = dates[13]
    searches = [ForwardSearch(), ForwardSearch()]
    actual = history.loc[dates].copy()
    for s, multiplier in zip(searches, [1, 50]):
        actual.loc[issue:] *= multiplier
        bank, _, fits, size = s.predict(past, base, actual=actual)
        assert fits == size == 0
        pd.testing.assert_frame_equal(bank["hybrid"], base)
        assert s.losses(dates[-1], "rules") == (None, 0)
        assert s.losses(dates[-1] + pd.Timedelta(days=1), "rules")[1] == 1
    a, b = [s.training(issue, "hybrid") for s in searches]
    assert len(a[0]) == len(a[1]) == 13
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_standalone_cp_and_budget():
    h = read_history(None)
    base = cp_base(h, SUBMISSION_DATES)
    pd.testing.assert_frame_equal(base, read_forecast(FILES / "coursework_cp_base.csv"),
                                  check_names=False, check_freq=False)
    pred = read_forecast(FILES / "coursework_cp_hybrid.csv")
    allocated = preserve_total(base, pred)
    pd.testing.assert_series_equal(allocated.sum(), base.sum())
    expected = read_forecast(FILES / "coursework_cp_allocation_hybrid.csv")
    pd.testing.assert_frame_equal(allocated, expected, check_names=False, check_freq=False)
    with pytest.raises(ValueError):
        preserve_total(base, pred.iloc[::-1])


def test_shape_normalization_and_members():
    data = read_history(None).tail(56).to_numpy(dtype=float)
    y = centered_blocks(data)
    data[:28] *= 3
    np.testing.assert_allclose(centered_blocks(data), y, atol=1e-12)
    members = [read_forecast(FILES / f"coursework_shape_{family}.csv") for family in ("ridge", "extra", "cat")]
    np.testing.assert_array_equal(np.median(members, axis=0), read_forecast(FILES / "coursework_shape.csv"))


def test_archived_folds_and_completed_inner_windows():
    h = read_history(None)
    daily = pd.read_csv(METRICS / "daily.csv", parse_dates=["date"])
    scores = pd.read_csv(METRICS / "folds.csv").set_index(["track", "method", "fold"], verify_integrity=True)
    ranges = {fold: dates for fold, family, dates in windows() if family != "deploy"}
    assert len(scores) == 70 * len(ranges) == 770
    assert len(daily) == 30 * len(scores)
    for key, group in daily.groupby(["track", "method", "fold"]):
        dates = ranges[key[2]]
        assert pd.DatetimeIndex(group.date).equals(dates)
        actual = h.loc[dates].values
        np.testing.assert_array_equal(group[["purchase_actual", "redeem_actual"]], actual)
        result = summarize_fold(actual, group[TARGETS].values)
        np.testing.assert_allclose(scores.loc[key, list(result)], list(result.values()), atol=1e-9)
    fits = pd.read_csv(METRICS / "fits.csv", parse_dates=["issue", "cutoff"])
    assert (fits.issue - fits.cutoff == pd.Timedelta(days=1)).all()
    assert fits.estimator_fits.sum() == json.loads((METRICS / "run.json").read_text())["fits"] == 12792
    cp = pd.read_csv(METRICS / "cp_fits.csv")
    assert cp.estimator_fits.sum() == 3608
    choices = pd.read_csv(METRICS / "cp_parameters.csv", parse_dates=["issue"])
    for r in cp.itertuples():
        dates = [d for f, window in ranges.items() if f.startswith("month") for d in window]
        assert r.train_rows == sum(d < pd.Timestamp(r.issue) for d in dates)
        count = sum(w[-1] < pd.Timestamp(r.issue) for f, w in ranges.items() if f.startswith("month"))
        params = choices[choices.issue == r.issue]
        assert set(params[params.method == "rules"].inner) == {count}
        assert set(params[params.method == "hybrid_cat"].inner) == {max(count - 1, 0)}


def test_export_hashes_and_scored_control():
    assert hashlib.sha256(CONTROL.read_bytes()).hexdigest() == CONTROL_SHA
    control = read_forecast(CONTROL)
    manifest = pd.read_csv(METRICS / "manifest.csv")
    assert set(manifest.file.dropna()) == {p.name for p in FILES.glob("*.csv")}
    assert manifest.file.nunique() == manifest.dropna(subset=["file"]).sha256.nunique()
    for row in manifest.itertuples():
        if row.unchanged_anchor:
            assert pd.isna(row.file) and row.method == "stack" and row.track in ("cahe", "replay")
            continue
        path = FILES / row.file
        assert read_sample(path) == 30
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
        pred = read_forecast(path)
        assert tuple(pred.ne(control).sum()) == (row.purchase_changes, row.redeem_changes)
        assert not pred.equals(control)
    calibrated = read_forecast(FILES / "replay_hybrid_purchase.csv")
    pd.testing.assert_series_equal(calibrated.redeem, control.redeem)
