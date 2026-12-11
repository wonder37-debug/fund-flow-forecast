import json

import numpy as np
import pandas as pd
import pytest

from experiments.highscore_codex import (
    CONFIG, TARGETS, cliff_points, score_block, submission_payload,
)
from experiments.verify_cahe import DATES
from src.features.calendar import build_calendar
from src.models.highscore_champion import active_cohorts, stl_forecast
from src.models.highscore_codex import (
    arima_forecast, calendar_columns, calendar_design, compact_columns, regress, select_groups,
)


def training_example():
    dates = pd.date_range("2014-04-01", periods=84)
    x = pd.DataFrame({"weekly": np.sin(np.arange(84) / 7 * 2 * np.pi)}, index=dates)
    x["duplicate"] = x.weekly
    y = pd.Series(100 + 16 * x.weekly + np.sin(np.arange(84)), index=dates)
    y.iloc[-4] += 300
    return x, y


def test_mad_rank_and_protected_day():
    x, y = training_example()
    protection = pd.Series(False, index=x.index)
    protection.iloc[-4] = True
    ols = regress(x, x, y)
    mad = regress(x, x, y, "mad")
    guard = regress(x, x, y, "mad_guard", protect=protection)
    assert compact_columns(x) == ["weekly"]
    assert mad.rank_before == mad.rank_after == 2
    assert mad.weights[-4] == 0
    assert guard.weights[-4] == 1
    assert guard.diagnostics.loc[x.index[-4], "protected_from_exclusion"]
    assert np.median(np.abs(mad.future - (100 + 16 * x.weekly))) < np.median(
        np.abs(ols.future - (100 + 16 * x.weekly)))


@pytest.mark.parametrize("method", ["student", "cook", "huber", "tukey", "relative_decay", "ridge"])
def test_regressions_are_finite_and_audited(method):
    x, y = training_example()
    fit = regress(x, x.iloc[:10], y, method)
    assert np.isfinite(fit.future).all()
    assert (fit.weights >= 0).all()
    assert fit.rank_before == 2
    assert fit.diagnostics.index.equals(y.index)
    assert np.isfinite(fit.diagnostics[["studentized", "cook", "leverage"]]).all().all()


def test_internal_selection_uses_only_past_validation_blocks():
    options = json.loads(CONFIG.read_text(encoding="utf8"))["options"]
    cal = build_calendar("2014-04-01", "2014-08-31").set_index("report_date")
    design = calendar_design(cal)
    dates = cal.loc[:"2014-07-15"].index
    actual = pd.Series(300 + 30 * design.weekday_1 - 130 * design.holiday, index=cal.index)
    a = select_groups(design.loc[dates], actual.loc[dates], cal.is_holiday.loc[dates],
                      method="ols", score=cliff_points, options=options)
    actual.loc["2014-07-16":] *= 1000
    b = select_groups(design.loc[dates], actual.loc[dates], cal.is_holiday.loc[dates],
                      method="ols", score=cliff_points, options=options)
    assert a == b
    assert a[1][-1][1] == "2014-07-15"
    assert all(end > start for start, end in a[1])
    assert "holiday" in a[0]
    assert set(calendar_columns(a[0])) <= set(design.columns)


def test_cohort_cutoff_blocks_future_max_and_future_acquisition():
    purchase, redeem = TARGETS.values()
    rows = pd.DataFrame({
        "user_id": [1, 2, 1, 2, 3],
        "report_date": [20140401, 20140401, 20140402, 20140402, 20140402],
        purchase: [4, 8, 5, 8, 99],
        redeem: [10, 0, 20, 100, 999],
        "active": [True] * 5,
    })
    asof = pd.Timestamp("2014-04-01")
    first = active_cohorts(rows, asof, 9, (purchase, redeem))
    rows.loc[rows.report_date > 20140401, redeem] *= 100
    second = active_cohorts(rows, asof, 9, (purchase, redeem))
    for high in (False, True):
        pd.testing.assert_frame_equal(first[high], second[high])
        assert int(first[high].exposure.iloc[-1]) == 1
    assert first[False][purchase].iloc[-1] == 8
    assert first[True][purchase].iloc[-1] == 4


def test_stl_keeps_fixed_30_forecasts_when_adding_day_31():
    calendar = build_calendar("2014-04-01", "2014-08-31").set_index("report_date")
    history = calendar.loc[:"2014-07-31"]
    values = pd.Series(100 * np.exp(.18 * np.cos(history.index.dayofweek)
                                    - .4 * history.is_holiday), index=history.index)
    dates = calendar.loc["2014-08-01":].index
    kwargs = dict(matched_start="2014-04-01", weekly_days=56, level_days=28, level_mode="previous_month")
    p30, _ = stl_forecast(values, dates[:30], calendar, **kwargs)
    p31, details = stl_forecast(values, dates, calendar, **kwargs)
    np.testing.assert_array_equal(p30, p31[:30])
    assert details["month_stl_days"] == len(history)
    assert np.isfinite(p31).all()
    with pytest.raises(ValueError, match="before the forecast"):
        stl_forecast(values, dates.insert(0, values.index[-1]), calendar, **kwargs)


def test_arima_reports_nonconvergence_and_order():
    y = 100 + np.random.default_rng(22).normal(0, 1, 60).cumsum()
    p, message = arima_forecast(y, 30, [(0, 1, 0)])
    assert p.shape == (30,)
    assert message["order"] == (0, 1, 0)
    assert message["fits"][0]["valid"]
    p, message = arima_forecast(y, 30, [(2, 1, 2)], maxiter=0)
    assert p is None and message["status"] == "no_converged_order"


def test_score_and_exclusion_preserve_denominator():
    dates = pd.date_range("2014-06-01", periods=30)
    truth = pd.DataFrame(100., columns=list(TARGETS), index=dates)
    pred = truth.copy()
    pred.iloc[0, 1] = 131
    row = score_block(truth, truth, pred)
    assert row["weighted_proxy"] == pytest.approx(300)
    assert row["delta_proxy"] == pytest.approx(5.5)
    assert row["delta_without_best"] == pytest.approx(0)
    assert row["best_day"] == "2014-06-01"
    pred.iloc[-1, 0] = np.nan
    row = score_block(pred, truth, truth)
    assert np.isnan(row["weighted_proxy"])
    assert np.isfinite(row["redeem_proxy"])


@pytest.mark.parametrize("target,field", [("purchase", 1), ("redeem", 2)])
def test_submission_retains_frozen_field_bytes(target, field):
    frozen = [[date.encode(), b"123.000", b"456.0"] for date in DATES.strftime("%Y%m%d")]
    new = pd.Series(10.7, index=DATES)
    result = [line.split(b",") for line in submission_payload(frozen, new, target).splitlines()]
    other = 3 - field
    assert len(result) == 30
    assert [line[0] for line in result] == [line[0] for line in frozen]
    assert [line[other] for line in result] == [line[other] for line in frozen]
    assert [line[field] for line in result] == [b"11"] * 30
    with pytest.raises(ValueError):
        submission_payload(frozen, new.iloc[1:], target)
