from dataclasses import replace

import numpy as np
import pandas as pd

from src.data.reference import daily_panel
from src.models.reference import ReferenceBaseline, aligned_month, forecast_users


def test_membership_uses_only_mature_redemptions_and_keeps_balance_only_users():
    rows = pd.DataFrame({
        "user_id": [1, 2, 3, 1], "report_date": pd.to_datetime(["2014-04-30"] * 3 + ["2014-05-01"]),
        "purchase": [100, 0, 0, 0], "redeem": [0, 0, 0, 5_000_000],
        "consume": [0] * 4, "transfer": [0, 0, 0, 5_000_000],
        "balance": [100, 5, 0, 0], "nonzero": [True, True, False, True]})
    cutoff = pd.Timestamp("2014-04-30")
    old = daily_panel(rows, cutoff)
    pd.testing.assert_frame_equal(old, daily_panel(rows.iloc[:3], cutoff))
    assert old.loc[("small", cutoff), "users"] == 2
    assert old.loc[("large", cutoff), "users"] == 0
    assert daily_panel(rows, pd.Timestamp("2014-05-01")).loc[("large", cutoff), "purchase"] == 100


def test_alignment_and_scale_forecast():
    block = pd.Series(np.arange(1., 32.), index=pd.date_range("2014-07-01", periods=31))
    aligned = aligned_month(block, True)
    assert len(aligned) == 30 and aligned[-1] == 30.5 and block.iloc[-1] == 31
    np.testing.assert_allclose(forecast_users(block, pd.date_range("2014-08-01", periods=3)), [32, 33, 34])


def test_flat_per_capita_reconstruction_across_partial_month():
    dates = pd.date_range("2014-01-01", "2014-05-20", name="report_date")
    users = np.arange(1, len(dates) + 1)
    hist = pd.DataFrame(dict(users=users, purchase=3*users, balance=7*users, consume=users,
                             transfer=4*users, redeem=5*users), index=dates)
    panel = pd.concat({"all": hist}, names=["segment"])
    model = replace(ReferenceBaseline(), grouped=False, arima=False, per_capita=True, business_scale=False)
    future = pd.date_range("2014-05-21", periods=30)
    pred, detail = model.predict(panel, future)
    size = np.arange(users[-1]+1, users[-1]+31)
    np.testing.assert_allclose(pred.purchase, 3*size)
    np.testing.assert_allclose(pred.redeem, 5*size)
    assert len(detail) == 90

def test_long_holiday_uses_piecewise_factor_only_in_last_six_days():
    from src.features.calendar import build_calendar
    from src.models.reference import forecast_series

    cal = build_calendar("2013-07-01", "2014-09-30").set_index("report_date")
    hist = cal.loc[:"2014-08-31"]
    y = pd.Series(100., index=hist.index)
    for date in ["2013-09-25", "2014-01-25"]:
        y.loc[date] = 130.
    for date in ["2013-09-26", "2014-01-26"]:
        y.loc[date] = 70.
    model = replace(ReferenceBaseline(), arima=False, week=False, month=False, holiday=False,
                    residual_transfer=False, adjust_makeup=False)
    result = forecast_series(y, hist, cal.loc["2014-09-01":], model)
    expected = np.ones(30)
    expected[[24, 25]] = [1.2, .8]
    np.testing.assert_allclose(result.factor, expected)

def test_residual_transfer_preserves_pure_week_cycle_on_saturday():
    from src.features.calendar import build_calendar
    from src.models.reference import forecast_series

    cal = build_calendar("2013-07-01", "2014-09-30").set_index("report_date")
    hist, future = cal.loc[:"2014-08-31"], cal.loc["2014-09-01":]
    y = pd.Series(np.where(hist.weekday < 5, 200., 50.), index=hist.index)
    model = ReferenceBaseline(month=False, arima=False, holiday=False, adjust_makeup=False)
    normal = forecast_series(y, hist, future, replace(model, national=False))
    migrated = forecast_series(y, hist, future, model)
    np.testing.assert_allclose(migrated.factor, normal.factor, rtol=1e-6)
    assert migrated.loc["2014-09-27", "factor"] < migrated.loc["2014-09-26", "factor"] / 3


def test_makeup_adjusts_only_official_workday_and_shrinks():
    from src.features.calendar import build_calendar
    from src.models.reference import calendar_shape

    cal = build_calendar("2014-09-25", "2014-09-30").set_index("report_date")
    season = (np.log([4., 4., 4., 4., 4., 1., 1.]), np.zeros(30))
    adjusted = calendar_shape(season, cal, True)
    np.testing.assert_allclose(adjusted, [4, 4, 1, 2, 4, 4])


def test_long_holiday_shrinks_two_donors_toward_neutral():
    from src.features.calendar import build_calendar
    from src.models.reference import forecast_series

    cal = build_calendar("2013-07-01", "2014-09-30").set_index("report_date")
    hist, future = cal.loc[:"2014-08-31"], cal.loc["2014-09-01":]
    y = pd.Series(100., index=hist.index)
    y.loc[["2013-09-27", "2014-01-27"]] = 200.
    model = ReferenceBaseline(week=False, month=False, holiday=False)
    result = forecast_series(y, hist, future, model)
    expected = pd.Series(1., index=future.index)
    expected.loc["2014-09-27"] = 2 ** (2 / (2 + 4))
    np.testing.assert_allclose(result.factor, expected)


def test_balance_adjustment_is_target_specific_and_history_only():
    from src.data.reference import calendar_inputs

    dates = pd.date_range("2014-06-01", "2014-08-31", name="report_date")
    hist = pd.DataFrame({"users": 2, "purchase": 5, "consume": 3, "transfer": 4,
                         "balance": np.where(dates.day > 24, 30., 10.)}, index=dates)
    panel = pd.concat({"all": hist}, names=["segment"])
    future = pd.date_range("2014-09-01", periods=30)
    prior, known = calendar_inputs(panel, future)
    assert prior.index.equals(dates) and known.index.equals(future)
    assert set(known).isdisjoint(hist.columns)
    model = ReferenceBaseline(grouped=False, level_method="ewma", business_scale=False)
    _, base = model.predict(panel, future)
    _, scaled = replace(model, business_scale=True, balance_target="transfer").predict(panel, future)
    for target in ("purchase", "consume"):
        np.testing.assert_allclose(base.loc[base.target == target, "amount"], scaled.loc[scaled.target == target, "amount"])
    np.testing.assert_allclose(scaled.loc[scaled.target == "transfer", "amount"],
                               np.sqrt(1.2) * base.loc[base.target == "transfer", "amount"])

def test_scored_artifact_and_candidate_selection():
    import hashlib
    import json
    from experiments.reference_repair import OUT, ROOT, SUB, development_scores, fold_windows

    ledger = json.loads((SUB / "online_submissions.json").read_text(encoding="utf-8"))
    entry, = [item for item in ledger["submissions"] if item["id"] == "champion_balance_scale"]
    assert entry["online"]["score"] == 110.0305
    assert hashlib.sha256((ROOT / entry["csv_path"]).read_bytes()).hexdigest() == entry["csv_sha256"]
    metrics = pd.read_csv(OUT / "fold_metrics.csv")
    scores = development_scores(metrics, fold_windows())
    selected, = pd.read_csv(OUT / "summary.csv").query("selected").model
    assert selected == scores[scores.index.str.startswith("repair_")].idxmax()
    comparison = pd.read_csv(OUT / "september_comparison.csv")
    submit = pd.read_csv(SUB / "reference_repair/best.csv", header=None)
    assert submit[0].astype(str).tolist() == comparison.report_date.str.replace("-", "").tolist()
    np.testing.assert_allclose(submit[[1, 2]], comparison[["candidate_purchase", "candidate_redeem"]],
                               atol=.5001, rtol=0)
