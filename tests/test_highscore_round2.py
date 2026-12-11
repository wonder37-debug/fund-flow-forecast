import json

import numpy as np
import pandas as pd
import pytest

from experiments.highscore_codex_round2 import (
    CONFIG, EDA, PROTECTION, Window, build_calendar, training_data, transfer,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL, PURCHASE_FEATURES_24, REDEEM_FEATURES_19
from src.models.highscore_round2 import fit_robust, grouped_columns, lemondy_step
from src.models.highscore_round2_features import periodic_rates


@pytest.fixture
def config():
    return json.loads(CONFIG.read_text(encoding="utf8"))


@pytest.mark.parametrize(("target", "features"), [("purchase", PURCHASE_FEATURES_24), ("redeem", REDEEM_FEATURES_19)])
def test_group_partition(target, features):
    groups = grouped_columns(target)
    assert sorted(name for group in groups.values() for name in group) == sorted(features)


@pytest.mark.parametrize("kind", ["joint", "day_scale", "relative", "student_t", "mm_lts", "huber_taper", "gm"])
def test_robust_fit_limits_contamination_and_handles_aliases(kind, config):
    rng = np.random.default_rng(70)
    n = 96
    x = pd.DataFrame({"weekly": np.sin(np.arange(n) / 7 * 2 * np.pi)})
    x["alias"] = 3 * x.weekly
    y = 160. + 22. * x.weekly + rng.normal(0, 2, n)
    y.iloc[-1] += 300
    day_type = np.where(np.arange(n) % 7 >= 5, "weekend", "workday")
    protected = np.zeros(n, dtype=bool)
    protected[1:3] = True
    fit = fit_robust(x, x, y, kind, day_type, protected, config["fit"])
    assert fit.info["retained_rank"] == 2
    assert fit.info["status"] not in {"weighted_rank_drop", "iteration_limit"}
    assert np.max(np.abs(fit.forecast - (160 + 22 * x.weekly))) < 8
    assert fit.weight[-1] < .45
    assert np.isfinite(fit.forecast).all()


def test_step_is_rank_aware_and_removes_irrelevant_term():
    n = 70
    v = np.arange(n)
    x = pd.DataFrame({"week": np.sin(v), "redundant": 2 * np.sin(v), "unsupported": np.cos(v)})
    y = pd.Series(20. + 4 * x.week + .01 * np.sin(5 * v))
    keep, path = lemondy_step(x, y, np.ones(n, dtype=bool))
    assert "unsupported" not in keep
    assert path


@pytest.mark.parametrize("variant", ["mean", "median", "ordinary", "normalized", "joint", "recent_joint"])
def test_period_snapshots_do_not_use_current_month_targets(variant, config):
    full = pd.date_range("2014-02-01", "2014-09-30")
    cutoff = pd.Timestamp("2014-08-31")
    dates = pd.date_range("2014-07-01", "2014-09-30")
    cal = build_calendar(full[0], full[-1]).set_index("report_date")
    cal["protected"] = cal[PROTECTION].any(axis=1)
    frame = pd.DataFrame({P_COL: 300 + full.dayofweek * 9, R_COL: 200 + full.day * 4}, index=full)
    before, audits = periodic_rates(frame, dates, cal, cutoff, variant, config["period"])
    shocked = frame.copy()
    shocked.loc["2014-08-01":] *= 99
    after, _ = periodic_rates(shocked, dates, cal, cutoff, variant, config["period"])
    pd.testing.assert_frame_equal(before.loc[:"2014-08-31"], after.loc[:"2014-08-31"])
    clean, _ = periodic_rates(frame.loc[:cutoff], dates, cal, cutoff, variant, config["period"])
    pd.testing.assert_frame_equal(before, clean)
    assert all(pd.Timestamp(r["history_end"]) < pd.Timestamp(r["month"]) for r in audits)


def test_all_models_ignore_future_amounts_and_activity(config):
    activity, labels = training_data(EDA)
    dates = pd.date_range("2014-08-01", periods=30)
    cal = build_calendar(activity.index[0], dates[-1]).set_index("report_date")
    cal["protected"] = cal[PROTECTION].any(axis=1)
    cal["fit_day_type"] = np.where(cal.protected, "protected", "ordinary")
    a = Window(activity, labels, dates, cal, config).fit()
    act2, labels2 = activity.copy(), labels.copy()
    act2.loc[dates[0]:] *= 9
    labels2.loc[dates[0]:] *= 10
    b = Window(act2, labels2, dates, cal, config).fit()
    assert a.outputs.keys() == b.outputs.keys()
    for name in a.outputs:
        pd.testing.assert_frame_equal(a.outputs[name], b.outputs[name])


def test_transfer_shape_preserves_level_and_non_target(config):
    dates = pd.date_range("2014-08-01", periods=31)
    y = pd.DataFrame({"purchase": 110., "redeem": 90.}, index=dates)
    post = y.assign(purchase=np.arange(31) + 150, redeem=np.arange(31) + 100)
    config["categories"] = {"periodic": ["example"]}
    estimates, _ = transfer({"example": post, "cp_huber": y}, y,
                            pd.DataFrame({"protected": dates.day <= 2}, index=dates), config)
    shape = estimates["purchase__example__shape60"]
    pd.testing.assert_series_equal(shape.redeem, y.redeem)
    assert shape.purchase.iloc[:30].sum() == pytest.approx(y.purchase.iloc[:30].sum())
    guard = estimates["purchase__example__ordinary60"]
    pd.testing.assert_series_equal(guard.purchase.iloc[:2], y.purchase.iloc[:2])

def test_roundoff_only_column_does_not_produce_an_extrapolation(config):
    x = pd.DataFrame({"daily": np.linspace(0, 1, 31)})
    x["old_rate"] = 1 + np.where(np.arange(31) % 2, np.finfo(float).eps, 0)
    f = pd.DataFrame({"daily": [.25, .75], "old_rate": [1.3, .7]})
    y = 100 + 20 * x.daily + .2 * np.sin(np.arange(31))
    ordinary = np.full(len(x), "workday")
    fit = fit_robust(x, f, y, "fixed", ordinary, np.zeros(len(x), dtype=bool), config["fit"])
    assert fit.info["unsupported_columns"] == ["old_rate"]
    np.testing.assert_allclose(fit.forecast, [105, 115], rtol=0, atol=.2)
