import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from experiments.cahe_purchase_huber import compare_fold, gate, purchase_ab
from src.models.cahe_purchase_huber import fit_huber, predict_purchase_pair
from src.models.chuanyu_reconstructed import P_COL, R_COL, ChuanyuConfig, predict_chuanyu_window


def test_huber_reduces_a_single_outliers_effect():
    x = np.arange(21.0).reshape(-1, 1)
    y = 10 + 2 * x[:, 0] + (np.arange(21) % 3 - 1) * 0.1
    y[10] += 100
    ols = LinearRegression().fit(x, y)
    fit = fit_huber(x, y, ols)
    outlier = x[10:11]
    assert fit.converged
    assert fit.weights[10] < 0.1
    assert abs(fit.predict(outlier)[0] - 30) < 0.15 * abs(ols.predict(outlier)[0] - 30)
    residual = y - ols.predict(x)
    assert fit.scale == pytest.approx(1.4826 * np.median(abs(residual - np.median(residual))))


def test_collinear_columns_still_give_finite_predictions():
    t = np.arange(20.0)
    x = np.column_stack([t, 2 * t, np.ones(len(t))])
    y = 7 + t + np.cos(t)
    fit = fit_huber(x, y, LinearRegression().fit(x, y))
    assert fit.converged
    assert fit.rank == fit.ols_rank == 1
    assert np.isfinite(fit.predict([[21, 42, 1]])).all()


def test_exact_zero_residual_is_a_perfect_fit():
    x = np.arange(8.0).reshape(-1, 1)
    y = np.full(8, 10.0)
    fit = fit_huber(x, y, LinearRegression().fit(x, y))
    assert fit.status == "perfect_fit"
    assert fit.converged
    assert fit.iterations == fit.scale == 0
    np.testing.assert_array_equal(fit.weights, np.ones(8))
    np.testing.assert_array_equal(fit.predict(x), y)


def test_zero_mad_with_nonzero_residual_explicitly_invalidates_candidate():
    x = np.ones((10, 1))
    y = np.array([5.0] * 9 + [80.0])
    fit = fit_huber(x, y, LinearRegression().fit(x, y))
    assert fit.status == "degenerate_scale"
    assert not fit.converged
    assert np.isnan(fit.predict(x)).all()


def test_invalid_input_and_budget_are_explicit():
    x = np.arange(20.0).reshape(-1, 1)
    y = 7 + x[:, 0] + np.cos(x[:, 0])
    y[10] += 100
    ols = LinearRegression().fit(x, y)
    assert fit_huber(x, np.full(20, np.inf), ols).status == "nonfinite_input"
    fit = fit_huber(x, y, ols, max_iterations=1)
    assert fit.status == "max_iterations"
    assert not fit.converged
    assert fit.iterations == 1


@pytest.mark.parametrize("start", ["2014-05-01", "2014-08-01"])
def test_shared_cp_ols_and_huber_ignore_post_cutoff_labels(start):
    dates = pd.date_range("2014-03-31", "2014-08-31")
    t = np.arange(len(dates), dtype=float)
    daily = pd.DataFrame({P_COL: 200 + t + np.cos(t), R_COL: 100 + t + np.sin(t)}, index=dates)
    first = pd.Timestamp(start)
    cutoff = first - pd.Timedelta(days=1)
    horizon = pd.date_range(first, first + pd.offsets.MonthEnd())
    altered = daily.copy()
    altered.loc[first:, [P_COL, R_COL]] *= 15
    original, fit = predict_purchase_pair(daily, cutoff=cutoff, pred_dates=horizon)
    mutated, changed = predict_purchase_pair(altered, cutoff=cutoff, pred_dates=horizon)
    base = predict_chuanyu_window(daily, cutoff=cutoff, pred_dates=horizon, config=ChuanyuConfig("test"))

    assert fit.converged and changed.converged
    np.testing.assert_array_equal(original.cp_ols, base[P_COL])
    pd.testing.assert_frame_equal(original, mutated)
    assert fit.scale == changed.scale


def test_fusion_changes_only_purchase_linear_input_on_each_day_type():
    dates = pd.to_datetime(["2014-06-02", "2014-06-12"])
    protected = pd.Series([True, False], index=dates)
    baseline = pd.Series([100, 200], index=dates)
    robust = pd.Series([110, 220], index=dates)
    inverted = pd.Series([np.nan, 300], index=dates)
    mlp = pd.Series([np.nan, 100], index=dates)
    redeem = pd.Series([77, 67], index=dates)
    full = purchase_ab(baseline, robust, inverted, mlp, redeem, protected)
    np.testing.assert_array_equal(full.a_purchase, [100, 200])
    np.testing.assert_array_equal(full.b_purchase, [110, 218])
    np.testing.assert_array_equal(full.a_redeem, full.b_redeem)
    np.testing.assert_array_equal(full.b_redeem, redeem)


def test_largest_positive_daily_contribution_is_removed():
    idx = pd.date_range("2014-08-01", periods=3)
    actual = pd.Series(100, index=idx)
    baseline = pd.Series([131, 100, 100], index=idx)
    robust = pd.Series([100, 105, 100], index=idx)
    daily, rows = compare_fold(actual, baseline, robust, pd.Series([False, True, False], index=idx))
    assert daily.at[idx[0], "delta_points"] == pytest.approx(10.0)
    assert rows[0]["max_positive_delta_date"] == "2014-08-01"
    assert rows[0]["delta_proxy_without_max_day"] < 0


def test_gate_rejects_component_only_and_wape_regression():
    folds = pd.DataFrame({
        "fold": ["month_2014-05", "month_2014-06", "month_2014-07", "month_2014-08"],
        "complete_cahe": [True, True, True, False],
        "fit_eligible": [True] * 4,
        "delta_proxy": [-9.0, 1.0, 2.0, 2.0],
        "delta_wape": [-0.01] * 4,
        "delta_proxy_without_max_day": [1.0] * 4,
    })
    missing = gate(folds)
    assert not missing["pass"]
    assert missing["checks"]["august_gain_at_least_one"] is None
    folds.loc[3, "complete_cahe"] = True
    assert gate(folds)["pass"]
    folds.loc[3, "delta_wape"] = 0.001
    assert not gate(folds)["pass"]
