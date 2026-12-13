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


def test_gate_handles_missing_month_and_order():
    folds = pd.DataFrame({
        "fold": ["month_2014-08", "month_2014-05", "month_2014-07", "month_2014-06"],
        "complete_cahe": [True] * 4,
        "fit_eligible": [True, False, True, True],
        "delta_proxy": [2.0] * 4,
        "delta_wape": [-0.01] * 4,
        "delta_proxy_without_max_day": [1.0] * 4,
    })
    assert gate(folds)["pass"]
    assert not gate(folds[folds.fold.ne("month_2014-05")])["pass"]
    assert not gate(folds[folds.fold.ne("month_2014-07")])["pass"]


def test_purchase_forecast_requires_dates_strictly_after_cutoff():
    dates = pd.date_range("2014-03-31", "2014-04-30")
    daily = pd.DataFrame({P_COL: 200.0, R_COL: 100.0}, index=dates)
    with pytest.raises(ValueError, match="after cutoff"):
        predict_purchase_pair(daily, cutoff=dates[-1], pred_dates=dates[-1:])


def test_fusion_rejects_misaligned_dates():
    dates = pd.date_range("2014-06-01", periods=2)
    aligned = pd.Series([100., 101.], index=dates)
    shifted = pd.Series([85., 86.], index=dates + pd.Timedelta(days=1))
    protected = pd.Series(False, index=dates)
    with pytest.raises(ValueError, match="aligned"):
        purchase_ab(aligned, aligned, shifted, aligned, aligned, protected)
    with pytest.raises(ValueError, match="aligned"):
        compare_fold(aligned, aligned, shifted, protected)


def test_september_export_preserves_scored_bytes_and_refuses_overwrite(tmp_path):
    from experiments.verify_cahe_purchase_huber import SCORED, verify_september

    verify_september(tmp_path)
    path = tmp_path / SCORED.name
    assert path.read_bytes() == SCORED.read_bytes()
    verify_september(tmp_path)
    path.write_bytes(b"previous output\n")
    with pytest.raises(FileExistsError):
        verify_september(tmp_path)
    assert path.read_bytes() == b"previous output\n"


def test_online_best_and_frozen_baseline_are_distinct():
    import hashlib
    import json
    from experiments.cahe_purchase_huber import LEDGER, ROOT

    ledger = json.loads(LEDGER.read_bytes())
    records = {entry["id"]: entry for entry in ledger["submissions"]}
    frozen = records[ledger["champion_submission_id"]]
    best = records[ledger["best_online_submission_id"]]
    assert frozen["id"] == "final_mech1_neural_pair_P10"
    huber = records["cahe_purchase_huber_201409"]
    assert huber["id"] == "cahe_purchase_huber_201409"
    joint = records["cahe_joint_events"]
    assert joint["id"] == "cahe_joint_events"
    assert best["id"] == "cahe_rest_salary_calendar_no25"
    assert frozen["online"]["score"] == 157.1242
    assert huber["online"]["score"] == 158.6410
    assert joint["online"]["score"] == 160.0984
    assert best["online"]["score"] == 161.1203
    ranked = [entry["online"]["score"] for entry in records.values()
              if entry["online"]["status"] == "submitted" and entry["online"]["score"] is not None]
    assert best["online"]["score"] == max(ranked)
    for entry in (best, joint, huber, frozen):
        assert hashlib.sha256((ROOT / entry["csv_path"]).read_bytes()).hexdigest() == entry["csv_sha256"]
