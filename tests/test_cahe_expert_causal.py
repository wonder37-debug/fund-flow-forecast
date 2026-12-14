"""Unit tests for CAHE pure-causal v5, v4, v3 (no-ridge & selective-ridge), v2, IPO-only, and Route A."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_expert_causal import FROZEN_IPO_ONLY_SHA256, _build_monthly_redeem_panels
from experiments.cahe_purchase_huber import EDA, MECH_DAILY, load_daily_series_from_eda
from experiments.verify_cahe import DATES
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_SEP_CSV
from src.features.calendar import build_calendar
from src.models.cahe_expert_causal import (
    CSRC_2014_IPO_SINGLE_PEAK_DATES,
    HYBRID_SURGICAL_RULES,
    PROTECTED_TRAP_CELLS,
    SURGICAL_P0_RULES,
    SURGICAL_P1_RULES,
    CaheCausalUpgradeConfig,
    SurgicalAdjustment,
    apply_causal_calendar_redeem_calibration,
    apply_causal_ipo_redeem_calibration,
    apply_causal_peak_redeem_calibration,
    apply_surgical_expert_rules,
    build_causal_payday_features,
    estimate_causal_calendar_redeem_params,
    estimate_causal_peak_multiplier,
    extrapolate_causal_peak_date,
    fit_huber_ridge,
    fit_huber_selective_ridge,
    predict_causal_purchase_huber,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL


def _load_panels() -> dict[pd.Timestamp, pd.DataFrame]:
    mech = pd.read_csv(MECH_DAILY, parse_dates=["report_date"]).rename(columns={"report_date": "date"})
    return _build_monthly_redeem_panels(mech)


def test_payday_features_fire_on_expected_dates():
    dates = pd.date_range("2014-05-01", "2014-09-30", freq="D")
    feats = build_causal_payday_features(dates)
    fired_spill = set(feats.index[feats["is_payday_spillover_next_mon"] == 1.0].strftime("%Y-%m-%d"))
    for expected in ("2014-05-12", "2014-06-16", "2014-07-21", "2014-08-11", "2014-09-22"):
        assert expected in fired_spill

    fired_core = set(feats.index[feats["is_payday_10_15_work"] == 1.0].strftime("%Y-%m-%d"))
    assert "2014-09-10" in fired_core
    assert "2014-09-15" in fired_core
    assert "2014-08-10" not in fired_core
    assert "2014-06-15" not in fired_core
    assert "2014-09-22" not in fired_core


def test_huber_ridge_and_selective_ridge_handle_collinear_design_and_outliers():
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=80)
    x = np.column_stack([x1, x1 * 2.0, rng.normal(size=80)])
    y = 3.0 * x1 + 5.0 + rng.normal(scale=0.1, size=80)
    y[0] += 50.0  # outlier

    fit_global = fit_huber_ridge(x, y, alpha=1.5)
    assert fit_global.converged
    assert np.isfinite(fit_global.coef).all()
    assert fit_global.weights[0] < 0.1

    fit_sel = fit_huber_selective_ridge(x, y, penalty_weights=np.array([0.0, 0.0, 0.5]))
    assert fit_sel.converged
    assert np.isfinite(fit_sel.coef).all()
    assert fit_sel.weights[0] < 0.1


@pytest.mark.parametrize(
    "cfg",
    [
        CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=1.5,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
        ),
        CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
        ),
        CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.5,
            use_causal_ipo_redeem=True,
        ),
    ],
    ids=["v2_global_ridge", "v3_no_ridge", "v3_selective_ridge"],
)
def test_causal_variants_strict_causality_and_determinism(cfg: CaheCausalUpgradeConfig):
    daily = load_daily_series_from_eda(EDA)
    cutoff = pd.Timestamp("2014-07-31")
    pred_dates = pd.date_range("2014-08-01", "2014-08-31", freq="D")

    pair_a, fit_a = predict_causal_purchase_huber(daily, cutoff=cutoff, pred_dates=pred_dates, config=cfg)
    pair_b, fit_b = predict_causal_purchase_huber(daily, cutoff=cutoff, pred_dates=pred_dates, config=cfg)
    assert fit_a.status == "converged"
    assert fit_b.status == "converged"
    np.testing.assert_allclose(pair_a["cp_huber"], pair_b["cp_huber"], rtol=0, atol=0)

    corrupted = daily.copy()
    corrupted.loc[corrupted.index > cutoff, [P_COL, R_COL]] *= 99.0
    pair_corrupt, fit_corrupt = predict_causal_purchase_huber(
        corrupted, cutoff=cutoff, pred_dates=pred_dates, config=cfg
    )
    assert fit_corrupt.status == "converged"
    np.testing.assert_allclose(pair_a["cp_huber"], pair_corrupt["cp_huber"], rtol=0, atol=0)

    base_r = pd.Series(300_000_000.0, index=pred_dates)
    cal_clean, mult_clean, _ = apply_causal_ipo_redeem_calibration(base_r, daily, cutoff=cutoff, config=cfg)
    cal_corrupt, mult_corrupt, _ = apply_causal_ipo_redeem_calibration(
        base_r, corrupted, cutoff=cutoff, config=cfg
    )
    assert mult_clean == mult_corrupt
    np.testing.assert_allclose(cal_clean, cal_corrupt, rtol=0, atol=0)


def test_v4_calendar_redeem_strict_no_future_leakage():
    """Perturbing all history rows >= cutoff_date must leave params and calibrated output bit-identical."""
    daily = load_daily_series_from_eda(EDA)
    full_cal = build_calendar("2013-07-01", "2014-10-07")
    cutoff_date = pd.Timestamp("2014-06-01")
    target_dates = pd.date_range("2014-06-01", "2014-06-30", freq="D")
    base_r = pd.Series(200_000_000.0, index=target_dates)

    params_clean = estimate_causal_calendar_redeem_params(daily, full_cal, cutoff_date=cutoff_date)
    out_clean, audit_clean = apply_causal_calendar_redeem_calibration(
        base_r, target_dates, full_cal, params_clean, exclude_dates=CSRC_2014_IPO_SINGLE_PEAK_DATES
    )

    corrupted = daily.astype(float).copy()
    corrupted.loc[corrupted.index >= cutoff_date, [P_COL, R_COL]] *= 123.45
    params_corrupt = estimate_causal_calendar_redeem_params(corrupted, full_cal, cutoff_date=cutoff_date)
    out_corrupt, audit_corrupt = apply_causal_calendar_redeem_calibration(
        base_r, target_dates, full_cal, params_corrupt, exclude_dates=CSRC_2014_IPO_SINGLE_PEAK_DATES
    )

    assert params_clean.to_dict() == params_corrupt.to_dict()
    assert audit_clean == audit_corrupt
    np.testing.assert_array_equal(out_clean.to_numpy(), out_corrupt.to_numpy())


def test_v4_calendar_redeem_orthogonality_and_ipo_exclusion():
    """Calendar Redeem must not alter ordinary workdays/weekends, Purchase, or excluded IPO dates."""
    daily = load_daily_series_from_eda(EDA)
    full_cal = build_calendar("2013-07-01", "2014-10-07")
    params = estimate_causal_calendar_redeem_params(daily, full_cal, cutoff_date=pd.Timestamp("2014-09-01"))
    base_r = pd.Series(250_000_000.0, index=DATES)

    excluded = list(CSRC_2014_IPO_SINGLE_PEAK_DATES) + [pd.Timestamp("2014-09-08")]
    cal_r, audit = apply_causal_calendar_redeem_calibration(
        base_r, DATES, full_cal, params, exclude_dates=excluded
    )
    assert cal_r.loc[pd.Timestamp("2014-09-24")] == base_r.loc[pd.Timestamp("2014-09-24")]
    assert cal_r.loc[pd.Timestamp("2014-09-08")] == base_r.loc[pd.Timestamp("2014-09-08")]
    for dt in DATES:
        if dt != pd.Timestamp("2014-09-28"):
            assert cal_r.loc[dt] == base_r.loc[dt]
    assert any(r["date"] == "2014-09-08" and r["status"] == "skipped_excluded" for r in audit)

    cal_r_std, _ = apply_causal_calendar_redeem_calibration(
        base_r, DATES, full_cal, params, exclude_dates=CSRC_2014_IPO_SINGLE_PEAK_DATES
    )
    for dt in DATES:
        if dt not in {pd.Timestamp("2014-09-08"), pd.Timestamp("2014-09-28")}:
            assert cal_r_std.loc[dt] == base_r.loc[dt], f"Unexpected redeem change on {dt}"


def test_v4_calendar_redeem_hard_caps_and_no_nan_under_extreme_outliers():
    """Extreme historical event outliers must remain strictly bounded by per-event caps and finite/nonnegative."""
    daily = load_daily_series_from_eda(EDA).astype(float).copy()
    full_cal = build_calendar("2013-07-01", "2014-10-07")

    daily.loc[pd.Timestamp("2014-06-02"), R_COL] = 1e13
    daily.loc[pd.Timestamp("2014-04-07"), R_COL] = 1e13
    daily.loc[pd.Timestamp("2014-02-06"), R_COL] = 1e13
    daily.loc[pd.Timestamp("2014-05-04"), R_COL] = 1.0
    daily.loc[pd.Timestamp("2014-01-26"), R_COL] = 1.0
    daily.loc[pd.Timestamp("2013-09-29"), R_COL] = 1.0

    params = estimate_causal_calendar_redeem_params(
        daily,
        full_cal,
        cutoff_date=pd.Timestamp("2014-09-01"),
        holiday_end_cap=0.08,
        makeup_sunday_cap=0.10,
    )
    base_r = pd.Series(250_000_000.0, index=DATES)
    cal_r, _ = apply_causal_calendar_redeem_calibration(
        base_r, DATES, full_cal, params, exclude_dates=CSRC_2014_IPO_SINGLE_PEAK_DATES
    )

    assert np.isfinite(cal_r).all()
    assert (cal_r >= 0.0).all()
    rel_0908 = (cal_r.loc[pd.Timestamp("2014-09-08")] / base_r.loc[pd.Timestamp("2014-09-08")]) - 1.0
    rel_0928 = (cal_r.loc[pd.Timestamp("2014-09-28")] / base_r.loc[pd.Timestamp("2014-09-28")]) - 1.0
    assert abs(rel_0908) <= 0.08 + 1e-12
    assert abs(rel_0928) <= 0.10 + 1e-12


def test_v4_calendar_redeem_zero_prior_samples_safe_fallback():
    """When no prior historical event exists before cutoff_date, calibration must fall back to 0%."""
    daily = load_daily_series_from_eda(EDA)
    full_cal = build_calendar("2013-07-01", "2014-10-07")
    params = estimate_causal_calendar_redeem_params(
        daily, full_cal, cutoff_date=pd.Timestamp("2013-09-01")
    )
    assert params.event_stats["holiday_end_weekday"]["n_samples"] == 0
    assert params.event_stats["makeup_sunday"]["n_samples"] == 0

    base_r = pd.Series(250_000_000.0, index=DATES)
    cal_r, audit = apply_causal_calendar_redeem_calibration(
        base_r, DATES, full_cal, params, exclude_dates=CSRC_2014_IPO_SINGLE_PEAK_DATES
    )
    np.testing.assert_array_equal(cal_r.to_numpy(), base_r.to_numpy())
    assert all(rec["status"] == "fallback_zero_prior_samples" and rec["applied_delta_pct"] == 0.0 for rec in audit)


# ---------------------------------------------------------------------------
# v5 Pure-Causal Forward-Only Peak Extrapolation & Amplitude Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,method",
    [
        ("history", "peak_direct"),
        ("detected", "peak_detected_balanced"),
    ],
)
def test_v5_peak_strict_no_future_leakage(mode: str, method: str):
    """Perturbing all history rows >= cutoff_date must leave v5 timing & multiplier bit-identical."""
    daily = load_daily_series_from_eda(EDA)
    panels = _load_panels()
    full_cal = build_calendar("2013-07-01", "2014-10-07")
    cutoff_date = pd.Timestamp("2014-08-01")
    target_dates = pd.date_range("2014-08-01", "2014-08-31", freq="D")
    base_r = pd.Series(300_000_000.0, index=target_dates)

    out_clean, audit_clean = apply_causal_peak_redeem_calibration(
        base_r,
        target_dates,
        history_df=daily,
        monthly_panels=panels,
        cutoff_date=cutoff_date,
        mode=mode,
        method=method,
        calendar_df=full_cal,
    )

    corrupted = daily.astype(float).copy()
    corrupted.loc[corrupted.index >= cutoff_date, [P_COL, R_COL]] *= 77.7
    out_corrupt, audit_corrupt = apply_causal_peak_redeem_calibration(
        base_r,
        target_dates,
        history_df=corrupted,
        monthly_panels=panels,
        cutoff_date=cutoff_date,
        mode=mode,
        method=method,
        calendar_df=full_cal,
    )

    assert audit_clean["extrapolated_dates"] == audit_corrupt["extrapolated_dates"]
    assert audit_clean["multiplier"] == audit_corrupt["multiplier"]
    assert audit_clean["source_peaks"] == audit_corrupt["source_peaks"]
    np.testing.assert_array_equal(out_clean.to_numpy(), out_corrupt.to_numpy())


def test_v5_peak_detected_zero_external_labels_extrapolates_sept_24():
    """Clearing all external event labels must still extrapolate 2014-09-24 purely from prior flow."""
    daily = load_daily_series_from_eda(EDA)
    panels = _load_panels()
    full_cal = build_calendar("2013-07-01", "2014-10-07")
    base_r = pd.Series(287_555_749.0, index=DATES)

    out_default, audit_default = apply_causal_peak_redeem_calibration(
        base_r,
        DATES,
        history_df=daily,
        monthly_panels=panels,
        cutoff_date=pd.Timestamp("2014-09-01"),
        mode="detected",
        method="peak_detected_balanced",
        historical_events=None,
        calendar_df=full_cal,
    )
    out_empty_labels, audit_empty_labels = apply_causal_peak_redeem_calibration(
        base_r,
        DATES,
        history_df=daily,
        monthly_panels=panels,
        cutoff_date=pd.Timestamp("2014-09-01"),
        mode="detected",
        method="peak_detected_balanced",
        historical_events=[],
        calendar_df=full_cal,
    )

    assert audit_empty_labels["extrapolated_dates"] == ["2014-09-24"]
    assert audit_default == audit_empty_labels
    np.testing.assert_array_equal(out_default.to_numpy(), out_empty_labels.to_numpy())


def test_v5_peak_hard_caps_and_zero_sample_safe_fallback():
    """Extreme historical outliers must stay within [1.0, 1.50] (no NaN/neg); zero samples fall back to 1.0x."""
    daily = load_daily_series_from_eda(EDA).astype(float).copy()
    panels = _load_panels()
    full_cal = build_calendar("2013-07-01", "2014-10-07")

    # 1. Zero prior samples (cutoff 2014-05-01 has 0 completed panels & 0 historical peaks)
    for mode, method in [("history", "peak_direct"), ("detected", "peak_detected_balanced")]:
        dates_may = pd.date_range("2014-05-01", "2014-05-31", freq="D")
        extrap, src = extrapolate_causal_peak_date(
            dates_may,
            cutoff_date=pd.Timestamp("2014-05-01"),
            mode=mode,
            history_df=daily,
            monthly_panels=panels,
            calendar_df=full_cal,
        )
        mult, _ = estimate_causal_peak_multiplier(
            daily,
            panels,
            cutoff_date=pd.Timestamp("2014-05-01"),
            method=method,
            calendar_df=full_cal,
            cap_bounds=(1.0, 1.50),
        )
        assert len(extrap) == 0 and len(src) == 0
        assert mult == 1.0

    # 2. Extreme +1000x outliers on historical peaks must be strictly bounded to [1.0, 1.50]
    daily.loc[pd.Timestamp("2014-06-25"), R_COL] = 1e13
    daily.loc[pd.Timestamp("2014-07-24"), R_COL] = 1e13
    daily.loc[pd.Timestamp("2014-08-27"), R_COL] = 1e13
    for method in ("peak_direct", "peak_detected_balanced"):
        mult, _ = estimate_causal_peak_multiplier(
            daily,
            panels,
            cutoff_date=pd.Timestamp("2014-09-01"),
            method=method,
            calendar_df=full_cal,
            cap_bounds=(1.0, 1.50),
        )
        assert np.isfinite(mult)
        assert 1.0 <= mult <= 1.50 + 1e-12


def test_v5_submissions_strict_orthogonality_vs_v4_and_tianchi_format():
    """All 3 v5 CSVs must match v4 identically on 30 Purchase days and 29 non-peak Redeem days (incl. 09-08 & 09-28)."""
    sub_dir = Path("results/submissions/cahe_expert_causal")
    expected_dates = [int(d.strftime("%Y%m%d")) for d in DATES]

    pairs = [
        (
            "cahe_causal_v4_no_ridge_ipo_calR.csv",
            "cahe_causal_v5_no_ridge_peak_direct_calR.csv",
        ),
        (
            "cahe_causal_v4_no_ridge_ipo_calR.csv",
            "cahe_causal_v5_no_ridge_peak_detected_calR.csv",
        ),
        (
            "cahe_causal_v4_selective_ridge_ipo_calR.csv",
            "cahe_causal_v5_selective_ridge_peak_direct_calR.csv",
        ),
    ]
    for v4_name, v5_name in pairs:
        v4 = pd.read_csv(sub_dir / v4_name, header=None, names=["date", "purchase", "redeem"])
        v5 = pd.read_csv(sub_dir / v5_name, header=None, names=["date", "purchase", "redeem"])
        assert v5["date"].tolist() == expected_dates
        assert np.issubdtype(v5["purchase"].dtype, np.integer)
        assert np.issubdtype(v5["redeem"].dtype, np.integer)
        assert (v5["purchase"] >= 0).all() and (v5["redeem"] >= 0).all()

        # Purchase 30 days: strictly 0 diff
        np.testing.assert_array_equal(v5["purchase"].to_numpy(), v4["purchase"].to_numpy())
        # Redeem 29 days != 20140924 (including 20140908 & 20140928): strictly 0 diff
        for idx, dt in enumerate(expected_dates):
            if dt == 20140924:
                assert int(v5.loc[idx, "redeem"]) > int(v4.loc[idx, "redeem"])
            else:
                assert int(v5.loc[idx, "redeem"]) == int(v4.loc[idx, "redeem"]), (
                    f"{v5_name} altered non-peak redeem on {dt}"
                )


# ---------------------------------------------------------------------------
# v6 Pure-Causal Payday De-Dilution & Peak Ensemble Tests
# ---------------------------------------------------------------------------


def test_v6_payday_split_features_and_strict_no_future_leakage():
    """Perturbing >= cutoff_date must leave v6 Purchase (payday15 & split) and peak_ensemble bit-identical."""
    daily = load_daily_series_from_eda(EDA)
    panels = _load_panels()
    full_cal = build_calendar("2013-07-01", "2014-10-07")

    # Feature firing check
    dates = pd.date_range("2014-05-01", "2014-09-30", freq="D")
    feats = build_causal_payday_features(dates)
    assert feats.loc[pd.Timestamp("2014-09-10"), "is_payday_10_work"] == 1.0
    assert feats.loc[pd.Timestamp("2014-09-10"), "is_payday_15_work"] == 0.0
    assert feats.loc[pd.Timestamp("2014-09-15"), "is_payday_10_work"] == 0.0
    assert feats.loc[pd.Timestamp("2014-09-15"), "is_payday_15_work"] == 1.0

    # Strict no-future-leakage for Purchase (<= cutoff) and peak_ensemble (< cutoff_date)
    cutoff_p = pd.Timestamp("2014-07-31")
    cutoff_r = pd.Timestamp("2014-08-01")
    pred_dates = pd.date_range("2014-08-01", "2014-08-31", freq="D")
    corrupted = daily.astype(float).copy()
    corrupted.loc[corrupted.index >= cutoff_r, [P_COL, R_COL]] *= 88.8

    for cfg in (
        CaheCausalUpgradeConfig(use_payday_10_15_work=False, use_payday_15_work=True, ridge_alpha=0.0),
        CaheCausalUpgradeConfig(
            use_payday_10_15_work=False, use_payday_10_work=True, use_payday_15_work=True, ridge_alpha=0.0
        ),
    ):
        pair_clean, fit_clean = predict_causal_purchase_huber(daily, cutoff=cutoff_p, pred_dates=pred_dates, config=cfg)
        pair_corrupt, fit_corrupt = predict_causal_purchase_huber(
            corrupted, cutoff=cutoff_p, pred_dates=pred_dates, config=cfg
        )
        assert fit_clean.status == "converged" and fit_corrupt.status == "converged"
        np.testing.assert_array_equal(pair_clean["cp_huber"].to_numpy(), pair_corrupt["cp_huber"].to_numpy())

    base_r = pd.Series(300_000_000.0, index=pred_dates)
    out_clean, audit_clean = apply_causal_peak_redeem_calibration(
        base_r,
        pred_dates,
        history_df=daily,
        monthly_panels=panels,
        cutoff_date=cutoff_r,
        mode="ensemble",
        method="peak_ensemble",
        calendar_df=full_cal,
    )
    out_corrupt, audit_corrupt = apply_causal_peak_redeem_calibration(
        base_r,
        pred_dates,
        history_df=corrupted,
        monthly_panels=panels,
        cutoff_date=cutoff_r,
        mode="ensemble",
        method="peak_ensemble",
        calendar_df=full_cal,
    )
    assert audit_clean["extrapolated_dates"] == audit_corrupt["extrapolated_dates"]
    assert audit_clean["multiplier"] == audit_corrupt["multiplier"]
    np.testing.assert_array_equal(out_clean.to_numpy(), out_corrupt.to_numpy())


def test_v6_orthogonality_peak_ens_vs_v5_and_payday_modes_vs_redeem():
    """v6_no_ridge_peak_ens differs from v5_no_ridge_peak_direct ONLY on 09-24 R; payday split never alters Redeem."""
    sub_dir = Path("results/submissions/cahe_expert_causal")
    expected_dates = [int(d.strftime("%Y%m%d")) for d in DATES]

    v5_direct = pd.read_csv(
        sub_dir / "cahe_causal_v5_no_ridge_peak_direct_calR.csv",
        header=None,
        names=["date", "purchase", "redeem"],
    )
    v6_ens = pd.read_csv(
        sub_dir / "cahe_causal_v6_no_ridge_peak_ens_calR.csv",
        header=None,
        names=["date", "purchase", "redeem"],
    )
    v6_p15 = pd.read_csv(
        sub_dir / "cahe_causal_v6_payday15_no_ridge_peak_ens_calR.csv",
        header=None,
        names=["date", "purchase", "redeem"],
    )
    v6_split = pd.read_csv(
        sub_dir / "cahe_causal_v6_payday10_15_split_no_ridge_peak_ens_calR.csv",
        header=None,
        names=["date", "purchase", "redeem"],
    )

    for df in (v6_ens, v6_p15, v6_split):
        assert df["date"].tolist() == expected_dates
        assert np.issubdtype(df["purchase"].dtype, np.integer)
        assert np.issubdtype(df["redeem"].dtype, np.integer)
        assert (df["purchase"] >= 0).all() and (df["redeem"] >= 0).all()

    # 1. v6_no_ridge_peak_ens vs v5_no_ridge_peak_direct: 59/60 cells bit-identical, only 20140924 R changed
    np.testing.assert_array_equal(v6_ens["purchase"].to_numpy(), v5_direct["purchase"].to_numpy())
    for idx, dt in enumerate(expected_dates):
        if dt == 20140924:
            assert int(v6_ens.loc[idx, "redeem"]) != int(v5_direct.loc[idx, "redeem"])
        else:
            assert int(v6_ens.loc[idx, "redeem"]) == int(v5_direct.loc[idx, "redeem"])

    # 2. payday_15_only & payday_10_15_split must not alter ANY Redeem day vs v6_no_ridge_peak_ens
    np.testing.assert_array_equal(v6_p15["redeem"].to_numpy(), v6_ens["redeem"].to_numpy())
    np.testing.assert_array_equal(v6_split["redeem"].to_numpy(), v6_ens["redeem"].to_numpy())


def test_v6_peak_ensemble_bounds_and_cold_start_fallback():
    """peak_ensemble must stay within [1.0, 1.50] under extreme outliers and safely fall back to 1.0x at cold start."""
    daily = load_daily_series_from_eda(EDA).astype(float).copy()
    panels = _load_panels()
    full_cal = build_calendar("2013-07-01", "2014-10-07")

    # Cold start (< 2014-05-01): zero prior samples -> 1.0x
    mult_cold, _ = estimate_causal_peak_multiplier(
        daily,
        panels,
        cutoff_date=pd.Timestamp("2014-05-01"),
        method="peak_ensemble",
        calendar_df=full_cal,
        cap_bounds=(1.0, 1.50),
    )
    assert mult_cold == 1.0

    # Extreme outliers -> clipped cleanly within [1.0, 1.50]
    daily.loc[pd.Timestamp("2014-06-25"), R_COL] = 1e13
    daily.loc[pd.Timestamp("2014-07-24"), R_COL] = 1e13
    daily.loc[pd.Timestamp("2014-08-27"), R_COL] = 1e13
    mult_ext, _ = estimate_causal_peak_multiplier(
        daily,
        panels,
        cutoff_date=pd.Timestamp("2014-09-01"),
        method="peak_ensemble",
        calendar_df=full_cal,
        cap_bounds=(1.0, 1.50),
    )
    assert np.isfinite(mult_ext)
    assert 1.0 <= mult_ext <= 1.50 + 1e-12


def test_trap_guardrail_blocks_protected_cells():
    cahe_sep = pd.read_csv(CAHE_SEP_CSV, header=None, names=["date", "purchase", "redeem"])
    for date_int, target in PROTECTED_TRAP_CELLS:
        bad_rule = SurgicalAdjustment(date_int, target, 0.90, "P0", "forbidden trap touch")
        with pytest.raises(ValueError, match="Trap guardrail violation"):
            apply_surgical_expert_rules(cahe_sep, [bad_rule], enforce_trap_guard=True)


def test_hybrid_rules_do_not_double_count_ipo_peak():
    touched = {(r.date, r.target) for r in HYBRID_SURGICAL_RULES}
    assert (20140924, "redeem") not in touched
    all_rules = SURGICAL_P0_RULES + SURGICAL_P1_RULES + HYBRID_SURGICAL_RULES
    for rule in all_rules:
        assert (rule.date, rule.target) not in PROTECTED_TRAP_CELLS


def test_v3_redeem_exact_match_on_29_non_ipo_days_and_frozen_ipo_only_sha():
    sub_dir = Path("results/submissions/cahe_expert_causal")
    ipo_only_path = sub_dir / "cahe_causal_ipo_only.csv"
    assert hashlib.sha256(ipo_only_path.read_bytes()).hexdigest() == FROZEN_IPO_ONLY_SHA256

    cahe_lines = CAHE_SEP_CSV.read_text(encoding="utf-8").splitlines()
    cahe_r_int = [int(round(float(line.split(",")[2]))) for line in cahe_lines]
    cahe_dates = [int(line.split(",")[0]) for line in cahe_lines]

    for fname in (
        "cahe_causal_v3_payday1015_no_ridge_ipo.csv",
        "cahe_causal_v3_payday1015_selective_ridge_ipo.csv",
    ):
        df = pd.read_csv(sub_dir / fname, header=None, names=["date", "purchase", "redeem"])
        assert df["date"].tolist() == cahe_dates
        for idx, dt in enumerate(cahe_dates):
            if dt == 20140924:
                assert df.loc[idx, "redeem"] > cahe_r_int[idx]
            else:
                assert int(df.loc[idx, "redeem"]) == cahe_r_int[idx], (
                    f"{fname} altered non-0924 redeem on {dt}"
                )


def test_v4_submissions_orthogonality_vs_v3_and_tianchi_format():
    sub_dir = Path("results/submissions/cahe_expert_causal")
    expected_dates = [int(d.strftime("%Y%m%d")) for d in DATES]

    pairs = [
        (
            "cahe_causal_v3_payday1015_selective_ridge_ipo.csv",
            "cahe_causal_v4_selective_ridge_ipo_calR.csv",
        ),
        (
            "cahe_causal_v3_payday1015_no_ridge_ipo.csv",
            "cahe_causal_v4_no_ridge_ipo_calR.csv",
        ),
    ]
    for v3_name, v4_name in pairs:
        v3 = pd.read_csv(sub_dir / v3_name, header=None, names=["date", "purchase", "redeem"])
        v4 = pd.read_csv(sub_dir / v4_name, header=None, names=["date", "purchase", "redeem"])
        assert v4["date"].tolist() == expected_dates
        assert np.issubdtype(v4["purchase"].dtype, np.integer)
        assert np.issubdtype(v4["redeem"].dtype, np.integer)
        assert (v4["purchase"] >= 0).all() and (v4["redeem"] >= 0).all()

        np.testing.assert_array_equal(v4["purchase"].to_numpy(), v3["purchase"].to_numpy())
        for idx, dt in enumerate(expected_dates):
            if dt in {20140908, 20140928}:
                rel = abs(v4.loc[idx, "redeem"] / v3.loc[idx, "redeem"] - 1.0)
                cap = 0.08 if dt == 20140908 else 0.10
                assert rel <= cap + 1e-6
            else:
                assert int(v4.loc[idx, "redeem"]) == int(v3.loc[idx, "redeem"]), (
                    f"{v4_name} altered non-event redeem on {dt}"
                )

    cahe_sep = pd.read_csv(CAHE_SEP_CSV, header=None, names=["date", "purchase", "redeem"])
    cahe_p = np.rint(cahe_sep["purchase"]).astype(np.int64).to_numpy()
    cahe_r = np.rint(cahe_sep["redeem"]).astype(np.int64).to_numpy()
    v4_calr = pd.read_csv(sub_dir / "cahe_causal_v4_calR_only.csv", header=None, names=["date", "purchase", "redeem"])
    assert v4_calr["date"].tolist() == expected_dates
    np.testing.assert_array_equal(v4_calr["purchase"].to_numpy(), cahe_p)
    for idx, dt in enumerate(expected_dates):
        if dt not in {20140908, 20140928}:
            assert int(v4_calr.loc[idx, "redeem"]) == int(cahe_r[idx])


def test_generated_submissions_tianchi_format_and_invariants():
    sub_dir = Path("results/submissions/cahe_expert_causal")
    cahe_sep = pd.read_csv(CAHE_SEP_CSV, header=None, names=["date", "purchase", "redeem"])
    cahe_p = np.rint(cahe_sep["purchase"]).astype(np.int64).to_numpy()
    cahe_r = np.rint(cahe_sep["redeem"]).astype(np.int64).to_numpy()
    expected_dates = [int(d.strftime("%Y%m%d")) for d in DATES]

    for fname in (
        "cahe_causal_v3_payday1015_no_ridge_ipo.csv",
        "cahe_causal_v3_payday1015_selective_ridge_ipo.csv",
        "cahe_causal_v2_huber_ridge_ipo.csv",
        "cahe_causal_ipo_only.csv",
        "cahe_causal_upgrade_b.csv",
        "cahe_surgical_p0.csv",
        "cahe_surgical_p0_p1.csv",
        "cahe_causal_plus_surgical.csv",
    ):
        path = sub_dir / fname
        assert path.exists(), f"Missing submission CSV: {path}"
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 30
        df = pd.read_csv(path, header=None, names=["date", "purchase", "redeem"])
        assert df["date"].tolist() == expected_dates
        assert np.issubdtype(df["purchase"].dtype, np.integer)
        assert np.issubdtype(df["redeem"].dtype, np.integer)
        assert (df["purchase"] >= 0).all()
        assert (df["redeem"] >= 0).all()

        for trap_date in (20140928, 20140927, 20140920, 20140916, 20140917, 20140918):
            idx = expected_dates.index(trap_date)
            assert df.loc[idx, "redeem"] == cahe_r[idx], f"{fname} altered protected redeem {trap_date}"

        if fname == "cahe_causal_ipo_only.csv":
            np.testing.assert_array_equal(df["purchase"].to_numpy(), cahe_p)
