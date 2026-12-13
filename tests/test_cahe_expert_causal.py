"""Unit tests for CAHE pure-causal v2 (Huber-Ridge + payday_10_15 + IPO) and Route A rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_purchase_huber import EDA, load_daily_series_from_eda
from experiments.verify_cahe import DATES
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_SEP_CSV
from src.models.cahe_expert_causal import (
    HYBRID_SURGICAL_RULES,
    PROTECTED_TRAP_CELLS,
    SURGICAL_P0_RULES,
    SURGICAL_P1_RULES,
    CaheCausalUpgradeConfig,
    SurgicalAdjustment,
    apply_causal_ipo_redeem_calibration,
    apply_surgical_expert_rules,
    build_causal_payday_features,
    fit_huber_ridge,
    predict_causal_purchase_huber,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL


def test_payday_features_fire_on_expected_dates():
    dates = pd.date_range("2014-05-01", "2014-09-30", freq="D")
    feats = build_causal_payday_features(dates)
    fired_spill = set(feats.index[feats["is_payday_spillover_next_mon"] == 1.0].strftime("%Y-%m-%d"))
    for expected in ("2014-05-12", "2014-06-16", "2014-07-21", "2014-08-11", "2014-09-22"):
        assert expected in fired_spill

    fired_core = set(feats.index[feats["is_payday_10_15_work"] == 1.0].strftime("%Y-%m-%d"))
    # Sep 10 (Wed) and Sep 15 (Mon) are workdays; Aug 10 (Sun) and Jun 15 (Sun) are weekends
    assert "2014-09-10" in fired_core
    assert "2014-09-15" in fired_core
    assert "2014-08-10" not in fired_core
    assert "2014-06-15" not in fired_core
    assert "2014-09-22" not in fired_core


def test_huber_ridge_handles_collinear_design_and_outliers():
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=80)
    x = np.column_stack([x1, x1 * 2.0, rng.normal(size=80)])
    y = 3.0 * x1 + 5.0 + rng.normal(scale=0.1, size=80)
    y[0] += 50.0  # outlier
    fit = fit_huber_ridge(x, y, alpha=1.5)
    assert fit.converged
    assert np.isfinite(fit.coef).all()
    assert fit.weights[0] < 0.1


def test_causal_v2_strict_causality_no_future_leakage():
    daily = load_daily_series_from_eda(EDA)
    cutoff = pd.Timestamp("2014-07-31")
    pred_dates = pd.date_range("2014-08-01", "2014-08-31", freq="D")
    cfg = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=1.5,
        use_causal_ipo_redeem=True,
    )

    pair_clean, fit_clean = predict_causal_purchase_huber(
        daily, cutoff=cutoff, pred_dates=pred_dates, config=cfg
    )
    corrupted = daily.copy()
    corrupted.loc[corrupted.index > cutoff, [P_COL, R_COL]] *= 99.0
    pair_corrupt, fit_corrupt = predict_causal_purchase_huber(
        corrupted, cutoff=cutoff, pred_dates=pred_dates, config=cfg
    )
    assert fit_clean.status == "converged"
    assert fit_corrupt.status == "converged"
    np.testing.assert_allclose(pair_clean["cp_huber"], pair_corrupt["cp_huber"], rtol=0, atol=0)

    base_r = pd.Series(300_000_000.0, index=pred_dates)
    cal_clean, mult_clean, _ = apply_causal_ipo_redeem_calibration(
        base_r, daily, cutoff=cutoff, config=cfg
    )
    cal_corrupt, mult_corrupt, _ = apply_causal_ipo_redeem_calibration(
        base_r, corrupted, cutoff=cutoff, config=cfg
    )
    assert mult_clean == mult_corrupt
    np.testing.assert_allclose(cal_clean, cal_corrupt, rtol=0, atol=0)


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


def test_generated_submissions_tianchi_format_and_invariants():
    sub_dir = Path("results/submissions/cahe_expert_causal")
    cahe_sep = pd.read_csv(CAHE_SEP_CSV, header=None, names=["date", "purchase", "redeem"])
    cahe_p = np.rint(cahe_sep["purchase"]).astype(np.int64).to_numpy()
    cahe_r = np.rint(cahe_sep["redeem"]).astype(np.int64).to_numpy()
    expected_dates = [int(d.strftime("%Y%m%d")) for d in DATES]

    for fname in (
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

        # Verify protected redeem days are NEVER cut across all candidates
        for trap_date in (20140928, 20140927, 20140920, 20140916, 20140917, 20140918):
            idx = expected_dates.index(trap_date)
            assert df.loc[idx, "redeem"] == cahe_r[idx], f"{fname} altered protected redeem {trap_date}"

        # Pure causal IPO-only must preserve exact integer CAHE purchase on all 30 days
        if fname == "cahe_causal_ipo_only.csv":
            np.testing.assert_array_equal(df["purchase"].to_numpy(), cahe_p)
