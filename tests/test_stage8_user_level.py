"""Unit tests for Stage 8 user-level PIT forecasting, leakage guards, and evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.stage8_user_level import (
    chronological_oos_selection,
    extended_fold_metrics,
    september_drift_audit,
)
from src.models.stage8_user_level import (
    ALL_FEATURE_GROUPS,
    Stage8ModelConfig,
    UserLedgerBundle,
    build_calendar_features,
    build_pit_snapshot,
    forecast_fold,
)
from src.submission import SUBMISSION_DATES


def _synthetic_bundle(seed: int = 7, spike_after: pd.Timestamp | None = None) -> UserLedgerBundle:
    """Create a small deterministic synthetic ledger spanning 2014-01-01..2014-06-30."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-01-01", "2014-06-30", freq="D")
    rows = []
    for uid in range(1, 25):
        bal = int(rng.integers(5000, 50000))
        for dt in dates:
            # Make user 24 go dormant with zero balance after 2014-04-15
            if uid == 24 and dt > pd.Timestamp("2014-04-15"):
                continue
            dp = int(rng.integers(500, 5000)) if rng.random() < 0.25 else 0
            r = int(rng.integers(300, 4000)) if rng.random() < 0.25 else 0
            share = max(int(bal * 0.00012), 1) if bal > 0 else 0
            if spike_after is not None and dt > spike_after:
                dp = dp + 5_000_000
                r = r + 4_000_000
                bal = bal + 10_000_000
            bal = max(bal + dp + share - r, 0)
            rows.append({
                "user_id": uid,
                "report_date": int(dt.strftime("%Y%m%d")),
                "date": dt,
                "tBalance": bal,
                "total_purchase_amt": dp + share,
                "direct_purchase_amt": dp,
                "share_amt": share,
                "total_redeem_amt": r,
                "has_dp": int(dp > 0),
                "has_p": int(dp + share > 0),
                "has_r": int(r > 0),
                "dow": int(dt.dayofweek),
                "dom": int(dt.day),
            })
    bal_df = pd.DataFrame(rows).sort_values(["user_id", "report_date"]).reset_index(drop=True)
    prof_df = pd.DataFrame({
        "user_id": np.arange(1, 25, dtype=np.int32),
        "sex": np.array([i % 2 for i in range(1, 25)], dtype=np.int8),
        "city": np.array([100 + (i % 5) for i in range(1, 25)], dtype=np.int32),
        "constellation_code": np.array([i % 12 for i in range(1, 25)], dtype=np.int8),
    })
    fund_df = pd.DataFrame({
        "date": dates,
        "mfd_daily_yield": [9.99 if (spike_after and d > spike_after) else 1.2 for d in dates],
        "mfd_7daily_yield": [99.0 if (spike_after and d > spike_after) else 4.5 for d in dates],
    })
    shibor_df = pd.DataFrame({
        "date": dates,
        "Interest_O_N": [99.0 if (spike_after and d > spike_after) else 2.5 for d in dates],
        "Interest_1_W": [99.0 if (spike_after and d > spike_after) else 3.2 for d in dates],
        "Interest_1_M": [99.0 if (spike_after and d > spike_after) else 4.1 for d in dates],
    })
    cal = build_calendar_features("2014-01-01", "2014-09-30")
    daily_actual = bal_df.groupby("date")[["total_purchase_amt", "direct_purchase_amt", "share_amt", "total_redeem_amt"]].sum()
    return UserLedgerBundle(bal_df, prof_df, fund_df, shibor_df, cal, daily_actual)


@pytest.mark.parametrize("model_type", ["simple_baseline", "two_part_poisson", "two_part_gamma", "tweedie"])
def test_strict_pit_zero_future_leakage(model_type: str) -> None:
    """Spiking all balances, flows, and rates after cutoff must not alter predictions."""
    cutoff = pd.Timestamp("2014-05-31")
    future_dates = pd.date_range("2014-06-01", "2014-06-10", freq="D")
    b_clean = _synthetic_bundle(seed=7, spike_after=None)
    b_spiked = _synthetic_bundle(seed=7, spike_after=cutoff)

    cfg = Stage8ModelConfig(
        name=f"test_{model_type}",
        model_type=model_type,
        train_snapshot_offsets=(31, 61),
        neg_sample_rate=0.5,
        n_estimators=20,
        min_child_samples=5,
        seed=42,
    )
    pred_clean, _ = forecast_fold(b_clean, cutoff, future_dates, cfg)
    pred_spiked, _ = forecast_fold(b_spiked, cutoff, future_dates, cfg)

    np.testing.assert_allclose(pred_clean["purchase"].to_numpy(), pred_spiked["purchase"].to_numpy(), rtol=0, atol=1e-9)
    np.testing.assert_allclose(pred_clean["redeem"].to_numpy(), pred_spiked["redeem"].to_numpy(), rtol=0, atol=1e-9)
    assert (pred_clean["purchase"] >= 0).all()
    assert (pred_clean["redeem"] >= 0).all()


def test_missing_after_last_date_means_zero_balance() -> None:
    """User omitted after last observed date before cutoff must have bal_at_cutoff == 0."""
    bundle = _synthetic_bundle(seed=7)
    snap, _, _, _ = build_pit_snapshot(bundle, pd.Timestamp("2014-05-31"))
    u24 = snap[snap["user_id"] == 24].iloc[0]
    assert u24["bal_at_cutoff"] == 0
    assert u24["is_zero_bal"] == 1
    assert u24["is_dormant_30"] == 1


def test_forecast_rejects_non_future_dates() -> None:
    bundle = _synthetic_bundle(seed=7)
    cfg = Stage8ModelConfig(name="test_guard", model_type="simple_baseline")
    with pytest.raises(ValueError, match="strictly after cutoff"):
        forecast_fold(bundle, pd.Timestamp("2014-05-31"), pd.date_range("2014-05-30", periods=5), cfg)


def test_feature_ablation_and_cohort_filter() -> None:
    bundle = _synthetic_bundle(seed=7)
    cfg = Stage8ModelConfig(
        name="test_abl",
        model_type="two_part_poisson",
        feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g not in ("profile", "rates")),
        cohort_filter="active_30d",
        train_snapshot_offsets=(31,),
        neg_sample_rate=0.5,
        n_estimators=15,
        min_child_samples=5,
    )
    assert "sex" not in cfg.active_features()
    assert "yield_at_cutoff" not in cfg.active_features()
    pred, diag = forecast_fold(bundle, pd.Timestamp("2014-05-31"), pd.date_range("2014-06-01", periods=5), cfg)
    assert len(pred) == 5
    # User 24 is dormant and must be excluded
    assert diag["n_infer_users"] < 24


def test_chronological_oos_selection_strict_causality() -> None:
    windows = {
        "month_2014-05": ("month", pd.date_range("2014-05-01", "2014-05-31")),
        "month_2014-06": ("month", pd.date_range("2014-06-01", "2014-06-30")),
        "month_2014-07": ("month", pd.date_range("2014-07-01", "2014-07-31")),
    }
    fold_df = pd.DataFrame([
        {"fold": "month_2014-05", "model": "m_a", "cliff": 160.0, "zero_total_days": 5},
        {"fold": "month_2014-05", "model": "m_b", "cliff": 140.0, "zero_total_days": 8},
        {"fold": "month_2014-05", "model": "ref_stage52_hybrid", "cliff": 150.0, "zero_total_days": 6},
        {"fold": "month_2014-06", "model": "m_a", "cliff": 130.0, "zero_total_days": 10},
        {"fold": "month_2014-06", "model": "m_b", "cliff": 190.0, "zero_total_days": 2},
        {"fold": "month_2014-06", "model": "ref_stage52_hybrid", "cliff": 135.0, "zero_total_days": 9},
        {"fold": "month_2014-07", "model": "m_a", "cliff": 155.0, "zero_total_days": 6},
        {"fold": "month_2014-07", "model": "m_b", "cliff": 170.0, "zero_total_days": 4},
        {"fold": "month_2014-07", "model": "ref_stage52_hybrid", "cliff": 150.0, "zero_total_days": 7},
    ])
    res = chronological_oos_selection(fold_df, windows, ["m_a", "m_b"])
    # For month_2014-06, only month_2014-05 is past -> m_a (160 > 140) must be selected
    r_jun = res[res["target_fold"] == "month_2014-06"].iloc[0]
    assert r_jun["selected_model"] == "m_a"
    assert r_jun["n_past_folds"] == 1
    # For month_2014-07, past mean: m_a=(160+130)/2=145, m_b=(140+190)/2=165 -> m_b must be selected
    r_jul = res[res["target_fold"] == "month_2014-07"].iloc[0]
    assert r_jul["selected_model"] == "m_b"
    assert r_jul["n_past_folds"] == 2


def test_extended_metrics_and_sep_drift_audit() -> None:
    act = np.array([[100.0, 100.0], [100.0, 100.0]])
    fc = np.array([[100.0, 140.0], [60.0, 100.0]])  # 1 bad P day (0.40), 1 bad R day (0.40)
    m = extended_fold_metrics(act, fc)
    assert m["zero_p_days"] == 1
    assert m["zero_r_days"] == 1
    assert m["zero_total_days"] == 2

    s52 = pd.DataFrame({"report_date": SUBMISSION_DATES, "purchase": np.full(30, 2.6e8), "redeem": np.full(30, 2.6e8)})
    ok_cand = s52.copy()
    ok_cand["purchase"] *= 1.03
    aud_ok, _ = september_drift_audit(ok_cand, s52)
    assert aud_ok["passes_drift_risk_audit"] is True

    bad_cand = s52.copy()
    bad_cand["redeem"] *= 1.25
    aud_bad, _ = september_drift_audit(bad_cand, s52)
    assert aud_bad["passes_drift_risk_audit"] is False
