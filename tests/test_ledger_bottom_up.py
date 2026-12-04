"""Unit & anti-leakage tests for Stage A ledger bottom-up forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.ledger_bottom_up import (
    LedgerBottomUpForecaster,
    LedgerConfig,
    assign_point_in_time_cohorts,
)


def _make_synthetic_ledger(n_days: int = 160, n_users: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2014-02-01", periods=n_days, freq="D")
    rows = []
    for u in range(n_users):
        bal = float(100_000 * (10 if u < 4 else (3 if u < 12 else 1)))
        is_per = u % 4 == 0
        for dt in dates:
            wd_mult = 0.6 if dt.weekday() >= 5 else 1.0
            dom_mult = 2.0 if (is_per and dt.day in (1, 15)) else 1.0
            p_bal = max(0.0, rng.normal(2000, 300) * wd_mult * dom_mult)
            p_bank = max(0.0, rng.normal(4000, 600) * wd_mult * dom_mult)
            sh = bal * 1.15 / 10000.0 * 0.985
            c_amt = max(0.0, rng.normal(1200, 200) * (1.1 if dt.weekday() >= 5 else 1.0))
            t_bal = max(0.0, rng.normal(900, 150))
            t_card = max(0.0, rng.normal(3500, 500) * wd_mult)
            ybal = bal
            bal = max(1000.0, bal + p_bal + p_bank + sh - (c_amt + t_bal + t_card))
            rows.append(
                {
                    "user_id": u,
                    "report_date": int(dt.strftime("%Y%m%d")),
                    "date": dt,
                    "tBalance": bal,
                    "yBalance": ybal,
                    "total_purchase_amt": p_bal + p_bank + sh,
                    "direct_purchase_amt": p_bal + p_bank,
                    "purchase_bal_amt": p_bal,
                    "purchase_bank_amt": p_bank,
                    "share_amt": sh,
                    "total_redeem_amt": c_amt + t_bal + t_card,
                    "consume_amt": c_amt,
                    "transfer_amt": t_bal + t_card,
                    "tftobal_amt": t_bal,
                    "tftocard_amt": t_card,
                }
            )
    ub = pd.DataFrame(rows)
    yi = pd.DataFrame({"mfd_daily_yield": 1.15 + 0.01 * np.sin(np.arange(n_days) / 10.0)}, index=dates)
    yi.index.name = "date"
    return ub, yi


def test_ledger_rejects_future_forecast_dates():
    ub, yi = _make_synthetic_ledger()
    cutoff = pd.Timestamp("2014-06-15")
    bad_dates = pd.date_range("2014-06-10", periods=10, freq="D")
    with pytest.raises(ValueError, match="<= cutoff"):
        LedgerBottomUpForecaster(LedgerConfig()).predict(ub, yi, cutoff, bad_dates)


def test_strict_post_cutoff_perturbation_invariance():
    """Perturbing ANY ledger or yield values strictly after cutoff must yield identical forecasts."""
    ub, yi = _make_synthetic_ledger(n_days=170, n_users=30)
    cutoff = pd.Timestamp("2014-06-20")
    fut_dates = pd.date_range("2014-06-21", periods=20, freq="D")

    ub_pert = ub.copy()
    post_mask = ub_pert["date"] > cutoff
    for col in ["total_purchase_amt", "purchase_bal_amt", "purchase_bank_amt", "share_amt", "total_redeem_amt", "consume_amt", "tftobal_amt", "tftocard_amt", "tBalance", "yBalance"]:
        ub_pert.loc[post_mask, col] *= 99.0
    yi_pert = yi.copy()
    yi_pert.loc[yi_pert.index > cutoff, "mfd_daily_yield"] = 999.0

    for cfg in [
        LedgerConfig(decomp_mode="aggregate", use_cohorts=False, use_turnover=False, use_cross_holiday=False),
        LedgerConfig(decomp_mode="accounting", use_cohorts=False, use_turnover=False, use_cross_holiday=False),
        LedgerConfig(decomp_mode="accounting", use_cohorts=True, use_turnover=True, use_cross_holiday=True),
    ]:
        p0, _ = LedgerBottomUpForecaster(cfg).predict(ub, yi, cutoff, fut_dates)
        p1, _ = LedgerBottomUpForecaster(cfg).predict(ub_pert, yi_pert, cutoff, fut_dates)
        np.testing.assert_allclose(p0.to_numpy(), p1.to_numpy(), rtol=0.0, atol=1e-9)


def test_accounting_identity_exact_sum():
    """Verify decomposed sub-components sum exactly to total purchase and redeem."""
    ub, yi = _make_synthetic_ledger(n_days=140, n_users=24)
    cutoff = pd.Timestamp("2014-06-10")
    fut_dates = pd.date_range("2014-06-11", periods=15, freq="D")

    cfg = LedgerConfig(decomp_mode="accounting", use_cohorts=True, use_turnover=True, use_cross_holiday=True)
    pred, detail = LedgerBottomUpForecaster(cfg).predict(ub, yi, cutoff, fut_dates)

    p_sum = sum(detail[c] for c in detail.columns if c.endswith(("_purchase_bal_amt", "_purchase_bank_amt", "_share_amt")))
    r_sum = sum(detail[c] for c in detail.columns if c.endswith(("_consume_amt", "_tftobal_amt", "_tftocard_amt")))
    np.testing.assert_allclose(pred["purchase"].to_numpy(), p_sum.to_numpy(), rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(pred["redeem"].to_numpy(), r_sum.to_numpy(), rtol=1e-9, atol=1e-6)
    assert (pred["purchase"] > 0).all() and (pred["redeem"] > 0).all()


def test_cohort_assignment_rejects_post_cutoff_rows():
    ub, _ = _make_synthetic_ledger(n_days=100, n_users=20)
    with pytest.raises(ValueError, match="Future rows"):
        assign_point_in_time_cohorts(ub, pd.Timestamp("2014-04-01"), pd.Timestamp("2014-03-01"))


def test_stage_a_artifacts_recomputation_and_sha256():
    """Verify saved Stage A artifacts, daily->fold recomputation, selection consistency, and SHA256."""
    import hashlib
    import json
    from pathlib import Path

    from experiments.stage4 import fold_windows, summarize_fold

    root = Path(__file__).resolve().parents[1]
    out = root / "results/metrics/ledger_bottom_up"
    sub = root / "results/submissions/ledger_bottom_up/best.csv"

    for fn in [
        "summary.csv",
        "fold_metrics.csv",
        "ablation.csv",
        "daily_backtest.csv",
        "september_comparison.csv",
        "cross_holiday_multipliers_sep.csv",
        "best_config.json",
        "reproducibility.json",
    ]:
        assert (out / fn).exists(), f"Missing Stage A artifact: {fn}"

    best_cfg = json.loads((out / "best_config.json").read_text())
    repro = json.loads((out / "reproducibility.json").read_text())
    fm = pd.read_csv(out / "fold_metrics.csv")
    db = pd.read_csv(out / "daily_backtest.csv")

    # Verify daily -> fold metric recomputation for selected model
    sel = best_cfg["selected_model"]
    fm_sel = fm[fm["model"] == sel].set_index("fold")
    for fold, grp in db[db["model"] == sel].groupby("fold"):
        recomp = summarize_fold(
            grp[["purchase_actual", "redeem_actual"]].to_numpy(dtype=float),
            grp[["purchase", "redeem"]].to_numpy(dtype=float),
        )
        assert abs(float(fm_sel.loc[fold, "cliff"]) - float(recomp["cliff"])) < 1e-3

    # Verify mature window selection_cliff matches best_config.json
    windows = fold_windows()
    mature = [k for k, (_, d) in windows.items() if d[-1] <= pd.Timestamp("2014-07-31")]
    sel_score = float(fm_sel.loc[mature].groupby("family")["cliff"].mean().mean())
    assert abs(sel_score - float(best_cfg["selection_cliff"])) < 1e-4

    # Verify submission CSV format & SHA256
    df_sub = pd.read_csv(sub, header=None, names=["report_date", "purchase", "redeem"])
    assert len(df_sub) == 30
    assert int(df_sub["report_date"].iloc[0]) == 20140901
    assert int(df_sub["report_date"].iloc[-1]) == 20140930
    assert (df_sub["purchase"] > 0).all() and (df_sub["redeem"] > 0).all()

    actual_sha = hashlib.sha256(sub.read_bytes()).hexdigest()
    assert actual_sha == best_cfg["submission_sha256"]
    assert actual_sha == repro["submission_sha256"]
