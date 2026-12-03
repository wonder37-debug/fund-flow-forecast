"""Unit & anti-leakage tests for Stage B hard-cliff Bayes decoder & custom LightGBM loss."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.calendar import build_calendar
from src.models.hard_cliff_bayes import (
    BayesDecoderConfig,
    bayes_optimal_cliff_multiplier,
    expected_hard_cliff,
    fit_causal_bayes_multipliers,
    smooth_hard_cliff_objective,
)


def test_bayes_optimal_multiplier_beats_unity_on_lognormal_cliff():
    """Verify Bayes-optimal k*(0, sigma) is strictly < 1.0 for right-skewed lognormal and beats k=1.0."""
    for sigma in (0.12, 0.20, 0.30):
        k_star = bayes_optimal_cliff_multiplier(bias=0.0, sigma=sigma)
        assert 0.85 < k_star < 1.0, f"Expected k* < 1 for sigma={sigma}, got {k_star}"
        assert expected_hard_cliff(k_star, 0.0, sigma) >= expected_hard_cliff(1.0, 0.0, sigma)

        # Verify via independent Monte Carlo simulation
        rng = np.random.default_rng(42)
        y = np.exp(rng.normal(0.0, sigma, size=100_000))
        mc_star = np.maximum(0.0, 1.0 - np.abs(k_star / y - 1.0) / 0.3).mean() * 10.0
        mc_one = np.maximum(0.0, 1.0 - np.abs(1.0 / y - 1.0) / 0.3).mean() * 10.0
        assert mc_star >= mc_one - 1e-3


def test_causal_bayes_decoder_rejects_future_residuals():
    dates = pd.date_range("2014-05-01", periods=40, freq="D")
    cal = build_calendar(dates.min(), dates.max())
    cal["report_date"] = pd.to_datetime(cal["report_date"])
    cal = cal.set_index("report_date")

    df = pd.DataFrame(
        {
            "purchase": 2.5e8,
            "redeem": 2.6e8,
            "purchase_actual": 2.5e8,
            "redeem_actual": 2.6e8,
        },
        index=dates,
    )
    cutoff = pd.Timestamp("2014-05-31")
    with pytest.raises(ValueError, match="Future residual rows"):
        fit_causal_bayes_multipliers(df, cal, cal.tail(5), cutoff, BayesDecoderConfig())


def test_smooth_hard_cliff_objective_gradient_sign_and_positive_hessian():
    class _DummyData:
        def __init__(self, y):
            self._y = y

        def get_label(self):
            return self._y

    y = np.zeros(5)
    preds = np.array([-0.40, -0.10, 0.0, 0.10, 0.40])
    grad, hess = smooth_hard_cliff_objective(preds, _DummyData(y))
    assert (hess > 0.0).all()
    assert grad[1] < 0.0 and grad[3] > 0.0 and abs(grad[2]) < 1e-9
    # Redescending beyond cliff: |grad(0.40)| < |grad(0.10)|
    assert abs(grad[4]) < abs(grad[3])


def test_stage_b_artifacts_and_sha256():
    """Verify Stage B saved metrics, ablation table, submission format, and SHA256."""
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    out = root / "results/metrics/hard_cliff_bayes"
    sub = root / "results/submissions/hard_cliff_bayes/best.csv"

    for fn in ["summary.csv", "fold_metrics.csv", "ablation.csv", "daily_backtest.csv", "september_comparison.csv", "best_config.json"]:
        assert (out / fn).exists(), f"Missing Stage B artifact: {fn}"

    best_cfg = json.loads((out / "best_config.json").read_text())
    ab = pd.read_csv(out / "ablation.csv").set_index("model")
    # Confirm custom hard_cliff loss reduced zero-cliff days vs standard L1
    assert int(ab.loc["b2_lgbm_hard_cliff", "delta_zero_days_11f"]) < 0
    assert int(ab.loc["ledger_m2e_bayes_var", "delta_zero_days_11f"]) < 0

    df_sub = pd.read_csv(sub, header=None, names=["report_date", "purchase", "redeem"])
    assert len(df_sub) == 30
    assert int(df_sub["report_date"].iloc[0]) == 20140901
    assert int(df_sub["report_date"].iloc[-1]) == 20140930
    assert hashlib.sha256(sub.read_bytes()).hexdigest() == best_cfg["submission_sha256"]
