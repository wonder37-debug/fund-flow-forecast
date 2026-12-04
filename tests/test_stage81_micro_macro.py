"""Unit tests for Stage 8.1 micro-macro PIT features, hierarchical modeling, and calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.stage81_micro_macro import (
    ALL_STAGE81_GROUPS,
    Stage81Config,
    Stage81Context,
    compute_pit_macro_state,
    forecast_fold_stage81,
    macro_daily_baseline,
)
from tests.test_stage8_user_level import _synthetic_bundle


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        dict(name="macro_inter", feature_groups=ALL_STAGE81_GROUPS),
        dict(name="hierarchical", feature_groups=ALL_STAGE81_GROUPS, hierarchical_mode=True),
        dict(
            name="full_aligned",
            feature_groups=ALL_STAGE81_GROUPS,
            train_snapshot_offsets=(31, 45, 61),
            recency_half_life_days=45.0,
            capital_weight_alpha=0.5,
            hierarchical_mode=True,
            agg_calibration=True,
            interest_mode="stage_a_yield_prop",
        ),
        dict(name="segmented", feature_groups=ALL_STAGE81_GROUPS, segmented_high_low=True),
    ],
)
def test_stage81_strict_pit_zero_future_leakage(cfg_kwargs: dict) -> None:
    """Spiking all balances, flows, and rates after cutoff must produce identical Stage 8.1 predictions."""
    cutoff = pd.Timestamp("2014-05-31")
    future_dates = pd.date_range("2014-06-01", "2014-06-10", freq="D")

    ctx_clean = Stage81Context(_synthetic_bundle(seed=11, spike_after=None))
    ctx_spiked = Stage81Context(_synthetic_bundle(seed=11, spike_after=cutoff))

    cfg = Stage81Config(
        neg_sample_rate=0.5,
        n_estimators=20,
        min_child_samples=5,
        seed=42,
        **cfg_kwargs,
    )
    p_clean, _ = forecast_fold_stage81(ctx_clean, cutoff, future_dates, cfg)
    p_spiked, _ = forecast_fold_stage81(ctx_spiked, cutoff, future_dates, cfg)

    np.testing.assert_allclose(p_clean["purchase"].to_numpy(), p_spiked["purchase"].to_numpy(), rtol=0, atol=1e-9)
    np.testing.assert_allclose(p_clean["redeem"].to_numpy(), p_spiked["redeem"].to_numpy(), rtol=0, atol=1e-9)
    assert (p_clean["purchase"] >= 0).all()
    assert (p_clean["redeem"] >= 0).all()


def test_macro_state_and_baseline_strictly_pit() -> None:
    cutoff = pd.Timestamp("2014-05-31")
    future_dates = pd.date_range("2014-06-01", "2014-06-10", freq="D")
    ctx_clean = Stage81Context(_synthetic_bundle(seed=11, spike_after=None))
    ctx_spiked = Stage81Context(_synthetic_bundle(seed=11, spike_after=cutoff))

    s_clean = compute_pit_macro_state(ctx_clean, cutoff)
    s_spiked = compute_pit_macro_state(ctx_spiked, cutoff)
    assert s_clean["total_bal_c"] == s_spiked["total_bal_c"]
    assert s_clean["scalars"] == s_spiked["scalars"]
    assert s_clean["hol_p"] == s_spiked["hol_p"]

    b_clean = macro_daily_baseline(ctx_clean, cutoff, future_dates)
    b_spiked = macro_daily_baseline(ctx_spiked, cutoff, future_dates)
    pd.testing.assert_frame_equal(b_clean, b_spiked)
    assert (b_clean["macro_base_dp"] > 0).all()
    assert (b_clean["macro_base_r"] > 0).all()


def test_stage81_rejects_non_future_dates() -> None:
    ctx = Stage81Context(_synthetic_bundle(seed=11))
    cfg = Stage81Config(name="guard_test")
    with pytest.raises(ValueError, match="strictly after cutoff"):
        forecast_fold_stage81(ctx, pd.Timestamp("2014-05-31"), pd.date_range("2014-05-31", periods=3), cfg)
