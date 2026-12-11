"""Unit tests for Stage 6.3 CI / CD / PRReg models and strict anti-leakage guarantees."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.ci_prreg import (
    CIPRRegConfig,
    CIPRRegForecaster,
    _encode_window_backbone,
    causal_forward_periodic_base,
    moving_average_decompose,
)


def _make_panel(grouped: bool = False, n_days: int = 130) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    dates = pd.date_range("2014-03-01", periods=n_days, freq="D")
    future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=30, freq="D")
    segs = ["small", "large"] if grouped else ["all"]
    rows = []
    rng = np.random.default_rng(11)
    for seg in segs:
        mult = 0.55 if seg == "small" else (0.45 if seg == "large" else 1.0)
        for d in dates:
            wd_factor = 0.7 if d.weekday() >= 5 else 1.1
            p = float(mult * wd_factor * (2.6e8 + rng.normal(0, 1.5e7)))
            c = float(mult * wd_factor * (0.6e8 + rng.normal(0, 5e6)))
            t = float(mult * wd_factor * (1.9e8 + rng.normal(0, 1.5e7)))
            rows.append(
                {
                    "segment": seg,
                    "report_date": d,
                    "purchase": max(p, 1e6),
                    "redeem": max(c + t, 1e6),
                    "consume": max(c, 1e5),
                    "transfer": max(t, 1e5),
                    "balance": 1e10 * mult,
                    "users": int(5000 * mult),
                }
            )
    panel = pd.DataFrame(rows).set_index(["segment", "report_date"]).sort_index()
    return panel, future


def _make_macro(start: str = "2014-03-01", periods: int = 190) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="D")
    df = pd.DataFrame(
        {
            "mfd_7daily_yield": np.linspace(4.5, 4.1, periods),
            "Interest_O_N": np.linspace(2.8, 3.2, periods),
            "Interest_1_W": np.linspace(3.5, 3.9, periods),
        },
        index=dates,
    )
    df.loc[df.index.weekday >= 5, ["Interest_O_N", "Interest_1_W"]] = np.nan
    return df


def test_moving_average_decompose_exact_reconstruction():
    x = np.random.default_rng(0).normal(size=(2, 28))
    seas, trend = moving_average_decompose(x, kernel_size=7)
    assert seas.shape == x.shape and trend.shape == x.shape
    np.testing.assert_allclose(seas + trend, x, atol=1e-12)


def test_rlinear_residual_still_applies_revin():
    """RLinear must apply RevIN standardization even when predicting statistical residuals."""
    rng = np.random.default_rng(42)
    x = rng.normal(loc=0.25, scale=0.40, size=(2, 28))
    feat, shift, scale = _encode_window_backbone(x, "rlinear", "ci", is_residual_target=True)
    np.testing.assert_allclose(shift, x.mean(axis=1), atol=1e-12)
    np.testing.assert_allclose(scale, x.std(axis=1) + 1e-4, atol=1e-12)
    np.testing.assert_allclose(feat.mean(axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(feat * scale[:, None] + shift[:, None], x, atol=1e-12)


@pytest.mark.parametrize(
    "cfg",
    [
        CIPRRegConfig(backbone="base_only", transform="resid_periodic"),
        CIPRRegConfig(backbone="base_only", transform="resid_champion"),
        CIPRRegConfig(backbone="nlinear", strategy="ci"),
        CIPRRegConfig(backbone="dlinear", strategy="ci"),
        CIPRRegConfig(backbone="rlinear", strategy="ci"),
        CIPRRegConfig(backbone="nlinear", strategy="cd", alpha=10.0),
        CIPRRegConfig(backbone="dlinear", strategy="cd", alpha=10.0),
        CIPRRegConfig(backbone="rlinear", strategy="cd", alpha=10.0),
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0),
        CIPRRegConfig(backbone="linear", strategy="prreg", decoder="pooled", use_calendar=False),
        CIPRRegConfig(backbone="linear", strategy="prreg", decoder="pooled", use_calendar=True, use_lag_trend=True, use_macro=True),
        CIPRRegConfig(backbone="linear", strategy="prreg", mode="split_redeem", grouped=True, decoder="pooled", use_calendar=True),
        CIPRRegConfig(backbone="rlinear", strategy="ci", decoder="pooled", use_calendar=True, transform="resid_periodic"),
        CIPRRegConfig(backbone="linear", strategy="prreg", decoder="pooled", use_calendar=True, transform="resid_champion"),
        CIPRRegConfig(backbone="linear", strategy="prreg", decoder="pooled", use_calendar=True, transform="resid_periodic", loss="huber"),
    ],
)
def test_ci_cd_prreg_all_modes_valid(cfg: CIPRRegConfig):
    panel, future = _make_panel(grouped=cfg.grouped)
    model = CIPRRegForecaster(cfg, macro_df=_make_macro())
    pred, detail = model.predict(panel, future)
    assert pred.index.equals(future)
    assert list(pred.columns) == ["purchase", "redeem"]
    assert np.isfinite(pred.to_numpy()).all()
    assert (pred.to_numpy() >= 0).all()
    assert detail.index.equals(future)


def test_ci_prreg_rejects_future_date_leakage():
    panel, _ = _make_panel(grouped=False)
    model = CIPRRegForecaster(CIPRRegConfig(backbone="nlinear", strategy="ci"))
    bad_dates = pd.date_range("2014-06-15", periods=30, freq="D")
    with pytest.raises(ValueError, match="immediately follow cutoff"):
        model.predict(panel, bad_dates)


def test_macro_perturbation_after_cutoff_has_zero_effect():
    panel, future = _make_panel(grouped=False, n_days=130)
    cutoff = panel.index.get_level_values("report_date").max()
    macro_clean = _make_macro("2014-03-01", periods=190)
    macro_clean.iloc[0, :] = np.nan

    macro_pert = macro_clean.copy()
    post_mask = macro_pert.index > cutoff
    assert post_mask.any()
    macro_pert.loc[post_mask, :] = macro_pert.loc[post_mask, :].fillna(1.0) * 500.0 + 12345.0

    cfg = CIPRRegConfig(backbone="linear", strategy="prreg", decoder="pooled", use_calendar=True, use_macro=True)
    pred_a, _ = CIPRRegForecaster(cfg, macro_df=macro_clean).predict(panel, future)
    pred_b, _ = CIPRRegForecaster(cfg, macro_df=macro_pert).predict(panel, future)
    np.testing.assert_array_equal(pred_a.to_numpy(), pred_b.to_numpy())


def test_ci_with_lag_trend_and_calendar_ignores_other_channel():
    """CI with lag/trend & calendar must remain strictly invariant to other-channel perturbations."""
    panel_a, future = _make_panel(grouped=False, n_days=120)
    panel_b = panel_a.copy()
    panel_b["redeem"] = panel_b["redeem"] + np.random.default_rng(99).normal(0, 8e7, len(panel_b))

    ci_cfg = CIPRRegConfig(
        backbone="rlinear", strategy="ci", decoder="pooled", use_calendar=True, use_lag_trend=True
    )
    ci_a, _ = CIPRRegForecaster(ci_cfg).predict(panel_a, future)
    ci_b, _ = CIPRRegForecaster(ci_cfg).predict(panel_b, future)
    np.testing.assert_allclose(ci_a["purchase"].to_numpy(), ci_b["purchase"].to_numpy(), rtol=0, atol=1e-6)

    pr_cfg = CIPRRegConfig(
        backbone="linear", strategy="prreg", alpha=5.0, decoder="pooled", use_calendar=True, use_lag_trend=True
    )
    pr_a, _ = CIPRRegForecaster(pr_cfg).predict(panel_a, future)
    pr_b, _ = CIPRRegForecaster(pr_cfg).predict(panel_b, future)
    assert not np.allclose(pr_a["purchase"].to_numpy(), pr_b["purchase"].to_numpy())


def test_saved_ci_prreg_artifacts_if_present():
    root = Path(__file__).resolve().parents[1]
    sub = root / "results/submissions/ci_prreg/best.csv"
    cfg_path = root / "results/metrics/ci_prreg/best_config.json"
    if sub.exists() and cfg_path.exists():
        df = pd.read_csv(sub, header=None, names=["date", "purchase", "redeem"])
        assert len(df) == 30
        assert df["date"].iloc[0] == 20140901 and df["date"].iloc[-1] == 20140930
        assert (df["purchase"] > 0).all() and (df["redeem"] > 0).all()
        meta = json.loads(cfg_path.read_text())
        assert "selected_model" in meta and "submission_sha256" in meta


def test_causal_forward_periodic_base_invariant_to_current_and_future_perturbation():
    """For any day t (both warm-up and forward blocks), perturbing observations >= t must not change hist_base[t]."""
    from src.data.reference import calendar_inputs

    panel, future = _make_panel(grouped=False, n_days=140)
    hc, fc = calendar_inputs(panel, future)
    s_full = panel.xs("all", level="segment")["purchase"].copy()
    # Target regime starts at day 30 so prior history exists before warm-up
    target_idx = s_full.index[30:]

    hb_clean, _ = causal_forward_periodic_base(s_full, hc, fc, target_idx)
    assert np.isfinite(hb_clean.to_numpy()).all()

    # Check both a warm-up day (offset 5) and a post-warmup forward-block day (offset 35)
    for offset in (0, 5, 20, 35):
        dt = target_idx[offset]
        s_pert = s_full.copy()
        s_pert.loc[s_pert.index >= dt] = s_pert.loc[s_pert.index >= dt] * 50.0 + 9e8
        hb_pert, _ = causal_forward_periodic_base(s_pert, hc, fc, target_idx)
        assert hb_pert.loc[dt] == pytest.approx(hb_clean.loc[dt], rel=0, abs=1e-9), f"Leakage at offset={offset} ({dt})"

    # When no strictly prior observation exists (target starts at s_full[0]), day 0 must be NaN (never uses itself)
    hb_from_start, _ = causal_forward_periodic_base(s_full, hc, fc, s_full.index)
    assert np.isnan(hb_from_start.iloc[0])
    assert np.isfinite(hb_from_start.iloc[1:]).all()
