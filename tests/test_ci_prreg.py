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
        for i, d in enumerate(dates):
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


@pytest.mark.parametrize(
    "cfg",
    [
        CIPRRegConfig(backbone="nlinear", strategy="ci"),
        CIPRRegConfig(backbone="dlinear", strategy="ci"),
        CIPRRegConfig(backbone="rlinear", strategy="ci"),
        CIPRRegConfig(backbone="nlinear", strategy="cd", alpha=0.1),
        CIPRRegConfig(backbone="dlinear", strategy="cd", alpha=0.1),
        CIPRRegConfig(backbone="rlinear", strategy="cd", alpha=0.1),
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0),
        CIPRRegConfig(backbone="linear", strategy="prreg", use_calendar=True, use_lag_trend=True, use_macro=True),
        CIPRRegConfig(backbone="linear", strategy="prreg", mode="split_redeem", grouped=True, use_calendar=True),
        CIPRRegConfig(backbone="linear", strategy="prreg", transform="resid_periodic", use_calendar=True),
        CIPRRegConfig(backbone="linear", strategy="prreg", transform="resid_champion", use_calendar=True),
        CIPRRegConfig(backbone="linear", strategy="prreg", transform="resid_periodic", use_calendar=True, loss="huber"),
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

    cfg = CIPRRegConfig(backbone="linear", strategy="prreg", use_calendar=True, use_macro=True)
    pred_a, _ = CIPRRegForecaster(cfg, macro_df=macro_clean).predict(panel, future)
    pred_b, _ = CIPRRegForecaster(cfg, macro_df=macro_pert).predict(panel, future)
    np.testing.assert_array_equal(pred_a.to_numpy(), pred_b.to_numpy())


def test_ci_ignores_other_channel_perturbation_while_cd_uses_it():
    """CI strategy must be invariant to perturbations in other channels; CD/PRReg must use cross-channel info."""
    panel_a, future = _make_panel(grouped=False, n_days=120)
    panel_b = panel_a.copy()
    # Perturb redeem channel only
    panel_b["redeem"] = panel_b["redeem"] + np.random.default_rng(99).normal(0, 8e7, len(panel_b))

    ci_a, _ = CIPRRegForecaster(CIPRRegConfig(backbone="rlinear", strategy="ci")).predict(panel_a, future)
    ci_b, _ = CIPRRegForecaster(CIPRRegConfig(backbone="rlinear", strategy="ci")).predict(panel_b, future)
    np.testing.assert_allclose(ci_a["purchase"].to_numpy(), ci_b["purchase"].to_numpy(), rtol=0, atol=1e-6)

    pr_a, _ = CIPRRegForecaster(CIPRRegConfig(backbone="linear", strategy="prreg", alpha=5.0)).predict(panel_a, future)
    pr_b, _ = CIPRRegForecaster(CIPRRegConfig(backbone="linear", strategy="prreg", alpha=5.0)).predict(panel_b, future)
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
