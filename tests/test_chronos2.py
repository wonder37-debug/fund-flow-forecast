"""Unit tests for Stage 6.2 Chronos-2 forecasting module and anti-leakage guarantees.

Runs cleanly without requiring `torch` or `chronos-forecasting` installed in CI.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.reference import calendar_inputs
from src.models.chronos2 import (
    MODEL_ID,
    MODEL_REVISION,
    Chronos2Config,
    Chronos2Forecaster,
    champion_consistent_base,
    periodic_median_base,
)


class _DummyChronos2Pipeline:
    """Deterministic torch-free mock matching Chronos2Pipeline.predict_quantiles API."""

    def __init__(self, skewed: bool = False):
        self.skewed = skewed
        self.last_inputs = None
        self.last_cross_learning = None
        self.last_quantile_levels = None

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, cross_learning=False):
        self.last_inputs = inputs
        self.last_cross_learning = cross_learning
        self.last_quantile_levels = list(quantile_levels)
        q_out, m_out = [], []
        for item in inputs:
            tgt = np.asarray(item["target"], dtype=np.float32)
            if tgt.ndim == 1:
                tgt = tgt[None, :]
            if "past_covariates" in item:
                for k, arr in item["past_covariates"].items():
                    assert len(arr) == tgt.shape[1], f"past_covariate {k} length mismatch"
                    assert np.isfinite(arr).all(), f"past_covariate {k} contains non-finite values"
            if "future_covariates" in item:
                for k, arr in item["future_covariates"].items():
                    assert len(arr) == prediction_length, f"future_covariate {k} length mismatch"
                    assert k in item.get("past_covariates", {}), f"future_covariate {k} missing from past"
            base = np.mean(tgt[:, -7:], axis=1, keepdims=True)
            median_arr = np.repeat(base, prediction_length, axis=1)
            # Construct skewed distribution when requested so true mean != median
            if self.skewed:
                q_slices = [median_arr * (0.85 + 0.6 * (q ** 2)) for q in quantile_levels]
            else:
                q_slices = [median_arr * (0.95 + 0.1 * q) for q in quantile_levels]
            q_arr = np.stack(q_slices, axis=-1)
            q_out.append(q_arr)
            m_out.append(median_arr)  # Mirrors Chronos-2 returning median as 2nd output
        return q_out, m_out


def _make_panel(grouped: bool = False, n_days: int = 120) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    dates = pd.date_range("2014-03-01", periods=n_days, freq="D")
    future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=30, freq="D")
    segs = ["small", "large"] if grouped else ["all"]
    rows = []
    rng = np.random.default_rng(7)
    for seg in segs:
        mult = 0.6 if seg == "small" else (0.4 if seg == "large" else 1.0)
        for d in dates:
            p = float(mult * (2.5e8 + rng.normal(0, 2e7)))
            c = float(mult * (0.6e8 + rng.normal(0, 5e6)))
            t = float(mult * (1.9e8 + rng.normal(0, 2e7)))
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


def _make_macro(start: str = "2014-03-01", periods: int = 180) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="D")
    df = pd.DataFrame(
        {
            "mfd_7daily_yield": np.linspace(4.5, 4.1, periods),
            "Interest_O_N": np.linspace(2.8, 3.2, periods),
            "Interest_1_W": np.linspace(3.5, 3.9, periods),
        },
        index=dates,
    )
    # Introduce realistic weekend gaps in Shibor
    df.loc[df.index.weekday >= 5, ["Interest_O_N", "Interest_1_W"]] = np.nan
    return df


@pytest.mark.parametrize(
    "cfg",
    [
        Chronos2Config(mode="univariate"),
        Chronos2Config(mode="multivariate", use_calendar=True, use_business=True),
        Chronos2Config(mode="split_redeem", use_calendar=True),
        Chronos2Config(mode="multivariate", grouped=True, use_calendar=True, cross_learning=True),
        Chronos2Config(mode="multivariate", per_capita=True, use_calendar=True),
        Chronos2Config(mode="multivariate", use_calendar=True, transform="log"),
        Chronos2Config(mode="multivariate", use_calendar=True, transform="resid_periodic"),
        Chronos2Config(mode="multivariate", use_calendar=True, transform="resid_champion"),
        Chronos2Config(mode="multivariate", point_method="expected_mean", history_window="recent90"),
    ],
)
def test_chronos2_modes_and_covariate_alignment(cfg: Chronos2Config):
    panel, future = _make_panel(grouped=cfg.grouped)
    pipe = _DummyChronos2Pipeline()
    model = Chronos2Forecaster(pipe, cfg, macro_df=_make_macro())
    pred, detail = model.predict(panel, future)
    assert pred.index.equals(future)
    assert list(pred.columns) == ["purchase", "redeem"]
    assert np.isfinite(pred.to_numpy()).all()
    assert (pred.to_numpy() >= 0).all()
    assert pipe.last_cross_learning == cfg.cross_learning
    assert detail.index.equals(future)


def test_chronos2_rejects_future_date_leakage():
    panel, _ = _make_panel(grouped=False)
    pipe = _DummyChronos2Pipeline()
    model = Chronos2Forecaster(pipe, Chronos2Config(mode="multivariate", use_calendar=True))
    bad_dates = pd.date_range("2014-06-20", periods=30, freq="D")
    with pytest.raises(ValueError, match="immediately follow cutoff"):
        model.predict(panel, bad_dates)


def test_macro_covariates_invariant_to_post_cutoff_perturbation():
    """Perturbing macro data strictly after cutoff must have zero effect on past covariates or predictions."""
    panel, future = _make_panel(grouped=False, n_days=120)
    cutoff = panel.index.get_level_values("report_date").max()

    macro_clean = _make_macro("2014-03-01", periods=180)
    # Also test leading missingness on first day to ensure no backward fill across cutoff
    macro_clean.iloc[0, :] = np.nan

    macro_perturbed = macro_clean.copy()
    post_mask = macro_perturbed.index > cutoff
    assert post_mask.any()
    macro_perturbed.loc[post_mask, :] = macro_perturbed.loc[post_mask, :].fillna(1.0) * 1000.0 + 99999.0

    cfg = Chronos2Config(mode="multivariate", use_calendar=True, use_macro=True)
    pipe_a, pipe_b = _DummyChronos2Pipeline(), _DummyChronos2Pipeline()
    pred_a, _ = Chronos2Forecaster(pipe_a, cfg, macro_df=macro_clean).predict(panel, future)
    pred_b, _ = Chronos2Forecaster(pipe_b, cfg, macro_df=macro_perturbed).predict(panel, future)

    np.testing.assert_array_equal(pred_a.to_numpy(), pred_b.to_numpy())
    for k in pipe_a.last_inputs[0]["past_covariates"]:
        np.testing.assert_array_equal(
            pipe_a.last_inputs[0]["past_covariates"][k],
            pipe_b.last_inputs[0]["past_covariates"][k],
        )


def test_expected_mean_differs_from_median_on_skewed_distribution():
    """True expected-value decoding via quantile integration must differ from q=0.50 on skewed outputs."""
    panel, future = _make_panel(grouped=False, n_days=90)
    pipe_med = _DummyChronos2Pipeline(skewed=True)
    pipe_mean = _DummyChronos2Pipeline(skewed=True)

    pred_med, _ = Chronos2Forecaster(
        pipe_med, Chronos2Config(mode="multivariate", quantile=0.50, point_method="quantile")
    ).predict(panel, future)
    pred_mean, _ = Chronos2Forecaster(
        pipe_mean, Chronos2Config(mode="multivariate", point_method="expected_mean")
    ).predict(panel, future)

    assert len(pipe_mean.last_quantile_levels) == 21
    assert not np.allclose(pred_med.to_numpy(), pred_mean.to_numpy())
    # For right-skewed q^2 distribution, E[Y] > median(Y)
    assert (pred_mean.to_numpy() > pred_med.to_numpy()).all()


def test_champion_consistent_base_history_and_future():
    panel, future = _make_panel(grouped=False, n_days=140)
    s = panel.xs("all", level="segment")["purchase"]
    hc, fc = calendar_inputs(panel, future)
    hb, fb = champion_consistent_base(s, hc, fc, s.index, grouped=False)
    assert hb.index.equals(s.index)
    assert fb.index.equals(future)
    assert (hb > 0).all() and (fb > 0).all()
    assert np.isfinite(hb.to_numpy()).all() and np.isfinite(fb.to_numpy()).all()


def test_periodic_median_base_point_in_time():
    panel, future = _make_panel(grouped=False, n_days=140)
    s = panel.xs("all", level="segment")["purchase"]
    hc, fc = calendar_inputs(panel, future)
    hb, fb = periodic_median_base(s, hc, fc)
    assert hb.index.equals(s.index)
    assert fb.index.equals(future)
    assert (hb > 0).all() and (fb > 0).all()


def test_saved_chronos2_artifacts_if_present():
    root = Path(__file__).resolve().parents[1]
    sub = root / "results/submissions/chronos2/best.csv"
    cfg_path = root / "results/metrics/chronos2/best_config.json"
    if sub.exists() and cfg_path.exists():
        df = pd.read_csv(sub, header=None, names=["date", "purchase", "redeem"])
        assert len(df) == 30
        assert df["date"].iloc[0] == 20140901 and df["date"].iloc[-1] == 20140930
        assert (df["purchase"] > 0).all() and (df["redeem"] > 0).all()
        meta = json.loads(cfg_path.read_text())
        assert meta["model_id"] == MODEL_ID
        assert meta.get("model_revision") == MODEL_REVISION
