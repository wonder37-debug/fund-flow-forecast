"""Unit tests for Stage 6.2 Chronos-2 forecasting module and anti-leakage guarantees."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.chronos2 import (
    Chronos2Config,
    Chronos2Forecaster,
    periodic_median_base,
)


class _DummyChronos2Pipeline:
    """Deterministic lightweight mock matching Chronos2Pipeline.predict_quantiles API."""

    def __init__(self):
        self.last_inputs = None
        self.last_cross_learning = None

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, cross_learning=False):
        self.last_inputs = inputs
        self.last_cross_learning = cross_learning
        q_out, m_out = [], []
        for item in inputs:
            tgt = np.asarray(item["target"], dtype=np.float32)
            if tgt.ndim == 1:
                tgt = tgt[None, :]
            n_ch = tgt.shape[0]
            # Verify covariate lengths align strictly with target history and horizon
            if "past_covariates" in item:
                for k, arr in item["past_covariates"].items():
                    assert len(arr) == tgt.shape[1], f"past_covariate {k} length mismatch"
            if "future_covariates" in item:
                for k, arr in item["future_covariates"].items():
                    assert len(arr) == prediction_length, f"future_covariate {k} length mismatch"
                    assert k in item.get("past_covariates", {}), f"future_covariate {k} missing from past"
            base = np.mean(tgt[:, -7:], axis=1, keepdims=True)
            mean_t = torch.tensor(np.repeat(base, prediction_length, axis=1), dtype=torch.float32)
            q_t = torch.stack(
                [mean_t * (0.95 + 0.1 * q) for q in quantile_levels],
                dim=-1,
            )
            q_out.append(q_t)
            m_out.append(mean_t)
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
        Chronos2Config(mode="multivariate", quantile=-1.0, history_window="recent90"),
    ],
)
def test_chronos2_modes_and_covariate_alignment(cfg: Chronos2Config):
    panel, future = _make_panel(grouped=cfg.grouped)
    pipe = _DummyChronos2Pipeline()
    model = Chronos2Forecaster(pipe, cfg)
    pred, detail = model.predict(panel, future)
    assert pred.index.equals(future)
    assert list(pred.columns) == ["purchase", "redeem"]
    assert np.isfinite(pred.to_numpy()).all()
    assert (pred.to_numpy() >= 0).all()
    assert pipe.last_cross_learning == cfg.cross_learning
    assert detail.index.equals(future)


def test_chronos2_rejects_future_date_leakage():
    panel, future = _make_panel(grouped=False)
    pipe = _DummyChronos2Pipeline()
    model = Chronos2Forecaster(pipe, Chronos2Config(mode="multivariate", use_calendar=True))
    # Overlapping forecast dates with history must raise ValueError
    bad_dates = pd.date_range("2014-06-20", periods=30, freq="D")
    with pytest.raises(ValueError, match="immediately follow cutoff"):
        model.predict(panel, bad_dates)


def test_periodic_median_base_point_in_time():
    panel, future = _make_panel(grouped=False, n_days=140)
    s = panel.xs("all", level="segment")["purchase"]
    from src.data.champion import calendar_inputs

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
        assert meta["model_id"] == "amazon/chronos-2"
