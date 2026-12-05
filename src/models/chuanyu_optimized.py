"""Optimized Chuanyu-family models with strictly causal periodic rates,
trend-cycle separation, log-space/robust regression, and target-specific fusion.

All feature and target statistics strictly mask out labels > cutoff before any
computation, guaranteeing zero future-label leakage across all 11 backtest folds
and September 2014 deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    QuantileRegressor,
    Ridge,
)
from sklearn.preprocessing import StandardScaler

from src.models.chuanyu_reconstructed import (
    P_COL,
    PURCHASE_FEATURES_24,
    R_COL,
    REDEEM_FEATURES_19,
    build_chuanyu_features,
)

PURCHASE_FEATURES_24_CLEAN: tuple[str, ...] = tuple(
    c + "_clean" if c in ("purchase_weekdayrate", "redeem_dayrate") else c
    for c in PURCHASE_FEATURES_24
)
REDEEM_FEATURES_19_CLEAN: tuple[str, ...] = tuple(
    c + "_clean" if c in ("purchase_weekdayrate", "redeem_dayrate") else c
    for c in REDEEM_FEATURES_19
)
PURCHASE_FEATURES_17_PRUNED: tuple[str, ...] = tuple(
    c for c in PURCHASE_FEATURES_24 if not c.startswith("weekday_onehot_")
)
REDEEM_FEATURES_18_PRUNED: tuple[str, ...] = tuple(
    c for c in REDEEM_FEATURES_19 if c != "is_secday_of_month"
)


@dataclass(frozen=True)
class TargetSpec:
    """Per-target modeling specification."""

    features: tuple[str, ...]
    model_type: str = "log_ridge"  # ols, ridge, lasso, enet, huber, quantile, wls_ridge, log_ols, log_ridge, log_huber, log_quantile, smooth_cliff, rel_l1, tukey_cliff
    alpha: float = 15.0
    epsilon: float = 1.35
    quantile: float = 0.50
    l1_ratio: float = 0.50
    weight_mode: str = "none"  # none, inv_y, inv_y2
    time_decay_halflife: float | None = None
    detrend_mode: str = "none"  # none, ewma28, ewma42, roll28_mean, roll28_median
    detrend_damp: float = 0.70
    use_clean_rates: bool = False
    tau: float = 0.04


@dataclass(frozen=True)
class ChuanyuOptConfig:
    """Full configuration for an optimized Chuanyu-family model."""

    name: str
    purchase: TargetSpec
    redeem: TargetSpec
    feature_start: str = "2014-03-31"
    train_start: str = "2014-04-01"
    rolling_train_days: int | None = None
    k_wd: float = 5.0
    k_day: float = 3.0


def build_clean_causal_chuanyu_features(
    daily_df: pd.DataFrame,
    *,
    feature_start: str = "2014-03-31",
    cutoff: str | pd.Timestamp = "2014-08-31",
    horizon_end: str | pd.Timestamp = "2014-10-14",
    k_wd: float = 5.0,
    k_day: float = 3.0,
) -> pd.DataFrame:
    """Extend Chuanyu features with strictly causal Empirical-Bayes shrunk periodic rates.

    Fixes two baseline quirks without altering the baseline module:
    1. Eliminates the April 2014 `denom = hist["month"].nunique() - 1 == 0` edge case.
    2. Eliminates within-training-set median lookahead by computing each day's
       weekday and day-of-month rates using ONLY observations strictly before that
       day (and <= cutoff), shrunk toward 1.0 when sample counts are small.
    """
    d = build_chuanyu_features(
        daily_df,
        feature_start=feature_start,
        cutoff=cutoff,
        horizon_end=horizon_end,
    )
    cutoff_ts = pd.Timestamp(cutoff)
    idx = d.index
    cutoff_pos = int(np.searchsorted(idx, cutoff_ts, side="right"))
    wds = d["weekday"].to_numpy(dtype=int)
    days = d["day"].to_numpy(dtype=int)

    for col, pre in [(P_COL, "purchase"), (R_COL, "redeem")]:
        vals = d[col].to_numpy(dtype=float)
        wd_rates = np.ones(len(d), dtype=float)
        day_rates = np.ones(len(d), dtype=float)

        for i in range(len(d)):
            hist_end = min(i, cutoff_pos)
            if hist_end < 7:
                continue
            hy = vals[:hist_end]
            valid = ~np.isnan(hy)
            if int(valid.sum()) < 7:
                continue
            hy = hy[valid]
            hwd = wds[:hist_end][valid]
            hday = days[:hist_end][valid]
            gmean = float(hy.mean())
            if gmean <= 0.0:
                continue

            # Empirical-Bayes shrunk weekday rate
            m_wd = hwd == wds[i]
            n_wd = int(m_wd.sum())
            wd_r = (n_wd * (float(hy[m_wd].mean()) / gmean) + k_wd * 1.0) / (n_wd + k_wd) if n_wd > 0 else 1.0
            wd_rates[i] = wd_r

            # Empirical-Bayes shrunk day-of-month residual rate (deseasonalized by weekday)
            wd_means = {w: float(hy[hwd == w].mean()) / gmean for w in range(7) if (hwd == w).any()}
            expected_wd = np.array([wd_means.get(int(w), 1.0) for w in hwd], dtype=float)
            deseas = (hy / gmean) / np.maximum(expected_wd, 0.2)
            m_day = hday == days[i]
            n_day = int(m_day.sum())
            day_r = (n_day * float(deseas[m_day].mean()) + k_day * 1.0) / (n_day + k_day) if n_day > 0 else 1.0
            day_rates[i] = wd_r * day_r

        d[pre + "_weekdayrate_clean"] = wd_rates
        d[pre + "_dayrate_clean"] = day_rates

    return d


def _compute_causal_levels(
    y_series: pd.Series, mode: str, damp: float
) -> tuple[np.ndarray, float]:
    """Compute strictly causal base level L_t (using <= t-1) for train and L_cutoff for test."""
    if mode == "none":
        return np.ones(len(y_series), dtype=float), 1.0

    if mode == "ewma28":
        raw_lvl = y_series.ewm(halflife=28, min_periods=1).mean()
    elif mode == "ewma42":
        raw_lvl = y_series.ewm(halflife=42, min_periods=1).mean()
    elif mode == "roll28_mean":
        raw_lvl = y_series.rolling(28, min_periods=7).mean().fillna(y_series.expanding().mean())
    elif mode == "roll28_median":
        raw_lvl = y_series.rolling(28, min_periods=7).median().fillna(y_series.expanding().median())
    else:
        raise ValueError(f"Unknown detrend_mode: {mode}")

    exp_lvl = y_series.expanding().mean()
    L_tr = (
        damp * raw_lvl.shift(1).fillna(y_series.iloc[0]).to_numpy(dtype=float)
        + (1.0 - damp) * exp_lvl.shift(1).fillna(y_series.iloc[0]).to_numpy(dtype=float)
    )
    L_te = damp * float(raw_lvl.iloc[-1]) + (1.0 - damp) * float(exp_lvl.iloc[-1])
    return np.maximum(L_tr, 1.0), max(L_te, 1.0)


def _fit_predict_single_target(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    col: str,
    cutoff_ts: pd.Timestamp,
    spec: TargetSpec,
) -> np.ndarray:
    """Fit and predict one target strictly from training data <= cutoff."""
    X_tr_raw = tr[list(spec.features)].astype(float).to_numpy()
    X_te_raw = te[list(spec.features)].astype(float).to_numpy()
    y_raw = tr[col].to_numpy(dtype=float)
    y_series = pd.Series(y_raw, index=tr.index)

    L_tr, L_te = _compute_causal_levels(y_series, spec.detrend_mode, spec.detrend_damp)
    y_norm = y_raw / L_tr

    # Sample weights (relative-error weighting and/or exponential time decay)
    sw = np.ones(len(y_raw), dtype=float)
    if spec.weight_mode == "inv_y":
        sw *= np.median(y_norm) / np.maximum(y_norm, 1e-6)
    elif spec.weight_mode == "inv_y2":
        sw *= (np.median(y_norm) / np.maximum(y_norm, 1e-6)) ** 2
    if spec.time_decay_halflife is not None:
        age = (cutoff_ts - tr.index).days.to_numpy(dtype=float)
        sw *= np.exp(-np.log(2.0) * age / spec.time_decay_halflife)
    use_sw = spec.weight_mode != "none" or spec.time_decay_halflife is not None

    mt = spec.model_type
    if mt == "ols" and not use_sw and spec.detrend_mode == "none":
        m = LinearRegression().fit(X_tr_raw, y_raw)
        return np.maximum(m.predict(X_te_raw), 1.0)

    sc = StandardScaler()
    Xs = sc.fit_transform(X_tr_raw)
    Xts = sc.transform(X_te_raw)

    if mt.startswith("log_"):
        ly = np.log(np.maximum(y_norm, 1e-9))
        sub = mt[4:]
        if sub == "ols":
            m = LinearRegression().fit(Xs, ly, sample_weight=sw if use_sw else None)
        elif sub == "ridge":
            m = Ridge(alpha=spec.alpha).fit(Xs, ly, sample_weight=sw if use_sw else None)
        elif sub == "huber":
            m = HuberRegressor(epsilon=spec.epsilon, alpha=spec.alpha, max_iter=2000).fit(
                Xs, ly, sample_weight=sw if use_sw else None
            )
        elif sub == "quantile":
            m = QuantileRegressor(quantile=spec.quantile, alpha=spec.alpha, solver="highs").fit(
                Xs, ly, sample_weight=sw if use_sw else None
            )
        else:
            raise ValueError(f"Unknown log model_type: {mt}")
        return np.maximum(L_te * np.exp(np.clip(m.predict(Xts), -10.0, 25.0)), 1.0)

    if mt in {"smooth_cliff", "rel_l1", "tukey_cliff"}:
        init_m = Ridge(alpha=15.0).fit(Xs, np.log(np.maximum(y_norm, 1e-9)))
        w0 = np.concatenate([[init_m.intercept_], init_m.coef_])
        X1 = np.column_stack([np.ones(len(Xs)), Xs])
        Xt1 = np.column_stack([np.ones(len(Xts)), Xts])

        def obj(w: np.ndarray) -> float:
            pred = np.exp(np.clip(X1 @ w, -10.0, 25.0))
            rel_e = np.abs(pred - y_norm) / np.maximum(y_norm, 1e-9)
            reg = spec.alpha * float(np.sum(w[1:] ** 2))
            if mt == "rel_l1":
                return float(np.mean(rel_e) + reg)
            if mt == "smooth_cliff":
                z = np.clip((0.30 - rel_e) / spec.tau, -30.0, 30.0)
                sig = 1.0 / (1.0 + np.exp(-z))
                return float(-np.mean(np.exp(-rel_e / 0.25) * sig) + reg)
            u = np.minimum(rel_e / 0.30, 1.0)
            return float(np.mean(1.0 - (1.0 - u ** 2) ** 3) + reg)

        res = minimize(obj, w0, method="BFGS", options={"maxiter": 300})
        return np.maximum(L_te * np.exp(np.clip(Xt1 @ res.x, -10.0, 25.0)), 1.0)

    # Linear-space models (scale y by 1e8 when detrend_mode == 'none' for numerical stability)
    scale = 1e8 if spec.detrend_mode == "none" else 1.0
    ys = y_norm / scale
    if mt == "ols":
        m = LinearRegression().fit(Xs, ys, sample_weight=sw if use_sw else None)
    elif mt in {"ridge", "wls_ridge"}:
        m = Ridge(alpha=spec.alpha).fit(Xs, ys, sample_weight=sw if use_sw else None)
    elif mt == "lasso":
        m = Lasso(alpha=spec.alpha / scale, max_iter=10000).fit(Xs, ys, sample_weight=sw if use_sw else None)
    elif mt == "enet":
        m = ElasticNet(alpha=spec.alpha, l1_ratio=spec.l1_ratio, max_iter=10000).fit(
            Xs, ys, sample_weight=sw if use_sw else None
        )
    elif mt == "huber":
        m = HuberRegressor(epsilon=spec.epsilon, alpha=spec.alpha, max_iter=2000).fit(
            Xs, ys, sample_weight=sw if use_sw else None
        )
    elif mt == "quantile":
        m = QuantileRegressor(quantile=spec.quantile, alpha=spec.alpha, solver="highs").fit(
            Xs, ys, sample_weight=sw if use_sw else None
        )
    else:
        raise ValueError(f"Unknown model_type: {mt}")

    return np.maximum(L_te * m.predict(Xts) * scale, 1.0)


def predict_chuanyu_opt_window(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    config: ChuanyuOptConfig,
) -> pd.DataFrame:
    """Fit an optimized Chuanyu-family model strictly <= cutoff and predict `pred_dates`."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    need_clean = config.purchase.use_clean_rates or config.redeem.use_clean_rates
    hend = max(pred_idx.max(), pd.Timestamp("2014-10-14"))

    if need_clean:
        d = build_clean_causal_chuanyu_features(
            daily_df,
            feature_start=config.feature_start,
            cutoff=cutoff_ts,
            horizon_end=hend,
            k_wd=config.k_wd,
            k_day=config.k_day,
        )
    else:
        d = build_chuanyu_features(
            daily_df,
            feature_start=config.feature_start,
            cutoff=cutoff_ts,
            horizon_end=hend,
        )

    eff_start = pd.Timestamp(config.train_start)
    if config.rolling_train_days is not None:
        eff_start = max(eff_start, cutoff_ts - pd.Timedelta(days=config.rolling_train_days - 1))

    tr = d.loc[eff_start:cutoff_ts].dropna(subset=[P_COL, R_COL])
    te = d.loc[pred_idx]

    p_pred = _fit_predict_single_target(tr, te, P_COL, cutoff_ts, config.purchase)
    r_pred = _fit_predict_single_target(tr, te, R_COL, cutoff_ts, config.redeem)
    return pd.DataFrame({"report_date": pred_idx, P_COL: p_pred, R_COL: r_pred})


def blend_target_arrays(
    components: dict[str, np.ndarray],
    weights: dict[str, float],
    *,
    mode: str = "arithmetic",
) -> np.ndarray:
    """Blend aligned non-negative prediction arrays with convex weights."""
    total_w = sum(weights.values())
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {total_w}")
    if any(w < -1e-9 for w in weights.values()):
        raise ValueError(f"Weights must be non-negative: {weights}")

    if mode == "arithmetic":
        out = np.zeros_like(next(iter(components.values())), dtype=float)
        for k, w in weights.items():
            if w != 0.0:
                out += w * np.asarray(components[k], dtype=float)
        return np.maximum(out, 1.0)
    if mode == "geometric":
        log_out = np.zeros_like(next(iter(components.values())), dtype=float)
        for k, w in weights.items():
            if w != 0.0:
                log_out += w * np.log(np.maximum(np.asarray(components[k], dtype=float), 1.0))
        return np.exp(log_out)
    raise ValueError(f"Unknown blend mode: {mode}")
