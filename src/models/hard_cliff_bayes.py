"""Stage B: Bayes-Optimal Hard-Cliff Decoder & Smooth Differentiable Hard-Cliff Objective.

Addresses the mismatch between standard MSE/MAE training objectives and the Tianchi
0.3 relative-error hard-cliff evaluation metric:
    score(y_hat, y) = max(0, 1 - |y_hat / y - 1| / 0.3) * 10

Module B1 — Strictly Causal Bayes-Optimal Hard-Cliff Decoder:
    Given point prediction `mu_t` and conditional log-error distribution
    `log(Y_t / mu_t) ~ N(b_t, sigma_t^2)` estimated strictly from historical
    residuals `<= cutoff`, solves via Gauss-Hermite quadrature + bounded 1D
    optimization:
        k*(b_t, sigma_t) = argmax_k E[ max(0, 1 - |k * exp(-Z) - 1| / 0.3) ]
    and outputs `y_hat*_t = mu_t * k*(b_t, sigma_t)`.

Module B2 — Smooth Differentiable Hard-Cliff Custom Objective for LightGBM:
    Optimizes a smooth, twice-differentiable surrogate of the 0.3 hard-cliff loss
    in log-residual space `e = y_hat_log - y_log`, concentrating gradient weight
    inside the scoring band `|exp(e) - 1| <= 0.3` and dampening outlier leverage
    beyond the cliff boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

# 401-point smooth midpoint quadrature over Z ~ N(0, 1) in [-4.5, 4.5]
# Avoids discrete-node kinks from the piecewise-linear cliff objective
_GH_Z = np.linspace(-4.5, 4.5, 401)
_GH_P = np.exp(-0.5 * _GH_Z ** 2)
_GH_P = _GH_P / _GH_P.sum()


def expected_hard_cliff(
    k: float,
    bias: float,
    sigma: float,
    cliff: float = 0.3,
    cliff_type: str = "linear",
) -> float:
    """Expected single-day cliff score (0..10) for y_hat = k * mu, log(Y/mu) ~ N(bias, sigma^2).

    `cliff_type`:
      - "linear": `max(0, 1 - rel / 0.30) * 10`
      - "exp": `10 * exp(-rel / 0.25)` if `rel <= 0.30` else `0` (exact match to `experiments/stage4.py::cliff_points`)
    """
    if sigma <= 1e-6:
        rel = abs(k * np.exp(-bias) - 1.0)
        if cliff_type == "exp":
            return float(10.0 * np.exp(-rel / 0.25) if rel <= cliff else 0.0)
        return float(max(0.0, 1.0 - rel / cliff) * 10.0)
    z = bias + sigma * _GH_Z
    rel = np.abs(k * np.exp(-z) - 1.0)
    if cliff_type == "exp":
        sc = np.where(rel <= cliff, 10.0 * np.exp(-rel / 0.25), 0.0)
    elif cliff_type == "linear":
        sc = np.maximum(0.0, 1.0 - rel / cliff) * 10.0
    else:
        raise ValueError(f"Unknown cliff_type: {cliff_type}")
    return float(np.dot(_GH_P, sc))


def bayes_optimal_cliff_multiplier(
    bias: float = 0.0,
    sigma: float = 0.15,
    cliff: float = 0.3,
    k_bounds: tuple[float, float] = (0.78, 1.22),
    cliff_type: str = "linear",
) -> float:
    """Solve k* = argmax_k E[Cliff(k * mu, Y)] for log(Y / mu) ~ N(bias, sigma^2)."""
    sigma = float(np.clip(sigma, 1e-4, 0.60))
    bias = float(np.clip(bias, -0.25, 0.25))
    lo = max(k_bounds[0], float(np.exp(bias) * 0.80))
    hi = min(k_bounds[1], float(np.exp(bias) * 1.20))
    res = minimize_scalar(
        lambda k: -expected_hard_cliff(k, bias, sigma, cliff=cliff, cliff_type=cliff_type),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-5},
    )
    return float(res.x)


@dataclass(frozen=True)
class BayesDecoderConfig:
    """Configuration for strictly causal conditional error estimation & Bayes decoding."""
    use_bias: bool = False  # False => pure variance-aware shift (bias=0); True => shrunk bias + variance
    cliff_type: str = "linear"  # "linear" or "exp" (exact match to experiments/stage4.py::cliff_points)
    sigma_shrink: float = 12.0  # Empirical Bayes shrinkage of regime sigma toward global sigma
    bias_shrink: float = 25.0  # Strong shrinkage of regime bias toward 0.0
    sigma_scale: float = 1.0  # Optional conservative damping of sigma (1.0 = exact empirical)
    min_hist_days: int = 21


def _regime_tag(cal_df: pd.DataFrame) -> pd.Series:
    """Coarse, low-variance calendar regime tag for conditional error scale estimation."""
    tags = []
    for dt, row in cal_df.iterrows():
        if bool(row.get("is_holiday", False)) or bool(row.get("is_makeup_workday", False)):
            tags.append("special")
        elif int(row["weekday"]) >= 5:
            tags.append("weekend")
        elif dt.day <= 3 or dt.day >= 28:
            tags.append("month_edge")
        else:
            tags.append("workday")
    return pd.Series(tags, index=cal_df.index, name="regime")


def fit_causal_bayes_multipliers(
    hist_daily: pd.DataFrame,
    hist_cal: pd.DataFrame,
    fut_cal: pd.DataFrame,
    cutoff: pd.Timestamp,
    cfg: BayesDecoderConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Estimate per-day Bayes-optimal multipliers (k_purchase, k_redeem) strictly from `hist_daily` (<= cutoff).

    `hist_daily` must have DatetimeIndex (or `report_date` column) <= cutoff and columns
    `purchase`, `redeem`, `purchase_actual`, `redeem_actual`.
    """
    df = hist_daily.copy()
    if "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"])
        df = df.set_index("report_date")
    if len(df) > 0 and df.index.max() > cutoff:
        raise ValueError(f"Future residual rows detected beyond cutoff {cutoff}: max={df.index.max()}")

    fut_reg = _regime_tag(fut_cal)
    horizon = len(fut_cal)
    if len(df) < cfg.min_hist_days:
        # Fallback to mild conservative prior sigma when no earlier fold residuals exist
        k_p = np.full(horizon, bayes_optimal_cliff_multiplier(0.0, 0.14 * cfg.sigma_scale, cliff_type=cfg.cliff_type), dtype=float)
        k_r = np.full(horizon, bayes_optimal_cliff_multiplier(0.0, 0.16 * cfg.sigma_scale, cliff_type=cfg.cliff_type), dtype=float)
        return k_p, k_r, {"n_hist_days": len(df), "fallback": True}

    # Deduplicate overlapping rolling-fold dates by taking mean log-residual per date
    df["log_err_p"] = np.log(np.maximum(df["purchase_actual"], 1.0) / np.maximum(df["purchase"], 1.0))
    df["log_err_r"] = np.log(np.maximum(df["redeem_actual"], 1.0) / np.maximum(df["redeem"], 1.0))
    by_day = df.groupby(level=0)[["log_err_p", "log_err_r"]].mean()
    h_cal = hist_cal.reindex(by_day.index)
    h_reg = _regime_tag(h_cal)

    out_k = {}
    diag: dict[str, Any] = {"n_hist_days": len(by_day), "fallback": False, "regimes": {}}
    for col, key in [("log_err_p", "purchase"), ("log_err_r", "redeem")]:
        vals = by_day[col].clip(-0.65, 0.65)
        # Robust MAD-based global scale
        g_med = float(vals.median())
        g_mad = float(np.median(np.abs(vals - g_med)) * 1.4826)
        g_sig = float(np.clip(g_mad if g_mad > 0.03 else float(vals.std(ddof=1)), 0.06, 0.35))
        g_bias = float(g_med) if cfg.use_bias else 0.0

        reg_params = {}
        for reg in ("workday", "weekend", "month_edge", "special"):
            sub = vals.loc[h_reg == reg]
            n = len(sub)
            if n >= 3:
                r_med = float(sub.median())
                r_mad = float(np.median(np.abs(sub - r_med)) * 1.4826)
                r_sig = float(np.clip(r_mad if r_mad > 0.03 else float(sub.std(ddof=1)), 0.06, 0.40))
                sig = (n * r_sig + cfg.sigma_shrink * g_sig) / (n + cfg.sigma_shrink)
                bias = ((n * r_med) / (n + cfg.bias_shrink)) if cfg.use_bias else 0.0
            else:
                sig = g_sig
                bias = (len(vals) * g_bias / (len(vals) + cfg.bias_shrink)) if cfg.use_bias else 0.0
            k_star = bayes_optimal_cliff_multiplier(bias=bias, sigma=sig * cfg.sigma_scale, cliff_type=cfg.cliff_type)
            reg_params[reg] = {"n": n, "sigma": round(sig, 4), "bias": round(bias, 4), "k_star": round(k_star, 4)}

        diag["regimes"][key] = reg_params
        out_k[key] = np.array([reg_params[r]["k_star"] for r in fut_reg], dtype=float)

    return out_k["purchase"], out_k["redeem"], diag


def smooth_hard_cliff_objective(preds: np.ndarray, train_data) -> tuple[np.ndarray, np.ndarray]:
    """Smooth twice-differentiable LightGBM custom objective approximating 0.3 hard-cliff loss.

    Operates in log-residual space `e = preds - y_true`, where `exp(e) - 1` is the relative error
    and `c = log(1.3) ~= 0.2624` is the cliff boundary:
    - Inside `|e| <= c`: smooth pseudo-Huber L1 slope (`delta=0.03`) matching linear cliff reward,
      plus slight asymmetric penalty against positive overshoot (`exp(e) - 1 > |exp(-e) - 1|`).
    - Beyond `|e| > c`: smooth saturation (redescending Cauchy-like weight) so extreme unforecastable
      outlier days do not distort tree splits away from the high-density scoring band.
    """
    y = train_data.get_label()
    e = preds - y
    delta = 0.035
    c = 0.28  # ~log(1.32)

    # Smooth L1 core: sqrt(e^2 + delta^2) - delta, modulated by redescending weight w(e) = 1 / (1 + (e/c)^4)
    # Asymmetric factor: slight extra weight on over-prediction (exp(e)-1 grows faster than 1-exp(-e))
    asym = np.where(e > 0.0, 1.08, 0.96)
    s = np.sqrt(e * e + delta * delta)
    u = e / c
    w = 1.0 / (1.0 + u ** 4)

    grad = asym * w * (e / s)
    # Strictly positive-definite Hessian floor for LightGBM numerical stability
    hess = np.maximum(asym * w * (delta * delta) / (s ** 3), 0.05)
    return grad, hess


def train_residual_lgbm(
    hist_base_df: pd.DataFrame,
    hist_cal: pd.DataFrame,
    fut_cal: pd.DataFrame,
    target: str,
    loss_mode: str = "l1",
    seed: int = 42,
) -> np.ndarray:
    """Train a strictly point-in-time LightGBM log-residual corrector on top of a base forecast.

    `hist_base_df` contains historical out-of-sample (or causal) `base` and `actual` columns <= cutoff.
    Supports `loss_mode` in {"l2", "l1", "hard_cliff"} under identical features & tree capacity.
    """
    import lightgbm as lgb

    def _feat(cal: pd.DataFrame) -> pd.DataFrame:
        idx = cal.index
        return pd.DataFrame(
            {
                "weekday": cal["weekday"].astype(float),
                "is_workday": cal["is_workday"].astype(float),
                "is_holiday": cal["is_holiday"].astype(float),
                "is_makeup": cal["is_makeup_workday"].astype(float),
                "days_to_hol": cal["days_to_holiday"].clip(-10, 10).astype(float),
                "dom": idx.day.astype(float),
                "is_month_start": (idx.day <= 3).astype(float),
                "is_month_end": (idx.day >= 28).astype(float),
                "sin_dom": np.sin(2.0 * np.pi * idx.day / 31.0),
                "cos_dom": np.cos(2.0 * np.pi * idx.day / 31.0),
            },
            index=idx,
        )

    y_log_res = np.log(
        np.maximum(hist_base_df[f"{target}_actual"].to_numpy(dtype=float), 1.0)
        / np.maximum(hist_base_df[target].to_numpy(dtype=float), 1.0)
    )
    y_log_res = np.clip(y_log_res, -0.50, 0.50)

    X_tr = _feat(hist_cal.reindex(hist_base_df.index))
    X_te = _feat(fut_cal)

    if len(X_tr) < 25:
        return np.ones(len(fut_cal), dtype=float)

    params: dict[str, Any] = {
        "learning_rate": 0.04,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 10,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "seed": seed,
        "verbose": -1,
        "n_jobs": 2,
    }
    dtrain = lgb.Dataset(X_tr, label=y_log_res, free_raw_data=False)
    if loss_mode == "l2":
        params["objective"] = "regression"
        booster = lgb.train(params, dtrain, num_boost_round=40)
    elif loss_mode == "l1":
        params["objective"] = "regression_l1"
        booster = lgb.train(params, dtrain, num_boost_round=40)
    elif loss_mode == "hard_cliff":
        params["objective"] = smooth_hard_cliff_objective
        booster = lgb.train(params, dtrain, num_boost_round=40)
    else:
        raise ValueError(f"Unknown loss_mode: {loss_mode}")

    pred_res = np.clip(booster.predict(X_te), -0.35, 0.35)
    return np.exp(pred_res)
