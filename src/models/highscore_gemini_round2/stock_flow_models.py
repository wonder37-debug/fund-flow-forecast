"""Direction G: Stock-Flow Balance-Turnover Recursive Model (G1) & State-Space Unobserved Components Model (G2)."""
from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_gemini_round2.channel_models import (
    _build_rich_calendar_features,
    _fit_log_huber_channel,
    aggregate_channel_daily,
)

TURNOVER_CHANNELS = ["purchase_bal_amt", "purchase_bank_amt", "consume_amt", "tftobal_amt", "tftocard_amt"]


def predict_g1_stock_flow_turnover(
    ub: pd.DataFrame,
    interest: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> Dict[str, np.ndarray]:
    """Direction G1: Financial Cash-Flow Stock-Flow Turnover Model.

    Enforces exact accounting conservation over the 30-day horizon:
        y_{c,t} = r_{c,t} * B_{t-1}
        share_amt_t = r_{share,t} * B_{t-1}
        P_t = share_amt_t + p_bal_t + p_bank_t
        R_t = consume_t + tftobal_t + tftocard_t
        B_t = B_{t-1} + P_t - R_t

    Because yBalance_t == tBalance_{t-1} holds with 0.0 error on all 427 days and
    channel turnover rates (p_bank/B, tftocard/B, transfer/B) are much more stationary
    across Apr-Aug than raw RMB levels, recursive stock-flow simulation captures
    fund-pool feedback naturally.
    """
    ch_daily = aggregate_channel_daily(ub, cutoff)
    hist = ch_daily.loc[(ch_daily.index >= pd.Timestamp("2014-04-01")) & (ch_daily.index <= cutoff)].copy()

    # Predict daily yield rate r_share_t (per 1 unit of yBalance)
    implied_y = (hist["share_amt"] / hist["yBalance"].replace(0, np.nan)).dropna()
    r_share_0 = float(implied_y.iloc[-14:].median())
    if len(implied_y) >= 28:
        r_prev = float(implied_y.iloc[-28:-14].median())
        y_decay = float(np.clip((r_share_0 / max(r_prev, 1e-9)) ** (1.0 / 14.0), 0.997, 1.001))
    else:
        y_decay = 1.0

    # Predict each active channel's turnover rate r_{c,t} = Y_{c,t} / yBalance_t
    rate_preds: Dict[str, np.ndarray] = {}
    for col in TURNOVER_CHANNELS:
        rate_s = (hist[col] / hist["yBalance"].replace(0, np.nan)).ffill().bfill()
        # Scale by 1e6 for numerical stability in log-Huber, then rescale back
        hl = 35.0 if col == "consume_amt" else (45.0 if col == "tftobal_amt" else 65.0)
        r_hat_scaled, _ = _fit_log_huber_channel(
            rate_s * 1e6,
            cutoff,
            pred_dates,
            halflife=hl,
            alpha=0.8,
            include_damped_trend=(col == "consume_amt"),
        )
        rate_preds[col] = r_hat_scaled / 1e6

    # Recursive stock-flow rollout starting from exact tBalance at cutoff
    cur_B = float(hist["tBalance"].iloc[-1])
    cur_r_share = r_share_0
    n_h = len(pred_dates)
    ch_out: Dict[str, np.ndarray] = {c: np.zeros(n_h, dtype=float) for c in ["share_amt"] + TURNOVER_CHANNELS}
    b_path = np.zeros(n_h, dtype=float)

    for i in range(n_h):
        cur_r_share *= y_decay
        ch_out["share_amt"][i] = max(cur_B * cur_r_share, 1.0)
        for col in TURNOVER_CHANNELS:
            ch_out[col][i] = max(cur_B * rate_preds[col][i], 1.0)
        p_t = ch_out["share_amt"][i] + ch_out["purchase_bal_amt"][i] + ch_out["purchase_bank_amt"][i]
        r_t = ch_out["consume_amt"][i] + ch_out["tftobal_amt"][i] + ch_out["tftocard_amt"][i]
        cur_B = max(cur_B + p_t - r_t, 1.0)
        b_path[i] = cur_B

    p_total = ch_out["share_amt"] + ch_out["purchase_bal_amt"] + ch_out["purchase_bank_amt"]
    r_raw = ch_out["consume_amt"] + ch_out["tftobal_amt"] + ch_out["tftocard_amt"]
    daily_pr = pd.DataFrame(
        {P_COL: ch_daily["total_purchase_amt"], R_COL: ch_daily["total_redeem_amt"]},
        index=ch_daily.index,
    )
    r_total = apply_causal_weekday_holiday_calibration_r(
        daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_raw
    )
    return {
        **ch_out,
        "total_purchase": p_total,
        "total_redeem": r_total,
        "balance_path": b_path,
    }


def predict_g2_state_space_ucm(
    daily: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Direction G2: Local-Level State-Space Unobserved Components Model (Kalman filter) on log(Y).

    Uses local level + deterministic 7-day seasonal + holiday/month-end exogenous regressors.
    Strictly causal (<= cutoff).
    """
    hist = daily.loc[(daily.index >= pd.Timestamp("2014-04-01")) & (daily.index <= cutoff)].copy()
    all_dates = hist.index.union(pred_dates)
    feats = _build_rich_calendar_features(all_dates)
    exog_cols = ["is_holiday", "is_pre_holiday", "is_post_holiday", "is_makeup_workday", "is_month_start_3", "is_month_end_3"]
    exog_tr = feats.loc[hist.index, exog_cols].to_numpy(dtype=float)
    exog_te = feats.loc[pred_dates, exog_cols].to_numpy(dtype=float)

    out = {}
    for col in [P_COL, R_COL]:
        y_log = np.log(np.maximum(hist[col].to_numpy(dtype=float), 1.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mod = UnobservedComponents(
                    y_log,
                    level="local level",
                    seasonal=7,
                    stochastic_seasonal=False,
                    exog=exog_tr,
                )
                res = mod.fit(disp=False, maxiter=200)
                fc = res.get_forecast(steps=len(pred_dates), exog=exog_te).predicted_mean
                # Small smearing correction
                resid = y_log - res.fittedvalues
                lo, hi = np.quantile(resid[7:], [0.05, 0.95])
                smear = float(np.mean(np.exp(np.clip(resid[7:], lo, hi))))
                pred = np.exp(np.asarray(fc, dtype=float)) * smear
            except Exception:
                pred, _ = _fit_log_huber_channel(hist[col], cutoff, pred_dates, halflife=60.0)
        out[col] = np.maximum(pred, 1.0)

    out[R_COL] = apply_causal_weekday_holiday_calibration_r(
        daily.loc[:cutoff], cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=out[R_COL]
    )
    return pd.DataFrame(out, index=pred_dates)
