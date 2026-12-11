"""Routes B2 & B3: Business channel accounting decomposition and causal user-behavior segmentation.

Route B2 (Business Decomposition & Channel-Level Forecasting):
- Exact accounting identities verified on 2,840,421-row raw `user_balance_table.csv`:
  * `total_purchase_amt == share_amt + purchase_bal_amt + purchase_bank_amt` (max err = 0)
  * `total_redeem_amt == consume_amt + transfer_amt == consume_amt + tftobal_amt + tftocard_amt` (max err = 0)
- Models:
  1. `predict_b2_consume_transfer_huber_r`: 2-channel Redeem (`consume_amt + transfer_amt`) with
     CP-Huber on each channel + optional WHC reconciliation.
  2. `predict_b2_six_channel_huber`: 6-channel accounting identity CP-Huber, with deterministic
     yield-rate `share_amt` recursion (`yBalance * daily_yield / 10000`) and optional proportional
     reconciliation to an aggregate anchor.

Route B3 (User Behavior Segmentation, strictly causal <= cutoff):
- Models:
  1. `predict_b3_big_small_50k_huber`: Top-4 Defense PPT Big/Small user split (`max_redeem >= 5,000,000`
     fen strictly using records `<= cutoff`), forecasting each cohort independently with CP-Huber.
  2. `predict_b3_per_capita_huber`: Top-4 Defense PPT per-capita decomposition `Y_t = N_t * A_t`
     using `observed_users` / `purchase_users` / `redeem_users` from `daily_activity.csv` or raw data.
  3. `predict_b3_freq_cohorts_huber`: Causal 60-day transaction-frequency cohorts
     (`high >= 10d`, `mid 3..9d`, `low < 3d` strictly `<= cutoff`), forecasting each cohort with CP-Huber.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models.cahe_purchase_huber import fit_huber
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import (
    P_COL,
    PURCHASE_FEATURES_24,
    R_COL,
    REDEEM_FEATURES_19,
    build_chuanyu_features,
)

PURCHASE_CHANNELS: tuple[str, ...] = ("share_amt", "purchase_bal_amt", "purchase_bank_amt")
REDEEM_CHANNELS_3: tuple[str, ...] = ("consume_amt", "tftobal_amt", "tftocard_amt")
REDEEM_CHANNELS_2: tuple[str, ...] = ("consume_amt", "transfer_amt")


def aggregate_raw_channels_and_cohorts(
    raw_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw `user_balance_table.csv` and `mfd_day_share_interest.csv`, returning:
    1. `channel_daily`: 427-day DataFrame indexed by `report_date` with exact channel sums & `mfd_daily_yield`.
    2. `raw_ub`: minimal user-date DataFrame (`user_id`, `report_date`, `total_purchase_amt`, `total_redeem_amt`)
       for strictly causal per-cutoff Route B3 user segmentation.
    """
    raw_path = Path(raw_dir)
    ub = pd.read_csv(
        raw_path / "user_balance_table.csv",
        usecols=[
            "user_id", "report_date", "tBalance", "yBalance",
            "total_purchase_amt", "direct_purchase_amt", "purchase_bal_amt", "purchase_bank_amt",
            "total_redeem_amt", "consume_amt", "transfer_amt", "tftobal_amt", "tftocard_amt", "share_amt",
        ],
    )
    ub["report_date"] = pd.to_datetime(ub["report_date"].astype(str), format="%Y%m%d")

    ch = ub.groupby("report_date")[[
        "tBalance", "yBalance",
        "total_purchase_amt", "direct_purchase_amt", "purchase_bal_amt", "purchase_bank_amt", "share_amt",
        "total_redeem_amt", "consume_amt", "transfer_amt", "tftobal_amt", "tftocard_amt",
    ]].sum().sort_index()
    ch["observed_users"] = ub.groupby("report_date")["user_id"].nunique()
    ch["purchase_users"] = ub.loc[ub["total_purchase_amt"] > 0].groupby("report_date")["user_id"].nunique()
    ch["redeem_users"] = ub.loc[ub["total_redeem_amt"] > 0].groupby("report_date")["user_id"].nunique()

    yield_path = raw_path / "mfd_day_share_interest.csv"
    if yield_path.exists():
        yf = pd.read_csv(yield_path)
        yf["report_date"] = pd.to_datetime(yf["mfd_date"].astype(str), format="%Y%m%d")
        yf = yf.set_index("report_date").sort_index()
        ch["mfd_daily_yield"] = yf["mfd_daily_yield"].reindex(ch.index).ffill().bfill()

    raw_min = ub[["user_id", "report_date", "total_purchase_amt", "total_redeem_amt"]].copy()
    return ch, raw_min


def _fit_huber_series(
    daily_df: pd.DataFrame,
    target_series: pd.Series,
    *,
    feats: list[str],
    cutoff: pd.Timestamp,
    pred_idx: pd.DatetimeIndex,
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Fit fixed-scale Huber IRLS on a single channel/cohort series using CP features."""
    d = build_chuanyu_features(
        daily_df,
        cutoff=cutoff,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
    )
    d["_y"] = target_series.reindex(d.index)
    d.loc[d.index > cutoff, "_y"] = np.nan
    tr = d.loc[train_start:cutoff].dropna(subset=["_y"])
    te = d.loc[pred_idx]
    x_tr = tr[feats].to_numpy(dtype=float)
    y_tr = tr["_y"].to_numpy(dtype=float)
    x_te = te[feats].to_numpy(dtype=float)
    ols = LinearRegression().fit(x_tr, y_tr)
    fit = fit_huber(x_tr, y_tr, ols)
    pred = fit.predict(x_te) if fit.coef is not None else ols.predict(x_te)
    return np.maximum(pred, 0.0)


def predict_b2_consume_transfer_huber_r(
    channel_daily: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-04-01",
    apply_whc: bool = True,
) -> pd.DataFrame:
    """Route B2-A: 2-channel Redeem (`consume_amt` + `transfer_amt`) modeled with CP-Huber."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hist = channel_daily.loc[:cutoff_ts]

    c_pred = _fit_huber_series(
        hist, hist["consume_amt"], feats=list(REDEEM_FEATURES_19),
        cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    t_pred = _fit_huber_series(
        hist, hist["transfer_amt"], feats=list(REDEEM_FEATURES_19),
        cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    r_sum = np.maximum(c_pred + t_pred, 1.0)
    if apply_whc:
        r_sum = apply_causal_weekday_holiday_calibration_r(
            hist, cutoff=cutoff_ts, pred_dates=pred_idx, base_redeem_pred=r_sum
        )
    return pd.DataFrame(
        {"consume_pred": c_pred, "transfer_pred": t_pred, R_COL: r_sum},
        index=pred_idx,
    )


def predict_b2_six_channel_huber(
    channel_daily: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-04-01",
    apply_whc: bool = True,
) -> pd.DataFrame:
    """Route B2-B: Full 6-channel accounting identity CP-Huber decomposition.

    - `share_amt`: deterministic daily yield recursion using last observed `yBalance` & `mfd_daily_yield`
      (strictly `<= cutoff`), with causal empirical ratio calibration `share_amt / (yBalance * yield / 1e4)`.
    - `purchase_bal_amt`, `purchase_bank_amt`: CP-Huber on `PURCHASE_FEATURES_24`.
    - `consume_amt`, `tftobal_amt`, `tftocard_amt`: CP-Huber on `REDEEM_FEATURES_19`.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hist = channel_daily.loc[:cutoff_ts]

    p_bal = _fit_huber_series(
        hist, hist["purchase_bal_amt"], feats=list(PURCHASE_FEATURES_24),
        cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    p_bank = _fit_huber_series(
        hist, hist["purchase_bank_amt"], feats=list(PURCHASE_FEATURES_24),
        cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    r_con = _fit_huber_series(
        hist, hist["consume_amt"], feats=list(REDEEM_FEATURES_19),
        cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    r_bal = _fit_huber_series(
        hist, hist["tftobal_amt"], feats=list(REDEEM_FEATURES_19),
        cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    r_card = _fit_huber_series(
        hist, hist["tftocard_amt"], feats=list(REDEEM_FEATURES_19),
        cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    r_sum = np.maximum(r_con + r_bal + r_card, 1.0)
    if apply_whc:
        r_sum = apply_causal_weekday_holiday_calibration_r(
            hist, cutoff=cutoff_ts, pred_dates=pred_idx, base_redeem_pred=r_sum
        )

    # Deterministic share_amt recursion strictly <= cutoff
    if "mfd_daily_yield" in hist.columns and "yBalance" in hist.columns:
        recent = hist.tail(14)
        denom = recent["yBalance"] * recent["mfd_daily_yield"] / 10000.0
        ratio = float((recent["share_amt"] / denom.replace(0, np.nan)).median())
        if not np.isfinite(ratio) or ratio <= 0:
            ratio = 1.0
        cur_bal = float(hist["tBalance"].iloc[-1])
        cur_yield = float(hist["mfd_daily_yield"].iloc[-1])
        p_share = np.zeros(len(pred_idx), dtype=float)
        for i in range(len(pred_idx)):
            sh = max(cur_bal * cur_yield / 10000.0 * ratio, 0.0)
            p_share[i] = sh
            cur_bal = max(cur_bal + p_bal[i] + p_bank[i] + sh - r_sum[i], 1.0)
    else:
        p_share = np.full(len(pred_idx), float(hist["share_amt"].tail(14).median()))

    p_sum = np.maximum(p_share + p_bal + p_bank, 1.0)
    return pd.DataFrame(
        {
            "share_pred": p_share,
            "purchase_bal_pred": p_bal,
            "purchase_bank_pred": p_bank,
            "consume_pred": r_con,
            "tftobal_pred": r_bal,
            "tftocard_pred": r_card,
            P_COL: p_sum,
            R_COL: r_sum,
        },
        index=pred_idx,
    )


def predict_b3_per_capita_huber(
    daily_activity_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-04-01",
) -> pd.DataFrame:
    """Route B3-B: Top-4 Defense PPT Per-Capita Decomposition `Y_t = N_t * A_t` (strictly causal).

    Forecasts `observed_users` (linear trend on `train_start..cutoff`) and per-capita
    `purchase / observed_users`, `redeem / observed_users` via CP-Huber, then multiplies.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    df = daily_activity_df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    if P_COL not in df.columns and "purchase" in df.columns:
        df[P_COL] = df["purchase"]
    if R_COL not in df.columns and "redeem" in df.columns:
        df[R_COL] = df["redeem"]
    hist = df.loc[:cutoff_ts]

    # Project observed_users linearly from train_start..cutoff
    u_hist = hist.loc[train_start:cutoff_ts, "observed_users"].astype(float)
    t0 = pd.Timestamp(train_start)
    t_tr = (u_hist.index - t0).days.to_numpy(dtype=float).reshape(-1, 1)
    t_te = (pred_idx - t0).days.to_numpy(dtype=float).reshape(-1, 1)
    u_pred = np.maximum(LinearRegression().fit(t_tr, u_hist.to_numpy()).predict(t_te), 1.0)

    p_pc = _fit_huber_series(
        hist, hist[P_COL] / hist["observed_users"].replace(0, np.nan),
        feats=list(PURCHASE_FEATURES_24), cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    r_pc = _fit_huber_series(
        hist, hist[R_COL] / hist["observed_users"].replace(0, np.nan),
        feats=list(REDEEM_FEATURES_19), cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
    )
    return pd.DataFrame(
        {P_COL: np.maximum(p_pc * u_pred, 1.0), R_COL: np.maximum(r_pc * u_pred, 1.0)},
        index=pred_idx,
    )


def _build_causal_user_cohorts_series(
    raw_ub: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    mode: str,
    big_threshold_fen: float = 5_000_000.0,
) -> dict[str, pd.DataFrame]:
    """Build strictly causal (`report_date <= cutoff`) cohort daily totals from raw user ledger."""
    sub = raw_ub.loc[raw_ub["report_date"] <= cutoff]
    all_dates = pd.date_range(sub["report_date"].min(), cutoff, freq="D")

    if mode == "big_small_50k":
        max_r = sub.groupby("user_id")["total_redeem_amt"].max()
        big_users = set(max_r[max_r >= big_threshold_fen].index)
        is_big = sub["user_id"].isin(big_users)
        groups = {"big_50k": sub[is_big], "small_50k": sub[~is_big]}
    elif mode == "freq_60d":
        win_start = cutoff - pd.Timedelta(days=59)
        recent = sub.loc[sub["report_date"] >= win_start]
        active = recent[(recent["total_purchase_amt"] > 0) | (recent["total_redeem_amt"] > 0)]
        freq = active.groupby("user_id")["report_date"].nunique()
        high_u = set(freq[freq >= 10].index)
        mid_u = set(freq[(freq >= 3) & (freq < 10)].index)
        in_high = sub["user_id"].isin(high_u)
        in_mid = sub["user_id"].isin(mid_u)
        groups = {
            "high_freq": sub[in_high],
            "mid_freq": sub[in_mid],
            "low_or_new": sub[~(in_high | in_mid)],
        }
    else:
        raise ValueError(f"Unknown cohort mode: {mode}")

    out: dict[str, pd.DataFrame] = {}
    for name, g in groups.items():
        agg = g.groupby("report_date")[[P_COL, R_COL]].sum().reindex(all_dates, fill_value=0.0)
        out[name] = agg
    return out


def predict_b3_big_small_50k_huber(
    daily_df: pd.DataFrame,
    raw_ub: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-04-01",
    big_threshold_fen: float = 5_000_000.0,
) -> pd.DataFrame:
    """Route B3-A: Top-4 Defense PPT Big/Small user split (`max_redeem >= 50,000 yuan`, strictly <= cutoff)."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hist = daily_df.loc[:cutoff_ts]
    cohorts = _build_causal_user_cohorts_series(
        raw_ub, cutoff=cutoff_ts, mode="big_small_50k", big_threshold_fen=big_threshold_fen
    )
    p_tot = np.zeros(len(pred_idx), dtype=float)
    r_tot = np.zeros(len(pred_idx), dtype=float)
    for cdf in cohorts.values():
        p_tot += _fit_huber_series(
            hist, cdf[P_COL], feats=list(PURCHASE_FEATURES_24),
            cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
        )
        r_tot += _fit_huber_series(
            hist, cdf[R_COL], feats=list(REDEEM_FEATURES_19),
            cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
        )
    return pd.DataFrame({P_COL: np.maximum(p_tot, 1.0), R_COL: np.maximum(r_tot, 1.0)}, index=pred_idx)


def predict_b3_freq_cohorts_huber(
    daily_df: pd.DataFrame,
    raw_ub: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-04-01",
) -> pd.DataFrame:
    """Route B3-C: Strictly causal 60-day activity-frequency user cohorts (`high/mid/low`) with CP-Huber."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hist = daily_df.loc[:cutoff_ts]
    cohorts = _build_causal_user_cohorts_series(raw_ub, cutoff=cutoff_ts, mode="freq_60d")
    p_tot = np.zeros(len(pred_idx), dtype=float)
    r_tot = np.zeros(len(pred_idx), dtype=float)
    for cdf in cohorts.values():
        p_tot += _fit_huber_series(
            hist, cdf[P_COL], feats=list(PURCHASE_FEATURES_24),
            cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
        )
        r_tot += _fit_huber_series(
            hist, cdf[R_COL], feats=list(REDEEM_FEATURES_19),
            cutoff=cutoff_ts, pred_idx=pred_idx, train_start=train_start,
        )
    return pd.DataFrame({P_COL: np.maximum(p_tot, 1.0), R_COL: np.maximum(r_tot, 1.0)}, index=pred_idx)
