"""Direction D (Heterogeneous 6-Channel & MinT-Shrink Reconciliation) + Direction F (Channel-Specific Holiday Calibration)."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, Ridge

from src.features.calendar import build_calendar
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import (
    ChuanyuConfig,
    P_COL,
    R_COL,
    prepare_chuanyu_window,
)

PURCHASE_CHANNELS = ["share_amt", "purchase_bal_amt", "purchase_bank_amt"]
REDEEM_CHANNELS = ["consume_amt", "tftobal_amt", "tftocard_amt"]
ALL_6_CHANNELS = PURCHASE_CHANNELS + REDEEM_CHANNELS


def aggregate_channel_daily(ub: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Strictly causal daily channel aggregation (<= cutoff)."""
    sub = ub.loc[ub["report_date"] <= cutoff]
    cols = ALL_6_CHANNELS + ["transfer_amt", "total_purchase_amt", "total_redeem_amt", "tBalance", "yBalance"]
    daily = sub.groupby("report_date")[cols].sum().sort_index()
    return daily


def _build_rich_calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Pure deterministic calendar design matrix (zero future leakage)."""
    cal = build_calendar(dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")).set_index("report_date")
    cal = cal.reindex(dates)
    feats = pd.DataFrame(index=dates)
    for wd in range(6):
        feats[f"wd_{wd}"] = (dates.dayofweek == wd).astype(float)
    day = dates.day.to_numpy(dtype=float)
    dim = dates.days_in_month.to_numpy(dtype=float)
    feats["is_month_start_3"] = (day <= 3).astype(float)
    feats["is_month_end_3"] = ((dim - day) <= 2).astype(float)
    feats["is_mid_month"] = ((day >= 10) & (day <= 16)).astype(float)
    feats["sin_m1"] = np.sin(2.0 * np.pi * day / dim)
    feats["cos_m1"] = np.cos(2.0 * np.pi * day / dim)
    feats["sin_m2"] = np.sin(4.0 * np.pi * day / dim)
    feats["cos_m2"] = np.cos(4.0 * np.pi * day / dim)
    for col in ["is_holiday", "is_pre_holiday", "is_post_holiday", "is_makeup_workday"]:
        feats[col] = cal[col].astype(float).to_numpy()
    feats["is_holiday_day1"] = (
        (cal["is_holiday"] == 1) & (cal["is_holiday"].shift(1, fill_value=0) == 0)
    ).astype(float).to_numpy()
    return feats


def _recency_weights(dates: pd.DatetimeIndex, cutoff: pd.Timestamp, halflife: float | None) -> np.ndarray:
    if halflife is None:
        return np.ones(len(dates), dtype=float)
    age = (cutoff - dates).days.to_numpy(dtype=float)
    return np.power(0.5, np.maximum(age, 0.0) / halflife)


def _fit_log_huber_channel(
    series: pd.Series,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    *,
    train_start: str = "2014-04-01",
    halflife: float | None = 60.0,
    alpha: float = 0.5,
    include_damped_trend: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Log-space Huber regression with optional exponential recency weights and damped trend."""
    hist = series.loc[(series.index >= pd.Timestamp(train_start)) & (series.index <= cutoff)].copy()
    all_dates = hist.index.union(pred_dates)
    feats = _build_rich_calendar_features(all_dates)
    if include_damped_trend:
        t0 = pd.Timestamp(train_start)
        t_idx = (all_dates - t0).days.to_numpy(dtype=float) / 30.0
        # Cap trend extrapolation at +0.5 month beyond cutoff to prevent runaway overshoot
        max_t = float((cutoff - t0).days) / 30.0
        feats["damped_trend"] = np.minimum(t_idx, max_t + 0.35)

    X_tr = feats.loc[hist.index].to_numpy(dtype=float)
    X_te = feats.loc[pred_dates].to_numpy(dtype=float)
    y_tr = np.log(np.maximum(hist.to_numpy(dtype=float), 1.0))
    w = _recency_weights(hist.index, cutoff, halflife)

    model = HuberRegressor(epsilon=1.35, alpha=alpha, max_iter=1000)
    model.fit(X_tr, y_tr, sample_weight=w)
    insample_log = model.predict(X_tr)
    pred_log = model.predict(X_te)
    # Duan smearing correction (weighted trimmed mean of exp(resid)) for unbiased back-transform
    resid = y_tr - insample_log
    lo, hi = np.quantile(resid, [0.05, 0.95])
    clipped_resid = np.clip(resid, lo, hi)
    smear = float(np.average(np.exp(clipped_resid), weights=w))
    return np.exp(pred_log) * smear, np.exp(insample_log) * smear


def _predict_share_amt_causal(
    ch_daily: pd.DataFrame,
    interest: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic balance * yield forecast for share_amt (corr=0.9976 with mfd_daily_yield)."""
    hist = ch_daily.loc[(ch_daily.index >= pd.Timestamp("2014-04-01")) & (ch_daily.index <= cutoff)]
    # In-sample fitted values using exact yBalance * implied recent yield
    implied_y = (hist["share_amt"] / hist["yBalance"].replace(0, np.nan)).dropna()
    last_14_rate = float(implied_y.iloc[-14:].median())
    # Estimate mild yield drift over last 28 days (damped)
    if len(implied_y) >= 28:
        r_prev = float(implied_y.iloc[-28:-14].median())
        daily_yield_decay = np.clip((last_14_rate / max(r_prev, 1e-9)) ** (1.0 / 14.0), 0.997, 1.001)
    else:
        daily_yield_decay = 1.0

    # Balance level at cutoff (damped net-flow drift)
    bal_hist = hist["tBalance"]
    b_cut = float(bal_hist.iloc[-1])
    if len(bal_hist) >= 28:
        net_daily = float((bal_hist.iloc[-1] - bal_hist.iloc[-28]) / 28.0) * 0.35
    else:
        net_daily = 0.0

    preds = []
    cur_b = b_cut
    cur_r = last_14_rate
    for _ in pred_dates:
        cur_r *= daily_yield_decay
        s_hat = max(cur_b * cur_r, 1.0)
        preds.append(s_hat)
        cur_b = max(cur_b + net_daily, 1.0)
    insample = (hist["yBalance"] * implied_y.rolling(7, min_periods=1).median().shift(1).bfill()).to_numpy(dtype=float)
    return np.asarray(preds, dtype=float), insample


def _fit_cp_huber_channel(
    ch_daily: pd.DataFrame,
    col: str,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    *,
    as_purchase: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit CAHE CP-Huber on a single channel series and return (pred, insample on >= 2014-04-01)."""
    tmp = pd.DataFrame(
        {
            P_COL: ch_daily[col] if as_purchase else ch_daily["total_purchase_amt"],
            R_COL: ch_daily["total_redeem_amt"] if as_purchase else ch_daily[col],
        },
        index=ch_daily.index,
    )
    cfg = ChuanyuConfig("CAHE")
    train_df, test_df = prepare_chuanyu_window(tmp, cutoff=cutoff, pred_dates=pred_dates, config=cfg)
    feat_cols = list(cfg.purchase_features if as_purchase else cfg.redeem_features)
    X_tr = train_df[feat_cols].to_numpy(dtype=float)
    X_te = test_df[feat_cols].to_numpy(dtype=float)
    y_tr = train_df[P_COL if as_purchase else R_COL].to_numpy(dtype=float)
    mod = HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=1000)
    mod.fit(X_tr, y_tr)
    pred = mod.predict(X_te)
    insample = pd.Series(mod.predict(X_tr), index=train_df.index)
    full_hist = ch_daily.loc[(ch_daily.index >= pd.Timestamp("2014-04-01")) & (ch_daily.index <= cutoff), col]
    insample_aligned = insample.reindex(full_hist.index).fillna(full_hist.median()).to_numpy(dtype=float)
    return np.maximum(pred, 1.0), insample_aligned


def predict_d2_heterogeneous_6ch(
    ub: pd.DataFrame,
    interest: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    *,
    apply_channel_holiday_shrink: bool = False,
) -> Dict[str, np.ndarray]:
    """Direction D2: Heterogeneous per-channel models tailored to each channel's verified dynamics.

    - share_amt: deterministic balance * damped yield recursion
    - purchase_bank_amt: CP-Huber (cleanest active channel, 0 outliers)
    - purchase_bal_amt: log-Huber with 60d recency decay (heavy-tail CV=0.416)
    - consume_amt: log-Huber with 35d recency decay + damped trend (+49% structural growth)
    - tftobal_amt: log-Huber with 45d recency decay (-20.7% structural decline)
    - tftocard_amt: 50% CP-Huber + 50% log-Huber (heavy-tail 48.5% >=50k + 2.03x Mon/Sat cycle)
    """
    ch_daily = aggregate_channel_daily(ub, cutoff)
    hist_dates = ch_daily.loc[(ch_daily.index >= pd.Timestamp("2014-04-01")) & (ch_daily.index <= cutoff)].index

    p_share, in_share = _predict_share_amt_causal(ch_daily, interest, cutoff, pred_dates)
    p_bank, in_bank = _fit_cp_huber_channel(ch_daily, "purchase_bank_amt", cutoff, pred_dates, as_purchase=True)
    p_bal, in_bal = _fit_log_huber_channel(
        ch_daily["purchase_bal_amt"], cutoff, pred_dates, halflife=60.0, alpha=0.8, include_damped_trend=False
    )

    r_cons, in_cons = _fit_log_huber_channel(
        ch_daily["consume_amt"], cutoff, pred_dates, halflife=35.0, alpha=0.5, include_damped_trend=True
    )
    r_tobal, in_tobal = _fit_log_huber_channel(
        ch_daily["tftobal_amt"], cutoff, pred_dates, halflife=45.0, alpha=0.8, include_damped_trend=False
    )
    r_tocard_cp, in_tocard_cp = _fit_cp_huber_channel(ch_daily, "tftocard_amt", cutoff, pred_dates, as_purchase=False)
    r_tocard_lh, in_tocard_lh = _fit_log_huber_channel(
        ch_daily["tftocard_amt"], cutoff, pred_dates, halflife=75.0, alpha=0.8, include_damped_trend=False
    )
    r_tocard = 0.5 * r_tocard_cp + 0.5 * r_tocard_lh
    in_tocard = 0.5 * in_tocard_cp + 0.5 * in_tocard_lh

    preds = {
        "share_amt": p_share,
        "purchase_bal_amt": p_bal,
        "purchase_bank_amt": p_bank,
        "consume_amt": r_cons,
        "tftobal_amt": r_tobal,
        "tftocard_amt": r_tocard,
    }
    insamples = {
        "share_amt": in_share,
        "purchase_bal_amt": in_bal,
        "purchase_bank_amt": in_bank,
        "consume_amt": in_cons,
        "tftobal_amt": in_tobal,
        "tftocard_amt": in_tocard,
    }

    if apply_channel_holiday_shrink:
        preds = apply_f_channel_hierarchical_holiday_calibration(ch_daily, preds, insamples, hist_dates, cutoff, pred_dates)

    p_total = preds["share_amt"] + preds["purchase_bal_amt"] + preds["purchase_bank_amt"]
    r_raw = preds["consume_amt"] + preds["tftobal_amt"] + preds["tftocard_amt"]
    # Apply causal WHC only if not already calibrated by Direction F channel holiday shrinkage
    if not apply_channel_holiday_shrink:
        daily_pr = pd.DataFrame(
            {P_COL: ch_daily["total_purchase_amt"], R_COL: ch_daily["total_redeem_amt"]},
            index=ch_daily.index,
        )
        r_total = apply_causal_weekday_holiday_calibration_r(
            daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_raw
        )
    else:
        r_total = r_raw

    return {
        **preds,
        "total_purchase": p_total,
        "total_redeem": r_total,
        "insamples": insamples,
        "hist_dates": hist_dates,
        "ch_daily": ch_daily,
    }


def predict_d2_tree_hybrid_6ch(
    ub: pd.DataFrame,
    interest: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> Dict[str, np.ndarray]:
    """Direction D2 variant: Regularized shallow ExtraTrees on non-linear channels + Huber/deterministic."""
    ch_daily = aggregate_channel_daily(ub, cutoff)
    hist = ch_daily.loc[(ch_daily.index >= pd.Timestamp("2014-04-01")) & (ch_daily.index <= cutoff)]
    all_dates = hist.index.union(pred_dates)
    feats = _build_rich_calendar_features(all_dates)
    X_tr = feats.loc[hist.index].to_numpy(dtype=float)
    X_te = feats.loc[pred_dates].to_numpy(dtype=float)
    w = _recency_weights(hist.index, cutoff, halflife=50.0)

    p_share, _ = _predict_share_amt_causal(ch_daily, interest, cutoff, pred_dates)
    p_bank, _ = _fit_cp_huber_channel(ch_daily, "purchase_bank_amt", cutoff, pred_dates, as_purchase=True)

    out = {"share_amt": p_share, "purchase_bank_amt": p_bank}
    for col in ["purchase_bal_amt", "consume_amt", "tftobal_amt", "tftocard_amt"]:
        y_log = np.log(np.maximum(hist[col].to_numpy(dtype=float), 1.0))
        et = ExtraTreesRegressor(n_estimators=120, max_depth=4, min_samples_leaf=5, random_state=42)
        et.fit(X_tr, y_log, sample_weight=w)
        # Blend 50% tree + 50% log-Huber to prevent step-function extrapolation drift
        lh_pred, _ = _fit_log_huber_channel(ch_daily[col], cutoff, pred_dates, halflife=50.0, alpha=0.8)
        out[col] = 0.5 * np.exp(et.predict(X_te)) + 0.5 * lh_pred

    p_total = out["share_amt"] + out["purchase_bal_amt"] + out["purchase_bank_amt"]
    r_raw = out["consume_amt"] + out["tftobal_amt"] + out["tftocard_amt"]
    daily_pr = pd.DataFrame(
        {P_COL: ch_daily["total_purchase_amt"], R_COL: ch_daily["total_redeem_amt"]},
        index=ch_daily.index,
    )
    r_total = apply_causal_weekday_holiday_calibration_r(
        daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_raw
    )
    out["total_purchase"] = p_total
    out["total_redeem"] = r_total
    return out


def apply_f_channel_hierarchical_holiday_calibration(
    ch_daily: pd.DataFrame,
    preds: Dict[str, np.ndarray],
    insamples: Dict[str, np.ndarray],
    hist_dates: pd.DatetimeIndex,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> Dict[str, np.ndarray]:
    """Direction F: Channel-specific hierarchical-shrinkage holiday & makeup-workday calibration.

    Unlike Round 1's aggregate EB event calibration (which mixed 1.0x share_amt, 0.90x tftobal,
    and 0.43x tftocard together), this shrinks each channel's residual event multiplier toward
    a domain-consistent prior using strictly causal (<= cutoff) residual ratios.
    """
    all_dates = hist_dates.union(pred_dates)
    cal = build_calendar(all_dates.min().strftime("%Y-%m-%d"), all_dates.max().strftime("%Y-%m-%d")).set_index("report_date")
    cal_h = cal.reindex(hist_dates)
    cal_f = cal.reindex(pred_dates)

    # Event categories strictly from public calendar
    def _event_bucket(c: pd.DataFrame) -> np.ndarray:
        out = np.full(len(c), "normal", dtype=object)
        out[c["is_post_holiday"].to_numpy() == 1] = "post_holiday"
        out[c["is_pre_holiday"].to_numpy() == 1] = "pre_holiday"
        out[c["is_makeup_workday"].to_numpy() == 1] = "makeup_workday"
        out[c["is_holiday"].to_numpy() == 1] = "holiday"
        return out

    b_h = _event_bucket(cal_h)
    b_f = _event_bucket(cal_f)

    # Conservative shrinkage strength k (higher k = stronger pull to 1.0 for sparse events)
    k_by_event = {"holiday": 4.0, "makeup_workday": 4.0, "pre_holiday": 6.0, "post_holiday": 6.0}
    calibrated = {}
    for ch in ALL_6_CHANNELS:
        arr = preds[ch].copy()
        if ch == "share_amt":
            # Interest accrual does not drop on holidays
            calibrated[ch] = arr
            continue
        actual_h = ch_daily.loc[hist_dates, ch].to_numpy(dtype=float)
        fit_h = np.maximum(insamples[ch], 1.0)
        ratio_h = np.clip(actual_h / fit_h, 0.4, 2.0)

        for ev, k in k_by_event.items():
            idx_f = np.where(b_f == ev)[0]
            if not len(idx_f):
                continue
            idx_h = np.where(b_h == ev)[0]
            if len(idx_h) == 0:
                continue
            med_r = float(np.median(ratio_h[idx_h]))
            # Hierarchical empirical shrinkage toward 1.0
            n_ev = float(len(idx_h))
            mult = (n_ev * med_r + k * 1.0) / (n_ev + k)
            mult = float(np.clip(mult, 0.72, 1.30))
            arr[idx_f] *= mult
        calibrated[ch] = arr
    return calibrated


def mint_shrink_reconcile(
    top_pred: np.ndarray,
    bottom_preds: np.ndarray,
    top_resid: np.ndarray,
    bottom_resids: np.ndarray,
    shrinkage: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Direction D3: MinT-Shrink hierarchical forecast reconciliation (Wickramasuriya et al. 2019).

    Parameters
    ----------
    top_pred : shape (H,)
        Base forecast for top aggregate series (e.g., Full CAHE-CP-Huber).
    bottom_preds : shape (H, m)
        Base forecasts for m bottom-level channels.
    top_resid : shape (T,)
        Strictly causal (<= cutoff) in-sample residuals of top model.
    bottom_resids : shape (T, m)
        Strictly causal (<= cutoff) in-sample residuals of bottom channel models.
    shrinkage : float in [0, 1]
        Ledoit-Wolf style shrinkage toward diagonal covariance (essential for T <= 153 small samples).

    Returns
    -------
    reconciled_top : shape (H,)
    reconciled_bottom : shape (H, m)
    """
    m = bottom_preds.shape[1]
    # Summing matrix S of shape (m + 1, m): row 0 is all ones (top = sum of bottom), rows 1..m are I_m
    S = np.vstack([np.ones((1, m), dtype=float), np.eye(m, dtype=float)])
    # Combined residual matrix E of shape (T, m + 1)
    E = np.column_stack([top_resid, bottom_resids])
    # Robust scale-stabilized covariance (clip extreme residual rows at 95th percentile norm)
    row_norms = np.linalg.norm(E, axis=1)
    cap = np.quantile(row_norms, 0.95) if len(row_norms) > 10 else np.inf
    scale_vec = np.where(row_norms > cap, cap / np.maximum(row_norms, 1e-9), 1.0)
    E_rob = E * scale_vec[:, None]

    W_sample = (E_rob.T @ E_rob) / max(len(E_rob), 1)
    W_diag = np.diag(np.diag(W_sample))
    W_shrink = (1.0 - shrinkage) * W_sample + shrinkage * W_diag
    # Ensure strict positive definiteness
    eps = 1e-6 * float(np.mean(np.diag(W_shrink))) + 1e-6
    W_shrink = W_shrink + eps * np.eye(m + 1)

    W_inv = np.linalg.inv(W_shrink)
    P_mat = np.linalg.inv(S.T @ W_inv @ S) @ S.T @ W_inv  # shape (m, m + 1)

    Y_base = np.column_stack([top_pred, bottom_preds])  # shape (H, m + 1)
    reconciled_bottom = (P_mat @ Y_base.T).T  # shape (H, m)
    reconciled_bottom = np.maximum(reconciled_bottom, 0.0)
    reconciled_top = reconciled_bottom.sum(axis=1)
    return reconciled_top, reconciled_bottom
