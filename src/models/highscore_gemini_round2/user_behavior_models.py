"""Direction E: Dynamic User Cohorts (E1), Channel Hurdle/Two-Part Model (E2), and Whale/Heavy-Tail Separation (E3)."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_gemini_round2.channel_models import (
    _fit_cp_huber_channel,
    _fit_log_huber_channel,
    _predict_share_amt_causal,
    aggregate_channel_daily,
)

ACTIVE_CHANNELS = ["purchase_bal_amt", "purchase_bank_amt", "consume_amt", "tftobal_amt", "tftocard_amt"]


def predict_e1_dynamic_cohorts(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Direction E1: Dynamic causal user cohorts rebuilt strictly at each cutoff (<= cutoff).

    Cohorts:
    - whale_high_bal: historical max single-day redeem >= 50k RMB OR cutoff-window avg balance >= 50k RMB
    - newly_active: first active trade within 60 days prior to cutoff (not whale)
    - core_high_freq: >= 12 active trade days in [cutoff-60d, cutoff] (long-term core)
    - low_freq_other: remaining users
    """
    hist = ub.loc[ub["report_date"] <= cutoff].copy()
    win60_start = cutoff - pd.Timedelta(days=60)
    h60 = hist.loc[hist["report_date"] > win60_start]

    # Build user-level attributes strictly from <= cutoff
    user_first_date = hist.groupby("user_id")["report_date"].min()
    user_max_r = hist.groupby("user_id")["total_redeem_amt"].max()
    user_max_b = h60.groupby("user_id")["tBalance"].max()
    # Active trade days in last 60d (excluding passive share_amt-only rows)
    active_tx = h60[(h60["purchase_bal_amt"] > 0) | (h60["purchase_bank_amt"] > 0) | (h60["total_redeem_amt"] > 0)]
    user_freq60 = active_tx.groupby("user_id")["report_date"].nunique()

    uids = pd.Index(hist["user_id"].unique())
    cohort = pd.Series("low_freq_other", index=uids)
    core_mask = user_freq60.reindex(uids, fill_value=0) >= 12
    cohort.loc[core_mask] = "core_high_freq"
    new_mask = user_first_date.reindex(uids) > win60_start
    cohort.loc[new_mask] = "newly_active"
    whale_mask = (user_max_r.reindex(uids, fill_value=0) >= 5_000_000) | (
        user_max_b.reindex(uids, fill_value=0) >= 5_000_000
    )
    cohort.loc[whale_mask] = "whale_high_bal"

    hist["cohort"] = hist["user_id"].map(cohort)
    daily_c = hist.groupby(["report_date", "cohort"])[["total_purchase_amt", "total_redeem_amt"]].sum().unstack(fill_value=0.0)
    daily_total = hist.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum().sort_index()

    p_sum = np.zeros(len(pred_dates), dtype=float)
    r_sum = np.zeros(len(pred_dates), dtype=float)

    for cname in ["whale_high_bal", "core_high_freq", "newly_active", "low_freq_other"]:
        if cname not in daily_c["total_purchase_amt"].columns:
            continue
        p_s = daily_c["total_purchase_amt"][cname]
        r_s = daily_c["total_redeem_amt"][cname]
        # Newly active cohort has strong recent ramp -> shorter halflife (30d); whales -> log-Huber (75d)
        hl = 30.0 if cname == "newly_active" else (75.0 if cname == "whale_high_bal" else 55.0)
        p_hat, _ = _fit_log_huber_channel(p_s, cutoff, pred_dates, halflife=hl, alpha=0.8)
        r_hat, _ = _fit_log_huber_channel(r_s, cutoff, pred_dates, halflife=hl, alpha=0.8)
        p_sum += p_hat
        r_sum += r_hat

    daily_pr = pd.DataFrame(
        {P_COL: daily_total["total_purchase_amt"], R_COL: daily_total["total_redeem_amt"]},
        index=daily_total.index,
    )
    r_cal = apply_causal_weekday_holiday_calibration_r(
        daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_sum
    )
    return pd.DataFrame({P_COL: p_sum, R_COL: r_cal}, index=pred_dates)


def predict_e2_channel_hurdle(
    ub: pd.DataFrame,
    interest: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> Dict[str, np.ndarray]:
    """Direction E2: Channel-level Hurdle / Two-Part Model: Y_{c,t} = N_{c,t} * E[amt | amt > 0].

    Solves Round 1's per-capita linear user-count overshoot by:
    1. Separating deterministic passive share_amt (7,393 users/day) from active trading channels.
    2. Predicting active channel user counts N_{c,t} with recency-weighted log-Huber (NO linear trend overshoot).
    3. Predicting conditional per-user transaction amount A_{c,t} with robust log-Huber (taming whale spikes).
    """
    hist = ub.loc[ub["report_date"] <= cutoff]
    ch_daily = aggregate_channel_daily(ub, cutoff)
    p_share, _ = _predict_share_amt_causal(ch_daily, interest, cutoff, pred_dates)

    # Count active users per channel per day strictly <= cutoff
    sub_stable = hist.loc[hist["report_date"] >= pd.Timestamp("2014-04-01")]
    counts = pd.DataFrame(index=ch_daily.loc[ch_daily.index >= pd.Timestamp("2014-04-01")].index)
    for col in ACTIVE_CHANNELS:
        counts[col] = sub_stable.groupby("report_date")[col].apply(lambda s: (s > 0).sum()).reindex(counts.index, fill_value=0)

    out: Dict[str, np.ndarray] = {"share_amt": p_share}
    for col in ACTIVE_CHANNELS:
        cnt_s = counts[col].astype(float)
        amt_s = ch_daily.loc[counts.index, col].astype(float)
        cond_s = (amt_s / cnt_s.replace(0.0, np.nan)).ffill().bfill()

        # Part 1: Occurrence / active user count (damped trend only for consume_amt which grew +12.3%)
        hl_cnt = 40.0 if col == "consume_amt" else 60.0
        n_hat, _ = _fit_log_huber_channel(
            cnt_s, cutoff, pred_dates, halflife=hl_cnt, alpha=0.8, include_damped_trend=(col == "consume_amt")
        )
        # Part 2: Conditional transaction amount given transaction > 0
        hl_amt = 35.0 if col == "consume_amt" else (45.0 if col == "tftobal_amt" else 65.0)
        a_hat, _ = _fit_log_huber_channel(
            cond_s, cutoff, pred_dates, halflife=hl_amt, alpha=1.0, include_damped_trend=(col == "consume_amt")
        )
        out[col] = n_hat * a_hat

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


def predict_e3_whale_separation(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    *,
    threshold_fen: int = 5_000_000,
) -> pd.DataFrame:
    """Direction E3: Heavy-Tail / Whale Transaction Separation (50k RMB or CatFoodDM 10k RMB).

    Splits daily flow into:
    - Ordinary layer (< threshold_fen): clean CP-Huber regression (low CV, minimal outliers)
    - Whale layer (>= threshold_fen): Two-Part heavy-tail model = predicted whale txn count *
      causal Winsorized (5%-90% trimmed) conditional whale ticket size.
    """
    hist = ub.loc[ub["report_date"] <= cutoff]
    dates_all = pd.DatetimeIndex(sorted(hist["report_date"].unique()))

    res_cols = {}
    for target_col, as_p in [("total_purchase_amt", True), ("total_redeem_amt", False)]:
        is_whale = hist[target_col] >= threshold_fen
        ord_daily = hist.loc[~is_whale].groupby("report_date")[target_col].sum().reindex(dates_all, fill_value=0.0)
        whale_sub = hist.loc[is_whale]
        whale_cnt = whale_sub.groupby("report_date")[target_col].size().reindex(dates_all, fill_value=0.0)
        whale_amt = whale_sub.groupby("report_date")[target_col].sum().reindex(dates_all, fill_value=0.0)

        # Fit ordinary layer with CP-Huber
        tmp_df = pd.DataFrame(
            {
                "total_purchase_amt": ord_daily if as_p else hist.groupby("report_date")["total_purchase_amt"].sum().reindex(dates_all, fill_value=0.0),
                "total_redeem_amt": hist.groupby("report_date")["total_redeem_amt"].sum().reindex(dates_all, fill_value=0.0) if as_p else ord_daily,
                "ord_target": ord_daily,
            },
            index=dates_all,
        )
        ord_pred, _ = _fit_cp_huber_channel(tmp_df, "ord_target", cutoff, pred_dates, as_purchase=as_p)

        # Whale layer: Two-part (count * Winsorized conditional ticket) on >= 2014-04-01
        stable_mask = dates_all >= pd.Timestamp("2014-04-01")
        w_cnt_s = whale_cnt.loc[stable_mask].astype(float) + 0.5  # smooth zero-count days
        w_cnt_hat, _ = _fit_log_huber_channel(w_cnt_s, cutoff, pred_dates, halflife=60.0, alpha=1.0)
        w_cnt_hat = np.maximum(w_cnt_hat - 0.5, 0.0)

        # Robust Winsorized conditional whale transaction size from <= cutoff (2014-04-01..cutoff)
        w_tx_stable = whale_sub.loc[whale_sub["report_date"] >= pd.Timestamp("2014-04-01"), target_col].to_numpy(dtype=float)
        if len(w_tx_stable) >= 10:
            lo, hi = np.quantile(w_tx_stable, [0.05, 0.90])
            robust_ticket = float(np.mean(np.clip(w_tx_stable, lo, hi)))
        elif len(w_tx_stable) > 0:
            robust_ticket = float(np.median(w_tx_stable))
        else:
            robust_ticket = 0.0

        # Blend two-part whale prediction with direct log-Huber whale amount for stability
        w_amt_s = whale_amt.loc[stable_mask].astype(float) + 1.0
        w_amt_lh, _ = _fit_log_huber_channel(w_amt_s, cutoff, pred_dates, halflife=60.0, alpha=1.2)
        whale_pred = 0.6 * (w_cnt_hat * robust_ticket) + 0.4 * w_amt_lh
        res_cols[P_COL if as_p else R_COL] = ord_pred + whale_pred

    daily_total = hist.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum().sort_index()
    daily_pr = pd.DataFrame(
        {P_COL: daily_total["total_purchase_amt"], R_COL: daily_total["total_redeem_amt"]},
        index=daily_total.index,
    )
    res_cols[R_COL] = apply_causal_weekday_holiday_calibration_r(
        daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=res_cols[R_COL]
    )
    return pd.DataFrame(res_cols, index=pred_dates)
