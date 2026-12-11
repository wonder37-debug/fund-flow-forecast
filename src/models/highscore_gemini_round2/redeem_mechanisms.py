"""Redeem-focused business mechanisms (P0 & P1):
- r1_three_tier_pot: 3-tier transaction-size heavy-tail separation (<1w / 1w-5w / >=5w POT Two-Part)
- r2_channel_size_cross: Channel x Size cross-modeling (consume MAD-cleaned + tftobal + tftocard <5w + tftocard >=5w POT)
- r3_balance_tier_hazard: 5-tier user yBalance redemption hazard model reading exact cutoff balance composition
- r4_freq_channel_cross: High-freq vs Low-freq x (consume vs transfer) behavioral cross-model
- r5_oos_reconciled_redeem: Out-of-sample rolling-CV weighted hierarchical reconciliation (fixes in-sample MinT bias)
- r6_channel_event_pos_cal: Multi-day holiday position (Day1/Day2/Day3) + Post-Holiday +1d tftocard backlog release + LOHO validation
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.features.calendar import build_calendar
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_gemini_round2.channel_models import (
    _fit_cp_huber_channel,
    _fit_log_huber_channel,
    aggregate_channel_daily,
    mint_shrink_reconcile,
)

BAL_BINS = [-1.0, 100_000.0, 1_000_000.0, 5_000_000.0, 20_000_000.0, 1e15]
BAL_LABELS = ["lt1k", "1k_10k", "10k_50k", "50k_200k", "ge200k"]


def _clean_channel_outliers_causal(series: pd.Series, mad_k: float = 3.0) -> pd.Series:
    """Winsorize extreme single-day spikes (> median + mad_k * MAD) strictly inside training history."""
    s = series.copy().astype(float)
    med = float(s.median())
    mad = float(1.4826 * np.median(np.abs(s - med)))
    if mad <= 0:
        return s
    hi = med + mad_k * mad
    lo = max(med - mad_k * mad, 1.0)
    return s.clip(lower=lo, upper=hi)


def _predict_two_part_heavy_tail(
    hist: pd.DataFrame,
    dates_all: pd.DatetimeIndex,
    col: str,
    threshold_fen: float,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    *,
    upper_q: float = 0.88,
    halflife: float = 60.0,
) -> np.ndarray:
    """Two-Part POT/Winsorized heavy-tail predictor for transactions >= threshold_fen."""
    whale_sub = hist.loc[hist[col] >= threshold_fen]
    whale_cnt = whale_sub.groupby("report_date")[col].size().reindex(dates_all, fill_value=0.0)
    whale_amt = whale_sub.groupby("report_date")[col].sum().reindex(dates_all, fill_value=0.0)

    stable_mask = dates_all >= pd.Timestamp("2014-04-01")
    w_cnt_s = whale_cnt.loc[stable_mask].astype(float) + 0.5
    w_cnt_hat, _ = _fit_log_huber_channel(w_cnt_s, cutoff, pred_dates, halflife=halflife, alpha=1.0)
    w_cnt_hat = np.maximum(w_cnt_hat - 0.5, 0.0)

    w_tx_stable = whale_sub.loc[whale_sub["report_date"] >= pd.Timestamp("2014-04-01"), col].to_numpy(dtype=float)
    if len(w_tx_stable) >= 10:
        lo, hi = np.quantile(w_tx_stable, [0.05, upper_q])
        robust_ticket = float(np.mean(np.clip(w_tx_stable, lo, hi)))
    elif len(w_tx_stable) > 0:
        robust_ticket = float(np.median(w_tx_stable))
    else:
        robust_ticket = 0.0

    w_amt_s = whale_amt.loc[stable_mask].astype(float) + 1.0
    w_amt_lh, _ = _fit_log_huber_channel(w_amt_s, cutoff, pred_dates, halflife=halflife, alpha=1.2)
    return 0.65 * (w_cnt_hat * robust_ticket) + 0.35 * w_amt_lh


def predict_r1_three_tier_pot(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> np.ndarray:
    """P0 Model R1: 3-Tier Size-Stratified Heavy-Tail Redeem Model.

    Separates Redeem into three empirically distinct volatility regimes (<= cutoff):
    - Tier 1 (< 1w RMB, CV=0.162): CP-Huber
    - Tier 2 (1w - 5w RMB, CV=0.283): CP-Huber
    - Tier 3 (>= 5w RMB, CV=0.611): Two-Part Winsorized POT heavy-tail model
    """
    hist = ub.loc[ub["report_date"] <= cutoff]
    dates_all = pd.DatetimeIndex(sorted(hist["report_date"].unique()))
    tot_p = hist.groupby("report_date")["total_purchase_amt"].sum().reindex(dates_all, fill_value=0.0)
    tot_r = hist.groupby("report_date")["total_redeem_amt"].sum().reindex(dates_all, fill_value=0.0)

    t1 = hist.loc[(hist["total_redeem_amt"] > 0) & (hist["total_redeem_amt"] < 1_000_000)].groupby("report_date")["total_redeem_amt"].sum().reindex(dates_all, fill_value=0.0)
    t2 = hist.loc[(hist["total_redeem_amt"] >= 1_000_000) & (hist["total_redeem_amt"] < 5_000_000)].groupby("report_date")["total_redeem_amt"].sum().reindex(dates_all, fill_value=0.0)

    df_t1 = pd.DataFrame({"total_purchase_amt": tot_p, "total_redeem_amt": tot_r, "target": t1}, index=dates_all)
    df_t2 = pd.DataFrame({"total_purchase_amt": tot_p, "total_redeem_amt": tot_r, "target": t2}, index=dates_all)

    p1, _ = _fit_cp_huber_channel(df_t1, "target", cutoff, pred_dates, as_purchase=False)
    p2, _ = _fit_cp_huber_channel(df_t2, "target", cutoff, pred_dates, as_purchase=False)
    p3 = _predict_two_part_heavy_tail(hist, dates_all, "total_redeem_amt", 5_000_000.0, cutoff, pred_dates, upper_q=0.88)

    r_raw = p1 + p2 + p3
    daily_pr = pd.DataFrame({P_COL: tot_p, R_COL: tot_r}, index=dates_all)
    return apply_causal_weekday_holiday_calibration_r(daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_raw)


def predict_r2_channel_size_cross(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> Dict[str, np.ndarray]:
    """P0 Model R2: Channel x Size Cross-Decomposition with Channel-Level Outlier Cleaning.

    - consume_amt: MAD-3.0 spike-cleaned (tames 7 promo outliers) + CP-Huber & recency log-Huber blend
    - tftobal_amt: CP-Huber & recency log-Huber blend
    - tftocard_amt (< 5w RMB): clean CP-Huber
    - tftocard_amt (>= 5w RMB, 48.5% of card outflows): Two-Part Winsorized POT heavy-tail model
    """
    hist = ub.loc[ub["report_date"] <= cutoff]
    dates_all = pd.DatetimeIndex(sorted(hist["report_date"].unique()))
    ch_daily = aggregate_channel_daily(ub, cutoff).reindex(dates_all, fill_value=0.0)

    # Clean consume spikes strictly on >= 2014-04-01 training window
    cons_s = ch_daily["consume_amt"].copy()
    stable = cons_s.index >= pd.Timestamp("2014-04-01")
    cons_clean = cons_s.astype(float).copy()
    cons_clean.loc[stable] = _clean_channel_outliers_causal(cons_s.loc[stable], mad_k=3.0)

    df_cons = ch_daily.copy()
    df_cons["consume_clean"] = cons_clean
    c_cp, _ = _fit_cp_huber_channel(df_cons, "consume_clean", cutoff, pred_dates, as_purchase=False)
    c_lh, _ = _fit_log_huber_channel(cons_clean, cutoff, pred_dates, halflife=40.0, alpha=0.6, include_damped_trend=True)
    pred_cons = 0.5 * c_cp + 0.5 * c_lh

    # tftobal
    tb_cp, _ = _fit_cp_huber_channel(ch_daily, "tftobal_amt", cutoff, pred_dates, as_purchase=False)
    tb_lh, _ = _fit_log_huber_channel(ch_daily["tftobal_amt"], cutoff, pred_dates, halflife=50.0, alpha=0.8)
    pred_tobal = 0.6 * tb_cp + 0.4 * tb_lh

    # tftocard split at 5w RMB (where 48.5% volume is >=5w whales!)
    card_ord = hist.loc[(hist["tftocard_amt"] > 0) & (hist["tftocard_amt"] < 5_000_000)].groupby("report_date")["tftocard_amt"].sum().reindex(dates_all, fill_value=0.0)
    df_card_ord = ch_daily.copy()
    df_card_ord["card_ord"] = card_ord
    pred_card_ord, _ = _fit_cp_huber_channel(df_card_ord, "card_ord", cutoff, pred_dates, as_purchase=False)
    pred_card_whale = _predict_two_part_heavy_tail(hist, dates_all, "tftocard_amt", 5_000_000.0, cutoff, pred_dates, upper_q=0.88)
    pred_card = pred_card_ord + pred_card_whale

    r_raw = pred_cons + pred_tobal + pred_card
    daily_pr = pd.DataFrame({P_COL: ch_daily["total_purchase_amt"], R_COL: ch_daily["total_redeem_amt"]}, index=dates_all)
    r_cal = apply_causal_weekday_holiday_calibration_r(daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_raw)
    return {
        "consume_amt": pred_cons,
        "tftobal_amt": pred_tobal,
        "tftocard_amt": pred_card,
        "total_redeem_raw": r_raw,
        "total_redeem": r_cal,
    }


def predict_r3_balance_tier_hazard(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> np.ndarray:
    """P0 Model R3: User Balance-Tier Redemption Hazard Model.

    Partitions users' daily starting balance yBalance into 5 tiers (<1k, 1k-10k, 10k-50k, 50k-200k, >=200k),
    forecasts each tier's daily redemption hazard rate h_{b,t} = R_{b,t} / yBalance_{b,t}, and multiplies
    by the tier's exact balance pool at cutoff (capturing the Apr->Aug shift from >=50k whales into 10k-50k retail).
    """
    hist = ub.loc[(ub["report_date"] >= pd.Timestamp("2014-04-01")) & (ub["report_date"] <= cutoff)].copy()
    hist["bal_tier"] = pd.cut(hist["yBalance"], bins=BAL_BINS, labels=BAL_LABELS)

    tier_daily = hist.groupby(["report_date", "bal_tier"], observed=False)[["yBalance", "tBalance", "total_redeem_amt"]].sum().unstack(fill_value=0.0)
    r_sum = np.zeros(len(pred_dates), dtype=float)

    for tier in BAL_LABELS:
        yb_s = tier_daily["yBalance"][tier].astype(float)
        tb_s = tier_daily["tBalance"][tier].astype(float)
        r_s = tier_daily["total_redeem_amt"][tier].astype(float)
        if tb_s.iloc[-1] <= 0 or r_s.mean() <= 0:
            continue
        # Daily hazard rate h_{b,t} = R_{b,t} / yBalance_{b,t}
        hazard_s = (r_s / yb_s.replace(0.0, np.nan)).ffill().bfill()
        hl = 45.0 if tier in ("lt1k", "1k_10k", "10k_50k") else 70.0
        h_hat_scaled, _ = _fit_log_huber_channel(hazard_s * 1e6, cutoff, pred_dates, halflife=hl, alpha=0.8)
        h_hat = h_hat_scaled / 1e6

        # Exact cutoff tier balance pool with gentle damped drift over last 28d
        b_cut = float(tb_s.iloc[-1])
        if len(tb_s) >= 28:
            daily_drift = float((tb_s.iloc[-1] - tb_s.iloc[-28]) / 28.0) * 0.25
        else:
            daily_drift = 0.0
        b_path = np.maximum(b_cut + daily_drift * np.arange(1, len(pred_dates) + 1, dtype=float), 1.0)
        r_sum += h_hat * b_path

    full_hist = ub.loc[ub["report_date"] <= cutoff].groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum().sort_index()
    daily_pr = pd.DataFrame({P_COL: full_hist["total_purchase_amt"], R_COL: full_hist["total_redeem_amt"]}, index=full_hist.index)
    return apply_causal_weekday_holiday_calibration_r(daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_sum)


def predict_r4_freq_channel_cross(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
) -> np.ndarray:
    """P0 Model R4: High-Freq vs Low-Freq x (consume vs transfer) Behavioral Cross-Model.

    Strictly inside <= cutoff, splits users by 60-day redeem frequency (>= 8 days vs < 8 days)
    and models 4 behavioral streams: (HF consume, HF transfer, LF consume, LF transfer).
    """
    hist = ub.loc[ub["report_date"] <= cutoff].copy()
    win60 = hist.loc[hist["report_date"] > cutoff - pd.Timedelta(days=60)]
    r_days = win60.loc[win60["total_redeem_amt"] > 0].groupby("user_id")["report_date"].nunique()
    hf_users = set(r_days[r_days >= 8].index)

    hist["is_hf"] = hist["user_id"].isin(hf_users)
    dates_all = pd.DatetimeIndex(sorted(hist["report_date"].unique()))
    tot_p = hist.groupby("report_date")["total_purchase_amt"].sum().reindex(dates_all, fill_value=0.0)
    tot_r = hist.groupby("report_date")["total_redeem_amt"].sum().reindex(dates_all, fill_value=0.0)

    r_sum = np.zeros(len(pred_dates), dtype=float)
    for is_hf in (True, False):
        sub_u = hist.loc[hist["is_hf"] == is_hf]
        for ch_col in ("consume_amt", "transfer_amt"):
            s = sub_u.groupby("report_date")[ch_col].sum().reindex(dates_all, fill_value=0.0)
            df_tmp = pd.DataFrame({"total_purchase_amt": tot_p, "total_redeem_amt": tot_r, "target": s}, index=dates_all)
            p_cp, _ = _fit_cp_huber_channel(df_tmp, "target", cutoff, pred_dates, as_purchase=False)
            r_sum += p_cp

    daily_pr = pd.DataFrame({P_COL: tot_p, R_COL: tot_r}, index=dates_all)
    return apply_causal_weekday_holiday_calibration_r(daily_pr, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=r_sum)


def predict_r5_oos_reconciled_redeem(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    top_r_pred: np.ndarray,
) -> np.ndarray:
    """P0 Model R5: Out-of-Sample Rolling-CV Weighted Hierarchical Reconciliation for Redeem.

    Fixes our earlier in-sample MinT-Shrink failure by estimating top vs bottom error covariance
    strictly from causal out-of-sample 14-day rolling holdout blocks inside <= cutoff.
    """
    ch_daily = aggregate_channel_daily(ub, cutoff)
    r2_now = predict_r2_channel_size_cross(ub, cutoff, pred_dates)
    bot_preds = np.column_stack([r2_now["consume_amt"], r2_now["tftobal_amt"], r2_now["tftocard_amt"]])
    # Scale bottom channels to match WHC-calibrated sum cleanly before reconciliation
    whc_ratio = r2_now["total_redeem"] / np.maximum(r2_now["total_redeem_raw"], 1.0)
    bot_preds = bot_preds * whc_ratio[:, None]

    # Collect strictly causal out-of-sample 14-day rolling residuals inside <= cutoff (up to 3 blocks)
    top_oos_res, bot_oos_res = [], []
    for k in (1, 2, 3):
        val_end = cutoff - pd.Timedelta(days=14 * (k - 1))
        val_start = val_end - pd.Timedelta(days=13)
        inner_cut = val_start - pd.Timedelta(days=1)
        if inner_cut < pd.Timestamp("2014-04-20"):
            continue
        val_dates = ch_daily.loc[(ch_daily.index >= val_start) & (ch_daily.index <= val_end)].index
        if len(val_dates) < 7:
            continue
        # Top inner proxy: CP-Huber on total_redeem_amt + WHC
        p_top_in, _ = _fit_cp_huber_channel(ch_daily, "total_redeem_amt", inner_cut, val_dates, as_purchase=False)
        daily_pr_in = pd.DataFrame(
            {P_COL: ch_daily.loc[:inner_cut, "total_purchase_amt"], R_COL: ch_daily.loc[:inner_cut, "total_redeem_amt"]}
        )
        p_top_in = apply_causal_weekday_holiday_calibration_r(daily_pr_in, cutoff=inner_cut, pred_dates=val_dates, base_redeem_pred=p_top_in)
        r2_in = predict_r2_channel_size_cross(ub, inner_cut, val_dates)
        w_in = r2_in["total_redeem"] / np.maximum(r2_in["total_redeem_raw"], 1.0)
        b_in = np.column_stack([r2_in["consume_amt"], r2_in["tftobal_amt"], r2_in["tftocard_amt"]]) * w_in[:, None]

        act_top = ch_daily.loc[val_dates, "total_redeem_amt"].to_numpy(dtype=float)
        act_bot = ch_daily.loc[val_dates, ["consume_amt", "tftobal_amt", "tftocard_amt"]].to_numpy(dtype=float)
        top_oos_res.append(act_top - p_top_in)
        bot_oos_res.append(act_bot - b_in)

    if not top_oos_res:
        # Short-window fallback (e.g. May fold with only 30d history): conservative 50/50 blend
        return 0.5 * top_r_pred + 0.5 * bot_preds.sum(axis=1)

    rec_top, _ = mint_shrink_reconcile(
        top_r_pred,
        bot_preds,
        np.concatenate(top_oos_res),
        np.vstack(bot_oos_res),
        shrinkage=0.7,
    )
    return rec_top


def _holiday_position_bucket(dates: pd.DatetimeIndex) -> np.ndarray:
    """Deterministic multi-day holiday position & post-holiday backlog bucket from public calendar."""
    pad_start = (dates.min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    pad_end = (dates.max() + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    cal = build_calendar(pad_start, pad_end).set_index("report_date")
    is_hol = cal["is_holiday"].to_numpy()
    is_mk = cal["is_makeup_workday"].to_numpy()
    idx_list = list(cal.index)
    pos_map = {}
    for i, d in enumerate(idx_list):
        if is_mk[i] == 1:
            pos_map[d] = "makeup_workday"
        elif is_hol[i] == 1:
            prev_h = is_hol[i - 1] if i > 0 else 0
            next_h = is_hol[i + 1] if i + 1 < len(idx_list) else 0
            if prev_h == 0:
                pos_map[d] = "hol_day1"
            elif next_h == 0:
                pos_map[d] = "hol_last"
            else:
                pos_map[d] = "hol_mid"
        elif i > 0 and is_hol[i - 1] == 1:
            pos_map[d] = "post_hol_d1"
        elif i + 1 < len(idx_list) and is_hol[i + 1] == 1:
            pos_map[d] = "pre_hol_d1"
        else:
            pos_map[d] = "normal"
    return np.asarray([pos_map[d] for d in dates], dtype=object)


def predict_r6_channel_event_pos_cal(
    ub: pd.DataFrame,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    base_r_channels: Dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """P1 Model R6: Channel-Specific Holiday Position & Post-Holiday Backlog Release Calibration.

    Explicitly separates:
    - hol_day1 / hol_mid / hol_last (e.g. Mid-Autumn Sep 8 is hol_last where tftobal recovers to 1.08x)
    - post_hol_d1 (backlog clearing release: tftocard surges ~1.24x while consume stays ~0.93x)
    - makeup_workday (bank clearing surge on Sun Sep 28)
    Shrunk hierarchically toward 1.0 strictly from <= cutoff historical residual ratios.
    """
    ch_daily = aggregate_channel_daily(ub, cutoff)
    if base_r_channels is None:
        base_r_channels = predict_r2_channel_size_cross(ub, cutoff, pred_dates)

    hist = ch_daily.loc[(ch_daily.index >= pd.Timestamp("2014-04-01")) & (ch_daily.index <= cutoff)]
    b_h = _holiday_position_bucket(hist.index)
    b_f = _holiday_position_bucket(pred_dates)

    # Normal workday baseline per channel strictly from <= cutoff
    cal_h = build_calendar(hist.index.min().strftime("%Y-%m-%d"), hist.index.max().strftime("%Y-%m-%d")).set_index("report_date").reindex(hist.index)
    norm_wd_mask = (b_h == "normal") & (cal_h["is_workday"].to_numpy() == 1)

    # Hierarchical shrinkage strength k
    k_map = {"hol_day1": 3.0, "hol_mid": 3.0, "hol_last": 3.0, "post_hol_d1": 4.0, "pre_hol_d1": 5.0, "makeup_workday": 4.0}
    total_cal = np.zeros(len(pred_dates), dtype=float)
    for ch in ("consume_amt", "tftobal_amt", "tftocard_amt"):
        arr = base_r_channels[ch].copy()
        wd_base = float(hist.loc[norm_wd_mask, ch].median()) if norm_wd_mask.any() else float(hist[ch].median())
        if wd_base <= 0:
            total_cal += arr
            continue
        # Compare channel's predicted event ratio vs historical median event ratio relative to normal workday
        for ev, k in k_map.items():
            idx_f = np.where(b_f == ev)[0]
            if not len(idx_f):
                continue
            idx_h = np.where(b_h == ev)[0]
            if not len(idx_h):
                continue
            hist_ratio = float(np.median(hist[ch].to_numpy(dtype=float)[idx_h]) / wd_base)
            # Current base forecast ratio relative to historical workday median
            pred_ratio = float(np.mean(arr[idx_f]) / wd_base)
            if pred_ratio <= 0:
                continue
            adj_raw = np.clip(hist_ratio / pred_ratio, 0.70, 1.35)
            n_ev = float(len(idx_h))
            mult = (n_ev * adj_raw + k * 1.0) / (n_ev + k)
            arr[idx_f] *= mult
        total_cal += arr
    return total_cal


def run_loho_holiday_validation(ub: pd.DataFrame) -> pd.DataFrame:
    """P1 Leave-One-Holiday-Out (LOHO) validation across Qingming, Labor Day, and Dragon Boat.

    Tests whether channel-specific holiday-position + post-holiday backlog calibration improves
    accuracy on held-out holiday blocks compared to uncalibrated channel predictions.
    """
    ch_daily = aggregate_channel_daily(ub, pd.Timestamp("2014-08-31"))
    hist = ch_daily.loc[(ch_daily.index >= pd.Timestamp("2014-04-01")) & (ch_daily.index <= pd.Timestamp("2014-08-31"))]
    buckets = _holiday_position_bucket(hist.index)
    cal = build_calendar("2014-04-01", "2014-08-31").set_index("report_date").reindex(hist.index)
    norm_wd = (buckets == "normal") & (cal["is_workday"].to_numpy() == 1)

    holidays = {
        "Qingming_2014-04": pd.date_range("2014-04-04", "2014-04-08", freq="D"),
        "LaborDay_2014-05": pd.date_range("2014-04-30", "2014-05-04", freq="D"),
        "DragonBoat_2014-06": pd.date_range("2014-05-30", "2014-06-03", freq="D"),
    }
    rows = []
    for hname, hdates in holidays.items():
        train_mask = ~hist.index.isin(hdates)
        # Baseline: simple weekday median per channel (no holiday-position adjustment)
        # Calibrated: channel-specific holiday-position multiplier learned from the other 2 holidays
        for d in hdates:
            b = buckets[hist.index.get_loc(d)]
            wd = d.dayofweek
            act_tot = float(hist.loc[d, "total_redeem_amt"])
            base_sum, cal_sum = 0.0, 0.0
            for ch in ("consume_amt", "tftobal_amt", "tftocard_amt"):
                tr_ch = hist.loc[train_mask, ch]
                tr_b = buckets[train_mask]
                tr_wd_base = float(hist.loc[train_mask & norm_wd, ch].median())
                wd_med = float(tr_ch.loc[tr_ch.index.dayofweek == wd].median())
                base_sum += wd_med
                ev_vals = tr_ch.to_numpy(dtype=float)[tr_b == b]
                if len(ev_vals) > 0 and tr_wd_base > 0:
                    ev_ratio = float(np.median(ev_vals) / tr_wd_base)
                    n_ev = float(len(ev_vals))
                    # Hierarchical shrink toward 1.0 (k=2.0 in LOHO where max 2 other holidays exist)
                    pred_c = tr_wd_base * ((n_ev * ev_ratio + 2.0 * (wd_med / tr_wd_base)) / (n_ev + 2.0))
                else:
                    pred_c = wd_med
                cal_sum += pred_c
            rows.append(
                {
                    "holiday_block": hname,
                    "date": d.strftime("%Y-%m-%d"),
                    "bucket": b,
                    "actual_r": act_tot,
                    "base_err": abs(base_sum - act_tot) / act_tot,
                    "cal_err": abs(cal_sum - act_tot) / act_tot,
                }
            )
    return pd.DataFrame(rows)
