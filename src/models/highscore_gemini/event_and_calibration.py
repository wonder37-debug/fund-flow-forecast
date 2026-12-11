"""Route B1: Similar-day / event-aware calibration, robust CP-Huber, and decision-theoretic shrinkage.

Mechanisms implemented (all strictly causal <= cutoff):
1. `predict_b1_robust_cp_huber`:
   - Upgrades ChuanyuXue periodic rates (`purchase_weekdayrate`, `redeem_dayrate`, etc.) from
     raw arithmetic means (vulnerable to June 16 IPO / holiday spikes) to median-based rates
     computed on non-holiday history, plus a Payday-Weekend Alignment feature (paydays 10/15/20
     falling on a weekend vs shifted Friday/Monday).
   - Fits fixed-scale Huber IRLS for BOTH Purchase (`PURCHASE_FEATURES_24`) and Redeem
     (`REDEEM_FEATURES_19`), testing whether CP-Huber-R can strengthen Redeem alongside TNE+WHC.
2. `apply_causal_eb_event_calibration`:
   - Hierarchical Empirical Bayes shrinkage of event-to-pre28d ratios across statutory weekday
     holidays, makeup workdays, post-holiday Day+1, and multi-day holiday T-1:
     `ratio_eb = (n * med_ratio + kappa * prior_ratio) / (n + kappa)`.
3. `apply_causal_asymmetric_cliff_shrinkage`:
   - Decision-theoretic point forecast calibration for Tianchi's asymmetric relative-error cliff
     score `cliff(|c * y_hat - y| / y)`. Estimates the optimal multiplicative factor `c*`
     (optionally separate for weekday vs weekend, shrunk toward 1.0 via Empirical Bayes)
     strictly from in-history causal residuals `<= cutoff`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from experiments.stage4 import cliff_points
from src.models.cahe_purchase_huber import fit_huber
from src.models.chuanyu_generalization import (
    MULTIDAY_HOLIDAY_T1_DATES,
    POST_HOLIDAY_DAY1_DATES,
)
from src.models.chuanyu_reconstructed import (
    HOLIDAY_SPANS_2014,
    MAKEUP_WORKDAYS_2014,
    P_COL,
    PURCHASE_FEATURES_24,
    R_COL,
    REDEEM_FEATURES_19,
    build_chuanyu_features,
)

PAYDAY_DOMS: tuple[int, ...] = (10, 15, 20)


def _holiday_set_2014() -> set[pd.Timestamp]:
    hol: set[pd.Timestamp] = set()
    for a, b in HOLIDAY_SPANS_2014:
        hol.update(pd.date_range(a, b))
    return hol


def build_robust_chuanyu_features(
    daily_df: pd.DataFrame,
    *,
    feature_start: str = "2014-03-31",
    cutoff: str | pd.Timestamp = "2014-08-31",
    horizon_end: str | pd.Timestamp = "2014-10-14",
    use_median_rates: bool = True,
    exclude_holidays_from_rates: bool = True,
) -> pd.DataFrame:
    """Causal Chuanyu features with outlier-cleaned median periodic rates and payday alignment."""
    cutoff_ts = pd.Timestamp(cutoff)
    d = build_chuanyu_features(
        daily_df,
        feature_start=feature_start,
        cutoff=cutoff_ts,
        horizon_end=horizon_end,
    )

    if use_median_rates:
        max_month = min(int(cutoff_ts.month) + 1, 9)
        for m in range(4, max_month + 1):
            month_start = pd.Timestamp(2014, m, 1)
            hist_end = min(month_start - pd.Timedelta(days=1), cutoff_ts)
            hist = d.loc[(d.index <= hist_end) & d[P_COL].notna()]
            if exclude_holidays_from_rates:
                clean_hist = hist[~hist["is_holiday"]]
                if len(clean_hist) >= 14:
                    hist = clean_hist
            mask = d["month"] == m
            if len(hist) == 0:
                continue
            denom = max(hist["month"].nunique() - 1, 1)
            for label, pre in [(P_COL, "purchase"), (R_COL, "redeem")]:
                med_all = float(hist[label].median())
                if med_all <= 0:
                    continue
                rate = hist.groupby("weekday")[label].median() / med_all
                counts = hist.groupby(["day", "weekday"]).size().rename("n").reset_index()
                counts["wr"] = counts["weekday"].map(rate)
                dayrate = (counts["n"] * counts["wr"]).groupby(counts["day"]).sum() / denom
                d.loc[mask, pre + "_weekdayrate"] = d.loc[mask, "weekday"].map(rate)
                d.loc[mask, pre + "_dayrate"] = d.loc[mask, pre + "_weekdayrate"] / d.loc[mask, "day"].map(dayrate)

        for c in ["purchase_weekdayrate", "redeem_weekdayrate", "purchase_dayrate", "redeem_dayrate"]:
            med = d[c].median() if d[c].notna().any() else 1.0
            d[c] = d[c].fillna(1.0 if pd.isna(med) else med)

    # Payday-Weekend Alignment features (strictly calendar-deterministic)
    is_payday_dom = d["day"].isin(PAYDAY_DOMS)
    d["is_payday_weekday"] = (is_payday_dom & (d["weekday"] < 5) & ~d["is_holiday"]).astype(float)
    d["is_payday_weekend"] = (is_payday_dom & (d["weekday"] >= 5)).astype(float)
    # Friday before a Saturday/Sunday payday
    next1_pay_we = d["is_payday_weekend"].shift(-1, fill_value=0.0)
    next2_pay_we = d["is_payday_weekend"].shift(-2, fill_value=0.0)
    d["is_payday_shift_friday"] = ((d["weekday"] == 4) & ((next1_pay_we > 0) | (next2_pay_we > 0))).astype(float)
    return d


def predict_b1_robust_cp_huber(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-04-01",
    use_median_rates: bool = True,
    add_payday_features: bool = False,
) -> pd.DataFrame:
    """Fit fixed-scale Huber IRLS on (optionally cleaned) CP features for both P and R."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    d = build_robust_chuanyu_features(
        daily_df,
        cutoff=cutoff_ts,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
        use_median_rates=use_median_rates,
        exclude_holidays_from_rates=use_median_rates,
    )
    train = d.loc[train_start:cutoff_ts].dropna(subset=[P_COL, R_COL])
    test = d.loc[pred_idx]

    extra = ["is_payday_weekday", "is_payday_weekend", "is_payday_shift_friday"] if add_payday_features else []
    out = pd.DataFrame(index=pred_idx)
    for col, base_feats in [(P_COL, PURCHASE_FEATURES_24), (R_COL, REDEEM_FEATURES_19)]:
        feats = list(base_feats) + extra
        x_tr = train[feats].to_numpy(dtype=float)
        y_tr = train[col].to_numpy(dtype=float)
        x_te = test[feats].to_numpy(dtype=float)
        ols = LinearRegression().fit(x_tr, y_tr)
        fit = fit_huber(x_tr, y_tr, ols)
        pred = fit.predict(x_te) if fit.coef is not None else ols.predict(x_te)
        out[col] = np.maximum(pred, 1.0)
    return out


def apply_causal_eb_event_calibration(
    daily_df: pd.DataFrame,
    *,
    target_col: str,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    base_pred: np.ndarray,
    kappa: float = 3.0,
    blend_alpha: float = 0.65,
    enable_weekday_holiday: bool = True,
    enable_makeup: bool = True,
    enable_post_holiday_d1: bool = False,
    enable_t1_before_holiday: bool = False,
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Hierarchical Empirical-Bayes causal event calibration.

    For each enabled event class, computes historical `actual / pre_28d_mean` ratios strictly
    `<= cutoff`, shrinks the median ratio toward 1.0 via `w = n / (n + kappa)`, and blends
    only matching dates in `pred_dates` toward `eb_ratio * pre_28d_mean(cutoff)`.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    out = np.asarray(base_pred, dtype=float).copy()
    if blend_alpha <= 0.0:
        return np.maximum(out, 1.0)

    df = daily_df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    pre28_cut = float(df.loc[cutoff_ts - pd.Timedelta(days=27) : cutoff_ts, target_col].mean())
    if not np.isfinite(pre28_cut) or pre28_cut <= 0.0:
        return np.maximum(out, 1.0)

    hol_2014 = _holiday_set_2014()
    event_groups: list[tuple[set[pd.Timestamp], set[pd.Timestamp]]] = []

    if enable_weekday_holiday:
        # Pool all 2014 statutory holidays for ratio estimation; apply to weekday holidays
        pool = {d for d in hol_2014 if d >= pd.Timestamp(train_start)}
        apply_set = {d for d in hol_2014 if d.dayofweek < 5}
        event_groups.append((pool, apply_set))
    if enable_makeup:
        mk_all = {
            pd.Timestamp(x)
            for x in ["2013-09-22", "2013-09-29", "2013-10-12", "2014-01-26", "2014-02-08", *MAKEUP_WORKDAYS_2014]
        }
        event_groups.append((mk_all, mk_all))
    if enable_post_holiday_d1:
        post_all = {pd.Timestamp(x) for x in POST_HOLIDAY_DAY1_DATES}
        event_groups.append((post_all, post_all))
    if enable_t1_before_holiday:
        t1_all = {pd.Timestamp(x) for x in MULTIDAY_HOLIDAY_T1_DATES}
        event_groups.append((t1_all, t1_all))

    for pool_dates, apply_dates in event_groups:
        hist_evs = [d for d in sorted(pool_dates) if d <= cutoff_ts and d in df.index]
        ratios = []
        for ed in hist_evs:
            pre28 = df.loc[ed - pd.Timedelta(days=28) : ed - pd.Timedelta(days=1), target_col]
            if len(pre28) >= 14 and float(pre28.mean()) > 0.0:
                ratios.append(float(df.loc[ed, target_col]) / float(pre28.mean()))
        if not ratios:
            continue
        n = len(ratios)
        med_r = float(np.median(ratios))
        eb_r = (n * med_r + kappa * 1.0) / (n + kappa)
        target_val = eb_r * pre28_cut
        eff_alpha = blend_alpha * (n / (n + 1.0))
        for i, dt in enumerate(pred_idx):
            if dt in apply_dates:
                out[i] = (1.0 - eff_alpha) * out[i] + eff_alpha * target_val

    return np.maximum(out, 1.0)


def estimate_causal_cliff_multiplier(
    actual: np.ndarray,
    fitted: np.ndarray,
    *,
    grid: np.ndarray | None = None,
    shrink_prior_n: float = 30.0,
    min_mult: float = 0.88,
    max_mult: float = 1.05,
) -> float:
    """Find multiplier `c*` maximizing Tianchi cliff score on historical (actual, fitted) pairs,
    shrunk toward 1.0 by `n / (n + shrink_prior_n)` to prevent small-sample overfitting.
    """
    a = np.asarray(actual, dtype=float)
    f = np.asarray(fitted, dtype=float)
    mask = np.isfinite(a) & np.isfinite(f) & (a > 0) & (f > 0)
    a, f = a[mask], f[mask]
    n = len(a)
    if n < 7:
        return 1.0
    if grid is None:
        grid = np.linspace(min_mult, max_mult, 86)
    best_c = 1.0
    best_score = -1.0
    for c in grid:
        err = np.abs(c * f - a) / a
        sc = float(cliff_points(err).mean())
        if sc > best_score:
            best_score = sc
            best_c = float(c)
    # Empirical-Bayes shrinkage toward 1.0
    c_shrunk = (n * best_c + shrink_prior_n * 1.0) / (n + shrink_prior_n)
    return float(np.clip(c_shrunk, min_mult, max_mult))


def apply_causal_asymmetric_cliff_shrinkage(
    hist_actual: pd.Series,
    hist_fitted: pd.Series,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    base_pred: np.ndarray,
    *,
    split_weekend: bool = True,
    shrink_prior_n: float = 30.0,
    min_mult: float = 0.90,
    max_mult: float = 1.03,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply strictly causal asymmetric cliff-optimal multiplicative calibration."""
    pred_idx = pd.DatetimeIndex(pred_dates)
    out = np.asarray(base_pred, dtype=float).copy()
    aligned = pd.DataFrame({"a": hist_actual, "f": hist_fitted}).dropna()
    if aligned.empty:
        return np.maximum(out, 1.0), {"c_global": 1.0}

    c_global = estimate_causal_cliff_multiplier(
        aligned["a"].to_numpy(),
        aligned["f"].to_numpy(),
        shrink_prior_n=shrink_prior_n,
        min_mult=min_mult,
        max_mult=max_mult,
    )
    if not split_weekend:
        return np.maximum(out * c_global, 1.0), {"c_global": c_global}

    is_we_hist = aligned.index.dayofweek >= 5
    c_wd = estimate_causal_cliff_multiplier(
        aligned.loc[~is_we_hist, "a"].to_numpy(),
        aligned.loc[~is_we_hist, "f"].to_numpy(),
        shrink_prior_n=shrink_prior_n,
        min_mult=min_mult,
        max_mult=max_mult,
    )
    c_we = estimate_causal_cliff_multiplier(
        aligned.loc[is_we_hist, "a"].to_numpy(),
        aligned.loc[is_we_hist, "f"].to_numpy(),
        shrink_prior_n=shrink_prior_n,
        min_mult=min_mult,
        max_mult=max_mult,
    )
    for i, dt in enumerate(pred_idx):
        out[i] *= c_we if dt.dayofweek >= 5 else c_wd
    return np.maximum(out, 1.0), {"c_global": c_global, "c_wd": c_wd, "c_we": c_we}
