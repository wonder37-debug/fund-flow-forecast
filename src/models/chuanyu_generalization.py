"""Generalization-focused statistical models and regime-aware evaluation for fund flow forecasting.

Preserves verified mechanisms of Chuanyu Purchase (macro level + sharp holiday/workday
structure) and Stage 5.2 Redeem (month-end day-of-month profile + outlier resilience) via:
1. Round 1 (archived): Ridge (P), June-2014 / causal Q90 outlier downweighting (R),
   Level-Shape decoupled blending (`Ctrl1`=149.6935, `Ctrl2`=150.2156).
2. Round 2 (verified online):
   - `apply_causal_weekday_holiday_calibration_r` (`Mech1` = **156.8797** NEW CHAMPION!):
     fixes Stage 5.2 R's weekday-holiday cliff on 2014-09-08 while keeping all other
     59 cells numerically identical to the 154.1104 baseline.
   - `predict_chuanyu_t1_cutoff_p` (`Mech3` = 151.7936, archived negative result):
     proved global OLS refitting with an added indicator disturbs all 30 days.
3. Round 3 (LOEO + Clean Non-Holiday Placebo verified local special-date calibrations
   applied directly on top of the 156.8797 `Mech1` champion without global refitting):
   - `apply_causal_local_event_calibration`: strictly causal median event-to-pre28d
     ratio calibration for verified event types (Post-holiday Day+1 Redeem backlog
     `n=7`, All-multi-day Holiday T-1 Purchase interest cutoff `n=6`, 7-day Golden
     Week T-1 Redeem drop `n=2`).

Monetary unit convention (consistent with docs/data_dictionary.md & docs/eda_report.md):
Raw amounts are integer fen (分); 1e8 fen = 1e6 yuan = 1 百万元 (1 million RMB).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from experiments.stage4 import cliff_points, summarize_fold
from src.models.chuanyu_reconstructed import (
    HOLIDAY_SPANS_2014,
    P_COL,
    PURCHASE_FEATURES_24,
    R_COL,
    REDEEM_FEATURES_19,
    build_chuanyu_features,
)

DEFAULT_STRESS_SHIFTS: tuple[float, ...] = (-0.08, -0.04, 0.0, 0.04, 0.08)
FEN_PER_MILLION_YUAN: float = 1e8

# Verified historical event dates (2013-07 ~ 2014-08, strictly from configs/holiday_calendar.json)
POST_HOLIDAY_DAY1_DATES: tuple[str, ...] = (
    "2013-09-22",
    "2013-10-08",
    "2014-01-02",
    "2014-02-07",
    "2014-04-08",
    "2014-05-04",
    "2014-06-03",
    "2014-09-09",
)
MULTIDAY_HOLIDAY_T1_DATES: tuple[str, ...] = (
    "2013-09-18",
    "2013-09-30",
    "2014-01-30",
    "2014-04-04",
    "2014-04-30",
    "2014-05-30",
    "2014-09-05",
    "2014-09-30",
)
GOLDEN_WEEK_7D_T1_DATES: tuple[str, ...] = (
    "2013-09-30",
    "2014-01-30",
    "2014-09-30",
)


def _holiday_date_set() -> set[pd.Timestamp]:
    hol: set[pd.Timestamp] = set()
    for a, b in HOLIDAY_SPANS_2014:
        hol.update(pd.date_range(a, b))
    return hol


def apply_causal_local_event_calibration(
    daily_df: pd.DataFrame,
    *,
    target_col: str,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    base_pred: np.ndarray,
    event_dates: Sequence[str | pd.Timestamp],
    blend_alpha: float = 0.50,
) -> np.ndarray:
    """Strictly causal local event-ratio calibration without global model refitting.

    Using ONLY observed event dates strictly <= cutoff, computes the median ratio
    `actual / pre_28d_mean` and blends `base_pred` toward `median_ratio * pre_28d_mean(cutoff)`
    ONLY on dates in `pred_dates` that match `event_dates`. All non-event dates are
    returned numerically identical to `base_pred`.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    out = np.asarray(base_pred, dtype=float).copy()
    if blend_alpha <= 0.0:
        return out

    ev_set = {pd.Timestamp(d) for d in event_dates}
    hist_evs = [d for d in sorted(ev_set) if d <= cutoff_ts and d in daily_df.index]
    if not hist_evs:
        return out

    ratios = []
    for ed in hist_evs:
        pre28 = daily_df.loc[ed - pd.Timedelta(days=28) : ed - pd.Timedelta(days=1), target_col]
        if len(pre28) >= 14 and float(pre28.mean()) > 0.0:
            ratios.append(float(daily_df.loc[ed, target_col]) / float(pre28.mean()))
    if not ratios:
        return out

    med_ratio = float(np.median(ratios))
    pre28_cut = float(daily_df.loc[cutoff_ts - pd.Timedelta(days=27) : cutoff_ts, target_col].mean())
    target_val = med_ratio * pre28_cut

    for i, dt in enumerate(pred_idx):
        if dt in ev_set:
            out[i] = (1.0 - blend_alpha) * out[i] + blend_alpha * target_val
    return np.maximum(out, 1.0)


def predict_chuanyu_t1_cutoff_p(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    include_t2: bool = False,
    feature_start: str = "2014-03-31",
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Chuanyu OLS Purchase augmented with Yu'e Bao T+1 holiday interest-cutoff indicator(s)."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    d = build_chuanyu_features(
        daily_df,
        feature_start=feature_start,
        cutoff=cutoff_ts,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
    )
    h = d["is_holiday"].astype(bool)
    first_h = h & ~h.shift(1, fill_value=False)
    d["is_t1_before_holiday"] = first_h.shift(-1, fill_value=False).astype(float)
    feats = list(PURCHASE_FEATURES_24) + ["is_t1_before_holiday"]
    if include_t2:
        d["is_t2_before_holiday"] = first_h.shift(-2, fill_value=False).astype(float)
        feats.append("is_t2_before_holiday")

    tr = d.loc[train_start:cutoff_ts].dropna(subset=[P_COL])
    te = d.loc[pred_idx]
    model = LinearRegression()
    model.fit(tr[feats].astype(float).to_numpy(), tr[P_COL].to_numpy(dtype=float))
    return np.maximum(model.predict(te[feats].astype(float).to_numpy()), 1.0)


def apply_causal_weekday_holiday_calibration_r(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    base_redeem_pred: np.ndarray,
    blend_alpha: float = 0.75,
    only_weekday_holiday: bool = True,
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Strictly causal statutory holiday calibration for Stage 5.2 Redeem (Mech1 = 156.8797)."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    out = np.asarray(base_redeem_pred, dtype=float).copy()
    hol_dates = _holiday_date_set()

    hist_hol = [
        d for d in sorted(hol_dates)
        if pd.Timestamp(train_start) <= d <= cutoff_ts and d in daily_df.index
    ]
    if not hist_hol or blend_alpha <= 0.0:
        return out

    ratios = []
    for hd in hist_hol:
        pre28 = float(daily_df.loc[hd - pd.Timedelta(days=28) : hd - pd.Timedelta(days=1), R_COL].mean())
        if pre28 > 0.0:
            ratios.append(float(daily_df.loc[hd, R_COL]) / pre28)
    if not ratios:
        return out

    med_ratio = float(np.median(ratios))
    pre28_cut = float(daily_df.loc[cutoff_ts - pd.Timedelta(days=27) : cutoff_ts, R_COL].mean())
    target_hol_val = med_ratio * pre28_cut

    for i, dt in enumerate(pred_idx):
        if dt in hol_dates:
            if only_weekday_holiday and dt.dayofweek >= 5:
                continue
            out[i] = (1.0 - blend_alpha) * out[i] + blend_alpha * target_hol_val
    return np.maximum(out, 1.0)


def predict_chuanyu_ridge_p(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    alpha: float = 5.0,
    feature_start: str = "2014-03-31",
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Level-preserving additive Ridge regression on Chuanyu P24 features (strictly <= cutoff)."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    d = build_chuanyu_features(
        daily_df,
        feature_start=feature_start,
        cutoff=cutoff_ts,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
    )
    tr = d.loc[train_start:cutoff_ts].dropna(subset=[P_COL])
    te = d.loc[pred_idx]
    Xtr = tr[PURCHASE_FEATURES_24].astype(float).to_numpy()
    Xte = te[PURCHASE_FEATURES_24].astype(float).to_numpy()
    y = tr[P_COL].to_numpy(dtype=float)
    if alpha <= 0.0:
        return np.maximum(LinearRegression().fit(Xtr, y).predict(Xte), 1.0)
    sc = StandardScaler()
    model = Ridge(alpha=alpha).fit(sc.fit_transform(Xtr), y)
    return np.maximum(model.predict(sc.transform(Xte)), 1.0)


def predict_chuanyu_per_capita_p(
    daily_df: pd.DataFrame,
    users_series: pd.Series,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    alpha: float = 5.0,
    feature_start: str = "2014-03-31",
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Per-capita Purchase model * linearly projected active users (reproducible negative-result test)."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    d = build_chuanyu_features(
        daily_df,
        feature_start=feature_start,
        cutoff=cutoff_ts,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
    )
    tr = d.loc[train_start:cutoff_ts].dropna(subset=[P_COL])
    te = d.loc[pred_idx]

    u_tr = users_series.loc[tr.index].to_numpy(dtype=float)
    t0 = pd.Timestamp(train_start)
    t_tr = (tr.index - t0).days.to_numpy(dtype=float).reshape(-1, 1)
    t_te = (pred_idx - t0).days.to_numpy(dtype=float).reshape(-1, 1)
    u_te = np.maximum(LinearRegression().fit(t_tr, u_tr).predict(t_te), 1.0)

    y_pc = tr[P_COL].to_numpy(dtype=float) / u_tr
    sc = StandardScaler()
    Xs = sc.fit_transform(tr[PURCHASE_FEATURES_24].astype(float).to_numpy())
    Xts = sc.transform(te[PURCHASE_FEATURES_24].astype(float).to_numpy())
    pred_pc = Ridge(alpha=alpha).fit(Xs, y_pc).predict(Xts)
    return np.maximum(pred_pc * u_te, 1.0)


def predict_chuanyu_june_deweighted_r(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    june_weight: float = 0.25,
    alpha: float = 10.0,
    downweight_month: int | None = 6,
    feature_start: str = "2014-03-31",
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Chuanyu R19 OLS/Ridge regression with optional month downweighting (strictly <= cutoff)."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    d = build_chuanyu_features(
        daily_df,
        feature_start=feature_start,
        cutoff=cutoff_ts,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
    )
    tr = d.loc[train_start:cutoff_ts].dropna(subset=[R_COL])
    te = d.loc[pred_idx]
    if downweight_month is not None:
        sw = np.where(tr.index.month == downweight_month, june_weight, 1.0)
    else:
        sw = np.ones(len(tr), dtype=float)
    Xtr = tr[REDEEM_FEATURES_19].astype(float).to_numpy()
    Xte = te[REDEEM_FEATURES_19].astype(float).to_numpy()
    y = tr[R_COL].to_numpy(dtype=float)
    if alpha <= 0.0:
        return np.maximum(LinearRegression().fit(Xtr, y, sample_weight=sw).predict(Xte), 1.0)
    sc = StandardScaler()
    model = Ridge(alpha=alpha).fit(sc.fit_transform(Xtr), y, sample_weight=sw)
    return np.maximum(model.predict(sc.transform(Xte)), 1.0)


def predict_chuanyu_causal_outlier_r(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    upper_quantile: float = 0.90,
    outlier_weight: float = 0.25,
    alpha: float = 10.0,
    feature_start: str = "2014-03-31",
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Data-driven causal Redeem outlier downweighting (no hardcoded month; strictly <= cutoff)."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    d = build_chuanyu_features(
        daily_df,
        feature_start=feature_start,
        cutoff=cutoff_ts,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
    )
    tr = d.loc[train_start:cutoff_ts].dropna(subset=[R_COL])
    te = d.loc[pred_idx]
    y = tr[R_COL].to_numpy(dtype=float)
    q_thresh = float(np.quantile(y, upper_quantile))
    sw = np.where(y > q_thresh, outlier_weight, 1.0)
    Xtr = tr[REDEEM_FEATURES_19].astype(float).to_numpy()
    Xte = te[REDEEM_FEATURES_19].astype(float).to_numpy()
    if alpha <= 0.0:
        return np.maximum(LinearRegression().fit(Xtr, y, sample_weight=sw).predict(Xte), 1.0)
    sc = StandardScaler()
    model = Ridge(alpha=alpha).fit(sc.fit_transform(Xtr), y, sample_weight=sw)
    return np.maximum(model.predict(sc.transform(Xte)), 1.0)


def level_shape_decoupled_blend(
    level_anchor: np.ndarray,
    shape_components: dict[str, np.ndarray],
    shape_weights: dict[str, float],
) -> np.ndarray:
    """Preserve `level_anchor`'s mean over a horizon while blending unit-mean shapes."""
    total_w = sum(shape_weights.values())
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(f"Shape weights must sum to 1.0, got {total_w}")
    if any(w < -1e-9 for w in shape_weights.values()):
        raise ValueError(f"Shape weights must be non-negative: {shape_weights}")

    anchor = np.asarray(level_anchor, dtype=float)
    target_mean = float(anchor.mean())
    blended_shape = np.zeros_like(anchor, dtype=float)
    for key, w in shape_weights.items():
        if w != 0.0:
            arr = np.maximum(np.asarray(shape_components[key], dtype=float), 1.0)
            blended_shape += w * (arr / float(arr.mean()))
    return np.maximum(target_mean * blended_shape, 1.0)


def causal_macro_level_diagnostic(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_p: np.ndarray,
    pred_r: np.ndarray,
    train_start: str = "2014-04-01",
    recent_days: int = 28,
    tolerance: float = 0.08,
) -> dict[str, float | bool]:
    """Purely causal pre-cutoff macro drift diagnostic (no post-hoc hardcoded September range)."""
    cutoff_ts = pd.Timestamp(cutoff)
    hist = daily_df.loc[train_start:cutoff_ts].dropna(subset=[P_COL, R_COL])
    recent = hist.tail(recent_days)

    out: dict[str, float | bool] = {}
    for prefix, col, pred in [("p", P_COL, pred_p), ("r", R_COL, pred_r)]:
        apr_m = float(hist[col].mean())
        rec_m = float(recent[col].mean())
        lo = min(apr_m, rec_m) * (1.0 - tolerance)
        hi = max(apr_m, rec_m) * (1.0 + tolerance)
        pm = float(np.mean(pred))
        out[f"{prefix}_apr_mean_m_yuan"] = apr_m / FEN_PER_MILLION_YUAN
        out[f"{prefix}_rec28_mean_m_yuan"] = rec_m / FEN_PER_MILLION_YUAN
        out[f"{prefix}_causal_lo_m_yuan"] = lo / FEN_PER_MILLION_YUAN
        out[f"{prefix}_causal_hi_m_yuan"] = hi / FEN_PER_MILLION_YUAN
        out[f"{prefix}_within_causal_envelope"] = bool(lo <= pm <= hi)
    return out


def evaluate_target_regime_aware(
    folds: pd.Series,
    actual: np.ndarray,
    pred: np.ndarray,
    *,
    shifts: Sequence[float] = DEFAULT_STRESS_SHIFTS,
) -> dict[str, float]:
    """Evaluate single-target predictions under raw, pure-shape, and level-shift stress regimes."""
    a_all = np.asarray(actual, dtype=float)
    p_all = np.maximum(np.asarray(pred, dtype=float), 1.0)

    raw_11, shp_11, stress_m_11, stress_min_11, bias_11, bad_11 = [], [], [], [], [], []
    m4_raw, m4_shp, m4_stress = [], [], []
    aug_raw = aug_shp = np.nan

    for fold_name, idx in folds.groupby(folds).groups.items():
        a = a_all[idx]
        p = p_all[idx]
        e0 = np.abs(p - a) / a
        r0 = float(30.0 * cliff_points(e0).mean())
        p_norm = p * (float(a.mean()) / float(p.mean()))
        s0 = float(30.0 * cliff_points(np.abs(p_norm - a) / a).mean())
        st = [
            float(30.0 * cliff_points(np.abs(p - a * (1.0 + d)) / (a * (1.0 + d))).mean())
            for d in shifts
        ]
        raw_11.append(r0)
        shp_11.append(s0)
        stress_m_11.append(float(np.mean(st)))
        stress_min_11.append(float(np.min(st)))
        bias_11.append(float(p.sum() / a.sum() - 1.0))
        bad_11.append(float((e0 > 0.30).mean()))
        if str(fold_name).startswith("month_"):
            m4_raw.append(r0)
            m4_shp.append(s0)
            m4_stress.append(float(np.mean(st)))
        if fold_name == "month_2014-08":
            aug_raw, aug_shp = r0, s0

    return {
        "raw_11f": float(np.mean(raw_11)),
        "shape_11f": float(np.mean(shp_11)),
        "stress_mean_11f": float(np.mean(stress_m_11)),
        "stress_min_11f": float(np.mean(stress_min_11)),
        "m4_raw": float(np.mean(m4_raw)),
        "m4_shape": float(np.mean(m4_shp)),
        "m4_stress_mean": float(np.mean(m4_stress)),
        "aug_raw": float(aug_raw),
        "aug_shape": float(aug_shp),
        "bias_11f": float(np.mean(bias_11)),
        "bad_day_rate_11f": float(np.mean(bad_11)),
    }


def evaluate_joint_regime_aware(
    folds: pd.Series,
    actual_p: np.ndarray,
    actual_r: np.ndarray,
    pred_p: np.ndarray,
    pred_r: np.ndarray,
    *,
    shifts: Sequence[float] = DEFAULT_STRESS_SHIFTS,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate joint (Purchase, Redeem) predictions with 2D independent (delta_P, delta_R) stress grid."""
    ap_all = np.asarray(actual_p, dtype=float)
    ar_all = np.asarray(actual_r, dtype=float)
    pp_all = np.maximum(np.asarray(pred_p, dtype=float), 1.0)
    pr_all = np.maximum(np.asarray(pred_r, dtype=float), 1.0)
    d_lo, d_hi = min(shifts), max(shifts)

    fold_rows = []
    for fold_name, idx in sorted(folds.groupby(folds).groups.items()):
        ap, ar = ap_all[idx], ar_all[idx]
        pp, pr = pp_all[idx], pr_all[idx]
        m = summarize_fold(np.column_stack([ap, ar]), np.column_stack([pp, pr]))
        sp = float(30.0 * cliff_points(np.abs(pp * (ap.mean() / pp.mean()) - ap) / ap).mean())
        sr = float(30.0 * cliff_points(np.abs(pr * (ar.mean() / pr.mean()) - ar) / ar).mean())

        p_scores = {
            d: float(30.0 * cliff_points(np.abs(pp - ap * (1.0 + d)) / (ap * (1.0 + d))).mean())
            for d in shifts
        }
        r_scores = {
            d: float(30.0 * cliff_points(np.abs(pr - ar * (1.0 + d)) / (ar * (1.0 + d))).mean())
            for d in shifts
        }
        grid_2d = [0.45 * p_scores[dp] + 0.55 * r_scores[dr] for dp in shifts for dr in shifts]
        opp_shock = min(
            0.45 * p_scores[d_hi] + 0.55 * r_scores[d_lo],
            0.45 * p_scores[d_lo] + 0.55 * r_scores[d_hi],
        )

        ep = np.abs(pp - ap) / ap
        er = np.abs(pr - ar) / ar
        fold_rows.append(
            {
                "fold": fold_name,
                "shape_p": sp,
                "shape_r": sr,
                "shape_cliff": 0.45 * sp + 0.55 * sr,
                "stress_mean_2d": float(np.mean(grid_2d)),
                "stress_min_2d": float(np.min(grid_2d)),
                "stress_opp_shock": float(opp_shock),
                "purchase_mape": float(ep.mean()),
                "redeem_mape": float(er.mean()),
                "zero_p_days": int((ep > 0.30).sum()),
                "zero_r_days": int((er > 0.30).sum()),
                "zero_total_days": int((ep > 0.30).sum() + (er > 0.30).sum()),
                **m,
            }
        )

    fdf = pd.DataFrame(fold_rows).sort_values("fold").reset_index(drop=True)
    fidx = fdf.set_index("fold")
    mat_m = fidx.loc[["month_2014-05", "month_2014-06", "month_2014-07"]]
    mat_w = fidx.loc[["weekly_2014-06-21", "weekly_2014-06-28"]]
    m_all = fidx[fidx.index.str.startswith("month_")]
    w_all = fidx[fidx.index.str.startswith("weekly_")]

    summary = {
        "raw_11f": float(fidx["cliff"].mean()),
        "shape_11f": float(fidx["shape_cliff"].mean()),
        "shape_p_11f": float(fidx["shape_p"].mean()),
        "shape_r_11f": float(fidx["shape_r"].mean()),
        "stress_mean_2d_11f": float(fidx["stress_mean_2d"].mean()),
        "stress_min_2d_11f": float(fidx["stress_min_2d"].mean()),
        "stress_opp_shock_11f": float(fidx["stress_opp_shock"].mean()),
        "selection_cliff": float(0.5 * mat_m["cliff"].mean() + 0.5 * mat_w["cliff"].mean()),
        "aug_month_cliff": float(fidx.loc["month_2014-08", "cliff"]),
        "aug_weekly_cliff": float(fidx.loc["weekly_2014-08-02", "cliff"]),
        "m4_raw": float(m_all["cliff"].mean()),
        "m4_shape": float(m_all["shape_cliff"].mean()),
        "w7_raw": float(w_all["cliff"].mean()),
        "worst_fold_cliff": float(fidx["cliff"].min()),
        "std_11f": float(fidx["cliff"].std()),
        "purchase_mape_11f": float(fidx["purchase_mape"].mean()),
        "redeem_mape_11f": float(fidx["redeem_mape"].mean()),
        "purchase_bias_11f": float(fidx["purchase_bias"].mean()),
        "redeem_bias_11f": float(fidx["redeem_bias"].mean()),
        "zero_total_days_11f": int(fidx["zero_total_days"].sum()),
    }
    return summary, fdf
