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


def compute_lead_time_drift_audit(
    daily_df: pd.DataFrame,
    *,
    short_max_lead: int = 10,
    long_min_lead: int = 25,
) -> pd.DataFrame:
    """Measure pre-event vs month-start-frozen 28d baseline drift by forecast lead time.

    Quantifies `|pre28_before_day / pre28_at_cutoff - 1|` (in %) where `cutoff` is
    `month_start(day) - 1d`, matching the real month-start 30-day forecasting task.
    """
    rows = []
    for target_label, col in [("Purchase", P_COL), ("Redeem", R_COL)]:
        for regime, start_dt in [
            ("all_2013-09_to_2014-08", "2013-09-01"),
            ("mature_2014-04_to_2014-08", "2014-04-01"),
        ]:
            sub = daily_df.loc[start_dt:"2014-08-31"]
            short_d, long_d = [], []
            for dt in sub.index:
                cut = dt.replace(day=1) - pd.Timedelta(days=1)
                lead = int((dt - cut).days)
                pre_ev = daily_df.loc[dt - pd.Timedelta(days=28) : dt - pd.Timedelta(days=1), col]
                pre_cut = daily_df.loc[cut - pd.Timedelta(days=27) : cut, col]
                if len(pre_ev) >= 14 and len(pre_cut) >= 14 and float(pre_cut.mean()) > 0.0:
                    drift = abs(float(pre_ev.mean()) / float(pre_cut.mean()) - 1.0) * 100.0
                    if lead <= short_max_lead:
                        short_d.append(drift)
                    elif lead >= long_min_lead:
                        long_d.append(drift)
            rows.append(
                {
                    "target": target_label,
                    "regime": regime,
                    "n_short": len(short_d),
                    "short_lead_median_drift_pct": float(np.median(short_d)) if short_d else np.nan,
                    "short_lead_p90_drift_pct": float(np.percentile(short_d, 90)) if short_d else np.nan,
                    "n_long": len(long_d),
                    "long_lead_median_drift_pct": float(np.median(long_d)) if long_d else np.nan,
                    "long_lead_p90_drift_pct": float(np.percentile(long_d, 90)) if long_d else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _cluster_event_episodes(dates: Sequence[pd.Timestamp], max_gap_days: int = 3) -> list[list[pd.Timestamp]]:
    """Group chronologically sorted dates within `max_gap_days` into correlated event episodes."""
    ordered = sorted(dates)
    if not ordered:
        return []
    episodes: list[list[pd.Timestamp]] = [[ordered[0]]]
    for dt in ordered[1:]:
        if (dt - episodes[-1][-1]).days <= max_gap_days:
            episodes[-1].append(dt)
        else:
            episodes.append([dt])
    return episodes


def run_strict_causal_event_audit(
    daily_df: pd.DataFrame,
    mech1_bt_months: pd.DataFrame,
    prev_champ_bt_months: pd.DataFrame,
    *,
    holidays: set[pd.Timestamp],
    makeup_workdays: set[pd.Timestamp],
    specs: Sequence[tuple],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly chronological, forecast-origin-frozen event validation and placebo suite.

    Each entry in `specs` is either a 6-tuple:
        `(rule_name, tgt, eval_strs, sep_strs, alpha, use_prev)`
    or an 8-tuple:
        `(rule_name, tgt, eval_strs, sep_strs, alpha, use_prev, hist_pool_strs, train_start)`
    where `hist_pool_strs` (optional) overrides the historical date pool used to estimate
    the causal multiplier (e.g., all 2014 holiday days including weekends for the actual
    Mech1 production rule `apply_causal_weekday_holiday_calibration_r`) and `train_start`
    enforces the production training-window lower bound.

    For every evaluated target event `d`:
    - Forecast origin is frozen at `cutoff = month_start(d) - 1 day`.
    - Multiplier is estimated ONLY from `hist_pool_dates` with `train_start <= hist_d <= cutoff`.
    - Forecast baseline `pre28_at_cutoff` and fallback same-weekday 4-week median
      (`frozen_wd4_at_cutoff`) use ONLY data strictly `<= cutoff`.
    - Consecutive events within 3 days are clustered into episodes (`n_eval_episodes`);
      descriptive episode-level bootstrap 90% CIs are reported ONLY when `n_eval_episodes >= 4`
      (and remain descriptive, not exact i.i.d. tests, due to shared macro regimes/priors).
    - Three forecast-origin-frozen placebo controls exclude all holidays, makeup workdays,
      AND `+/-1d` holiday-adjacent transition days:
        1. `p1_same_wd`: same cutoff, same month, same day-of-week.
        2. `p2_same_lead`: same cutoff, same month, lead within `+/-7` days.
        3. `p3_mech1_same_wd`: `p1_same_wd` restricted to out-of-sample reference model months.
    """
    special_days = set(holidays) | set(makeup_workdays)
    adj_holidays: set[pd.Timestamp] = set()
    for hd in holidays:
        adj_holidays.add(hd - pd.Timedelta(days=1))
        adj_holidays.add(hd + pd.Timedelta(days=1))
    contaminated = special_days | adj_holidays

    def _pre28_before_event(col: str, dt: pd.Timestamp) -> float:
        s = daily_df.loc[dt - pd.Timedelta(days=28) : dt - pd.Timedelta(days=1), col]
        return float(s.mean()) if len(s) >= 14 else np.nan

    def _pre28_at_cutoff(col: str, cut: pd.Timestamp) -> float:
        s = daily_df.loc[cut - pd.Timedelta(days=27) : cut, col]
        return float(s.mean()) if len(s) >= 14 else np.nan

    def _frozen_wd4(col: str, target_dt: pd.Timestamp, cut: pd.Timestamp) -> float:
        hist = daily_df.loc[:cut, col]
        same_wd = hist[hist.index.dayofweek == target_dt.dayofweek].tail(4)
        return float(same_wd.median()) if len(same_wd) >= 2 else np.nan

    def _same_month_clean_mean(col: str, dt: pd.Timestamp) -> float:
        m_start = dt.replace(day=1)
        m_end = m_start + pd.offsets.MonthEnd(0)
        s = daily_df.loc[m_start:m_end, col]
        s = s[~s.index.isin(special_days)]
        return float(s.mean()) if len(s) > 0 else np.nan

    rng = np.random.default_rng(seed)
    summary_rows = []
    detail_rows = []

    for spec in specs:
        if len(spec) == 6:
            rule_name, tgt, ev_strs, sep_strs, alpha, use_prev = spec
            hist_pool_strs = ev_strs
            train_start_ts: pd.Timestamp | None = None
        elif len(spec) == 8:
            rule_name, tgt, ev_strs, sep_strs, alpha, use_prev, hist_pool_strs, train_start_str = spec
            train_start_ts = pd.Timestamp(train_start_str) if train_start_str is not None else None
        else:
            raise ValueError(f"Expected 6-tuple or 8-tuple spec, got len={len(spec)}")

        col = P_COL if tgt == "P" else R_COL
        bt_col = "purchase" if tgt == "P" else "redeem"
        ref_bt = prev_champ_bt_months if use_prev else mech1_bt_months
        dts = sorted(pd.Timestamp(x) for x in ev_strs)
        pool_dts = sorted(pd.Timestamp(x) for x in hist_pool_strs)

        pool_ratio_ev = {
            d: float(daily_df.loc[d, col]) / _pre28_before_event(col, d)
            for d in pool_dts
            if d in daily_df.index and np.isfinite(_pre28_before_event(col, d))
        }
        ev_ratio_ev = {d: float(daily_df.loc[d, col]) / _pre28_before_event(col, d) for d in dts}
        ev_ratio_cut = {
            d: float(daily_df.loc[d, col]) / _pre28_at_cutoff(col, d.replace(day=1) - pd.Timedelta(days=1))
            for d in dts
        }
        ev_ratio_month = {d: float(daily_df.loc[d, col]) / _same_month_clean_mean(col, d) for d in dts}

        eval_date_deltas: dict[pd.Timestamp, float] = {}
        ev_dpts, ev_dape = [], []
        m1_dpts, m1_dape = [], []
        p1_dpts, p1_dape = [], []
        p2_dpts, p2_dape = [], []
        p3_dpts, p3_dape = [], []

        for d in dts:
            cut = d.replace(day=1) - pd.Timedelta(days=1)
            lead = int((d - cut).days)
            prior = [
                x
                for x in pool_dts
                if x <= cut and x in pool_ratio_ev and (train_start_ts is None or x >= train_start_ts)
            ]
            act = float(daily_df.loc[d, col])
            m28_cut = _pre28_at_cutoff(col, cut)
            m28_ev = _pre28_before_event(col, d)
            in_ref_bt = d in ref_bt.index
            bp = float(ref_bt.loc[d, bt_col]) if in_ref_bt else _frozen_wd4(col, d, cut)
            bp_src = "prev154" if (in_ref_bt and use_prev) else ("mech1" if in_ref_bt else "frozen_wd4")

            if not prior:
                detail_rows.append(
                    {
                        "rule": rule_name,
                        "target": tgt,
                        "event_date": d.strftime("%Y-%m-%d"),
                        "weekday": d.strftime("%a"),
                        "cutoff": cut.strftime("%Y-%m-%d"),
                        "lead_days": lead,
                        "n_prior_events": 0,
                        "evaluated": False,
                        "bp_source": bp_src,
                        "actual_m_yuan": act / FEN_PER_MILLION_YUAN,
                        "pre28_cutoff_m_yuan": m28_cut / FEN_PER_MILLION_YUAN,
                        "pre28_event_m_yuan": m28_ev / FEN_PER_MILLION_YUAN,
                        "ratio_to_pre28_event": ev_ratio_ev[d],
                        "ratio_to_pre28_cutoff": ev_ratio_cut[d],
                        "ratio_to_same_month_clean": ev_ratio_month[d],
                        "prior_med_ratio": np.nan,
                        "base_pred_m_yuan": bp / FEN_PER_MILLION_YUAN,
                        "new_pred_m_yuan": np.nan,
                        "base_pts": float(cliff_points(abs(bp - act) / act)),
                        "new_pts": np.nan,
                        "delta_pts": np.nan,
                        "base_ape_pct": abs(bp - act) / act * 100.0,
                        "new_ape_pct": np.nan,
                        "delta_ape_pct": np.nan,
                    }
                )
                continue

            prior_med = float(np.median([pool_ratio_ev[x] for x in prior]))
            new_pred = max((1.0 - alpha) * bp + alpha * (prior_med * m28_cut), 1.0)
            b_pts = float(cliff_points(abs(bp - act) / act))
            n_pts = float(cliff_points(abs(new_pred - act) / act))
            b_ape = abs(bp - act) / act * 100.0
            n_ape = abs(new_pred - act) / act * 100.0
            d_pts = n_pts - b_pts
            d_ape = n_ape - b_ape

            eval_date_deltas[d] = d_pts
            ev_dpts.append(d_pts)
            ev_dape.append(d_ape)
            if in_ref_bt:
                m1_dpts.append(d_pts)
                m1_dape.append(d_ape)

            detail_rows.append(
                {
                    "rule": rule_name,
                    "target": tgt,
                    "event_date": d.strftime("%Y-%m-%d"),
                    "weekday": d.strftime("%a"),
                    "cutoff": cut.strftime("%Y-%m-%d"),
                    "lead_days": lead,
                    "n_prior_events": len(prior),
                    "evaluated": True,
                    "bp_source": bp_src,
                    "actual_m_yuan": act / FEN_PER_MILLION_YUAN,
                    "pre28_cutoff_m_yuan": m28_cut / FEN_PER_MILLION_YUAN,
                    "pre28_event_m_yuan": m28_ev / FEN_PER_MILLION_YUAN,
                    "ratio_to_pre28_event": ev_ratio_ev[d],
                    "ratio_to_pre28_cutoff": ev_ratio_cut[d],
                    "ratio_to_same_month_clean": ev_ratio_month[d],
                    "prior_med_ratio": prior_med,
                    "base_pred_m_yuan": bp / FEN_PER_MILLION_YUAN,
                    "new_pred_m_yuan": new_pred / FEN_PER_MILLION_YUAN,
                    "base_pts": b_pts,
                    "new_pts": n_pts,
                    "delta_pts": d_pts,
                    "base_ape_pct": b_ape,
                    "new_ape_pct": n_ape,
                    "delta_ape_pct": d_ape,
                }
            )

            # Same-cutoff, same-month, uncontaminated placebo controls
            m_start = d.replace(day=1)
            m_end = m_start + pd.offsets.MonthEnd(0)
            for pd_dt in pd.date_range(m_start, m_end):
                if pd_dt not in daily_df.index or pd_dt in contaminated or pd_dt == d:
                    continue
                pa = float(daily_df.loc[pd_dt, col])
                p_in_bt = pd_dt in ref_bt.index
                pb = float(ref_bt.loc[pd_dt, bt_col]) if p_in_bt else _frozen_wd4(col, pd_dt, cut)
                if not np.isfinite(pb):
                    continue
                pn = max((1.0 - alpha) * pb + alpha * (prior_med * m28_cut), 1.0)
                pd_pts = float(cliff_points(abs(pn - pa) / pa)) - float(cliff_points(abs(pb - pa) / pa))
                pd_ape = (abs(pn - pa) / pa - abs(pb - pa) / pa) * 100.0
                if pd_dt.dayofweek == d.dayofweek:
                    p1_dpts.append(pd_pts)
                    p1_dape.append(pd_ape)
                    if p_in_bt:
                        p3_dpts.append(pd_pts)
                        p3_dape.append(pd_ape)
                if abs((pd_dt - d).days) <= 7:
                    p2_dpts.append(pd_pts)
                    p2_dape.append(pd_ape)

        arr = np.asarray(ev_dpts, dtype=float)
        episodes = _cluster_event_episodes(list(eval_date_deltas.keys()), max_gap_days=3)
        ep_means = np.asarray(
            [float(np.mean([eval_date_deltas[dt] for dt in ep])) for ep in episodes],
            dtype=float,
        )
        n_ep = len(ep_means)
        if n_ep >= 4:
            boots = rng.choice(ep_means, size=(n_bootstrap, n_ep), replace=True).mean(axis=1)
            ci_lo, ci_hi = float(np.percentile(boots, 5)), float(np.percentile(boots, 95))
        else:
            ci_lo, ci_hi = np.nan, np.nan

        rm_vals = list(ev_ratio_month.values())
        re_vals = list(ev_ratio_ev.values())
        p1_mean = float(np.mean(p1_dpts)) if p1_dpts else np.nan
        p2_mean = float(np.mean(p2_dpts)) if p2_dpts else np.nan
        p3_mean = float(np.mean(p3_dpts)) if p3_dpts else np.nan
        mean_dpts = float(np.mean(arr)) if len(arr) else np.nan
        ep_mean_dpts = float(np.mean(ep_means)) if n_ep else np.nan
        # Strict offline promotion gate: >=4 distinct episodes, descriptive episode-bootstrap 90% CI > 0,
        # zero cliff loss, and clear negative separation on BOTH weekday and lead-time placebos (<= -0.5).
        strict_gate = bool(
            n_ep >= 4
            and np.isfinite(ci_lo)
            and ci_lo > 0.0
            and int((arr < 0).sum()) == 0
            and np.isfinite(p1_mean)
            and p1_mean <= -0.5
            and np.isfinite(p2_mean)
            and p2_mean <= -0.5
        )
        summary_rows.append(
            {
                "rule": rule_name,
                "target": tgt,
                "alpha": alpha,
                "n_total_events": len(dts),
                "n_eval_chronological": len(arr),
                "n_eval_episodes": n_ep,
                "n_eval_mech1": len(m1_dpts),
                "med_ratio_pre28_ev": float(np.median(re_vals)),
                "med_ratio_same_month_clean": float(np.median(rm_vals)),
                "iqr_ratio_same_month_clean": float(np.percentile(rm_vals, 75) - np.percentile(rm_vals, 25)),
                "causal_mean_delta_pts": mean_dpts,
                "episode_mean_delta_pts": ep_mean_dpts,
                "episode_ci90_lo": ci_lo,
                "episode_ci90_hi": ci_hi,
                "causal_worst_delta_pts": float(np.min(arr)) if len(arr) else np.nan,
                "causal_wins": int((arr > 0).sum()),
                "causal_ties": int((arr == 0).sum()),
                "causal_losses": int((arr < 0).sum()),
                "causal_mean_delta_ape_pct": float(np.mean(ev_dape)) if ev_dape else np.nan,
                "causal_ape_wins": int(sum(x < 0 for x in ev_dape)),
                "causal_ape_losses": int(sum(x > 0 for x in ev_dape)),
                "mech1_mean_delta_pts": float(np.mean(m1_dpts)) if m1_dpts else np.nan,
                "p1_same_wd_n": len(p1_dpts),
                "p1_same_wd_delta_pts": p1_mean,
                "p1_same_wd_delta_ape_pct": float(np.mean(p1_dape)) if p1_dape else np.nan,
                "p2_same_lead_n": len(p2_dpts),
                "p2_same_lead_delta_pts": p2_mean,
                "p2_same_lead_delta_ape_pct": float(np.mean(p2_dape)) if p2_dape else np.nan,
                "p3_mech1_same_wd_n": len(p3_dpts),
                "p3_mech1_same_wd_delta_pts": p3_mean,
                "strict_promotion_gate_passed": strict_gate,
                "sep_dates": ",".join(sep_strs),
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)
