"""Generalization-focused statistical models and regime-aware evaluation for fund flow forecasting.

Preserves verified mechanisms of Chuanyu Purchase (macro level + holiday structure)
and Stage 5.2 Redeem (June-outlier resilience + calibrated level) via:
1. Level-preserving additive Ridge regularization for Purchase (taming P24 collinearity).
2. June-2014 618/mid-year liquidity outlier downweighting for Chuanyu Redeem.
3. Causal Level-Shape Decoupled Ensembling (preserving verified macro level while
   combining superior unit-normalized calendar/holiday shapes).
4. Regime-Aware Evaluation (Pure Shape Score + Level-Shift Stress Testing across
   delta in {-8%, -4%, 0%, +4%, +8%}).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from experiments.stage4 import cliff_points, summarize_fold
from src.models.chuanyu_reconstructed import (
    P_COL,
    PURCHASE_FEATURES_24,
    R_COL,
    REDEEM_FEATURES_19,
    build_chuanyu_features,
)

DEFAULT_STRESS_SHIFTS: tuple[float, ...] = (-0.08, -0.04, 0.0, 0.04, 0.08)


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
    sc = StandardScaler()
    Xs = sc.fit_transform(tr[PURCHASE_FEATURES_24].astype(float).to_numpy())
    Xts = sc.transform(te[PURCHASE_FEATURES_24].astype(float).to_numpy())
    model = Ridge(alpha=alpha)
    model.fit(Xs, tr[P_COL].to_numpy(dtype=float))
    return np.maximum(model.predict(Xts), 1.0)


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
    feature_start: str = "2014-03-31",
    train_start: str = "2014-04-01",
) -> np.ndarray:
    """Chuanyu R19 Ridge regression downweighting June 2014 (618/mid-year liquidity outlier)."""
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
    sw = np.where(
        (tr.index >= pd.Timestamp("2014-06-01")) & (tr.index <= pd.Timestamp("2014-06-30")),
        june_weight,
        1.0,
    )
    sc = StandardScaler()
    Xs = sc.fit_transform(tr[REDEEM_FEATURES_19].astype(float).to_numpy())
    Xts = sc.transform(te[REDEEM_FEATURES_19].astype(float).to_numpy())
    model = Ridge(alpha=alpha)
    model.fit(Xs, tr[R_COL].to_numpy(dtype=float), sample_weight=sw)
    return np.maximum(model.predict(Xts), 1.0)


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
    """Evaluate joint (Purchase, Redeem) predictions with raw, shape, and regime-stress metrics."""
    ap_all = np.asarray(actual_p, dtype=float)
    ar_all = np.asarray(actual_r, dtype=float)
    pp_all = np.maximum(np.asarray(pred_p, dtype=float), 1.0)
    pr_all = np.maximum(np.asarray(pred_r, dtype=float), 1.0)

    fold_rows = []
    for fold_name, idx in sorted(folds.groupby(folds).groups.items()):
        ap, ar = ap_all[idx], ar_all[idx]
        pp, pr = pp_all[idx], pr_all[idx]
        m = summarize_fold(np.column_stack([ap, ar]), np.column_stack([pp, pr]))
        sp = float(30.0 * cliff_points(np.abs(pp * (ap.mean() / pp.mean()) - ap) / ap).mean())
        sr = float(30.0 * cliff_points(np.abs(pr * (ar.mean() / pr.mean()) - ar) / ar).mean())
        st = [
            0.45 * float(30.0 * cliff_points(np.abs(pp - ap * (1.0 + d)) / (ap * (1.0 + d))).mean())
            + 0.55 * float(30.0 * cliff_points(np.abs(pr - ar * (1.0 + d)) / (ar * (1.0 + d))).mean())
            for d in shifts
        ]
        ep = np.abs(pp - ap) / ap
        er = np.abs(pr - ar) / ar
        fold_rows.append(
            {
                "fold": fold_name,
                "shape_p": sp,
                "shape_r": sr,
                "shape_cliff": 0.45 * sp + 0.55 * sr,
                "stress_mean": float(np.mean(st)),
                "stress_min": float(np.min(st)),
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
        "stress_mean_11f": float(fidx["stress_mean"].mean()),
        "stress_min_11f": float(fidx["stress_min"].mean()),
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
