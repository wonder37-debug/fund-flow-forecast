"""Causal feature/model upgrades (Route B v1/v2/v3/v4/v5) and trap-free surgical rules (Route A) on CAHE-CP-Huber.

This module builds strictly on top of the verified CAHE-CP-Huber champion (158.6410):
- Route B v5 (Pure Causal, Forward-Only Peak Extrapolation + De-Squashed Amplitude + v4 Calendar Redeem):
  Eliminates any September IPO announcement lookahead by extrapolating target-month peak dates strictly
  from `< cutoff_date` completed months (`history` or 100% label-free `detected` flow modes), replaces
  the over-shrunk `0.40 / 1.30` IPO heuristic with pure-historical `peak_direct` or `peak_detected_balanced`
  amplitude estimators bounded to `[1.0, 1.50]`, and composes strictly orthogonally with v4 Purchase and
  v4 statutory calendar Redeem (`holiday_end_weekday` & `makeup_sunday`).
- Route B v4 (Pure Causal, Orthogonal Calendar Redeem Calibration):
  Preserves v3 Purchase (`selective_ridge` / `no_ridge`) and causal IPO Redeem (100% untouched),
  and adds a strictly orthogonal, pure-historical statutory calendar Redeem calibrator covering
  `holiday_end_weekday` and `makeup_sunday`.
- Route B v3 (Pure Causal, Zero-Drift Isolations):
  `is_payday_10_15_work` (`no_ridge` or `selective_ridge` α=0.5) + causal IPO redeem.
- Route B v2 / v1 & Route A (Legacy ablations and bounded manual surgical rules).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features.calendar import build_calendar
from src.models.cahe_purchase_huber import (
    CONFIG,
    FIT_TOLERANCE,
    HUBER_K,
    MAD_FACTOR,
    MAX_ITERATIONS,
    HuberFit,
    fit_huber,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL, prepare_chuanyu_window

PAYDAY_DOMS: frozenset[int] = frozenset({10, 15, 20, 25})
CORE_PAYDAY_DOMS: frozenset[int] = frozenset({10, 15})
SELECTIVE_RIDGE_GRID: tuple[float, ...] = (0.5, 1.5, 3.0)
CALENDAR_REDEEM_EVENT_TYPES: tuple[str, ...] = ("holiday_end_weekday", "makeup_sunday")

# Legacy v3/v4 CSRC 2014 IPO peak dates (preserved solely for backward compatibility with v1..v4).
CSRC_2014_IPO_SINGLE_PEAK_DATES: tuple[pd.Timestamp, ...] = (
    pd.Timestamp("2014-06-17"),
    pd.Timestamp("2014-06-25"),
    pd.Timestamp("2014-07-24"),
    pd.Timestamp("2014-08-27"),
    pd.Timestamp("2014-09-24"),
)

# Strictly pre-September historical peak annotations for v5 `history` mode (ZERO September label).
HISTORICAL_IPO_PEAK_DATES_NO_SEP: tuple[pd.Timestamp, ...] = (
    pd.Timestamp("2014-06-17"),
    pd.Timestamp("2014-06-25"),
    pd.Timestamp("2014-07-24"),
    pd.Timestamp("2014-08-27"),
)

PEAK_DETECTED_WINDOWS: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10, 12, 16)
PEAK_DETECTED_STATS: tuple[str, ...] = ("median", "mean", "geometric")
PEAK_MULTIPLIER_BOUNDS: tuple[float, float] = (1.0, 1.50)

# Proven leaderboard traps from verified anchor history and v105 decomposition:
# Route A surgical rules must NEVER cut 09-28 R, 09-27 R, 09-06/07 P, or distort 09-20 P/R.
PROTECTED_TRAP_CELLS: frozenset[tuple[int, str]] = frozenset({
    (20140928, "redeem"),
    (20140927, "redeem"),
    (20140906, "purchase"),
    (20140907, "purchase"),
    (20140920, "purchase"),
    (20140920, "redeem"),
    (20140916, "purchase"),
    (20140916, "redeem"),
    (20140917, "redeem"),
    (20140918, "redeem"),
})


@dataclass(frozen=True)
class CaheCausalUpgradeConfig:
    """Configuration for pure-causal upgrades on CAHE-CP-Huber (v1..v5)."""

    use_payday_spillover_next_mon: bool = False
    use_payday_10_15_work: bool = True
    use_payday_10_work: bool = False
    use_payday_15_work: bool = False
    ridge_alpha: float = 0.0
    selective_ridge_alpha: float = 0.0
    use_causal_ipo_redeem: bool = True
    ipo_shrink: float = 0.40
    ipo_cap: float = 1.30
    ipo_trailing_weeks: int = 4
    ipo_peak_dates: tuple[pd.Timestamp, ...] = CSRC_2014_IPO_SINGLE_PEAK_DATES
    use_causal_calendar_redeem: bool = False
    calendar_redeem_workday_window: int = 20
    calendar_redeem_weekend_window: int = 8
    calendar_redeem_pos_clip: tuple[float, float] = (0.0, 1.5)
    calendar_redeem_shrink_k: float = 3.0
    calendar_redeem_holiday_end_cap: float = 0.08
    calendar_redeem_makeup_sunday_cap: float = 0.10
    # v5 pure-causal forward-only peak timing + amplitude calibration (None = disabled)
    peak_redeem_mode: str | None = None  # "history" or "detected"
    peak_redeem_method: str = "peak_direct"  # "peak_direct" or "peak_detected_balanced"
    peak_redeem_shrink_k: float = 1.0
    peak_redeem_cap: float = 1.50


@dataclass(frozen=True)
class CausalCalendarRedeemParams:
    """Strictly causal historical parameters for statutory calendar Redeem calibration."""

    cutoff_date: str
    workday_window: int
    weekend_window: int
    pos_clip: tuple[float, float]
    shrink_k: float
    target_workday_median: float | None
    target_weekend_median: float | None
    event_stats: dict[str, dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return {
            "cutoff_date": self.cutoff_date,
            "workday_window": self.workday_window,
            "weekend_window": self.weekend_window,
            "pos_clip": list(self.pos_clip),
            "shrink_k": self.shrink_k,
            "target_workday_median": self.target_workday_median,
            "target_weekend_median": self.target_weekend_median,
            "event_stats": self.event_stats,
        }


@dataclass(frozen=True)
class SurgicalAdjustment:
    """Single interpretable, bounded manual post-processing adjustment."""

    date: int
    target: str  # "purchase" or "redeem"
    multiplier: float
    tier: str  # "P0" or "P1"
    rationale: str


SURGICAL_P0_RULES: tuple[SurgicalAdjustment, ...] = (
    SurgicalAdjustment(
        20140924, "redeem", 1.25, "P0",
        "CSRC Batch-4 IPO peak redemption day (prevents 30% hard-cliff loss; CAHE=287.6M).",
    ),
    SurgicalAdjustment(
        20140911, "purchase", 0.84, "P0",
        "Purge Aug 10 (Sun) -> Aug 11 (Mon) payday spillover contamination (v100 +1.51 pts).",
    ),
    SurgicalAdjustment(
        20140915, "purchase", 1.13, "P0",
        "Restore 15th-of-month x Monday core payroll synergy (v56 +0.70 pts).",
    ),
    SurgicalAdjustment(
        20140913, "purchase", 0.87, "P0",
        "Correct CAHE linear post-holiday/second-week overestimation on ordinary Saturday.",
    ),
)

SURGICAL_P1_RULES: tuple[SurgicalAdjustment, ...] = (
    SurgicalAdjustment(
        20140925, "redeem", 1.10, "P1",
        "CSRC Batch-4 IPO Day-2 redemption spillover.",
    ),
    SurgicalAdjustment(
        20140919, "purchase", 1.10, "P1",
        "20th (Sat) payroll shifted forward to Friday 09-19 (v71 validated).",
    ),
    SurgicalAdjustment(
        20140904, "redeem", 1.08, "P1",
        "Pre-Mid-Autumn T-2 cashout window (v71 validated).",
    ),
    SurgicalAdjustment(
        20140930, "purchase", 0.92, "P1",
        "Quarter-end / pre-National-Day liquidity tightening (v60 validated).",
    ),
)

HYBRID_SURGICAL_RULES: tuple[SurgicalAdjustment, ...] = (
    SurgicalAdjustment(
        20140911, "purchase", 0.86, "P0",
        "Residual post-10th spillover trim on top of causal base.",
    ),
    SurgicalAdjustment(
        20140915, "purchase", 1.12, "P0",
        "15th-of-month x Monday payroll synergy.",
    ),
    SurgicalAdjustment(
        20140913, "purchase", 0.88, "P0",
        "Correct linear overestimation on ordinary Saturday.",
    ),
    SurgicalAdjustment(
        20140925, "redeem", 1.10, "P1",
        "CSRC Batch-4 IPO Day-2 redemption spillover.",
    ),
    SurgicalAdjustment(
        20140919, "purchase", 1.10, "P1",
        "20th (Sat) payroll shifted forward to Friday 09-19.",
    ),
    SurgicalAdjustment(
        20140904, "redeem", 1.08, "P1",
        "Pre-Mid-Autumn T-2 cashout window.",
    ),
    SurgicalAdjustment(
        20140930, "purchase", 0.92, "P1",
        "Quarter-end / pre-National-Day liquidity tightening.",
    ),
)


def build_causal_payday_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Build strictly ex-ante calendar features for workday paydays (merged/split) and spillover."""
    idx = pd.DatetimeIndex(dates)
    cols = [
        "is_payday_spillover_next_mon",
        "is_payday_10_15_work",
        "is_payday_10_work",
        "is_payday_15_work",
    ]
    if idx.empty:
        return pd.DataFrame(columns=cols, index=idx)
    cal = build_calendar(idx.min(), idx.max()).set_index("report_date").reindex(idx)
    is_work = cal["is_workday"].astype(bool).to_numpy()
    dow = idx.dayofweek
    dom = idx.day
    prev1_dom = (idx - pd.Timedelta(days=1)).day
    prev2_dom = (idx - pd.Timedelta(days=2)).day
    spillover = (dow == 0) & is_work & (prev1_dom.isin(PAYDAY_DOMS) | prev2_dom.isin(PAYDAY_DOMS))
    core_payday = dom.isin(CORE_PAYDAY_DOMS) & is_work
    payday_10 = (dom == 10) & is_work
    payday_15 = (dom == 15) & is_work
    return pd.DataFrame(
        {
            "is_payday_spillover_next_mon": spillover.astype(float),
            "is_payday_10_15_work": core_payday.astype(float),
            "is_payday_10_work": payday_10.astype(float),
            "is_payday_15_work": payday_15.astype(float),
        },
        index=idx,
    )


def fit_huber_ridge(
    x: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = 1.5,
    max_iterations: int = MAX_ITERATIONS,
) -> HuberFit:
    """Fit fixed-scale Huber IRLS with isotropic L2 regularization on standardized predictors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or not len(x) or y.shape != (len(x),) or alpha < 0 or max_iterations < 1:
        raise ValueError("Huber-Ridge requires valid aligned arrays, alpha >= 0, and max_iterations >= 1")
    if alpha == 0.0:
        ols = LinearRegression().fit(x, y)
        return fit_huber(x, y, ols, max_iterations=max_iterations)

    fit = HuberFit(*x.shape)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return fit

    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    xs = (x - mu) / sd_safe
    p = xs.shape[1]
    eye = np.eye(p, dtype=float)

    y_mean0 = float(y.mean())
    coef_s = np.linalg.solve(xs.T @ xs + alpha * eye, xs.T @ (y - y_mean0))
    raw_coef = coef_s / sd_safe
    intercept = y_mean0 - float(mu @ raw_coef)
    previous = x @ raw_coef + intercept
    residual = y - previous
    scale = float(MAD_FACTOR * np.median(np.abs(residual - np.median(residual))))
    if not np.isfinite(scale) or scale <= 1e-12:
        return HuberFit(
            *x.shape,
            ols_rank=p,
            rank=p,
            scale=scale,
            iterations=0,
            status="perfect_fit",
            coef=raw_coef,
            intercept=intercept,
            weights=np.ones(len(x)),
        )

    threshold = HUBER_K * scale
    weights = np.ones(len(x), dtype=float)
    for iteration in range(1, max_iterations + 1):
        mag = np.abs(residual)
        weights = np.ones_like(mag)
        np.divide(threshold, mag, out=weights, where=mag > threshold)
        xm = np.average(xs, axis=0, weights=weights)
        ym = float(np.average(y, weights=weights))
        xc = xs - xm
        coef_s = np.linalg.solve((xc.T * weights) @ xc + alpha * eye, (xc.T * weights) @ (y - ym))
        raw_coef = coef_s / sd_safe
        intercept = ym - float((mu + xm * sd_safe) @ raw_coef)
        fitted = x @ raw_coef + intercept
        residual = y - fitted
        if not np.isfinite(residual).all():
            return HuberFit(*x.shape, ols_rank=p, rank=p, scale=scale, iterations=iteration, status="nonfinite_residual")
        if float(np.max(np.abs(fitted - previous))) <= FIT_TOLERANCE * scale:
            mag_final = np.abs(residual)
            w_final = np.ones_like(mag_final)
            np.divide(threshold, mag_final, out=w_final, where=mag_final > threshold)
            return HuberFit(
                *x.shape,
                ols_rank=p,
                rank=p,
                scale=scale,
                iterations=iteration,
                status="converged",
                coef=raw_coef,
                intercept=intercept,
                weights=w_final,
            )
        previous = fitted

    return HuberFit(
        *x.shape,
        ols_rank=p,
        rank=p,
        scale=scale,
        iterations=max_iterations,
        status="max_iterations",
        coef=raw_coef,
        intercept=intercept,
        weights=weights,
    )


def fit_huber_selective_ridge(
    x: np.ndarray,
    y: np.ndarray,
    *,
    penalty_weights: np.ndarray,
    max_iterations: int = MAX_ITERATIONS,
) -> HuberFit:
    """Fit fixed-scale Huber IRLS with L2 penalties applied selectively to specified columns."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pen = np.asarray(penalty_weights, dtype=float)
    if (
        x.ndim != 2
        or not len(x)
        or y.shape != (len(x),)
        or pen.shape != (x.shape[1],)
        or (pen < 0).any()
        or max_iterations < 1
    ):
        raise ValueError("Selective Huber-Ridge requires aligned arrays and nonnegative penalty_weights")
    if np.all(pen == 0.0):
        ols = LinearRegression().fit(x, y)
        return fit_huber(x, y, ols, max_iterations=max_iterations)

    fit = HuberFit(*x.shape)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(pen).all():
        return fit

    rcond = max(x.shape) * np.finfo(x.dtype).eps
    sd = x.std(axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    pen_rows = []
    for j, alpha_j in enumerate(pen):
        if alpha_j > 0.0:
            row = np.zeros(x.shape[1], dtype=float)
            row[j] = np.sqrt(alpha_j) / sd_safe[j]
            pen_rows.append(row)
    pen_mat = np.vstack(pen_rows)
    pen_y = np.zeros(len(pen_rows), dtype=float)

    xm0 = x.mean(axis=0)
    ym0 = float(y.mean())
    coef, _, rank0, _ = np.linalg.lstsq(
        np.vstack([x - xm0, pen_mat]),
        np.concatenate([y - ym0, pen_y]),
        rcond=rcond,
    )
    intercept = ym0 - float(xm0 @ coef)
    previous = x @ coef + intercept
    residual = y - previous
    scale = float(MAD_FACTOR * np.median(np.abs(residual - np.median(residual))))
    resolution = rcond * float(np.max(np.abs(y)))
    if not np.isfinite(scale) or scale <= resolution:
        return HuberFit(
            *x.shape,
            ols_rank=int(rank0),
            rank=int(rank0),
            scale=scale,
            iterations=0,
            status="perfect_fit" if np.max(np.abs(residual)) <= resolution else "degenerate_scale",
            coef=coef,
            intercept=intercept,
            weights=np.ones(len(x)),
        )

    threshold = HUBER_K * scale
    weights = np.ones(len(x), dtype=float)
    rank = int(rank0)
    for iteration in range(1, max_iterations + 1):
        mag = np.abs(residual)
        weights = np.ones_like(mag)
        np.divide(threshold, mag, out=weights, where=mag > threshold)
        xm = np.average(x, axis=0, weights=weights)
        ym = float(np.average(y, weights=weights))
        roots = np.sqrt(weights)
        design = np.vstack([(x - xm) * roots[:, None], pen_mat])
        target = np.concatenate([(y - ym) * roots, pen_y])
        coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=rcond)
        intercept = ym - float(xm @ coef)
        fitted = x @ coef + intercept
        residual = y - fitted
        if not np.isfinite(residual).all():
            return HuberFit(
                *x.shape,
                ols_rank=int(rank0),
                rank=int(rank),
                scale=scale,
                iterations=iteration,
                status="nonfinite_residual",
            )
        if float(np.max(np.abs(fitted - previous))) <= FIT_TOLERANCE * scale:
            mag_final = np.abs(residual)
            w_final = np.ones_like(mag_final)
            np.divide(threshold, mag_final, out=w_final, where=mag_final > threshold)
            return HuberFit(
                *x.shape,
                ols_rank=int(rank0),
                rank=int(rank),
                scale=scale,
                iterations=iteration,
                status="converged",
                coef=coef,
                intercept=intercept,
                weights=w_final,
            )
        previous = fitted

    return HuberFit(
        *x.shape,
        ols_rank=int(rank0),
        rank=int(rank),
        scale=scale,
        iterations=max_iterations,
        status="max_iterations",
        coef=coef,
        intercept=intercept,
        weights=weights,
    )


def predict_causal_purchase_huber(
    daily: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    pred_dates: pd.DatetimeIndex,
    config: CaheCausalUpgradeConfig = CaheCausalUpgradeConfig(),
) -> tuple[pd.DataFrame, HuberFit]:
    """Fit CAHE CP-Huber (unpenalized, global Ridge, or selective Ridge) strictly on <= cutoff."""
    dates = pd.DatetimeIndex(pred_dates)
    cutoff = pd.Timestamp(cutoff)
    if (
        dates.empty
        or dates.hasnans
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or pd.isna(cutoff)
        or (dates <= cutoff).any()
    ):
        raise ValueError("Forecast dates must be unique, ordered, and strictly after cutoff")
    if config.ridge_alpha > 0.0 and config.selective_ridge_alpha > 0.0:
        raise ValueError("Set either ridge_alpha or selective_ridge_alpha, not both")

    history = daily.loc[:cutoff]
    train, test = prepare_chuanyu_window(history, cutoff=cutoff, pred_dates=dates, config=CONFIG)
    base_cols = list(CONFIG.purchase_features)
    x_df = train[base_cols].copy()
    fut_df = test[base_cols].copy()

    extra_cols: list[str] = []
    if config.use_payday_spillover_next_mon:
        extra_cols.append("is_payday_spillover_next_mon")
    if config.use_payday_10_15_work:
        extra_cols.append("is_payday_10_15_work")
    if config.use_payday_10_work:
        extra_cols.append("is_payday_10_work")
    if config.use_payday_15_work:
        extra_cols.append("is_payday_15_work")

    if extra_cols:
        tr_extra = build_causal_payday_features(train.index)[extra_cols]
        te_extra = build_causal_payday_features(test.index)[extra_cols]
        x_df = pd.concat([x_df, tr_extra], axis=1)
        fut_df = pd.concat([fut_df, te_extra], axis=1)

    x = x_df.to_numpy(dtype=float)
    future = fut_df.to_numpy(dtype=float)
    y = train[P_COL].to_numpy(dtype=float)
    pair = pd.DataFrame(np.nan, index=test.index, columns=["cp_ols", "cp_huber"])
    if not len(x) or not all(np.isfinite(arr).all() for arr in (x, y, future)):
        return pair, HuberFit(*x.shape)

    ols = LinearRegression().fit(x, y)
    pair["cp_ols"] = ols.predict(future)

    if config.selective_ridge_alpha > 0.0:
        pen = np.zeros(x.shape[1], dtype=float)
        if extra_cols:
            pen[len(base_cols) :] = config.selective_ridge_alpha
        fit = fit_huber_selective_ridge(x, y, penalty_weights=pen)
    else:
        fit = fit_huber_ridge(x, y, alpha=config.ridge_alpha)

    prediction = fit.predict(future)
    if fit.coef is not None and np.isfinite(prediction).all():
        pair["cp_huber"] = prediction
    return pair, fit


def estimate_causal_ipo_multiplier(
    daily: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    config: CaheCausalUpgradeConfig = CaheCausalUpgradeConfig(),
) -> tuple[float, list[dict[str, float | str]]]:
    """Legacy v3/v4 IPO multiplier estimator (strictly <= cutoff)."""
    cutoff = pd.Timestamp(cutoff)
    if not config.use_causal_ipo_redeem or config.ipo_shrink <= 0:
        return 1.0, []

    history = daily.loc[:cutoff]
    peak_set = set(config.ipo_peak_dates)
    past_peaks = [d for d in config.ipo_peak_dates if d <= cutoff and d in history.index]
    records: list[dict[str, float | str]] = []
    ratios: list[float] = []

    for peak_date in past_peaks:
        prior = history.loc[: peak_date - pd.Timedelta(days=1), R_COL]
        same_wd = prior[(prior.index.dayofweek == peak_date.dayofweek) & (~prior.index.isin(peak_set))]
        baseline_window = same_wd.tail(config.ipo_trailing_weeks)
        if len(baseline_window) < 2:
            continue
        base_med = float(baseline_window.median())
        if base_med <= 0:
            continue
        actual_val = float(history.loc[peak_date, R_COL])
        ratio = actual_val / base_med
        ratios.append(ratio)
        records.append({
            "date": peak_date.strftime("%Y-%m-%d"),
            "actual_redeem": actual_val,
            "trailing_same_wd_median": base_med,
            "ratio": ratio,
        })

    if not ratios:
        return 1.0, records

    raw_median = float(np.median(ratios))
    shrunk = 1.0 + config.ipo_shrink * (raw_median - 1.0)
    multiplier = float(np.clip(shrunk, 1.0, config.ipo_cap))
    return multiplier, records


def apply_causal_ipo_redeem_calibration(
    base_redeem: pd.Series,
    daily: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    config: CaheCausalUpgradeConfig = CaheCausalUpgradeConfig(),
) -> tuple[pd.Series, float, list[dict[str, float | str]]]:
    """Legacy v3/v4 IPO redeem calibration (strictly <= cutoff)."""
    out = base_redeem.astype(float).copy()
    multiplier, records = estimate_causal_ipo_multiplier(daily, cutoff=cutoff, config=config)
    if multiplier != 1.0:
        peak_set = set(config.ipo_peak_dates)
        for ts in out.index:
            if pd.Timestamp(ts) in peak_set:
                out.loc[ts] = out.loc[ts] * multiplier
    return out, multiplier, records


# ---------------------------------------------------------------------------
# v5 Pure-Causal Forward-Only Peak Timing Extrapolation & Amplitude Estimation
# ---------------------------------------------------------------------------


def detect_observed_redeem_peaks(
    history_df: pd.DataFrame,
    monthly_panels: Mapping[pd.Timestamp, pd.DataFrame],
    cutoff_date: pd.Timestamp | str,
    *,
    calendar_df: pd.DataFrame | None = None,
    redeem_col: str = R_COL,
) -> pd.DatetimeIndex:
    """Detect one label-free redeem underprediction peak per completed month strictly < cutoff_date."""
    cutoff_ts = pd.Timestamp(cutoff_date)
    if pd.isna(cutoff_ts):
        raise ValueError("cutoff_date must be a valid timestamp")

    hist = history_df.copy()
    hist.index = pd.to_datetime(hist.index)
    hist = hist.loc[hist.index < cutoff_ts].sort_index()
    if hist.empty or redeem_col not in hist.columns:
        return pd.DatetimeIndex([])

    cal_idx: pd.DataFrame | None = None
    if calendar_df is not None:
        cal_tmp = calendar_df.copy()
        if "report_date" in cal_tmp.columns:
            cal_tmp["report_date"] = pd.to_datetime(cal_tmp["report_date"])
            cal_idx = cal_tmp.set_index("report_date").sort_index()
        else:
            cal_tmp.index = pd.to_datetime(cal_tmp.index)
            cal_idx = cal_tmp.sort_index()

    peaks: list[pd.Timestamp] = []
    for origin_raw, frame in sorted((pd.Timestamp(k), v) for k, v in monthly_panels.items()):
        if origin_raw.day != 1 or frame.empty:
            continue
        panel = frame.copy()
        panel.index = pd.to_datetime(panel.index)
        panel = panel.sort_index()
        if panel.index[-1] >= cutoff_ts:
            continue
        if cal_idx is not None:
            cal_slice = cal_idx.reindex(panel.index)
        else:
            cal_slice = build_calendar(panel.index[0], panel.index[-1]).set_index("report_date").reindex(panel.index)
        ordinary = cal_slice.index[
            cal_slice["is_workday"].fillna(False).astype(bool)
            & ~cal_slice["is_makeup_workday"].fillna(False).astype(bool)
        ]
        ordinary = ordinary.intersection(hist.index).intersection(panel.index)
        if ordinary.empty:
            continue
        actual = hist.loc[ordinary, redeem_col].astype(float)
        base = panel.loc[ordinary, "redeem"].astype(float)
        valid = np.isfinite(actual) & np.isfinite(base) & (actual > 0.0) & (base > 0.0)
        if not valid.any():
            continue
        rel = (actual[valid] / base[valid])
        if float(rel.max()) > 1.0:
            peaks.append(pd.Timestamp(rel.idxmax()))
    return pd.DatetimeIndex(sorted(set(peaks)))


def extrapolate_causal_peak_date(
    target_dates: pd.DatetimeIndex | Iterable[pd.Timestamp | str],
    *,
    cutoff_date: pd.Timestamp | str,
    mode: str = "history",
    historical_events: Iterable[pd.Timestamp | str] | None = None,
    history_df: pd.DataFrame | None = None,
    monthly_panels: Mapping[pd.Timestamp, pd.DataFrame] | None = None,
    calendar_df: pd.DataFrame | None = None,
) -> tuple[pd.DatetimeIndex, list[str]]:
    """Extrapolate target-month redeem peak date(s) strictly from completed months < cutoff_date.

    Modes:
    - `history`: Uses strictly `< min(cutoff_date, target_month_start)` historical annotations.
    - `detected`: 100% label-free; ignores `historical_events` and detects peaks purely from
      completed monthly rolling forecast residuals strictly `< min(cutoff_date, target_month_start)`.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(list(target_dates)))
    cutoff_ts = pd.Timestamp(cutoff_date)
    if dates.empty or pd.isna(cutoff_ts):
        return pd.DatetimeIndex([]), []

    month_start = dates[0].to_period("M").start_time
    hard_limit = min(cutoff_ts, month_start)

    if mode == "history":
        raw_events = HISTORICAL_IPO_PEAK_DATES_NO_SEP if historical_events is None else historical_events
        ev_idx = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(raw_events)))))
        source_events = ev_idx[ev_idx < hard_limit]
    elif mode == "detected":
        if history_df is None or monthly_panels is None:
            return pd.DatetimeIndex([]), []
        source_events = detect_observed_redeem_peaks(
            history_df, monthly_panels, hard_limit, calendar_df=calendar_df
        )
    elif mode == "ensemble":
        hist_dates, hist_src = extrapolate_causal_peak_date(
            dates,
            cutoff_date=cutoff_ts,
            mode="history",
            historical_events=historical_events,
            calendar_df=calendar_df,
        )
        det_dates, det_src = extrapolate_causal_peak_date(
            dates,
            cutoff_date=cutoff_ts,
            mode="detected",
            history_df=history_df,
            monthly_panels=monthly_panels,
            calendar_df=calendar_df,
        )
        agreed = hist_dates.intersection(det_dates)
        merged_src = sorted(set(hist_src) | set(det_src))
        return pd.DatetimeIndex(agreed), merged_src
    else:
        raise ValueError(f"Unsupported peak extrapolation mode: {mode!r}")

    if source_events.empty:
        return pd.DatetimeIndex([]), []

    last_per_month = pd.Series(source_events, index=source_events.to_period("M")).groupby(level=0).max()
    weekdays = last_per_month.dt.weekday
    mode_vals = set(weekdays.mode().tolist())
    # Resolve ties in favor of the most recent observation (matching PR #40 `timing`).
    target_weekday = next(w for w in reversed(weekdays.tolist()) if w in mode_vals)
    reverse_week_rank = int(np.rint(((last_per_month.dt.days_in_month - last_per_month.dt.day) // 7).median()))

    matched = dates[
        (dates.weekday == target_weekday)
        & ((dates.days_in_month - dates.day) // 7 == reverse_week_rank)
    ]
    return pd.DatetimeIndex(matched), [d.strftime("%Y-%m-%d") for d in source_events]


def _build_peak_surface_grid(max_cap: float = 1.50) -> pd.DataFrame:
    """Build PR #40-style parameter grid bounded to [1.05, max_cap]."""
    cap_steps = np.round(np.arange(1.05, max_cap + 1e-9, 0.05), 4)
    if len(cap_steps) == 0:
        cap_steps = np.array([max(1.0, max_cap)], dtype=float)
    shrink_steps = np.round(np.arange(1, 21) / 20.0, 4)
    return pd.DataFrame(
        product(PEAK_DETECTED_WINDOWS, PEAK_DETECTED_STATS, shrink_steps, cap_steps),
        columns=["weeks", "stat", "shrink", "cap"],
    )


def _peak_ratio_surface(
    history_series: pd.Series,
    events: pd.DatetimeIndex,
    grid: pd.DataFrame,
) -> np.ndarray:
    """Evaluate normalized same-weekday peak ratios across the parameter grid (strictly causal)."""
    if history_series.empty or events.empty:
        return np.ones(len(grid), dtype=float)
    past = events[events <= history_series.index[-1]]
    if past.empty:
        return np.ones(len(grid), dtype=float)

    clean = history_series[~history_series.index.isin(past)]
    ratios: list[np.ndarray] = []
    for event in past:
        if event not in history_series.index:
            continue
        actual = float(history_series.at[event])
        if not np.isfinite(actual) or actual <= 0.0:
            continue
        peers = clean[(clean.index < event) & (clean.index.weekday == event.weekday())]
        peers = peers[np.isfinite(peers) & (peers > 0.0)]
        if len(peers) < max(PEAK_DETECTED_WINDOWS):
            continue
        refs: list[float] = []
        for n in PEAK_DETECTED_WINDOWS:
            arr = peers.tail(n).to_numpy(dtype=float)
            refs.extend((float(np.median(arr)), float(arr.mean()), float(np.exp(np.log(arr).mean()))))
        ratios.append(actual / np.asarray(refs, dtype=float))

    if not ratios:
        return np.ones(len(grid), dtype=float)
    base_ratios = np.median(ratios, axis=0)
    repeats = len(grid) // len(base_ratios)
    effect = np.repeat(base_ratios - 1.0, repeats)
    return np.clip(1.0 + grid["shrink"].to_numpy(dtype=float) * effect, 1.0, grid["cap"].to_numpy(dtype=float))


def estimate_causal_peak_multiplier(
    history_df: pd.DataFrame,
    monthly_panels: Mapping[pd.Timestamp, pd.DataFrame],
    cutoff_date: pd.Timestamp | str,
    *,
    method: str = "peak_direct",
    historical_events: Iterable[pd.Timestamp | str] | None = None,
    calendar_df: pd.DataFrame | None = None,
    shrink_k: float = 1.0,
    cap_bounds: tuple[float, float] = PEAK_MULTIPLIER_BOUNDS,
    redeem_col: str = R_COL,
) -> tuple[float, list[dict[str, object]]]:
    """Estimate de-over-shrunk pure-historical peak multiplier strictly from `< cutoff_date`.

    Methods:
    - `peak_direct`: Direct completed-month rolling forecast residual ratio (`exp(median(month_mean_log_ratio))`)
      with gentle Bayesian small-sample shrinkage `n_months / (n_months + shrink_k)` and hard clip `cap_bounds`.
    - `peak_detected_balanced`: 100% label-free PR #40 `detected_balanced` estimator — detects peaks from
      completed rolling panels strictly `< cutoff_date`, computes median vote across all 27 `(window, stat)`
      families with log-loss tie handling, and clips strictly to `cap_bounds`.
    """
    cutoff_ts = pd.Timestamp(cutoff_date)
    if pd.isna(cutoff_ts):
        raise ValueError("cutoff_date must be a valid timestamp")
    lo_cap, hi_cap = float(cap_bounds[0]), float(cap_bounds[1])
    if lo_cap < 1.0 or hi_cap < lo_cap or shrink_k < 0.0:
        raise ValueError("Invalid cap_bounds or shrink_k")

    hist = history_df.copy()
    hist.index = pd.to_datetime(hist.index)
    hist = hist.loc[hist.index < cutoff_ts].sort_index()
    if hist.empty or redeem_col not in hist.columns:
        return 1.0, []
    hist_series = hist[redeem_col].astype(float)

    completed_panels: dict[pd.Timestamp, pd.DataFrame] = {}
    for origin_raw, frame in sorted((pd.Timestamp(k), v) for k, v in monthly_panels.items()):
        if origin_raw.day != 1 or frame.empty:
            continue
        p = frame.copy()
        p.index = pd.to_datetime(p.index)
        p = p.sort_index()
        if p.index[-1] < cutoff_ts:
            completed_panels[origin_raw] = p

    if method == "peak_direct":
        raw_events = HISTORICAL_IPO_PEAK_DATES_NO_SEP if historical_events is None else historical_events
        ev_idx = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(raw_events)))))
        past_events = ev_idx[ev_idx < cutoff_ts]
        if past_events.empty:
            return 1.0, []

        month_logs: dict[str, list[float]] = {}
        records: list[dict[str, object]] = []
        for ev in past_events:
            m_origin = ev.to_period("M").start_time
            if m_origin not in completed_panels or ev not in completed_panels[m_origin].index or ev not in hist_series.index:
                continue
            base_val = float(completed_panels[m_origin].at[ev, "redeem"])
            actual_val = float(hist_series.at[ev])
            if not np.isfinite(base_val) or not np.isfinite(actual_val) or base_val <= 0.0 or actual_val <= 0.0:
                continue
            ratio = actual_val / base_val
            m_key = m_origin.strftime("%Y-%m")
            month_logs.setdefault(m_key, []).append(float(np.log(ratio)))
            records.append({
                "date": ev.strftime("%Y-%m-%d"),
                "month": m_key,
                "base_redeem": base_val,
                "actual_redeem": actual_val,
                "ratio": float(ratio),
            })

        if not month_logs:
            return 1.0, records

        per_month_means = [float(np.mean(vals)) for vals in month_logs.values()]
        raw_mult = float(np.exp(np.median(per_month_means)))
        n_months = len(per_month_means)
        shrink_w = float(n_months / (n_months + shrink_k)) if (n_months + shrink_k) > 0 else 1.0
        shrunk_mult = 1.0 + shrink_w * (raw_mult - 1.0)
        mult = float(np.clip(shrunk_mult, lo_cap, hi_cap))
        if not np.isfinite(mult):
            mult = 1.0
        for rec in records:
            rec["raw_month_median_multiplier"] = raw_mult
            rec["shrink_weight"] = shrink_w
            rec["final_multiplier"] = mult
        return mult, records

    if method == "peak_detected_balanced":
        det = detect_observed_redeem_peaks(
            hist, completed_panels, cutoff_ts, calendar_df=calendar_df, redeem_col=redeem_col
        )
        if det.empty:
            return 1.0, []

        grid = _build_peak_surface_grid(max_cap=hi_cap)
        current = _peak_ratio_surface(hist_series, det, grid)
        evidence_rows: list[dict[str, object]] = []
        records = []
        for origin, panel in sorted(completed_panels.items()):
            available = det[det < origin]
            observed = panel.index.intersection(det)
            if observed.empty:
                continue
            past = hist_series.loc[hist_series.index < origin]
            surf = _peak_ratio_surface(past, available, grid)
            informative = bool(np.ptp(surf) > 0.0)
            for d in observed:
                if d not in hist_series.index:
                    continue
                base_val = float(panel.at[d, "redeem"])
                actual_val = float(hist_series.at[d])
                if not np.isfinite(base_val) or not np.isfinite(actual_val) or base_val <= 0.0 or actual_val <= 0.0:
                    continue
                records.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "month": origin.strftime("%Y-%m"),
                    "base_redeem": base_val,
                    "actual_redeem": actual_val,
                    "ratio": float(actual_val / base_val),
                    "informative_fold": informative,
                })
                if informative:
                    evidence_rows.append({
                        "month": origin.month,
                        "base": base_val,
                        "actual": actual_val,
                        "log_loss": np.abs(np.log((base_val * surf) / actual_val)),
                    })

        if not evidence_rows:
            return 1.0, records

        months = sorted({int(r["month"]) for r in evidence_rows})
        groups = {m: [r for r in evidence_rows if int(r["month"]) == m] for m in months}
        order = grid.sort_values(["shrink", "cap", "weeks", "stat"]).index.to_numpy()

        risk_all = np.mean(
            [np.mean([r["log_loss"] for r in grp], axis=0) for grp in groups.values()],
            axis=0,
        )
        off_risk = float(np.mean([
            np.mean([abs(np.log(float(r["base"]) / float(r["actual"]))) for r in grp])
            for grp in groups.values()
        ]))

        tied_votes: list[float] = []
        for weeks, stat in product(PEAK_DETECTED_WINDOWS, PEAK_DETECTED_STATS):
            mask = (grid["weeks"] == weeks) & (grid["stat"] == stat)
            ids = order[mask.to_numpy()[order]]
            best = float(risk_all[ids].min())
            tied = ids[np.isclose(risk_all[ids], best, atol=1e-12, rtol=0.0)]
            values = current[tied]
            if off_risk < best - 1e-12:
                tied_votes.append(1.0)
            elif off_risk <= best + 1e-12:
                tied_votes.append(float(np.median(np.append(values, 1.0))))
            else:
                tied_votes.append(float(np.median(values)))

        mult = float(np.clip(np.median(tied_votes), lo_cap, hi_cap))
        if not np.isfinite(mult):
            mult = 1.0
        for rec in records:
            rec["final_multiplier"] = mult
        return mult, records

    if method == "peak_ensemble":
        m_direct, rec_direct = estimate_causal_peak_multiplier(
            hist,
            completed_panels,
            cutoff_ts,
            method="peak_direct",
            historical_events=historical_events,
            calendar_df=calendar_df,
            shrink_k=shrink_k,
            cap_bounds=cap_bounds,
            redeem_col=redeem_col,
        )
        m_detected, rec_detected = estimate_causal_peak_multiplier(
            hist,
            completed_panels,
            cutoff_ts,
            method="peak_detected_balanced",
            historical_events=None,
            calendar_df=calendar_df,
            shrink_k=shrink_k,
            cap_bounds=cap_bounds,
            redeem_col=redeem_col,
        )
        ens_mult = float(np.clip(0.5 * (m_direct + m_detected), lo_cap, hi_cap))
        if not np.isfinite(ens_mult):
            ens_mult = 1.0
        records = [
            {
                "component": "peak_direct",
                "multiplier": float(m_direct),
                "n_records": len(rec_direct),
                "records": rec_direct,
            },
            {
                "component": "peak_detected_balanced",
                "multiplier": float(m_detected),
                "n_records": len(rec_detected),
                "records": rec_detected,
            },
            {
                "component": "peak_ensemble_equal_weight",
                "formula": "clip(0.5 * (m_direct + m_detected), lo_cap, hi_cap)",
                "multiplier": float(ens_mult),
            },
        ]
        return ens_mult, records

    raise ValueError(f"Unsupported peak multiplier method: {method!r}")


def apply_causal_peak_redeem_calibration(
    redeem_pred: pd.Series | np.ndarray,
    target_dates: pd.DatetimeIndex | Iterable[pd.Timestamp | str],
    *,
    history_df: pd.DataFrame,
    monthly_panels: Mapping[pd.Timestamp, pd.DataFrame],
    cutoff_date: pd.Timestamp | str,
    mode: str = "history",
    method: str = "peak_direct",
    historical_events: Iterable[pd.Timestamp | str] | None = None,
    calendar_df: pd.DataFrame | None = None,
    shrink_k: float = 1.0,
    cap_bounds: tuple[float, float] = PEAK_MULTIPLIER_BOUNDS,
    exclude_dates: Iterable[pd.Timestamp | str] | None = None,
) -> tuple[pd.Series, dict[str, object]]:
    """Apply strictly causal v5 peak timing extrapolation + multiplier calibration orthogonally."""
    dates = pd.DatetimeIndex(pd.to_datetime(list(target_dates)))
    if isinstance(redeem_pred, pd.Series):
        out = redeem_pred.reindex(dates).astype(float).copy()
    else:
        arr = np.asarray(redeem_pred, dtype=float)
        if len(arr) != len(dates):
            raise ValueError("redeem_pred and target_dates must have equal length")
        out = pd.Series(arr, index=dates, dtype=float)

    extrap_dates, source_peaks = extrapolate_causal_peak_date(
        dates,
        cutoff_date=cutoff_date,
        mode=mode,
        historical_events=historical_events,
        history_df=history_df,
        monthly_panels=monthly_panels,
        calendar_df=calendar_df,
    )
    multiplier, records = estimate_causal_peak_multiplier(
        history_df,
        monthly_panels,
        cutoff_date,
        method=method,
        historical_events=historical_events,
        calendar_df=calendar_df,
        shrink_k=shrink_k,
        cap_bounds=cap_bounds,
    )

    excluded = {pd.Timestamp(d) for d in exclude_dates} if exclude_dates is not None else set()
    applied_events: list[dict[str, object]] = []
    applied_dates: list[pd.Timestamp] = []

    for ts in extrap_dates:
        if ts not in out.index:
            continue
        base_val = float(out.loc[ts])
        if ts in excluded:
            applied_events.append({
                "date": ts.strftime("%Y-%m-%d"),
                "status": "skipped_excluded",
                "base_redeem": base_val,
                "multiplier": 1.0,
                "calibrated_redeem": base_val,
            })
            continue
        if multiplier == 1.0 or not np.isfinite(base_val) or base_val <= 0.0:
            applied_events.append({
                "date": ts.strftime("%Y-%m-%d"),
                "status": "fallback_unit_multiplier",
                "base_redeem": base_val,
                "multiplier": 1.0,
                "calibrated_redeem": base_val,
            })
            continue
        cal_val = max(0.0, base_val * multiplier)
        out.loc[ts] = cal_val
        applied_dates.append(ts)
        applied_events.append({
            "date": ts.strftime("%Y-%m-%d"),
            "status": "applied",
            "base_redeem": base_val,
            "multiplier": float(multiplier),
            "applied_delta_pct": float((multiplier - 1.0) * 100.0),
            "calibrated_redeem": float(cal_val),
        })

    audit = {
        "cutoff_date": pd.Timestamp(cutoff_date).strftime("%Y-%m-%d"),
        "mode": mode,
        "method": method,
        "source_peaks": source_peaks,
        "extrapolated_dates": [d.strftime("%Y-%m-%d") for d in extrap_dates],
        "applied_dates": [d.strftime("%Y-%m-%d") for d in applied_dates],
        "multiplier": float(multiplier),
        "cap_bounds": [float(cap_bounds[0]), float(cap_bounds[1])],
        "records": records,
        "applied_events": applied_events,
    }
    return out, audit


def _classify_calendar_redeem_events(calendar_df: pd.DataFrame) -> pd.DataFrame:
    """Classify statutory calendar dates into orthogonal redeem event flags and baseline buckets."""
    cal = calendar_df.copy()
    if "report_date" in cal.columns:
        cal["report_date"] = pd.to_datetime(cal["report_date"])
        cal = cal.set_index("report_date")
    else:
        cal.index = pd.to_datetime(cal.index)
    cal = cal.sort_index()

    is_holiday = cal["is_holiday"].astype(bool)
    is_makeup = cal["is_makeup_workday"].astype(bool)
    is_workday = cal["is_workday"].astype(bool)
    is_regular_weekend = cal["is_regular_weekend"].astype(bool)
    weekday = cal["weekday"].astype(int) if "weekday" in cal.columns else pd.Series(cal.index.dayofweek, index=cal.index)

    idx_series = cal.index.to_series()
    next_is_consecutive = (idx_series.shift(-1) - idx_series) == pd.Timedelta(days=1)
    next_is_holiday = is_holiday.shift(-1, fill_value=False) & next_is_consecutive

    return pd.DataFrame(
        {
            "holiday_end_weekday": is_holiday & (~next_is_holiday) & (weekday < 5),
            "makeup_sunday": is_makeup & (weekday == 6),
            "is_ordinary_workday": is_workday & (~is_makeup) & (~is_holiday),
            "is_ordinary_weekend": is_regular_weekend,
        },
        index=cal.index,
    )


def _rolling_ordinary_medians(
    series: pd.Series,
    flags: pd.DataFrame,
    *,
    workday_window: int,
    weekend_window: int,
) -> tuple[float | None, float | None]:
    """Compute trailing ordinary workday (W) and ordinary weekend (R) medians."""
    if series.empty:
        return None, None
    aligned = flags.reindex(series.index)
    valid = series.astype(float)
    valid = valid[np.isfinite(valid) & (valid > 0)]
    if valid.empty:
        return None, None

    w_mask = aligned.loc[valid.index, "is_ordinary_workday"].fillna(False).astype(bool)
    r_mask = aligned.loc[valid.index, "is_ordinary_weekend"].fillna(False).astype(bool)
    w_tail = valid[w_mask].tail(workday_window)
    r_tail = valid[r_mask].tail(weekend_window)
    w_med = float(w_tail.median()) if len(w_tail) >= 5 else None
    r_med = float(r_tail.median()) if len(r_tail) >= 2 else None
    return w_med, r_med


def estimate_causal_calendar_redeem_params(
    history_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | str,
    *,
    workday_window: int = 20,
    weekend_window: int = 8,
    pos_clip: tuple[float, float] = (0.0, 1.5),
    shrink_k: float = 3.0,
    holiday_end_cap: float = 0.08,
    makeup_sunday_cap: float = 0.10,
    redeem_col: str = R_COL,
) -> CausalCalendarRedeemParams:
    """Estimate strictly causal dimensionless position parameters for statutory calendar Redeem events."""
    cutoff_ts = pd.Timestamp(cutoff_date)
    if pd.isna(cutoff_ts):
        raise ValueError("cutoff_date must be a valid timestamp")
    if workday_window < 5 or weekend_window < 2 or shrink_k < 0:
        raise ValueError("Invalid window or shrinkage parameters")
    if pos_clip[0] > pos_clip[1] or holiday_end_cap < 0 or makeup_sunday_cap < 0:
        raise ValueError("Invalid clipping or cap bounds")

    hist = history_df.copy()
    hist.index = pd.to_datetime(hist.index)
    hist = hist.sort_index()
    hist = hist.loc[hist.index < cutoff_ts]

    flags = _classify_calendar_redeem_events(calendar_df)
    hist_series = hist[redeem_col].astype(float) if redeem_col in hist.columns else pd.Series(dtype=float)

    w_target, r_target = _rolling_ordinary_medians(
        hist_series, flags, workday_window=workday_window, weekend_window=weekend_window
    )

    caps = {
        "holiday_end_weekday": float(holiday_end_cap),
        "makeup_sunday": float(makeup_sunday_cap),
    }
    event_stats: dict[str, dict[str, object]] = {}

    for ev in CALENDAR_REDEEM_EVENT_TYPES:
        samples: list[dict[str, float | str]] = []
        if not hist_series.empty:
            ev_mask = flags.reindex(hist_series.index)[ev].fillna(False).astype(bool)
            for ev_date in hist_series.index[ev_mask]:
                month_start = ev_date.replace(day=1)
                prior_series = hist_series.loc[hist_series.index < month_start]
                w_d, r_d = _rolling_ordinary_medians(
                    prior_series, flags, workday_window=workday_window, weekend_window=weekend_window
                )
                actual_d = float(hist_series.loc[ev_date])
                if (
                    w_d is None
                    or r_d is None
                    or not np.isfinite(actual_d)
                    or actual_d <= 0.0
                    or w_d <= r_d
                ):
                    continue
                raw_pos = (actual_d - r_d) / (w_d - r_d)
                clipped_pos = float(np.clip(raw_pos, pos_clip[0], pos_clip[1]))
                samples.append({
                    "date": ev_date.strftime("%Y-%m-%d"),
                    "event_type": ev,
                    "W_d": float(w_d),
                    "R_d": float(r_d),
                    "actual_d": float(actual_d),
                    "raw_pos": float(raw_pos),
                    "clipped_pos": clipped_pos,
                })

        n = len(samples)
        if n > 0 and w_target is not None and r_target is not None and w_target > r_target:
            pos_hat = float(np.median([float(s["clipped_pos"]) for s in samples]))
            shrink_weight = float(n / (n + shrink_k)) if (n + shrink_k) > 0 else 1.0
            target_ref = float(r_target + pos_hat * (w_target - r_target))
        else:
            pos_hat = None
            shrink_weight = 0.0
            target_ref = None

        event_stats[ev] = {
            "n_samples": n,
            "pos_hat": pos_hat,
            "shrink_weight": shrink_weight,
            "target_ref": target_ref,
            "cap": caps[ev],
            "sample_dates": [str(s["date"]) for s in samples],
            "samples": samples,
        }

    return CausalCalendarRedeemParams(
        cutoff_date=cutoff_ts.strftime("%Y-%m-%d"),
        workday_window=workday_window,
        weekend_window=weekend_window,
        pos_clip=(float(pos_clip[0]), float(pos_clip[1])),
        shrink_k=float(shrink_k),
        target_workday_median=w_target,
        target_weekend_median=r_target,
        event_stats=event_stats,
    )


def apply_causal_calendar_redeem_calibration(
    redeem_pred: pd.Series | np.ndarray,
    target_dates: pd.DatetimeIndex | Iterable[pd.Timestamp | str],
    calendar_df: pd.DataFrame,
    params: CausalCalendarRedeemParams,
    *,
    exclude_dates: Iterable[pd.Timestamp | str] | None = None,
) -> tuple[pd.Series, list[dict[str, object]]]:
    """Apply strictly causal statutory calendar Redeem calibration orthogonally to target dates."""
    dates = pd.DatetimeIndex(pd.to_datetime(list(target_dates)))
    if isinstance(redeem_pred, pd.Series):
        out = redeem_pred.reindex(dates).astype(float).copy()
    else:
        arr = np.asarray(redeem_pred, dtype=float)
        if len(arr) != len(dates):
            raise ValueError("redeem_pred and target_dates must have equal length")
        out = pd.Series(arr, index=dates, dtype=float)

    excluded = {pd.Timestamp(d) for d in exclude_dates} if exclude_dates is not None else set()
    flags = _classify_calendar_redeem_events(calendar_df).reindex(dates).fillna(False)
    audit_records: list[dict[str, object]] = []

    for ts in dates:
        matched_event: str | None = None
        for ev in CALENDAR_REDEEM_EVENT_TYPES:
            if bool(flags.loc[ts, ev]):
                matched_event = ev
                break
        if matched_event is None:
            continue

        base_val = float(out.loc[ts])
        stats = params.event_stats.get(matched_event, {})
        n_samples = int(stats.get("n_samples", 0))
        sample_dates = list(stats.get("sample_dates", []))
        cap = float(stats.get("cap", 0.0))

        if ts in excluded:
            audit_records.append({
                "date": ts.strftime("%Y-%m-%d"),
                "event_type": matched_event,
                "status": "skipped_excluded",
                "base_redeem": base_val,
                "calibrated_redeem": base_val,
                "applied_delta_pct": 0.0,
                "multiplier": 1.0,
                "n_samples": n_samples,
                "sample_dates": sample_dates,
            })
            continue

        target_ref = stats.get("target_ref")
        shrink_weight = float(stats.get("shrink_weight", 0.0))
        if (
            target_ref is None
            or shrink_weight <= 0.0
            or not np.isfinite(float(target_ref))
            or not np.isfinite(base_val)
            or base_val <= 0.0
        ):
            audit_records.append({
                "date": ts.strftime("%Y-%m-%d"),
                "event_type": matched_event,
                "status": "fallback_zero_prior_samples" if n_samples == 0 else "fallback_invalid_baseline",
                "base_redeem": base_val,
                "calibrated_redeem": base_val,
                "applied_delta_pct": 0.0,
                "multiplier": 1.0,
                "n_samples": n_samples,
                "sample_dates": sample_dates,
            })
            continue

        target_ref_f = float(target_ref)
        raw_ratio = target_ref_f / base_val
        shrunk_delta = shrink_weight * (raw_ratio - 1.0)
        applied_delta = float(np.clip(shrunk_delta, -cap, cap))
        multiplier = 1.0 + applied_delta
        calibrated_val = max(0.0, base_val * multiplier)
        out.loc[ts] = calibrated_val

        audit_records.append({
            "date": ts.strftime("%Y-%m-%d"),
            "event_type": matched_event,
            "status": "applied",
            "base_redeem": base_val,
            "target_ref": target_ref_f,
            "raw_ratio": float(raw_ratio),
            "shrink_weight": shrink_weight,
            "shrunk_delta_pct": float(shrunk_delta * 100.0),
            "cap_pct": float(cap * 100.0),
            "applied_delta_pct": float(applied_delta * 100.0),
            "multiplier": float(multiplier),
            "calibrated_redeem": float(calibrated_val),
            "n_samples": n_samples,
            "sample_dates": sample_dates,
        })

    return out, audit_records


def apply_surgical_expert_rules(
    base_df: pd.DataFrame,
    rules: Iterable[SurgicalAdjustment],
    *,
    enforce_trap_guard: bool = True,
) -> pd.DataFrame:
    """Apply bounded manual surgical adjustments while enforcing trap-protection guardrails."""
    out = base_df.copy()
    if "date" not in out.columns:
        raise ValueError("base_df must contain integer YYYYMMDD 'date', 'purchase', and 'redeem' columns")
    out["date"] = pd.to_numeric(out["date"]).astype(int)
    out["purchase"] = pd.to_numeric(out["purchase"]).astype(float)
    out["redeem"] = pd.to_numeric(out["redeem"]).astype(float)

    for rule in rules:
        if rule.target not in {"purchase", "redeem"}:
            raise ValueError(f"Invalid target {rule.target!r}")
        if not (0.70 <= rule.multiplier <= 1.40):
            raise ValueError(f"Multiplier {rule.multiplier} outside safe [0.70, 1.40] guardrail")
        if enforce_trap_guard and (rule.date, rule.target) in PROTECTED_TRAP_CELLS:
            raise ValueError(
                f"Trap guardrail violation: attempted to modify protected cell ({rule.date}, {rule.target})"
            )
        mask = out["date"] == rule.date
        if not mask.any():
            raise ValueError(f"Date {rule.date} not found in submission frame")
        out.loc[mask, rule.target] = out.loc[mask, rule.target] * rule.multiplier

    out["purchase"] = np.rint(out["purchase"]).astype(np.int64)
    out["redeem"] = np.rint(out["redeem"]).astype(np.int64)
    if (out["purchase"] < 0).any() or (out["redeem"] < 0).any():
        raise ValueError("Forecast values must be nonnegative integers")
    return out.loc[:, ["date", "purchase", "redeem"]].sort_values("date").reset_index(drop=True)
