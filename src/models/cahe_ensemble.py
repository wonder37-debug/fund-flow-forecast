"""Frozen CAHE Ensemble fusion and calibration."""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.features.calendar import build_calendar
from src.models.cahe_expert_causal import (
    HISTORICAL_IPO_PEAK_DATES_NO_SEP,
    CaheCausalUpgradeConfig as CAHEEnsembleConfig,
    apply_causal_calendar_redeem_calibration as apply_calendar_calibration,
    apply_causal_peak_redeem_calibration as apply_peak_calibration,
    estimate_causal_calendar_redeem_params as fit_calendar_calibration,
    extrapolate_causal_peak_date as predict_peak_date,
)

ORIGINS = pd.date_range("2014-05-01", "2014-09-01", freq="MS")
PROTECTED = ["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]
ENSEMBLE_CONFIG = CAHEEnsembleConfig(
    use_payday_10_15_work=True, ridge_alpha=0., selective_ridge_alpha=0.,
    use_causal_ipo_redeem=False, ipo_peak_dates=(), use_causal_calendar_redeem=True,
    peak_redeem_mode="ensemble", peak_redeem_method="peak_ensemble",
    peak_redeem_shrink_k=1., peak_redeem_cap=1.50,
)


def calendar():
    return build_calendar("2013-07-01", "2014-10-07")


def blend_purchase(frame, *, base="cp_huber", weight=.10, protect=True, network=None):
    """Blend CP-Huber with CP-iTransformer and CP-MLP on ordinary days."""
    pair = (frame.cp_itransformer + frame.cp_mlp) / 2 if network is None else frame[network]
    mixed = (1 - weight) * frame[base] + weight * pair
    return mixed.where(~frame.protected, frame[base]) if protect else mixed


def historical_peaks(issue, panels):
    # Historical annotations become usable only when their whole issue month has elapsed.
    return tuple(d for d in HISTORICAL_IPO_PEAK_DATES_NO_SEP
                 if d < issue and d.to_period("M").start_time in panels)


def calibrate_redemption(past, panels, base, cal, cfg=ENSEMBLE_CONFIG):
    """Apply the peak multiplier ensemble, then calendar calibration on other dates."""
    dates = base.index
    issue = dates[0]
    if issue not in ORIGINS or not dates.equals(pd.date_range(issue, periods=30)):
        raise ValueError("Expected a monthly 30-day horizon")
    if not past.index.equals(pd.date_range("2013-07-01", issue - pd.Timedelta(days=1))):
        raise ValueError("History boundary mismatch")
    if set(panels) != set(ORIGINS[ORIGINS < issue]):
        raise ValueError("Only prior monthly predictions are permitted")
    for start, frame in panels.items():
        if (not frame.index.equals(pd.date_range(start, periods=30)) or frame.index[-1] >= issue
                or not np.isfinite(frame.redeem).all() or frame.redeem.le(0).any()):
            raise ValueError("Invalid or immature monthly predictions")

    events = historical_peaks(issue, panels)
    inputs = dict(history_df=past, monthly_panels=panels, cutoff_date=issue,
                  historical_events=events, calendar_df=cal)
    peak = {"applied_dates": [], "multiplier": 1.}
    adjusted = base.copy()
    if cfg.peak_redeem_mode:
        adjusted, peak = apply_peak_calibration(
            base, dates, **inputs, mode=cfg.peak_redeem_mode, method=cfg.peak_redeem_method,
            shrink_k=cfg.peak_redeem_shrink_k, cap_bounds=(1., cfg.peak_redeem_cap))
    params, actions = None, []
    if cfg.use_causal_calendar_redeem:
        params = fit_calendar_calibration(
            past, cal, issue, workday_window=cfg.calendar_redeem_workday_window,
            weekend_window=cfg.calendar_redeem_weekend_window, pos_clip=cfg.calendar_redeem_pos_clip,
            shrink_k=cfg.calendar_redeem_shrink_k, holiday_end_cap=cfg.calendar_redeem_holiday_end_cap,
            makeup_sunday_cap=cfg.calendar_redeem_makeup_sunday_cap)
        adjusted, actions = apply_calendar_calibration(
            adjusted, dates, cal, params, exclude_dates=peak["applied_dates"])
    audit = dict(last_observation=str(past.index[-1].date()),
                 panel_ends=[str(p.index[-1].date()) for p in panels.values()],
                 annotations=[str(d.date()) for d in events], peak=peak,
                 calendar_params=params.to_dict() if params else None, calendar_actions=actions)
    if cfg == ENSEMBLE_CONFIG:
        for mode in ("history", "detected"):
            targets, sources = predict_peak_date(dates, **inputs, mode=mode)
            audit[mode] = dict(sources=sources, targets=targets.strftime("%Y-%m-%d").tolist())
    if not np.isfinite(adjusted).all() or adjusted.le(0).any():
        raise ArithmeticError("Invalid redemption forecast")
    return adjusted, audit


# One change at a time. These diagnostics never select the production configuration.
ABLATIONS = {
    "no_peak": replace(ENSEMBLE_CONFIG, peak_redeem_mode=None),
    "history_only": replace(ENSEMBLE_CONFIG, peak_redeem_mode="history", peak_redeem_method="peak_direct"),
    "detected_only": replace(ENSEMBLE_CONFIG, peak_redeem_mode="detected",
                             peak_redeem_method="peak_detected_balanced"),
    "no_calendar": replace(ENSEMBLE_CONFIG, use_causal_calendar_redeem=False),
}
SENSITIVITY = {
    "peak_k_0": replace(ENSEMBLE_CONFIG, peak_redeem_shrink_k=0.),
    "peak_k_2": replace(ENSEMBLE_CONFIG, peak_redeem_shrink_k=2.),
    "peak_cap_1.40": replace(ENSEMBLE_CONFIG, peak_redeem_cap=1.40),
    "calendar_k_1": replace(ENSEMBLE_CONFIG, calendar_redeem_shrink_k=1.),
    "calendar_k_5": replace(ENSEMBLE_CONFIG, calendar_redeem_shrink_k=5.),
}
