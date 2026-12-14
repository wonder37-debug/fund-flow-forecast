"""Run chronological backtest, ablations, drift/orthogonality audits, and September 2014 generation for CAHE Causal v3/v4/v5."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cahe_purchase_huber import (
    EDA,
    MECH_DAILY,
    NEURAL_DAILY,
    PANEL,
    PROTECTION,
    ROOT,
    SHORTLIST,
    _model_block,
    _neural_means,
    load_daily_series_from_eda,
    purchase_ab,
)
from experiments.final_deep_evaluation import MECH
from experiments.stage4 import cliff_points, fold_windows
from experiments.verify_cahe import DATES
from experiments.verify_cahe_purchase_huber import CUTOFF as SEP_CUTOFF
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_SEP_CSV
from src.features.calendar import build_calendar
from src.models.cahe_expert_causal import (
    HYBRID_SURGICAL_RULES,
    SELECTIVE_RIDGE_GRID,
    SURGICAL_P0_RULES,
    SURGICAL_P1_RULES,
    CaheCausalUpgradeConfig,
    CausalCalendarRedeemParams,
    apply_causal_calendar_redeem_calibration,
    apply_causal_ipo_redeem_calibration,
    apply_causal_peak_redeem_calibration,
    apply_surgical_expert_rules,
    estimate_causal_calendar_redeem_params,
    predict_causal_purchase_huber,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL

SUBMISSION_DIR = ROOT / "results/submissions/cahe_expert_causal"
METRICS_DIR = ROOT / "results/metrics/cahe_expert_causal"
FROZEN_IPO_ONLY_SHA256 = "664aebd79549531e5d063a1e9dc83b1ba390d32173a3caabc6f3c37a79460457"
SENSITIVE_PURCHASE_DATES: tuple[int, ...] = (
    20140906,
    20140907,
    20140908,
    20140927,
    20140928,
    20140929,
    20140930,
)
SEP_CALENDAR_REDEEM_EVENT_DATES: tuple[int, ...] = (20140908, 20140928)


def _build_monthly_redeem_panels(mech: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    """Build mapping from month-start origin to frozen baseline redeem panel for chronological backtest."""
    panels: dict[pd.Timestamp, pd.DataFrame] = {}
    for fold, (kind, dates) in fold_windows().items():
        if kind != "month":
            continue
        ref = _model_block(mech, MECH, fold, ["purchase", "redeem"]).reindex(dates)
        panels[pd.Timestamp(dates[0])] = ref[["redeem"]].copy()
    return panels


def _score_series(pred: pd.Series, actual: pd.Series) -> dict[str, float]:
    err = (pred - actual).abs() / actual
    pts = 30.0 * cliff_points(err).mean()
    wape = float((pred - actual).abs().sum() / actual.sum())
    bad_days = int((err > 0.30).sum())
    return {"proxy_300": float(pts), "wape": wape, "bad_days": bad_days}


def _score_combined(
    pred_p: pd.Series,
    actual_p: pd.Series,
    pred_r: pd.Series,
    actual_r: pd.Series,
) -> dict[str, float]:
    ps = _score_series(pred_p, actual_p)
    rs = _score_series(pred_r, actual_r)
    return {
        "purchase_proxy_300": ps["proxy_300"],
        "redeem_proxy_300": rs["proxy_300"],
        "combined_proxy_300": 0.45 * ps["proxy_300"] + 0.55 * rs["proxy_300"],
        "purchase_wape": ps["wape"],
        "redeem_wape": rs["wape"],
        "weighted_wape": 0.45 * ps["wape"] + 0.55 * rs["wape"],
        "purchase_bad_days": ps["bad_days"],
        "redeem_bad_days": rs["bad_days"],
    }


def _write_submission(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.loc[:, ["date", "purchase", "redeem"]].copy()
    out["date"] = pd.to_numeric(out["date"]).astype(int)
    out["purchase"] = np.rint(out["purchase"]).astype(np.int64)
    out["redeem"] = np.rint(out["redeem"]).astype(np.int64)
    expected_dates = [int(d.strftime("%Y%m%d")) for d in DATES]
    if out["date"].tolist() != expected_dates:
        raise ValueError(f"Submission {path.name} dates do not match 20140901..20140930")
    if (out["purchase"] < 0).any() or (out["redeem"] < 0).any():
        raise ValueError(f"Submission {path.name} contains negative values")
    payload = out.to_csv(header=False, index=False, lineterminator="\n").encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _eval_variant_folds(
    variant_name: str,
    cfg: CaheCausalUpgradeConfig,
    daily: pd.DataFrame,
    full_cal: pd.DataFrame,
    mech: pd.DataFrame,
    monthly_panels: dict[pd.Timestamp, pd.DataFrame],
    archive: pd.DataFrame,
    raw: pd.DataFrame,
    choices: pd.DataFrame,
    protected_days: pd.Series,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    cal_fold_audits: list[dict[str, object]] = []
    peak_fold_audits: list[dict[str, object]] = []
    for fold, (kind, dates) in fold_windows().items():
        if kind != "month":
            continue
        cutoff = dates[0] - pd.Timedelta(days=1)
        pair, fit = predict_causal_purchase_huber(daily, cutoff=cutoff, pred_dates=dates, config=cfg)
        protected = protected_days.loc[dates]
        ref = _model_block(mech, MECH, fold, ["purchase", "redeem"]).reindex(dates)
        inverted, mlp = _neural_means(raw, archive, choices, fold, dates)
        full = purchase_ab(ref.purchase, pair.cp_huber, inverted, mlp, ref.redeem, protected)

        pred_r = full.b_redeem.copy()
        ipo_mult = 1.0
        peak_extrap_str = ""
        peak_mult = 1.0
        peak_exclude: list[pd.Timestamp] = []

        if cfg.peak_redeem_mode is not None:
            # v5 forward-only peak extrapolation & amplitude calibration strictly < dates[0]
            pred_r, peak_audit = apply_causal_peak_redeem_calibration(
                pred_r,
                dates,
                history_df=daily,
                monthly_panels=monthly_panels,
                cutoff_date=dates[0],
                mode=cfg.peak_redeem_mode,
                method=cfg.peak_redeem_method,
                calendar_df=full_cal,
                shrink_k=cfg.peak_redeem_shrink_k,
                cap_bounds=(1.0, cfg.peak_redeem_cap),
            )
            peak_mult = float(peak_audit["multiplier"])
            ipo_mult = peak_mult
            peak_extrap_str = ",".join(peak_audit["extrapolated_dates"])
            peak_exclude = [pd.Timestamp(d) for d in peak_audit["applied_dates"]]
            peak_fold_audits.append({
                "variant": variant_name,
                "fold": fold,
                **peak_audit,
            })
        elif cfg.use_causal_ipo_redeem:
            pred_r, ipo_mult, _ = apply_causal_ipo_redeem_calibration(
                pred_r, daily, cutoff=cutoff, config=cfg
            )
            peak_exclude = list(cfg.ipo_peak_dates)

        cal_holiday_end_n = 0
        cal_makeup_sunday_n = 0
        cal_events_summary = ""
        if cfg.use_causal_calendar_redeem:
            cal_params = estimate_causal_calendar_redeem_params(
                daily,
                full_cal,
                cutoff_date=dates[0],
                workday_window=cfg.calendar_redeem_workday_window,
                weekend_window=cfg.calendar_redeem_weekend_window,
                pos_clip=cfg.calendar_redeem_pos_clip,
                shrink_k=cfg.calendar_redeem_shrink_k,
                holiday_end_cap=cfg.calendar_redeem_holiday_end_cap,
                makeup_sunday_cap=cfg.calendar_redeem_makeup_sunday_cap,
            )
            pred_r, cal_audit = apply_causal_calendar_redeem_calibration(
                pred_r, dates, full_cal, cal_params, exclude_dates=peak_exclude or None
            )
            cal_holiday_end_n = int(cal_params.event_stats["holiday_end_weekday"]["n_samples"])
            cal_makeup_sunday_n = int(cal_params.event_stats["makeup_sunday"]["n_samples"])
            cal_events_summary = "; ".join(
                f"{rec['date']}({rec['event_type']}):{rec['applied_delta_pct']:+.2f}%"
                for rec in cal_audit
            )
            cal_fold_audits.append({
                "variant": variant_name,
                "fold": fold,
                "cutoff_date": dates[0].strftime("%Y-%m-%d"),
                "params": cal_params.to_dict(),
                "applied_events": cal_audit,
            })

        truth = daily.loc[dates]
        metrics = _score_combined(full.b_purchase, truth[P_COL], pred_r, truth[R_COL])
        rows.append({
            "variant": variant_name,
            "fold": fold,
            "cutoff": cutoff.strftime("%Y-%m-%d"),
            "fit_status": fit.status,
            "ipo_multiplier": round(ipo_mult, 4),
            "peak_extrapolated_dates": peak_extrap_str,
            "peak_multiplier": round(peak_mult, 4),
            "cal_holiday_end_n": cal_holiday_end_n,
            "cal_makeup_sunday_n": cal_makeup_sunday_n,
            "cal_applied_events": cal_events_summary,
            **metrics,
        })
    return rows, cal_fold_audits, peak_fold_audits


def select_selective_ridge_alpha(
    daily: pd.DataFrame,
    full_cal: pd.DataFrame,
    mech: pd.DataFrame,
    monthly_panels: dict[pd.Timestamp, pd.DataFrame],
    archive: pd.DataFrame,
    raw: pd.DataFrame,
    choices: pd.DataFrame,
    protected_days: pd.Series,
) -> tuple[float, list[dict[str, object]]]:
    """Select selective L2 alpha from {0.5, 1.5, 3.0} strictly on historical 2014-05..08 folds."""
    grid_summary: list[dict[str, object]] = []
    for alpha in SELECTIVE_RIDGE_GRID:
        cfg = CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=alpha,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=False,
        )
        rows, _, _ = _eval_variant_folds(
            f"sel_ridge_{alpha}", cfg, daily, full_cal, mech, monthly_panels, archive, raw, choices, protected_days
        )
        grp = pd.DataFrame(rows)
        g68 = grp[grp["fold"].isin(["month_2014-06", "month_2014-07", "month_2014-08"])]
        g8 = grp[grp["fold"] == "month_2014-08"].iloc[0]
        grid_summary.append({
            "selective_ridge_alpha": alpha,
            "mean4_combined_proxy": float(grp["combined_proxy_300"].mean()),
            "mean6_8_combined_proxy": float(g68["combined_proxy_300"].mean()),
            "aug_combined_proxy": float(g8["combined_proxy_300"]),
            "mean4_weighted_wape": float(grp["weighted_wape"].mean()),
            "aug_weighted_wape": float(g8["weighted_wape"]),
            "total_bad_days_4m": int(grp["purchase_bad_days"].sum() + grp["redeem_bad_days"].sum()),
        })
    best = max(grid_summary, key=lambda r: (r["mean4_combined_proxy"], r["mean6_8_combined_proxy"]))
    return float(best["selective_ridge_alpha"]), grid_summary


def run_backtest_ablation(
    daily: pd.DataFrame,
    full_cal: pd.DataFrame,
    mech: pd.DataFrame,
    monthly_panels: dict[pd.Timestamp, pd.DataFrame],
    archive: pd.DataFrame,
    raw: pd.DataFrame,
    choices: pd.DataFrame,
    protected_days: pd.Series,
    *,
    selected_selective_alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]], list[dict[str, object]]]:
    """Run 4-month chronological backtest (2014-05..08) across all pure-causal ablations (v1..v5)."""
    variants = {
        "cahe_cp_huber_base": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=False,
        ),
        "causal_ipo_only": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=False,
        ),
        "route_b_v1_spillover_ipo": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=True,
            use_payday_10_15_work=False,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=False,
        ),
        "huber_ridge_1.5_only": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            ridge_alpha=1.5,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=False,
        ),
        "huber_ridge_1.5_payday1015": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=1.5,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=False,
        ),
        "causal_v2_huber_ridge_ipo": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=1.5,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=False,
        ),
        "causal_v3_payday1015_no_ridge_ipo": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=False,
        ),
        "causal_v3_payday1015_selective_ridge_ipo": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=selected_selective_alpha,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=False,
        ),
        "causal_v4_calR_only": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=True,
        ),
        "causal_v4_selective_ridge_ipo_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=selected_selective_alpha,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=True,
        ),
        "causal_v4_no_ridge_ipo_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
            use_causal_calendar_redeem=True,
        ),
        "causal_v5_no_ridge_peak_direct_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=True,
            peak_redeem_mode="history",
            peak_redeem_method="peak_direct",
            peak_redeem_shrink_k=1.0,
            peak_redeem_cap=1.50,
        ),
        "causal_v5_no_ridge_peak_detected_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=True,
            peak_redeem_mode="detected",
            peak_redeem_method="peak_detected_balanced",
            peak_redeem_cap=1.50,
        ),
        "causal_v5_selective_ridge_peak_direct_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=selected_selective_alpha,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=True,
            peak_redeem_mode="history",
            peak_redeem_method="peak_direct",
            peak_redeem_shrink_k=1.0,
            peak_redeem_cap=1.50,
        ),
        "causal_v6_no_ridge_peak_ens_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            use_payday_10_work=False,
            use_payday_15_work=False,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=True,
            peak_redeem_mode="ensemble",
            peak_redeem_method="peak_ensemble",
            peak_redeem_shrink_k=1.0,
            peak_redeem_cap=1.50,
        ),
        "causal_v6_payday15_no_ridge_peak_ens_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            use_payday_10_work=False,
            use_payday_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=True,
            peak_redeem_mode="ensemble",
            peak_redeem_method="peak_ensemble",
            peak_redeem_shrink_k=1.0,
            peak_redeem_cap=1.50,
        ),
        "causal_v6_payday10_15_split_no_ridge_peak_ens_calR": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            use_payday_10_work=True,
            use_payday_15_work=True,
            ridge_alpha=0.0,
            selective_ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
            use_causal_calendar_redeem=True,
            peak_redeem_mode="ensemble",
            peak_redeem_method="peak_ensemble",
            peak_redeem_shrink_k=1.0,
            peak_redeem_cap=1.50,
        ),
    }

    fold_rows: list[dict[str, object]] = []
    cal_audits: list[dict[str, object]] = []
    peak_audits: list[dict[str, object]] = []
    for variant_name, cfg in variants.items():
        rows, c_audits, p_audits = _eval_variant_folds(
            variant_name, cfg, daily, full_cal, mech, monthly_panels, archive, raw, choices, protected_days
        )
        fold_rows.extend(rows)
        if variant_name == "causal_v4_selective_ridge_ipo_calR":
            cal_audits.extend(c_audits)
        if variant_name in {
            "causal_v5_no_ridge_peak_direct_calR",
            "causal_v5_no_ridge_peak_detected_calR",
            "causal_v6_no_ridge_peak_ens_calR",
        }:
            peak_audits.extend(p_audits)

    folds_df = pd.DataFrame(fold_rows)
    ablation_rows: list[dict[str, object]] = []
    for variant_name, grp in folds_df.groupby("variant", sort=False):
        g68 = grp[grp["fold"].isin(["month_2014-06", "month_2014-07", "month_2014-08"])]
        g8 = grp[grp["fold"] == "month_2014-08"].iloc[0]
        ablation_rows.append({
            "variant": variant_name,
            "mean4_purchase_proxy": float(grp["purchase_proxy_300"].mean()),
            "mean4_redeem_proxy": float(grp["redeem_proxy_300"].mean()),
            "mean4_combined_proxy": float(grp["combined_proxy_300"].mean()),
            "mean6_8_purchase_proxy": float(g68["purchase_proxy_300"].mean()),
            "mean6_8_redeem_proxy": float(g68["redeem_proxy_300"].mean()),
            "mean6_8_combined_proxy": float(g68["combined_proxy_300"].mean()),
            "aug_combined_proxy": float(g8["combined_proxy_300"]),
            "mean4_weighted_wape": float(grp["weighted_wape"].mean()),
            "aug_weighted_wape": float(g8["weighted_wape"]),
            "total_bad_days_4m": int(grp["purchase_bad_days"].sum() + grp["redeem_bad_days"].sum()),
        })
    ablation_df = pd.DataFrame(ablation_rows)
    return folds_df, ablation_df, cal_audits, peak_audits


def _build_causal_september(
    daily: pd.DataFrame,
    full_cal: pd.DataFrame,
    monthly_panels: dict[pd.Timestamp, pd.DataFrame],
    inverted: pd.Series,
    mlp: pd.Series,
    frozen_redeem: pd.Series,
    sep_protected: pd.Series,
    cfg: CaheCausalUpgradeConfig,
) -> tuple[
    pd.DataFrame,
    object,
    float,
    list[dict[str, float | str]],
    CausalCalendarRedeemParams | None,
    list[dict[str, object]],
    dict[str, object] | None,
]:
    pair, fit = predict_causal_purchase_huber(daily, cutoff=SEP_CUTOFF, pred_dates=DATES, config=cfg)
    if fit.status != "converged":
        raise RuntimeError(f"September Huber fit did not converge: {fit.status}")
    blended = purchase_ab(pair.cp_ols, pair.cp_huber, inverted, mlp, frozen_redeem, sep_protected)

    redeem_cal = blended.b_redeem.copy()
    ipo_mult = 1.0
    ipo_records: list[dict[str, float | str]] = []
    peak_audit: dict[str, object] | None = None
    peak_exclude: list[pd.Timestamp] = []

    if cfg.peak_redeem_mode is not None:
        redeem_cal, peak_audit = apply_causal_peak_redeem_calibration(
            redeem_cal,
            DATES,
            history_df=daily,
            monthly_panels=monthly_panels,
            cutoff_date=DATES[0],
            mode=cfg.peak_redeem_mode,
            method=cfg.peak_redeem_method,
            calendar_df=full_cal,
            shrink_k=cfg.peak_redeem_shrink_k,
            cap_bounds=(1.0, cfg.peak_redeem_cap),
        )
        ipo_mult = float(peak_audit["multiplier"])
        peak_exclude = [pd.Timestamp(d) for d in peak_audit["applied_dates"]]
    elif cfg.use_causal_ipo_redeem:
        redeem_cal, ipo_mult, ipo_records = apply_causal_ipo_redeem_calibration(
            redeem_cal, daily, cutoff=SEP_CUTOFF, config=cfg
        )
        peak_exclude = list(cfg.ipo_peak_dates)

    cal_params: CausalCalendarRedeemParams | None = None
    cal_audit: list[dict[str, object]] = []
    if cfg.use_causal_calendar_redeem:
        cal_params = estimate_causal_calendar_redeem_params(
            daily,
            full_cal,
            cutoff_date=DATES[0],
            workday_window=cfg.calendar_redeem_workday_window,
            weekend_window=cfg.calendar_redeem_weekend_window,
            pos_clip=cfg.calendar_redeem_pos_clip,
            shrink_k=cfg.calendar_redeem_shrink_k,
            holiday_end_cap=cfg.calendar_redeem_holiday_end_cap,
            makeup_sunday_cap=cfg.calendar_redeem_makeup_sunday_cap,
        )
        redeem_cal, cal_audit = apply_causal_calendar_redeem_calibration(
            redeem_cal, DATES, full_cal, cal_params, exclude_dates=peak_exclude or None
        )

    frame = pd.DataFrame({
        "date": [int(d.strftime("%Y%m%d")) for d in DATES],
        "purchase": np.rint(blended.b_purchase.to_numpy()).astype(np.int64),
        "redeem": np.rint(redeem_cal.to_numpy()).astype(np.int64),
    })
    return frame, fit, ipo_mult, ipo_records, cal_params, cal_audit, peak_audit


def _build_drift_audit(
    cahe_sep: pd.DataFrame,
    candidates: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Audit holiday/makeup/month-end purchase drift (09-06..08, 09-27..30) and target lifts."""
    base_p = cahe_sep.set_index("date")["purchase"].astype(float)
    base_r = cahe_sep.set_index("date")["redeem"].astype(float)
    base_r_int = np.rint(base_r).astype(np.int64)
    sens = list(SENSITIVE_PURCHASE_DATES)
    non_ipo_dates = [d for d in base_r.index if d != 20140924]
    non_event_dates = [d for d in base_r.index if d not in {20140908, 20140924, 20140928}]

    rows: list[dict[str, object]] = []
    for name, frame in candidates.items():
        fp = frame.set_index("date")["purchase"].astype(float)
        fr = frame.set_index("date")["redeem"].astype(float)
        fr_int = np.rint(fr).astype(np.int64)
        rel_p = (fp - base_p) / base_p * 100.0
        rel_r = (fr - base_r) / base_r * 100.0

        sens_abs = rel_p.loc[sens].abs()
        max_sens_date = int(sens_abs.idxmax())
        rows.append({
            "candidate": name,
            "max_sensitive_purchase_drift_pct": float(sens_abs.max()),
            "max_sensitive_purchase_drift_date": max_sens_date,
            "sensitive_drift_within_2pct": bool(float(sens_abs.max()) <= 2.0),
            "p_0906_pct": float(rel_p.loc[20140906]),
            "p_0907_pct": float(rel_p.loc[20140907]),
            "p_0908_pct": float(rel_p.loc[20140908]),
            "p_0927_pct": float(rel_p.loc[20140927]),
            "p_0928_pct": float(rel_p.loc[20140928]),
            "p_0929_pct": float(rel_p.loc[20140929]),
            "p_0930_pct": float(rel_p.loc[20140930]),
            "p_0910_lift_pct": float(rel_p.loc[20140910]),
            "p_0915_lift_pct": float(rel_p.loc[20140915]),
            "r_0908_lift_pct": float(rel_r.loc[20140908]),
            "r_0924_lift_pct": float(rel_r.loc[20140924]),
            "r_0928_lift_pct": float(rel_r.loc[20140928]),
            "non_0924_redeem_changed_days": int((fr_int.loc[non_ipo_dates] != base_r_int.loc[non_ipo_dates]).sum()),
            "non_event_redeem_changed_days": int((fr_int.loc[non_event_dates] != base_r_int.loc[non_event_dates]).sum()),
        })
    return pd.DataFrame(rows)


def _audit_v4_orthogonality(
    v3_df: pd.DataFrame,
    v4_df: pd.DataFrame,
    *,
    pair_name: str,
) -> dict[str, object]:
    """Verify strict orthogonality of v4 vs v3: 0.00% Purchase diff, 0.00% Redeem diff outside {09-08, 09-28}."""
    p3 = np.rint(v3_df.set_index("date")["purchase"].astype(float)).astype(np.int64)
    p4 = np.rint(v4_df.set_index("date")["purchase"].astype(float)).astype(np.int64)
    r3 = np.rint(v3_df.set_index("date")["redeem"].astype(float)).astype(np.int64)
    r4 = np.rint(v4_df.set_index("date")["redeem"].astype(float)).astype(np.int64)

    p_rel = ((p4 - p3).abs() / p3 * 100.0)
    r_rel = ((r4 - r3) / r3 * 100.0)
    non_cal_dates = [d for d in r3.index if d not in SEP_CALENDAR_REDEEM_EVENT_DATES]

    return {
        "pair": pair_name,
        "purchase_30d_max_abs_diff_pct": float(p_rel.max()),
        "purchase_changed_days": int((p4 != p3).sum()),
        "redeem_28d_non_event_max_abs_diff_pct": float(r_rel.loc[non_cal_dates].abs().max()),
        "redeem_28d_non_event_changed_days": int((r4.loc[non_cal_dates] != r3.loc[non_cal_dates]).sum()),
        "redeem_0924_ipo_diff_pct": float(r_rel.loc[20140924]),
        "redeem_0908_diff_pct": float(r_rel.loc[20140908]),
        "redeem_0908_v3": int(r3.loc[20140908]),
        "redeem_0908_v4": int(r4.loc[20140908]),
        "redeem_0928_diff_pct": float(r_rel.loc[20140928]),
        "redeem_0928_v3": int(r3.loc[20140928]),
        "redeem_0928_v4": int(r4.loc[20140928]),
    }


def _audit_v5_orthogonality(
    v4_df: pd.DataFrame,
    v5_df: pd.DataFrame,
    *,
    pair_name: str,
    peak_audit: dict[str, object],
    base_redeem_0924: float,
) -> dict[str, object]:
    """Verify strict orthogonality of v5 vs v4: 0.000000% Purchase & 0.000000% Redeem outside peak date."""
    p4 = np.rint(v4_df.set_index("date")["purchase"].astype(float)).astype(np.int64)
    p5 = np.rint(v5_df.set_index("date")["purchase"].astype(float)).astype(np.int64)
    r4 = np.rint(v4_df.set_index("date")["redeem"].astype(float)).astype(np.int64)
    r5 = np.rint(v5_df.set_index("date")["redeem"].astype(float)).astype(np.int64)

    extrap_int = [int(pd.Timestamp(d).strftime("%Y%m%d")) for d in peak_audit["extrapolated_dates"]]
    non_peak_dates = [d for d in r4.index if d not in set(extrap_int)]
    p_rel = (p5 - p4).abs() / p4 * 100.0
    r_rel = (r5 - r4) / r4 * 100.0

    return {
        "pair": pair_name,
        "extrapolated_peak_dates": peak_audit["extrapolated_dates"],
        "peak_multiplier": float(peak_audit["multiplier"]),
        "purchase_30d_max_abs_diff_pct": float(p_rel.max()),
        "purchase_changed_days": int((p5 != p4).sum()),
        "redeem_29d_non_peak_max_abs_diff_pct": float(r_rel.loc[non_peak_dates].abs().max()),
        "redeem_29d_non_peak_changed_days": int((r5.loc[non_peak_dates] != r4.loc[non_peak_dates]).sum()),
        "redeem_0908_diff_pct": float(r_rel.loc[20140908]),
        "redeem_0928_diff_pct": float(r_rel.loc[20140928]),
        "redeem_0924_base": int(round(base_redeem_0924)),
        "redeem_0924_v4": int(r4.loc[20140924]),
        "redeem_0924_v5": int(r5.loc[20140924]),
        "redeem_0924_diff_vs_v4_pct": float(r_rel.loc[20140924]),
    }


def generate_september_candidates(
    daily: pd.DataFrame,
    full_cal: pd.DataFrame,
    monthly_panels: dict[pd.Timestamp, pd.DataFrame],
    archive: pd.DataFrame,
    raw: pd.DataFrame,
    choices: pd.DataFrame,
    *,
    selected_selective_alpha: float,
    submission_dir: Path = SUBMISSION_DIR,
    metrics_dir: Path = METRICS_DIR,
    reference_v105: Path | None = None,
) -> dict[str, object]:
    """Generate September 2014 CSVs for Pure Causal v5, v4, v3, v2, IPO-only, v1, and Route A."""
    cahe_sep = pd.read_csv(CAHE_SEP_CSV, header=None, names=["date", "purchase", "redeem"])
    cahe_sep["date"] = cahe_sep["date"].astype(int)
    frozen_redeem = pd.Series(cahe_sep["redeem"].to_numpy(dtype=float), index=DATES)
    base_redeem_0924 = float(frozen_redeem.loc[pd.Timestamp("2014-09-24")])

    inverted, mlp = _neural_means(raw, archive, choices, "september", DATES)
    sep_cal = build_calendar(DATES[0], DATES[-1]).set_index("report_date")
    sep_protected = sep_cal[PROTECTION].any(axis=1)

    # 1. Pure Causal v3
    cfg_v3_no_ridge = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
        use_causal_calendar_redeem=False,
    )
    causal_v3_no_ridge_df, fit_v3_nr, sep_ipo_mult, ipo_records, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v3_no_ridge
    )

    cfg_v3_sel_ridge = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=selected_selective_alpha,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
        use_causal_calendar_redeem=False,
    )
    causal_v3_sel_ridge_df, fit_v3_sr, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v3_sel_ridge
    )

    # 2. Pure Causal v4
    cfg_v4_sel_ridge = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=selected_selective_alpha,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
        use_causal_calendar_redeem=True,
    )
    causal_v4_sel_ridge_df, _, _, _, sep_cal_params, sep_cal_audit, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v4_sel_ridge
    )

    cfg_v4_no_ridge = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
        use_causal_calendar_redeem=True,
    )
    causal_v4_no_ridge_df, _, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v4_no_ridge
    )

    cfg_v4_calr_only = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=False,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=False,
        use_causal_calendar_redeem=True,
    )
    causal_v4_calr_only_df, _, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v4_calr_only
    )

    # 3. Pure Causal v5 (forward-only peak extrapolation + de-squashed amplitude + v4 calendar Redeem)
    cfg_v5_nr_direct = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=False,
        use_causal_calendar_redeem=True,
        peak_redeem_mode="history",
        peak_redeem_method="peak_direct",
        peak_redeem_shrink_k=1.0,
        peak_redeem_cap=1.50,
    )
    causal_v5_nr_direct_df, _, _, _, _, _, sep_peak_direct_audit = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v5_nr_direct
    )

    cfg_v5_nr_detected = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=False,
        use_causal_calendar_redeem=True,
        peak_redeem_mode="detected",
        peak_redeem_method="peak_detected_balanced",
        peak_redeem_cap=1.50,
    )
    causal_v5_nr_detected_df, _, _, _, _, _, sep_peak_detected_audit = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v5_nr_detected
    )

    cfg_v5_sr_direct = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=selected_selective_alpha,
        use_causal_ipo_redeem=False,
        use_causal_calendar_redeem=True,
        peak_redeem_mode="history",
        peak_redeem_method="peak_direct",
        peak_redeem_shrink_k=1.0,
        peak_redeem_cap=1.50,
    )
    causal_v5_sr_direct_df, _, _, _, _, _, sep_peak_sr_direct_audit = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v5_sr_direct
    )

    # 3b. Pure Causal v6 (Payday de-dilution + equal-weight peak_ensemble + v4 calendar Redeem)
    cfg_v6_nr_ens = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        use_payday_10_work=False,
        use_payday_15_work=False,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=False,
        use_causal_calendar_redeem=True,
        peak_redeem_mode="ensemble",
        peak_redeem_method="peak_ensemble",
        peak_redeem_shrink_k=1.0,
        peak_redeem_cap=1.50,
    )
    causal_v6_nr_ens_df, _, _, _, _, _, sep_peak_ens_audit = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v6_nr_ens
    )

    cfg_v6_p15_ens = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=False,
        use_payday_10_work=False,
        use_payday_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=False,
        use_causal_calendar_redeem=True,
        peak_redeem_mode="ensemble",
        peak_redeem_method="peak_ensemble",
        peak_redeem_shrink_k=1.0,
        peak_redeem_cap=1.50,
    )
    causal_v6_p15_ens_df, _, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v6_p15_ens
    )

    cfg_v6_split_ens = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=False,
        use_payday_10_work=True,
        use_payday_15_work=True,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=False,
        use_causal_calendar_redeem=True,
        peak_redeem_mode="ensemble",
        peak_redeem_method="peak_ensemble",
        peak_redeem_shrink_k=1.0,
        peak_redeem_cap=1.50,
    )
    causal_v6_split_ens_df, _, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v6_split_ens
    )

    # 4. Legacy v2 / IPO-only / v1 / Route A
    cfg_v2 = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=1.5,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
        use_causal_calendar_redeem=False,
    )
    causal_v2_df, _, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_v2
    )

    cfg_ipo = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=False,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
        use_causal_calendar_redeem=False,
    )
    causal_ipo_df, _, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_ipo
    )

    cfg_b_v1 = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=True,
        use_payday_10_15_work=False,
        ridge_alpha=0.0,
        selective_ridge_alpha=0.0,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
        use_causal_calendar_redeem=False,
    )
    route_b_v1_df, _, _, _, _, _, _ = _build_causal_september(
        daily, full_cal, monthly_panels, inverted, mlp, frozen_redeem, sep_protected, cfg_b_v1
    )
    route_a_p0_df = apply_surgical_expert_rules(cahe_sep, SURGICAL_P0_RULES, enforce_trap_guard=True)
    route_a_p0_p1_df = apply_surgical_expert_rules(
        cahe_sep, SURGICAL_P0_RULES + SURGICAL_P1_RULES, enforce_trap_guard=True
    )
    route_ab_hybrid_df = apply_surgical_expert_rules(
        route_b_v1_df, HYBRID_SURGICAL_RULES, enforce_trap_guard=True
    )

    candidates = {
        "cahe_causal_v6_payday15_no_ridge_peak_ens_calR": causal_v6_p15_ens_df,
        "cahe_causal_v6_payday10_15_split_no_ridge_peak_ens_calR": causal_v6_split_ens_df,
        "cahe_causal_v6_no_ridge_peak_ens_calR": causal_v6_nr_ens_df,
        "cahe_causal_v5_no_ridge_peak_direct_calR": causal_v5_nr_direct_df,
        "cahe_causal_v5_no_ridge_peak_detected_calR": causal_v5_nr_detected_df,
        "cahe_causal_v5_selective_ridge_peak_direct_calR": causal_v5_sr_direct_df,
        "cahe_causal_v4_selective_ridge_ipo_calR": causal_v4_sel_ridge_df,
        "cahe_causal_v4_no_ridge_ipo_calR": causal_v4_no_ridge_df,
        "cahe_causal_v4_calR_only": causal_v4_calr_only_df,
        "cahe_causal_v3_payday1015_no_ridge_ipo": causal_v3_no_ridge_df,
        "cahe_causal_v3_payday1015_selective_ridge_ipo": causal_v3_sel_ridge_df,
        "cahe_causal_ipo_only": causal_ipo_df,
        "cahe_causal_v2_huber_ridge_ipo": causal_v2_df,
        "cahe_causal_upgrade_b": route_b_v1_df,
        "cahe_surgical_p0": route_a_p0_df,
        "cahe_surgical_p0_p1": route_a_p0_p1_df,
        "cahe_causal_plus_surgical": route_ab_hybrid_df,
    }

    sha256_map: dict[str, str] = {}
    for name, frame in candidates.items():
        if name == "cahe_causal_ipo_only" and (submission_dir / f"{name}.csv").exists():
            existing_sha = hashlib.sha256((submission_dir / f"{name}.csv").read_bytes()).hexdigest()
            new_payload = frame.loc[:, ["date", "purchase", "redeem"]].to_csv(
                header=False, index=False, lineterminator="\n"
            ).encode("utf-8")
            new_sha = hashlib.sha256(new_payload).hexdigest()
            if existing_sha != new_sha or existing_sha != FROZEN_IPO_ONLY_SHA256:
                raise RuntimeError(f"cahe_causal_ipo_only.csv drift detected: {existing_sha} vs {new_sha}")
            sha256_map[name] = existing_sha
        else:
            sha256_map[name] = _write_submission(frame, submission_dir / f"{name}.csv")

    v105_df = None
    if reference_v105 is not None and reference_v105.exists():
        v105_df = pd.read_csv(reference_v105, header=None, names=["date", "purchase", "redeem"])
        v105_df["date"] = v105_df["date"].astype(int)

    cahe_p_int = np.rint(cahe_sep["purchase"]).astype(np.int64)
    cahe_r_int = np.rint(cahe_sep["redeem"]).astype(np.int64)
    comp_rows = []
    for name, frame in [("cahe_cp_huber_champion", cahe_sep), *candidates.items()]:
        p_diff_cahe = (frame["purchase"] - cahe_sep["purchase"]).abs() / cahe_sep["purchase"]
        r_diff_cahe = (frame["redeem"] - cahe_sep["redeem"]).abs() / cahe_sep["redeem"]
        row = {
            "candidate": name,
            "purchase_sum": int(np.rint(frame["purchase"]).sum()),
            "redeem_sum": int(np.rint(frame["redeem"]).sum()),
            "changed_p_days_vs_cahe": int((np.rint(frame["purchase"]).astype(np.int64) != cahe_p_int).sum()),
            "changed_r_days_vs_cahe": int((np.rint(frame["redeem"]).astype(np.int64) != cahe_r_int).sum()),
            "mape_p_vs_cahe_pct": float(p_diff_cahe.mean() * 100),
            "mape_r_vs_cahe_pct": float(r_diff_cahe.mean() * 100),
            "sha256_prefix": sha256_map.get(name, "")[:16],
        }
        if v105_df is not None:
            p_diff_v105 = (frame["purchase"] - v105_df["purchase"]).abs() / v105_df["purchase"]
            r_diff_v105 = (frame["redeem"] - v105_df["redeem"]).abs() / v105_df["redeem"]
            row["mape_p_vs_v105_pct"] = float(p_diff_v105.mean() * 100)
            row["mape_r_vs_v105_pct"] = float(r_diff_v105.mean() * 100)
            row["weighted_mape_vs_v105_pct"] = float((0.45 * p_diff_v105 + 0.55 * r_diff_v105).mean() * 100)
        comp_rows.append(row)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comp_rows).to_csv(metrics_dir / "september_comparison.csv", index=False, lineterminator="\n")

    causal_only_map = {
        "cahe_causal_v6_payday15_no_ridge_peak_ens_calR": causal_v6_p15_ens_df,
        "cahe_causal_v6_payday10_15_split_no_ridge_peak_ens_calR": causal_v6_split_ens_df,
        "cahe_causal_v6_no_ridge_peak_ens_calR": causal_v6_nr_ens_df,
        "cahe_causal_v5_no_ridge_peak_direct_calR": causal_v5_nr_direct_df,
        "cahe_causal_v5_no_ridge_peak_detected_calR": causal_v5_nr_detected_df,
        "cahe_causal_v5_selective_ridge_peak_direct_calR": causal_v5_sr_direct_df,
        "cahe_causal_v4_selective_ridge_ipo_calR": causal_v4_sel_ridge_df,
        "cahe_causal_v4_no_ridge_ipo_calR": causal_v4_no_ridge_df,
        "cahe_causal_v4_calR_only": causal_v4_calr_only_df,
        "cahe_causal_v3_payday1015_no_ridge_ipo": causal_v3_no_ridge_df,
        "cahe_causal_v3_payday1015_selective_ridge_ipo": causal_v3_sel_ridge_df,
        "cahe_causal_ipo_only": causal_ipo_df,
        "cahe_causal_v2_huber_ridge_ipo": causal_v2_df,
        "cahe_causal_upgrade_b": route_b_v1_df,
    }
    drift_df = _build_drift_audit(cahe_sep, causal_only_map)
    drift_df.to_csv(metrics_dir / "september_drift_audit.csv", index=False, lineterminator="\n")

    v4_orthogonality_audits = [
        _audit_v4_orthogonality(
            causal_v3_sel_ridge_df,
            causal_v4_sel_ridge_df,
            pair_name="v4_selective_ridge_ipo_calR_vs_v3_selective_ridge_ipo",
        ),
        _audit_v4_orthogonality(
            causal_v3_no_ridge_df,
            causal_v4_no_ridge_df,
            pair_name="v4_no_ridge_ipo_calR_vs_v3_no_ridge_ipo",
        ),
        _audit_v4_orthogonality(
            cahe_sep,
            causal_v4_calr_only_df,
            pair_name="v4_calR_only_vs_cahe_cp_huber_base",
        ),
    ]

    v5_orthogonality_audits = [
        _audit_v5_orthogonality(
            causal_v4_no_ridge_df,
            causal_v5_nr_direct_df,
            pair_name="v5_no_ridge_peak_direct_calR_vs_v4_no_ridge_ipo_calR",
            peak_audit=sep_peak_direct_audit or {},
            base_redeem_0924=base_redeem_0924,
        ),
        _audit_v5_orthogonality(
            causal_v4_no_ridge_df,
            causal_v5_nr_detected_df,
            pair_name="v5_no_ridge_peak_detected_calR_vs_v4_no_ridge_ipo_calR",
            peak_audit=sep_peak_detected_audit or {},
            base_redeem_0924=base_redeem_0924,
        ),
        _audit_v5_orthogonality(
            causal_v4_sel_ridge_df,
            causal_v5_sr_direct_df,
            pair_name="v5_selective_ridge_peak_direct_calR_vs_v4_selective_ridge_ipo_calR",
            peak_audit=sep_peak_sr_direct_audit or {},
            base_redeem_0924=base_redeem_0924,
        ),
    ]

    v6_orthogonality_audits = [
        _audit_v5_orthogonality(
            causal_v5_nr_direct_df,
            causal_v6_nr_ens_df,
            pair_name="v6_no_ridge_peak_ens_calR_vs_v5_no_ridge_peak_direct_calR",
            peak_audit=sep_peak_ens_audit or {},
            base_redeem_0924=base_redeem_0924,
        ),
        _audit_v5_orthogonality(
            causal_v4_no_ridge_df,
            causal_v6_nr_ens_df,
            pair_name="v6_no_ridge_peak_ens_calR_vs_v4_no_ridge_ipo_calR",
            peak_audit=sep_peak_ens_audit or {},
            base_redeem_0924=base_redeem_0924,
        ),
    ]

    daily_tbl = pd.DataFrame({
        "date": cahe_sep["date"],
        "cahe_p": cahe_sep["purchase"],
        "cahe_r": cahe_sep["redeem"],
        "v6_p15_ens_p": causal_v6_p15_ens_df["purchase"],
        "v6_p15_ens_r": causal_v6_p15_ens_df["redeem"],
        "v6_split_ens_p": causal_v6_split_ens_df["purchase"],
        "v6_split_ens_r": causal_v6_split_ens_df["redeem"],
        "v6_nr_ens_p": causal_v6_nr_ens_df["purchase"],
        "v6_nr_ens_r": causal_v6_nr_ens_df["redeem"],
        "v5_nr_direct_p": causal_v5_nr_direct_df["purchase"],
        "v5_nr_direct_r": causal_v5_nr_direct_df["redeem"],
        "v5_nr_detected_p": causal_v5_nr_detected_df["purchase"],
        "v5_nr_detected_r": causal_v5_nr_detected_df["redeem"],
        "v5_sr_direct_p": causal_v5_sr_direct_df["purchase"],
        "v5_sr_direct_r": causal_v5_sr_direct_df["redeem"],
        "v4_sel_ridge_p": causal_v4_sel_ridge_df["purchase"],
        "v4_sel_ridge_r": causal_v4_sel_ridge_df["redeem"],
        "v4_no_ridge_p": causal_v4_no_ridge_df["purchase"],
        "v4_no_ridge_r": causal_v4_no_ridge_df["redeem"],
        "v4_calr_only_p": causal_v4_calr_only_df["purchase"],
        "v4_calr_only_r": causal_v4_calr_only_df["redeem"],
        "v3_no_ridge_p": causal_v3_no_ridge_df["purchase"],
        "v3_no_ridge_r": causal_v3_no_ridge_df["redeem"],
        "v3_sel_ridge_p": causal_v3_sel_ridge_df["purchase"],
        "v3_sel_ridge_r": causal_v3_sel_ridge_df["redeem"],
        "causal_ipo_p": causal_ipo_df["purchase"],
        "causal_ipo_r": causal_ipo_df["redeem"],
        "causal_v2_p": causal_v2_df["purchase"],
        "causal_v2_r": causal_v2_df["redeem"],
        "route_b_p": route_b_v1_df["purchase"],
        "route_b_r": route_b_v1_df["redeem"],
        "p0_p": route_a_p0_df["purchase"],
        "p0_r": route_a_p0_df["redeem"],
        "p0_p1_p": route_a_p0_p1_df["purchase"],
        "p0_p1_r": route_a_p0_p1_df["redeem"],
    })
    if v105_df is not None:
        daily_tbl["v105_p"] = v105_df["purchase"]
        daily_tbl["v105_r"] = v105_df["redeem"]
    daily_tbl.to_csv(metrics_dir / "september_daily_diff.csv", index=False, lineterminator="\n")

    return {
        "selected_selective_ridge_alpha": selected_selective_alpha,
        "september_ipo_multiplier": round(sep_ipo_mult, 6),
        "historical_ipo_calibration_records": ipo_records,
        "september_calendar_redeem_params": sep_cal_params.to_dict() if sep_cal_params else None,
        "september_calendar_redeem_audit": sep_cal_audit,
        "september_v5_peak_direct_audit": sep_peak_direct_audit,
        "september_v5_peak_detected_audit": sep_peak_detected_audit,
        "september_v6_peak_ensemble_audit": sep_peak_ens_audit,
        "v4_orthogonality_audits": v4_orthogonality_audits,
        "v5_orthogonality_audits": v5_orthogonality_audits,
        "v6_orthogonality_audits": v6_orthogonality_audits,
        "v3_no_ridge_iterations": fit_v3_nr.iterations,
        "v3_selective_ridge_iterations": fit_v3_sr.iterations,
        "submissions_sha256": sha256_map,
        "september_drift_audit": drift_df.to_dict(orient="records"),
        "september_comparison": comp_rows,
    }


def main(
    *,
    submission_dir: Path = SUBMISSION_DIR,
    metrics_dir: Path = METRICS_DIR,
    reference_v105: Path | None = None,
) -> dict[str, object]:
    daily = load_daily_series_from_eda(EDA)
    full_cal = build_calendar("2013-07-01", "2014-10-07")
    mech = pd.read_csv(MECH_DAILY, parse_dates=["report_date"]).rename(columns={"report_date": "date"})
    monthly_panels = _build_monthly_redeem_panels(mech)
    archive = pd.read_csv(PANEL, parse_dates=["date"])
    raw = pd.read_csv(NEURAL_DAILY, parse_dates=["issue", "date"])
    choices = pd.read_csv(SHORTLIST).query("target == 'purchase'")
    cal = build_calendar("2014-04-01", "2014-09-30").set_index("report_date")
    protected_days = cal[PROTECTION].any(axis=1)

    selected_alpha, grid_summary = select_selective_ridge_alpha(
        daily, full_cal, mech, monthly_panels, archive, raw, choices, protected_days
    )
    folds_df, ablation_df, cal_fold_audits, peak_fold_audits = run_backtest_ablation(
        daily, full_cal, mech, monthly_panels, archive, raw, choices, protected_days,
        selected_selective_alpha=selected_alpha,
    )
    metrics_dir.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(metrics_dir / "backtest_folds.csv", index=False, lineterminator="\n")
    ablation_df.to_csv(metrics_dir / "feature_ablation.csv", index=False, lineterminator="\n")

    sep_summary = generate_september_candidates(
        daily,
        full_cal,
        monthly_panels,
        archive,
        raw,
        choices,
        selected_selective_alpha=selected_alpha,
        submission_dir=submission_dir,
        metrics_dir=metrics_dir,
        reference_v105=reference_v105,
    )
    summary = {
        "selective_ridge_grid_cv": grid_summary,
        "backtest_ablation": ablation_df.to_dict(orient="records"),
        "backtest_calendar_redeem_audits": cal_fold_audits,
        "backtest_v5_peak_audits": peak_fold_audits,
        **sep_summary,
    }
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-dir", type=Path, default=SUBMISSION_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--reference-v105", type=Path, default=None)
    args = parser.parse_args()
    res = main(
        submission_dir=args.submission_dir,
        metrics_dir=args.metrics_dir,
        reference_v105=args.reference_v105,
    )
    print(json.dumps(res, indent=2))
