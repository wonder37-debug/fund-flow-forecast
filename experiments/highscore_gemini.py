"""Comprehensive 11-fold causal benchmark & CAHE-CP-Huber integration for Gemini research route.

Evaluates:
- Anchor baselines: CAHE-CP-OLS (`mech1_chP_s52R_whc`), CAHE-CP-Huber (158.6410 online)
- Route B4 (External High-Score Reproductions, standalone):
  * ChuanyuXue Periodic Factor (mean & median variants)
  * BruceQD Weekly-Normalized Median Weekday Factor
  * Roge-hyj Statistical Baseline (strictly causal EB calibration, zero September probing)
  * Top-4 2015 Defense PPT Inspired Reconstruction (2-stage iterative STL multiplicative)
  * kfeng123/romantic ROCK.R (STL + deseasonalized OLS + consume/transfer split)
  * peizhe/Pur_Red_forecast (log-HoltWinters & ARIMAX)
- Route B1 (Event Calibration, Robust CP-Huber & Decision-Theoretic Asymmetric Shrinkage):
  * CP-Huber-R (Huber IRLS on REDEEM_FEATURES_19) + WHC
  * Robust-Rate CP-Huber (outlier-cleaned median periodic rates, with/without payday alignment)
  * Hierarchical EB Event Calibration (weekday holiday, makeup workday, post-holiday D+1, T-1)
  * Decision-Theoretic Asymmetric Cliff Shrinkage (strictly causal <= cutoff)
- Route B2 (Business Channel Accounting Decomposition):
  * 2-channel Redeem (`consume_amt + transfer_amt` CP-Huber + WHC)
  * 6-channel Accounting Identity CP-Huber (`share_amt` yield recursion + 5 channels + WHC)
- Route B3 (User Behavior Segmentation, strictly causal <= cutoff):
  * Top-4 PPT 50,000-yuan Big/Small User Split (`max_redeem >= 5,000,000` fen)
  * Top-4 PPT Per-Capita Decomposition (`Y_t = N_t * A_t`)
  * 60-day Activity-Frequency Cohorts (`high / mid / low`)
- Integration into CAHE-CP-Huber (freezing one target while upgrading/blending the other)

Outputs:
- `results/metrics/highscore_gemini/summary.csv`
- `results/metrics/highscore_gemini/fold_metrics.csv`
- `results/metrics/highscore_gemini/daily_backtest.csv`
- `results/metrics/highscore_gemini/integration_summary.csv`
- `results/metrics/highscore_gemini/september_comparison.csv`
- `results/metrics/highscore_gemini/run_metadata.json`
- `results/submissions/highscore_gemini/*.csv` (3-5 highest-value September 2014 candidates)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from experiments.cahe_purchase_huber import (
    CHAMPION,
    EDA,
    NEURAL_DAILY,
    PANEL,
    PROTECTION,
    ROOT,
    SHORTLIST,
    TNE_DAILY,
    _model_block,
    _neural_means,
    purchase_ab,
)
from experiments.chuanyu_reconstructed import load_daily_series_from_eda
from experiments.deep_closeout_evaluation import protected_blend
from experiments.stage4 import cliff_points, fold_windows
from experiments.verify_cahe import DATES as SEP_DATES
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_HUBER_SEP_CSV
from src.features.calendar import build_calendar
from src.models.cahe_purchase_huber import fit_huber, predict_purchase_pair
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import (
    P_COL,
    PURCHASE_FEATURES_24,
    R_COL,
    REDEEM_FEATURES_19,
    build_chuanyu_features,
)
from src.models.highscore_gemini.channel_and_cohort import (
    aggregate_raw_channels_and_cohorts,
    predict_b2_consume_transfer_huber_r,
    predict_b2_six_channel_huber,
    predict_b3_big_small_50k_huber,
    predict_b3_freq_cohorts_huber,
    predict_b3_per_capita_huber,
)
from src.models.highscore_gemini.event_and_calibration import (
    apply_causal_asymmetric_cliff_shrinkage,
    apply_causal_eb_event_calibration,
    predict_b1_robust_cp_huber,
)
from src.models.highscore_gemini.external_reproductions import (
    predict_bruce_median_pf,
    predict_chuanyu_periodic_factor,
    predict_kfeng_stl_lm,
    predict_peizhe_arimax,
    predict_peizhe_log_holtwinters,
    predict_roge_eb_calibration,
    predict_top4_stl_multiplicative,
)


def _score_series(pred: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    p = np.maximum(np.asarray(pred, dtype=float), 1.0)
    a = np.asarray(actual, dtype=float)
    err = np.abs(p - a) / a
    return {
        "proxy": float(30.0 * cliff_points(err).mean()),
        "mape": float(err.mean()),
        "wape": float(np.abs(p - a).sum() / a.sum()),
        "bias": float(p.sum() / a.sum() - 1.0),
        "bad_rate": float((err > 0.30).mean()),
    }


def _evaluate_predictions(
    daily_records: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ddf = pd.DataFrame(daily_records)
    fold_rows = []
    for (model, fold, kind), grp in ddf.groupby(["model", "fold", "kind"], sort=True):
        sp = _score_series(grp["pred_p"].to_numpy(), grp["actual_p"].to_numpy())
        sr = _score_series(grp["pred_r"].to_numpy(), grp["actual_r"].to_numpy())
        fold_rows.append({
            "model": model,
            "fold": fold,
            "kind": kind,
            "days": len(grp),
            "p_proxy": sp["proxy"],
            "r_proxy": sr["proxy"],
            "comp_proxy": 0.45 * sp["proxy"] + 0.55 * sr["proxy"],
            "p_mape": sp["mape"],
            "r_mape": sr["mape"],
            "p_wape": sp["wape"],
            "r_wape": sr["wape"],
            "p_bias": sp["bias"],
            "r_bias": sr["bias"],
            "p_bad_rate": sp["bad_rate"],
            "r_bad_rate": sr["bad_rate"],
        })
    fdf = pd.DataFrame(fold_rows)

    summary_rows = []
    for model, grp in fdf.groupby("model", sort=False):
        m4 = grp[grp["kind"] == "month"]
        w7 = grp[grp["kind"] == "weekly"]
        aug = grp[grp["fold"] == "month_2014-08"].iloc[0]
        summary_rows.append({
            "model": model,
            "comp_11f": float(grp["comp_proxy"].mean()),
            "p_11f": float(grp["p_proxy"].mean()),
            "r_11f": float(grp["r_proxy"].mean()),
            "comp_m4": float(m4["comp_proxy"].mean()),
            "p_m4": float(m4["p_proxy"].mean()),
            "r_m4": float(m4["r_proxy"].mean()),
            "comp_w7": float(w7["comp_proxy"].mean()),
            "p_w7": float(w7["p_proxy"].mean()),
            "r_w7": float(w7["r_proxy"].mean()),
            "comp_aug": float(aug["comp_proxy"]),
            "p_aug": float(aug["p_proxy"]),
            "r_aug": float(aug["r_proxy"]),
            "p_mape_11f": float(grp["p_mape"].mean()),
            "r_mape_11f": float(grp["r_mape"].mean()),
            "p_wape_11f": float(grp["p_wape"].mean()),
            "r_wape_11f": float(grp["r_wape"].mean()),
            "p_bias_11f": float(grp["p_bias"].mean()),
            "r_bias_11f": float(grp["r_bias"].mean()),
            "p_bad_11f": float(grp["p_bad_rate"].mean()),
            "r_bad_11f": float(grp["r_bad_rate"].mean()),
        })
    sdf = pd.DataFrame(summary_rows).sort_values("comp_11f", ascending=False).reset_index(drop=True)
    return sdf, fdf


def _cp_huber_fitted_series(daily: pd.DataFrame, cutoff: pd.Timestamp, col: str, feats: list[str]) -> pd.Series:
    d = build_chuanyu_features(daily, cutoff=cutoff, horizon_end=max(cutoff, pd.Timestamp("2014-10-14")))
    tr = d.loc["2014-04-01":cutoff].dropna(subset=[col])
    x = tr[feats].to_numpy(dtype=float)
    y = tr[col].to_numpy(dtype=float)
    ols = LinearRegression().fit(x, y)
    fit = fit_huber(x, y, ols)
    fitted = fit.predict(x) if fit.coef is not None else ols.predict(x)
    return pd.Series(fitted, index=tr.index)


def _save_submission(path: Path, dates: pd.DatetimeIndex, pred_p: np.ndarray, pred_r: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    p_int = np.rint(np.maximum(pred_p, 1.0)).astype(np.int64)
    r_int = np.rint(np.maximum(pred_r, 1.0)).astype(np.int64)
    lines = [
        f"{dt:%Y%m%d},{p},{r}"
        for dt, p, r in zip(dates, p_int, r_int)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_all(raw_dir: Path | None, metrics_dir: Path, subs_dir: Path) -> None:
    t0 = time.time()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    subs_dir.mkdir(parents=True, exist_ok=True)

    daily = load_daily_series_from_eda(EDA)
    eda_full = pd.read_csv(EDA, parse_dates=["report_date"]).set_index("report_date").sort_index()
    tne_df = pd.read_csv(TNE_DAILY, parse_dates=["Unnamed: 0"]).rename(columns={"Unnamed: 0": "date"})

    has_raw = raw_dir is not None and (raw_dir / "user_balance_table.csv").exists()
    channel_daily = None
    raw_ub = None
    if has_raw:
        print(f"[INFO] Loading raw Tianchi data from {raw_dir} ...")
        channel_daily, raw_ub = aggregate_raw_channels_and_cohorts(raw_dir)
        # Verify exact match with committed EDA daily series
        p_diff = float((channel_daily[P_COL] - daily[P_COL]).abs().max())
        r_diff = float((channel_daily[R_COL] - daily[R_COL]).abs().max())
        assert p_diff == 0.0 and r_diff == 0.0, f"Raw mismatch: P={p_diff}, R={r_diff}"
        print(f"[INFO] Verified raw user_balance_table (rows={len(raw_ub):,}) exact 0.0 diff vs EDA.")
    else:
        print("[WARN] Raw user_balance_table.csv not provided; Route B2/B3 raw-ledger models skipped.")

    # Cache per-fold predictions for every model so we can also evaluate CAHE-CP-Huber integrations
    fold_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    fold_truths: dict[str, tuple[str, pd.DatetimeIndex, np.ndarray, np.ndarray]] = {}

    def _record(model_name: str, fold: str, pp: np.ndarray, pr: np.ndarray) -> None:
        fold_preds.setdefault(model_name, {})[fold] = (
            np.maximum(np.asarray(pp, dtype=float), 1.0),
            np.maximum(np.asarray(pr, dtype=float), 1.0),
        )

    for fold, (kind, dates) in fold_windows().items():
        cutoff = dates[0] - pd.Timedelta(days=1)
        hist = daily.loc[:cutoff]
        truth = daily.loc[dates]
        ap = truth[P_COL].to_numpy(dtype=float)
        ar = truth[R_COL].to_numpy(dtype=float)
        fold_truths[fold] = (kind, dates, ap, ar)

        # 0. Anchor baselines: CP-OLS + TNE+WHC, and CP-Huber + TNE+WHC (CAHE-CP-Huber linear base)
        pair, _ = predict_purchase_pair(hist, cutoff=cutoff, pred_dates=dates)
        pp_ols = pair["cp_ols"].to_numpy(dtype=float)
        pp_hub = pair["cp_huber"].to_numpy(dtype=float)
        tne_r = _model_block(tne_df, "member_stage52_hybrid", fold, ["redeem"]).redeem.reindex(dates).to_numpy(float)
        whc_r = apply_causal_weekday_holiday_calibration_r(hist, cutoff=cutoff, pred_dates=dates, base_redeem_pred=tne_r)
        _record("anchor_cp_ols_tne_whc", fold, pp_ols, whc_r)
        _record("anchor_cp_huber_tne_whc", fold, pp_hub, whc_r)

        # Route B4: External high-score reproductions
        b4_chuanyu_pf = predict_chuanyu_periodic_factor(hist, cutoff=cutoff, pred_dates=dates, use_median=False)
        _record("b4_chuanyu_periodic_mean", fold, b4_chuanyu_pf[P_COL], b4_chuanyu_pf[R_COL])

        b4_chuanyu_pf_med = predict_chuanyu_periodic_factor(hist, cutoff=cutoff, pred_dates=dates, use_median=True)
        _record("b4_chuanyu_periodic_median", fold, b4_chuanyu_pf_med[P_COL], b4_chuanyu_pf_med[R_COL])

        b4_bruce = predict_bruce_median_pf(hist, cutoff=cutoff, pred_dates=dates)
        _record("b4_bruce_median_pf", fold, b4_bruce[P_COL], b4_bruce[R_COL])

        b4_roge = predict_roge_eb_calibration(hist, cutoff=cutoff, pred_dates=dates)
        _record("b4_roge_eb_causal", fold, b4_roge[P_COL], b4_roge[R_COL])

        b4_top4 = predict_top4_stl_multiplicative(hist, cutoff=cutoff, pred_dates=dates)
        _record("b4_top4_stl_mult", fold, b4_top4[P_COL], b4_top4[R_COL])

        b4_kfeng = predict_kfeng_stl_lm(hist, cutoff=cutoff, pred_dates=dates, channel_df=channel_daily)
        _record("b4_kfeng_stl_lm", fold, b4_kfeng[P_COL], b4_kfeng[R_COL])

        b4_hw = predict_peizhe_log_holtwinters(hist, cutoff=cutoff, pred_dates=dates)
        _record("b4_peizhe_log_hw", fold, b4_hw[P_COL], b4_hw[R_COL])

        b4_arimax = predict_peizhe_arimax(hist, cutoff=cutoff, pred_dates=dates)
        _record("b4_peizhe_arimax", fold, b4_arimax[P_COL], b4_arimax[R_COL])

        # Route B1: Robust CP-Huber (for both P and R), Payday features, EB Event Calibration, Cliff Shrinkage
        b1_cp_huber_both = predict_b1_robust_cp_huber(
            hist, cutoff=cutoff, pred_dates=dates, use_median_rates=False, add_payday_features=False
        )
        r_cp_hub_whc = apply_causal_weekday_holiday_calibration_r(
            hist, cutoff=cutoff, pred_dates=dates, base_redeem_pred=b1_cp_huber_both[R_COL].to_numpy()
        )
        _record("b1_cp_huber_both_whc", fold, b1_cp_huber_both[P_COL], r_cp_hub_whc)

        b1_robust_rates = predict_b1_robust_cp_huber(
            hist, cutoff=cutoff, pred_dates=dates, use_median_rates=True, add_payday_features=False
        )
        r_rob_whc = apply_causal_weekday_holiday_calibration_r(
            hist, cutoff=cutoff, pred_dates=dates, base_redeem_pred=b1_robust_rates[R_COL].to_numpy()
        )
        _record("b1_robust_rates_cp_huber", fold, b1_robust_rates[P_COL], r_rob_whc)

        b1_payday = predict_b1_robust_cp_huber(
            hist, cutoff=cutoff, pred_dates=dates, use_median_rates=True, add_payday_features=True
        )
        r_pay_whc = apply_causal_weekday_holiday_calibration_r(
            hist, cutoff=cutoff, pred_dates=dates, base_redeem_pred=b1_payday[R_COL].to_numpy()
        )
        _record("b1_robust_rates_payday_huber", fold, b1_payday[P_COL], r_pay_whc)

        # B1 EB event calibration applied to anchor
        p_eb_ev = apply_causal_eb_event_calibration(
            hist, target_col=P_COL, cutoff=cutoff, pred_dates=dates, base_pred=pp_hub,
            enable_weekday_holiday=False, enable_makeup=True, enable_t1_before_holiday=True,
        )
        r_eb_ev = apply_causal_eb_event_calibration(
            hist, target_col=R_COL, cutoff=cutoff, pred_dates=dates, base_pred=tne_r,
            enable_weekday_holiday=True, enable_makeup=True, enable_post_holiday_d1=True,
        )
        _record("b1_eb_event_cal", fold, p_eb_ev, r_eb_ev)

        # B1 Asymmetric Cliff Shrinkage (strictly causal on in-history Huber fitted values <= cutoff)
        p_fit_hist = _cp_huber_fitted_series(hist, cutoff, P_COL, list(PURCHASE_FEATURES_24))
        r_fit_hist = _cp_huber_fitted_series(hist, cutoff, R_COL, list(REDEEM_FEATURES_19))
        p_shrunk, _ = apply_causal_asymmetric_cliff_shrinkage(
            hist[P_COL], p_fit_hist, dates, pp_hub, split_weekend=True, shrink_prior_n=30.0
        )
        r_shrunk, _ = apply_causal_asymmetric_cliff_shrinkage(
            hist[R_COL], r_fit_hist, dates, whc_r, split_weekend=True, shrink_prior_n=30.0
        )
        _record("b1_asymmetric_cliff_shrink", fold, p_shrunk, r_shrunk)

        # Route B2: Business Channel Accounting Decomposition
        if channel_daily is not None:
            b2_ct = predict_b2_consume_transfer_huber_r(channel_daily, cutoff=cutoff, pred_dates=dates, apply_whc=True)
            _record("b2_consume_transfer_huber", fold, pp_hub, b2_ct[R_COL])

            b2_6ch = predict_b2_six_channel_huber(channel_daily, cutoff=cutoff, pred_dates=dates, apply_whc=True)
            _record("b2_six_channel_huber", fold, b2_6ch[P_COL], b2_6ch[R_COL])

        # Route B3: User Behavior Segmentation
        b3_pc = predict_b3_per_capita_huber(eda_full, cutoff=cutoff, pred_dates=dates)
        _record("b3_per_capita_huber", fold, b3_pc[P_COL], b3_pc[R_COL])

        if raw_ub is not None:
            b3_50k = predict_b3_big_small_50k_huber(hist, raw_ub, cutoff=cutoff, pred_dates=dates)
            r_50k_whc = apply_causal_weekday_holiday_calibration_r(
                hist, cutoff=cutoff, pred_dates=dates, base_redeem_pred=b3_50k[R_COL].to_numpy()
            )
            _record("b3_big_small_50k_huber", fold, b3_50k[P_COL], r_50k_whc)

            b3_freq = predict_b3_freq_cohorts_huber(hist, raw_ub, cutoff=cutoff, pred_dates=dates)
            r_freq_whc = apply_causal_weekday_holiday_calibration_r(
                hist, cutoff=cutoff, pred_dates=dates, base_redeem_pred=b3_freq[R_COL].to_numpy()
            )
            _record("b3_freq_cohorts_huber", fold, b3_freq[P_COL], r_freq_whc)

    # Evaluate all standalone models
    standalone_records = []
    for model_name, fdict in fold_preds.items():
        for fold, (pp, pr) in fdict.items():
            kind, dates, ap, ar = fold_truths[fold]
            for i, dt in enumerate(dates):
                standalone_records.append({
                    "model": model_name, "fold": fold, "kind": kind, "date": dt,
                    "actual_p": ap[i], "actual_r": ar[i], "pred_p": pp[i], "pred_r": pr[i],
                })
    standalone_summary, standalone_folds = _evaluate_predictions(standalone_records)
    print("\n=== STANDALONE 11-FOLD BENCHMARK ===")
    cols_show = ["model", "comp_11f", "p_11f", "r_11f", "comp_m4", "comp_w7", "comp_aug", "p_bias_11f", "r_bias_11f", "r_bad_11f"]
    print(standalone_summary[cols_show].to_string(index=False))

    # Integration ablations into CAHE-CP-Huber (freeze one target, upgrade/blend the other)
    # Test clean single-target integrations first, then best joint combinations
    integ_specs: list[tuple[str, str, float, str, float]] = [
        # (name, p_alt_model, p_alt_weight, r_alt_model, r_alt_weight)
        ("base_cahe_cp_huber", "anchor_cp_huber_tne_whc", 0.0, "anchor_cp_huber_tne_whc", 0.0),
        # Purchase-only integrations (Redeem frozen = TNE+WHC)
        ("integ_P_robust_rates_100", "b1_robust_rates_cp_huber", 1.0, "anchor_cp_huber_tne_whc", 0.0),
        ("integ_P_robust_rates_50", "b1_robust_rates_cp_huber", 0.5, "anchor_cp_huber_tne_whc", 0.0),
        ("integ_P_top4_stl_30", "b4_top4_stl_mult", 0.3, "anchor_cp_huber_tne_whc", 0.0),
        ("integ_P_chuanyu_pf_med_25", "b4_chuanyu_periodic_median", 0.25, "anchor_cp_huber_tne_whc", 0.0),
        ("integ_P_cliff_shrink_100", "b1_asymmetric_cliff_shrink", 1.0, "anchor_cp_huber_tne_whc", 0.0),
        # Redeem-only integrations (Purchase frozen = CP-Huber)
        ("integ_R_cp_huber_whc_100", "anchor_cp_huber_tne_whc", 0.0, "b1_cp_huber_both_whc", 1.0),
        ("integ_R_cp_huber_whc_50", "anchor_cp_huber_tne_whc", 0.0, "b1_cp_huber_both_whc", 0.5),
        ("integ_R_robust_cp_huber_50", "anchor_cp_huber_tne_whc", 0.0, "b1_robust_rates_cp_huber", 0.5),
        ("integ_R_top4_stl_50", "anchor_cp_huber_tne_whc", 0.0, "b4_top4_stl_mult", 0.5),
        ("integ_R_top4_stl_35", "anchor_cp_huber_tne_whc", 0.0, "b4_top4_stl_mult", 0.35),
        ("integ_R_chuanyu_pf_med_35", "anchor_cp_huber_tne_whc", 0.0, "b4_chuanyu_periodic_median", 0.35),
        ("integ_R_cliff_shrink_100", "anchor_cp_huber_tne_whc", 0.0, "b1_asymmetric_cliff_shrink", 1.0),
        ("integ_R_eb_event_100", "anchor_cp_huber_tne_whc", 0.0, "b1_eb_event_cal", 1.0),
    ]
    if channel_daily is not None:
        integ_specs.extend([
            ("integ_R_b2_consume_transfer_50", "anchor_cp_huber_tne_whc", 0.0, "b2_consume_transfer_huber", 0.5),
            ("integ_R_b2_consume_transfer_100", "anchor_cp_huber_tne_whc", 0.0, "b2_consume_transfer_huber", 1.0),
            ("integ_P_b2_six_channel_50", "b2_six_channel_huber", 0.5, "anchor_cp_huber_tne_whc", 0.0),
            ("integ_R_b2_six_channel_50", "anchor_cp_huber_tne_whc", 0.0, "b2_six_channel_huber", 0.5),
        ])
    if raw_ub is not None:
        integ_specs.extend([
            ("integ_P_b3_big_small_50k_50", "b3_big_small_50k_huber", 0.5, "anchor_cp_huber_tne_whc", 0.0),
            ("integ_R_b3_big_small_50k_50", "anchor_cp_huber_tne_whc", 0.0, "b3_big_small_50k_huber", 0.5),
            ("integ_R_b3_freq_cohorts_50", "anchor_cp_huber_tne_whc", 0.0, "b3_freq_cohorts_huber", 0.5),
        ])

    # Joint combinations of the strongest orthogonal signals
    integ_specs.extend([
        ("joint_P_top4stl30_R_cphub50", "b4_top4_stl_mult", 0.30, "b1_cp_huber_both_whc", 0.50),
        ("joint_P_rob50_R_cphub50", "b1_robust_rates_cp_huber", 0.50, "b1_cp_huber_both_whc", 0.50),
    ])
    if channel_daily is not None:
        integ_specs.extend([
            ("joint_P_top4stl30_R_b2ct50", "b4_top4_stl_mult", 0.30, "b2_consume_transfer_huber", 0.50),
            ("joint_P_b2_6ch50_R_b2ct50", "b2_six_channel_huber", 0.50, "b2_consume_transfer_huber", 0.50),
        ])

    integ_records = []
    for name, pm, pw, rm, rw in integ_specs:
        for fold in fold_truths:
            kind, dates, ap, ar = fold_truths[fold]
            base_p, base_r = fold_preds["anchor_cp_huber_tne_whc"][fold]
            alt_p = fold_preds[pm][fold][0]
            alt_r = fold_preds[rm][fold][1]
            pp = (1.0 - pw) * base_p + pw * alt_p
            pr = (1.0 - rw) * base_r + rw * alt_r
            for i, dt in enumerate(dates):
                integ_records.append({
                    "model": name, "fold": fold, "kind": kind, "date": dt,
                    "actual_p": ap[i], "actual_r": ar[i], "pred_p": pp[i], "pred_r": pr[i],
                })

    # Also test a 3-way Redeem orthogonal ensemble (50% TNE+WHC + 25% Top-4 STL + 25% B2 Consume/Transfer CP-Huber)
    if channel_daily is not None:
        for fold in fold_truths:
            kind, dates, ap, ar = fold_truths[fold]
            base_p, base_r = fold_preds["anchor_cp_huber_tne_whc"][fold]
            r_stl = fold_preds["b4_top4_stl_mult"][fold][1]
            r_b2 = fold_preds["b2_consume_transfer_huber"][fold][1]
            r_3way = 0.50 * base_r + 0.25 * r_stl + 0.25 * r_b2
            for i, dt in enumerate(dates):
                integ_records.append({
                    "model": "integ_R_3way_tne50_stl25_b2ct25", "fold": fold, "kind": kind, "date": dt,
                    "actual_p": ap[i], "actual_r": ar[i], "pred_p": base_p[i], "pred_r": r_3way[i],
                })
            # Joint: Robust-Rate P (50%) + 3-way R
            p_rob = 0.50 * base_p + 0.50 * fold_preds["b1_robust_rates_cp_huber"][fold][0]
            for i, dt in enumerate(dates):
                integ_records.append({
                    "model": "joint_P_rob50_R_3way_tne50_stl25_b2ct25", "fold": fold, "kind": kind, "date": dt,
                    "actual_p": ap[i], "actual_r": ar[i], "pred_p": p_rob[i], "pred_r": r_3way[i],
                })

    integ_summary, integ_folds = _evaluate_predictions(integ_records)
    print("\n=== CAHE-CP-HUBER INTEGRATION ABLATIONS (11-FOLD) ===")
    print(integ_summary[cols_show].to_string(index=False))

    # Save metrics CSVs
    standalone_summary.to_csv(metrics_dir / "summary.csv", index=False, lineterminator="\n")
    standalone_folds.to_csv(metrics_dir / "fold_metrics.csv", index=False, lineterminator="\n")
    pd.DataFrame(standalone_records).to_csv(metrics_dir / "daily_backtest.csv", index=False, lineterminator="\n")
    integ_summary.to_csv(metrics_dir / "integration_summary.csv", index=False, lineterminator="\n")
    integ_folds.to_csv(metrics_dir / "integration_fold_metrics.csv", index=False, lineterminator="\n")

    # =========================================================================
    # Generate September 2014 Candidate Submissions on top of exact CAHE-CP-Huber (158.6410)
    # =========================================================================
    sep_cutoff = pd.Timestamp("2014-08-31")
    hist_sep = daily.loc[:sep_cutoff]
    base_sep_df = pd.read_csv(CAHE_HUBER_SEP_CSV, header=None, names=["report_date", "purchase", "redeem"])
    base_sep_p = base_sep_df["purchase"].to_numpy(dtype=float)
    base_sep_r = base_sep_df["redeem"].to_numpy(dtype=float)

    # Exact neural pair for September ordinary days
    inverted_sep, mlp_sep = _neural_means(
        pd.read_csv(NEURAL_DAILY, parse_dates=["issue", "date"]),
        pd.read_csv(PANEL, parse_dates=["date"]),
        pd.read_csv(SHORTLIST).query("target == 'purchase'"),
        "september",
        SEP_DATES,
    )
    protected_sep = build_calendar(SEP_DATES[0], SEP_DATES[-1]).set_index("report_date")[PROTECTION].any(axis=1)
    pair_sep = (inverted_sep + mlp_sep) / 2.0

    # Fit September models strictly <= 2014-08-31
    sep_b1_both = predict_b1_robust_cp_huber(hist_sep, cutoff=sep_cutoff, pred_dates=SEP_DATES, use_median_rates=False)
    sep_b1_both_r = apply_causal_weekday_holiday_calibration_r(
        hist_sep, cutoff=sep_cutoff, pred_dates=SEP_DATES, base_redeem_pred=sep_b1_both[R_COL].to_numpy()
    )
    sep_b1_rob = predict_b1_robust_cp_huber(hist_sep, cutoff=sep_cutoff, pred_dates=SEP_DATES, use_median_rates=True)
    sep_b1_rob_p_full = protected_blend(sep_b1_rob[P_COL], pair_sep, protected_sep).to_numpy(dtype=float)

    sep_top4 = predict_top4_stl_multiplicative(hist_sep, cutoff=sep_cutoff, pred_dates=SEP_DATES)
    sep_b2_ct_r = (
        predict_b2_consume_transfer_huber_r(channel_daily, cutoff=sep_cutoff, pred_dates=SEP_DATES, apply_whc=True)[R_COL].to_numpy()
        if channel_daily is not None else sep_b1_both_r
    )
    sep_b3_50k_r = (
        apply_causal_weekday_holiday_calibration_r(
            hist_sep, cutoff=sep_cutoff, pred_dates=SEP_DATES,
            base_redeem_pred=predict_b3_big_small_50k_huber(hist_sep, raw_ub, cutoff=sep_cutoff, pred_dates=SEP_DATES)[R_COL].to_numpy(),
        )
        if raw_ub is not None else sep_b1_both_r
    )

    # Compute strictly causal September B2 6-channel and Asymmetric Cliff Shrinkage
    sep_b2_6ch = (
        predict_b2_six_channel_huber(channel_daily, cutoff=sep_cutoff, pred_dates=SEP_DATES, apply_whc=True)
        if channel_daily is not None else sep_b1_both
    )
    sep_p_fit_hist = _cp_huber_fitted_series(hist_sep, sep_cutoff, P_COL, list(PURCHASE_FEATURES_24))
    sep_r_fit_hist = _cp_huber_fitted_series(hist_sep, sep_cutoff, R_COL, list(REDEEM_FEATURES_19))
    sep_p_shrunk, sep_p_shrink_info = apply_causal_asymmetric_cliff_shrinkage(
        hist_sep[P_COL], sep_p_fit_hist, SEP_DATES, base_sep_p, split_weekend=True, shrink_prior_n=30.0
    )
    sep_r_shrunk, sep_r_shrink_info = apply_causal_asymmetric_cliff_shrinkage(
        hist_sep[R_COL], sep_r_fit_hist, SEP_DATES, base_sep_r, split_weekend=True, shrink_prior_n=30.0
    )
    print(f"[INFO] Causal Sep shrinkage multipliers: P={sep_p_shrink_info}, R={sep_r_shrink_info}")

    # 5 highest-value September 2014 candidates (strictly causal, zero September peeking)
    candidates = {
        "cand1_P_top4stl30_R_frozen.csv": (
            0.70 * base_sep_p + 0.30 * sep_top4[P_COL].to_numpy(),
            base_sep_r,
        ),
        "cand2_P_b2_6ch50_R_frozen.csv": (
            0.50 * base_sep_p + 0.50 * sep_b2_6ch[P_COL].to_numpy(),
            base_sep_r,
        ),
        "cand3_P_frozen_R_b2_consume_transfer50.csv": (
            base_sep_p,
            0.50 * base_sep_r + 0.50 * sep_b2_ct_r,
        ),
        "cand4_asymmetric_cliff_shrink_both.csv": (
            sep_p_shrunk,
            sep_r_shrunk,
        ),
        "cand5_joint_P_top4stl30_R_b2ct50.csv": (
            0.70 * base_sep_p + 0.30 * sep_top4[P_COL].to_numpy(),
            0.50 * base_sep_r + 0.50 * sep_b2_ct_r,
        ),
    }

    sep_rows = [{
        "candidate": "baseline_cahe_cp_huber_158.6410",
        "p_mean_m_yuan": float(base_sep_p.mean() / 1e8),
        "r_mean_m_yuan": float(base_sep_r.mean() / 1e8),
        "net_flow_m_yuan": float((base_sep_p - base_sep_r).sum() / 1e8),
        "p_sep08_m_yuan": float(base_sep_p[7] / 1e8),
        "r_sep08_m_yuan": float(base_sep_r[7] / 1e8),
        "r_sep28_m_yuan": float(base_sep_r[27] / 1e8),
        "r_sep30_m_yuan": float(base_sep_r[29] / 1e8),
        "max_p_rel_diff_pct": 0.0,
        "max_r_rel_diff_pct": 0.0,
    }]
    for fname, (cp, cr) in candidates.items():
        _save_submission(subs_dir / fname, SEP_DATES, cp, cr)
        sep_rows.append({
            "candidate": fname,
            "p_mean_m_yuan": float(cp.mean() / 1e8),
            "r_mean_m_yuan": float(cr.mean() / 1e8),
            "net_flow_m_yuan": float((cp - cr).sum() / 1e8),
            "p_sep08_m_yuan": float(cp[7] / 1e8),
            "r_sep08_m_yuan": float(cr[7] / 1e8),
            "r_sep28_m_yuan": float(cr[27] / 1e8),
            "r_sep30_m_yuan": float(cr[29] / 1e8),
            "max_p_rel_diff_pct": float(np.max(np.abs(cp - base_sep_p) / base_sep_p) * 100.0),
            "max_r_rel_diff_pct": float(np.max(np.abs(cr - base_sep_r) / base_sep_r) * 100.0),
        })

    sep_comp = pd.DataFrame(sep_rows)
    sep_comp.to_csv(metrics_dir / "september_comparison.csv", index=False, lineterminator="\n")
    print("\n=== SEPTEMBER 2014 CANDIDATE COMPARISON ===")
    print(sep_comp.to_string(index=False))

    meta = {
        "has_raw_user_balance_table": has_raw,
        "raw_rows": int(len(raw_ub)) if raw_ub is not None else 0,
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_standalone_models": int(standalone_summary.shape[0]),
        "n_integration_models": int(integ_summary.shape[0]),
        "candidates": list(candidates.keys()),
    }
    (metrics_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Completed in {meta['elapsed_seconds']}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=None, help="Optional dir with user_balance_table.csv")
    parser.add_argument("--metrics-dir", type=Path, default=ROOT / "results/metrics/highscore_gemini")
    parser.add_argument("--subs-dir", type=Path, default=ROOT / "results/submissions/highscore_gemini")
    args = parser.parse_args()
    run_all(args.raw_dir, args.metrics_dir, args.subs_dir)
