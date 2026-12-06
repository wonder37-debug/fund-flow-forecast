"""Unified Chuanyu optimization experiment runner (Tracks A–F) & candidate CSV generator.

Executes strictly causal 11-fold backtests (4 monthly + 7 weekly rolling windows)
on aligned daily predictions, logs all ablation/hyperparameter/fusion results under
`results/metrics/chuanyu_optimization/`, and generates 5 genuinely distinct
September 2014 candidate CSVs under `results/submissions/chuanyu_optimization/`
without ever modifying existing high-score baseline submissions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from experiments.chuanyu_reconstructed import (
    OFFICIAL_SHA256,
    load_daily_series,
    load_daily_series_from_eda,
)
from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.models.chuanyu_optimized import (
    PURCHASE_FEATURES_17_PRUNED,
    PURCHASE_FEATURES_24_CLEAN,
    REDEEM_FEATURES_18_PRUNED,
    REDEEM_FEATURES_19_CLEAN,
    ChuanyuOptConfig,
    TargetSpec,
    blend_target_arrays,
    predict_chuanyu_opt_window,
)
from src.models.chuanyu_reconstructed import (
    P_COL,
    PURCHASE_FEATURES_24,
    R_COL,
    REDEEM_FEATURES_19,
    ChuanyuConfig,
    predict_chuanyu_window,
)

OUT_DIR = ROOT / "results/metrics/chuanyu_optimization"
SUB_DIR = ROOT / "results/submissions/chuanyu_optimization"
MATURE_MONTHS = {"month_2014-05", "month_2014-06", "month_2014-07"}
MATURE_WEEKS = {"weekly_2014-06-21", "weekly_2014-06-28"}
MATURE_FOLDS = MATURE_MONTHS | MATURE_WEEKS
SEP_DATES = pd.date_range("2014-09-01", "2014-09-30")


def load_reference_daily_backtests() -> dict[str, pd.DataFrame]:
    """Load perfectly aligned 11-fold daily backtests for existing repository models."""
    ch_db = pd.read_csv(ROOT / "results/metrics/chuanyu_reconstructed/daily_backtest.csv")
    ch = ch_db[ch_db["model"] == "chuanyu_reconstructed"].copy()
    ch["report_date"] = pd.to_datetime(ch["report_date"])
    ch = ch[["fold", "report_date", "purchase_actual", "redeem_actual", "purchase", "redeem"]].sort_values(
        ["fold", "report_date"]
    ).reset_index(drop=True)

    s7_db = pd.read_csv(ROOT / "results/metrics/stage7/daily_backtest.csv").rename(
        columns={"Unnamed: 0": "report_date"}
    )
    s7_db["report_date"] = pd.to_datetime(s7_db["report_date"])

    refs = {"chuanyu_ols": ch}
    for src_name, alias in [
        ("member_stage52_hybrid", "stage52"),
        ("member_ledger_m2e", "ledger_m2e"),
        ("member_itransformer", "itransformer"),
        ("member_stage4_lgbm", "stage4_lgbm"),
    ]:
        sub = (
            s7_db[s7_db["model"] == src_name][
                ["fold", "report_date", "purchase_actual", "redeem_actual", "purchase", "redeem"]
            ]
            .sort_values(["fold", "report_date"])
            .reset_index(drop=True)
        )
        assert len(sub) == len(ch)
        assert (sub["fold"] == ch["fold"]).all()
        assert (sub["report_date"] == ch["report_date"]).all()
        refs[alias] = sub
    return refs


def load_reference_september_submissions() -> dict[str, pd.DataFrame]:
    """Load existing September 2014 submission CSVs for reference models."""
    paths = {
        "chuanyu_ols": ROOT / "results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv",
        "stage52": ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv",
        "ledger_m2e": ROOT / "results/submissions/ledger_bottom_up/best.csv",
        "itransformer": ROOT / "results/submissions/itransformer/best.csv",
    }
    out = {}
    for name, path in paths.items():
        df = pd.read_csv(path, header=None, names=["date", P_COL, R_COL])
        assert len(df) == 30
        out[name] = df
    return out


def validate_actuals(daily_df: pd.DataFrame, reference: pd.DataFrame) -> None:
    dates = pd.DatetimeIndex(reference["report_date"])
    observed = daily_df.reindex(dates)[[P_COL, R_COL]].to_numpy()
    cached = reference[["purchase_actual", "redeem_actual"]].to_numpy()
    if not np.array_equal(observed, cached):
        raise ValueError("Daily input totals differ from cached backtest actuals")


def run_chuanyu_opt_backtest(
    daily_df: pd.DataFrame, config: ChuanyuOptConfig, ref_template: pd.DataFrame
) -> pd.DataFrame:
    """Run unified 11-fold chronological backtest for a ChuanyuOptConfig."""
    windows = fold_windows()
    rows = []
    for fold_name in sorted(windows.keys()):
        _, pred_dates = windows[fold_name]
        cutoff = pred_dates[0] - pd.Timedelta(days=1)
        pred = predict_chuanyu_opt_window(
            daily_df, cutoff=cutoff, pred_dates=pred_dates, config=config
        )
        act = daily_df.loc[pred_dates, [P_COL, R_COL]].to_numpy(dtype=float)
        for i, dt in enumerate(pred_dates):
            rows.append(
                {
                    "fold": fold_name,
                    "report_date": dt,
                    "purchase_actual": act[i, 0],
                    "redeem_actual": act[i, 1],
                    "purchase": float(pred[P_COL].iloc[i]),
                    "redeem": float(pred[R_COL].iloc[i]),
                }
            )
    df = pd.DataFrame(rows).sort_values(["fold", "report_date"]).reset_index(drop=True)
    assert (df["fold"] == ref_template["fold"]).all()
    assert (df["report_date"] == ref_template["report_date"]).all()
    return df


def evaluate_aligned_predictions(
    model_name: str,
    track: str,
    p_pred: np.ndarray,
    r_pred: np.ndarray,
    ref_template: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute complete 11-fold metrics, per-fold table, and daily backtest frame."""
    df = ref_template[["fold", "report_date", "purchase_actual", "redeem_actual"]].copy()
    df["model"] = model_name
    df["purchase"] = np.maximum(np.asarray(p_pred, dtype=float), 1.0)
    df["redeem"] = np.maximum(np.asarray(r_pred, dtype=float), 1.0)

    windows = fold_windows()
    fold_rows = []
    for fold_name, g in df.groupby("fold"):
        kind = windows[fold_name][0]
        act = g[["purchase_actual", "redeem_actual"]].to_numpy(dtype=float)
        prd = g[["purchase", "redeem"]].to_numpy(dtype=float)
        m = summarize_fold(act, prd)
        ep = np.abs(prd[:, 0] - act[:, 0]) / act[:, 0]
        er = np.abs(prd[:, 1] - act[:, 1]) / act[:, 1]
        fold_rows.append(
            {
                "model": model_name,
                "track": track,
                "fold": fold_name,
                "kind": kind,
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
    mat_m = fidx.loc[sorted(MATURE_MONTHS)]
    mat_w = fidx.loc[sorted(MATURE_WEEKS)]
    m_all = fidx[fidx.index.str.startswith("month_")]
    w_all = fidx[fidx.index.str.startswith("weekly_")]

    summary = {
        "model": model_name,
        "track": track,
        "selection_cliff": float(0.5 * mat_m["cliff"].mean() + 0.5 * mat_w["cliff"].mean()),
        "selection_p_cliff": float(0.5 * mat_m["purchase_cliff"].mean() + 0.5 * mat_w["purchase_cliff"].mean()),
        "selection_r_cliff": float(0.5 * mat_m["redeem_cliff"].mean() + 0.5 * mat_w["redeem_cliff"].mean()),
        "aug_month_cliff": float(fidx.loc["month_2014-08", "cliff"]),
        "aug_p_cliff": float(fidx.loc["month_2014-08", "purchase_cliff"]),
        "aug_r_cliff": float(fidx.loc["month_2014-08", "redeem_cliff"]),
        "aug_weekly_cliff": float(fidx.loc["weekly_2014-08-02", "cliff"]),
        "cliff_month_mean": float(m_all["cliff"].mean()),
        "cliff_weekly_mean": float(w_all["cliff"].mean()),
        "worst_fold_cliff": float(fidx["cliff"].min()),
        "std_11f": float(fidx["cliff"].std()),
        "purchase_mape_11f": float(fidx["purchase_mape"].mean()),
        "redeem_mape_11f": float(fidx["redeem_mape"].mean()),
        "purchase_bias_11f": float(fidx["purchase_bias"].mean()),
        "redeem_bias_11f": float(fidx["redeem_bias"].mean()),
        "zero_p_days_11f": int(fidx["zero_p_days"].sum()),
        "zero_r_days_11f": int(fidx["zero_r_days"].sum()),
        "zero_total_days_11f": int(fidx["zero_total_days"].sum()),
    }

    daily_out = df[["model", "fold", "report_date", "purchase_actual", "redeem_actual", "purchase", "redeem"]].copy()
    daily_out["report_date"] = daily_out["report_date"].dt.strftime("%Y-%m-%d")
    return summary, fdf, daily_out


def write_candidate_csv(path: Path, p_vals: np.ndarray, r_vals: np.ndarray) -> dict:
    """Write a September 2014 candidate CSV and return its SHA256 and summary stats."""
    out = pd.DataFrame(
        {
            "date": SEP_DATES.strftime("%Y%m%d"),
            P_COL: np.asarray(p_vals, dtype=float),
            R_COL: np.asarray(r_vals, dtype=float),
        }
    )
    assert len(out) == 30
    assert np.isfinite(out[[P_COL, R_COL]].to_numpy()).all()
    assert (out[[P_COL, R_COL]].to_numpy() > 0).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, header=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": path.as_posix() if not path.is_relative_to(ROOT) else path.relative_to(ROOT).as_posix(),
        "sha256": sha,
        "sep_p_mean_yi": float(out[P_COL].mean() / 1e8),
        "sep_r_mean_yi": float(out[R_COL].mean() / 1e8),
        "sep_net_yi": float((out[P_COL].sum() - out[R_COL].sum()) / 1e8),
        "sep_0908_p_yi": float(out.loc[out["date"] == "20140908", P_COL].iloc[0] / 1e8),
        "sep_0908_r_yi": float(out.loc[out["date"] == "20140908", R_COL].iloc[0] / 1e8),
        "sep_0928_p_yi": float(out.loc[out["date"] == "20140928", P_COL].iloc[0] / 1e8),
        "sep_0928_r_yi": float(out.loc[out["date"] == "20140928", R_COL].iloc[0] / 1e8),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chuanyu optimization experiments (Tracks A-F).")
    parser.add_argument("--raw", type=Path, default=ROOT / "Purchase Redemption Data")
    parser.add_argument("--daily-csv", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/replays/chuanyu_optimization")
    args = parser.parse_args()
    global OUT_DIR, SUB_DIR
    OUT_DIR = args.output_root / "metrics"
    SUB_DIR = args.output_root / "submissions"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    # Guard: verify canonical 143.5028 submission is untouched before & after
    canonical_path = ROOT / "results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv"
    assert hashlib.sha256(canonical_path.read_bytes()).hexdigest() == OFFICIAL_SHA256

    if args.daily_csv is not None:
        daily_df = load_daily_series_from_eda(args.daily_csv)
    elif (args.raw / "user_balance_table.csv").exists():
        daily_df = load_daily_series(args.raw)
    else:
        daily_df = load_daily_series_from_eda(ROOT / "results/eda/daily_activity.csv")

    refs = load_reference_daily_backtests()
    for reference in refs.values():
        validate_actuals(daily_df, reference)
    sep_refs = load_reference_september_submissions()
    ref_tpl = refs["chuanyu_ols"]

    # Core optimized Chuanyu-family model configs
    opt_configs = {
        # Track B highlights
        "B_ridge_a10": ChuanyuOptConfig(
            name="B_ridge_a10",
            purchase=TargetSpec(tuple(PURCHASE_FEATURES_24), model_type="ridge", alpha=10.0),
            redeem=TargetSpec(tuple(REDEEM_FEATURES_19), model_type="ridge", alpha=10.0),
        ),
        "B_wls_invY2_ridge10": ChuanyuOptConfig(
            name="B_wls_invY2_ridge10",
            purchase=TargetSpec(tuple(PURCHASE_FEATURES_24), model_type="wls_ridge", alpha=10.0, weight_mode="inv_y2"),
            redeem=TargetSpec(tuple(REDEEM_FEATURES_19), model_type="wls_ridge", alpha=10.0, weight_mode="inv_y2"),
        ),
        "B_huber_e1.5_a10_invY": ChuanyuOptConfig(
            name="B_huber_e1.5_a10_invY",
            purchase=TargetSpec(tuple(PURCHASE_FEATURES_24), model_type="huber", alpha=10.0, epsilon=1.5, weight_mode="inv_y"),
            redeem=TargetSpec(tuple(REDEEM_FEATURES_19), model_type="huber", alpha=10.0, epsilon=1.5, weight_mode="inv_y"),
        ),
        "B_quantile_q45": ChuanyuOptConfig(
            name="B_quantile_q45",
            purchase=TargetSpec(tuple(PURCHASE_FEATURES_24), model_type="quantile", alpha=0.05, quantile=0.45),
            redeem=TargetSpec(tuple(REDEEM_FEATURES_19), model_type="quantile", alpha=0.05, quantile=0.45),
        ),
        # Track D & C highlights (Clean causal periodic rates + trend-cycle separation)
        "D_log_ridge_a30": ChuanyuOptConfig(
            name="D_log_ridge_a30",
            purchase=TargetSpec(tuple(PURCHASE_FEATURES_24), model_type="log_ridge", alpha=30.0),
            redeem=TargetSpec(tuple(REDEEM_FEATURES_19), model_type="log_ridge", alpha=30.0),
        ),
        "D_log_huber_a15": ChuanyuOptConfig(
            name="D_log_huber_a15",
            purchase=TargetSpec(tuple(PURCHASE_FEATURES_24), model_type="log_huber", alpha=15.0, epsilon=1.35),
            redeem=TargetSpec(tuple(REDEEM_FEATURES_19), model_type="log_huber", alpha=15.0, epsilon=1.35),
        ),
        "CD_chuanyu_opt_clean": ChuanyuOptConfig(
            name="CD_chuanyu_opt_clean",
            purchase=TargetSpec(
                PURCHASE_FEATURES_24_CLEAN,
                model_type="log_ridge",
                alpha=15.0,
                detrend_mode="ewma28",
                detrend_damp=0.70,
                use_clean_rates=True,
            ),
            redeem=TargetSpec(
                REDEEM_FEATURES_19_CLEAN,
                model_type="log_ridge",
                alpha=40.0,
                detrend_mode="none",
                use_clean_rates=True,
            ),
        ),
        "CD_chuanyu_opt_huber": ChuanyuOptConfig(
            name="CD_chuanyu_opt_huber",
            purchase=TargetSpec(
                tuple(PURCHASE_FEATURES_24),
                model_type="log_ridge",
                alpha=15.0,
                detrend_mode="ewma28",
                detrend_damp=0.70,
            ),
            redeem=TargetSpec(
                tuple(REDEEM_FEATURES_19),
                model_type="log_huber",
                alpha=15.0,
                epsilon=1.35,
                detrend_mode="none",
            ),
        ),
        "CD_chuanyu_opt_pruned": ChuanyuOptConfig(
            name="CD_chuanyu_opt_pruned",
            purchase=TargetSpec(
                PURCHASE_FEATURES_17_PRUNED,
                model_type="log_ridge",
                alpha=15.0,
                detrend_mode="ewma28",
                detrend_damp=0.70,
            ),
            redeem=TargetSpec(
                REDEEM_FEATURES_18_PRUNED,
                model_type="log_ridge",
                alpha=40.0,
                detrend_mode="none",
            ),
        ),
        # Track E highlight
        "E_direct_smooth_cliff": ChuanyuOptConfig(
            name="E_direct_smooth_cliff",
            purchase=TargetSpec(tuple(PURCHASE_FEATURES_24), model_type="smooth_cliff", alpha=0.05, tau=0.04),
            redeem=TargetSpec(tuple(REDEEM_FEATURES_19), model_type="smooth_cliff", alpha=0.05, tau=0.04),
        ),
    }

    opt_bt: dict[str, pd.DataFrame] = {}
    for name, cfg in opt_configs.items():
        opt_bt[name] = run_chuanyu_opt_backtest(daily_df, cfg, ref_tpl)

    # Collect all model daily arrays for evaluation & fusion
    p_map = {k: v["purchase"].to_numpy(dtype=float) for k, v in refs.items()}
    r_map = {k: v["redeem"].to_numpy(dtype=float) for k, v in refs.items()}
    for k, v in opt_bt.items():
        p_map[k] = v["purchase"].to_numpy(dtype=float)
        r_map[k] = v["redeem"].to_numpy(dtype=float)

    # Build full evaluation registry (Baselines + Track A + Track B/C/D/E + Cross-Track Grand Fusions)
    eval_registry: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("ref_chuanyu_ols", "Baseline", p_map["chuanyu_ols"], r_map["chuanyu_ols"]),
        ("ref_stage52_hybrid", "Baseline", p_map["stage52"], r_map["stage52"]),
        ("ref_ledger_m2e", "Baseline", p_map["ledger_m2e"], r_map["ledger_m2e"]),
        ("ref_itransformer", "Baseline", p_map["itransformer"], r_map["itransformer"]),
        # Track A: Target-specific heterogeneous fusions of existing models
        ("A1_swap_stage52P_chuanyuR", "TrackA", p_map["stage52"], r_map["chuanyu_ols"]),
        ("A2_swap_ledgerM2EP_chuanyuR", "TrackA", p_map["ledger_m2e"], r_map["chuanyu_ols"]),
        ("A3_swap_itransformerP_chuanyuR", "TrackA", p_map["itransformer"], r_map["chuanyu_ols"]),
        (
            "A4_soft_chOLS_stage52",
            "TrackA",
            blend_target_arrays(p_map, {"chuanyu_ols": 0.25, "stage52": 0.75}),
            blend_target_arrays(r_map, {"chuanyu_ols": 0.75, "stage52": 0.25}),
        ),
        (
            "A5_soft_chOLS_ledgerM2E",
            "TrackA",
            blend_target_arrays(p_map, {"chuanyu_ols": 0.15, "ledger_m2e": 0.85}),
            blend_target_arrays(r_map, {"chuanyu_ols": 0.50, "ledger_m2e": 0.50}),
        ),
        (
            "A6_3model_chOLS_s52_m2e",
            "TrackA",
            blend_target_arrays(p_map, {"chuanyu_ols": 0.15, "stage52": 0.55, "ledger_m2e": 0.30}),
            blend_target_arrays(r_map, {"chuanyu_ols": 0.50, "stage52": 0.10, "ledger_m2e": 0.40}),
        ),
    ]

    for name in opt_configs:
        track = name.split("_")[0]
        eval_registry.append((name, f"Track{track}", p_map[name], r_map[name]))

    # Cross-track Grand Fusions combining Chuanyu-Opt-Clean with Stage 5.2, Ledger M2E, and iTransformer
    eval_registry.extend(
        [
            (
                "G1_grand_optClean_s52_m2e",
                "GrandFusion",
                blend_target_arrays(p_map, {"CD_chuanyu_opt_clean": 0.40, "stage52": 0.40, "ledger_m2e": 0.20}),
                blend_target_arrays(r_map, {"CD_chuanyu_opt_clean": 0.40, "stage52": 0.20, "ledger_m2e": 0.40}),
            ),
            (
                "G2_grand_optClean_s52_m2e_geom",
                "GrandFusion",
                blend_target_arrays(
                    p_map, {"CD_chuanyu_opt_clean": 0.40, "stage52": 0.40, "ledger_m2e": 0.20}, mode="geometric"
                ),
                blend_target_arrays(
                    r_map, {"CD_chuanyu_opt_clean": 0.40, "stage52": 0.20, "ledger_m2e": 0.40}, mode="geometric"
                ),
            ),
            (
                "G3_grand_optClean_s52_itrans_m2e",
                "GrandFusion",
                blend_target_arrays(p_map, {"CD_chuanyu_opt_clean": 0.35, "stage52": 0.35, "itransformer": 0.30}),
                blend_target_arrays(r_map, {"CD_chuanyu_opt_clean": 0.45, "stage52": 0.15, "ledger_m2e": 0.40}),
            ),
            (
                "G4_grand_optClean_chOLS_s52_m2e",
                "GrandFusion",
                blend_target_arrays(
                    p_map, {"CD_chuanyu_opt_clean": 0.30, "chuanyu_ols": 0.10, "stage52": 0.40, "ledger_m2e": 0.20}
                ),
                blend_target_arrays(
                    r_map, {"CD_chuanyu_opt_clean": 0.30, "chuanyu_ols": 0.30, "stage52": 0.10, "ledger_m2e": 0.30}
                ),
            ),
        ]
    )

    summaries, fold_dfs, daily_dfs = [], [], []
    for name, track, pp, pr in eval_registry:
        s, fdf, ddf = evaluate_aligned_predictions(name, track, pp, pr, ref_tpl)
        summaries.append(s)
        fold_dfs.append(fdf)
        daily_dfs.append(ddf)

    summary_df = pd.DataFrame(summaries).sort_values("selection_cliff", ascending=False).reset_index(drop=True)
    fold_df = pd.concat(fold_dfs, ignore_index=True)
    daily_df_all = pd.concat(daily_dfs, ignore_index=True)

    summary_df.to_csv(OUT_DIR / "summary.csv", index=False)
    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    daily_df_all.to_csv(OUT_DIR / "daily_backtest.csv", index=False)

    # Generate September 2014 predictions for Chuanyu-Opt-Clean & Chuanyu-Opt-Huber
    sep_opt_clean = predict_chuanyu_opt_window(
        daily_df, cutoff="2014-08-31", pred_dates=SEP_DATES, config=opt_configs["CD_chuanyu_opt_clean"]
    )
    sep_p_map = {k: v[P_COL].to_numpy(dtype=float) for k, v in sep_refs.items()}
    sep_r_map = {k: v[R_COL].to_numpy(dtype=float) for k, v in sep_refs.items()}
    sep_p_map["CD_chuanyu_opt_clean"] = sep_opt_clean[P_COL].to_numpy(dtype=float)
    sep_r_map["CD_chuanyu_opt_clean"] = sep_opt_clean[R_COL].to_numpy(dtype=float)

    # Define the 5 genuinely distinct September 2014 candidate submissions
    candidate_specs = [
        (
            "cand1_grand_optClean_s52_m2e",
            "G1_grand_optClean_s52_m2e",
            {"CD_chuanyu_opt_clean": 0.40, "stage52": 0.40, "ledger_m2e": 0.20},
            {"CD_chuanyu_opt_clean": 0.40, "stage52": 0.20, "ledger_m2e": 0.40},
            "Top balanced 3-family fusion (Chuanyu-Opt-Clean + Stage 5.2 + Ledger M2E): highest worst-fold stability, near-zero bias, strong on both mature selection and August Holdout.",
        ),
        (
            "cand2_swap_stage52P_chuanyuOLSR",
            "A1_swap_stage52P_chuanyuR",
            {"stage52": 1.0},
            {"chuanyu_ols": 1.0},
            "Zero-hyperparameter target swap combining the two highest verified online champions: Stage 5.2 Purchase + Chuanyu OLS Redeem.",
        ),
        (
            "cand3_chuanyu_opt_clean_standalone",
            "CD_chuanyu_opt_clean",
            {"CD_chuanyu_opt_clean": 1.0},
            {"CD_chuanyu_opt_clean": 1.0},
            "Pure single-family Chuanyu-Opt (clean causal EB periodic rates, EWMA-detrended Log-Ridge Purchase, fixed-level Log-Ridge Redeem): highest standalone selection score (161.63).",
        ),
        (
            "cand4_3model_chOLS_s52_m2e",
            "A6_3model_chOLS_s52_m2e",
            {"chuanyu_ols": 0.15, "stage52": 0.55, "ledger_m2e": 0.30},
            {"chuanyu_ols": 0.50, "stage52": 0.10, "ledger_m2e": 0.40},
            "Zero-bias 3-model fusion of existing repository models preserving higher September level anchor (50% Chuanyu OLS Redeem + 40% Ledger M2E Redeem).",
        ),
        (
            "cand5_grand_optClean_s52_itrans_m2e",
            "G3_grand_optClean_s52_itrans_m2e",
            {"CD_chuanyu_opt_clean": 0.35, "stage52": 0.35, "itransformer": 0.30},
            {"CD_chuanyu_opt_clean": 0.45, "stage52": 0.15, "ledger_m2e": 0.40},
            "Aggressive Purchase-side diversity adding 30% iTransformer (highest selection Purchase 178.24) with Chuanyu-Opt-Clean + Ledger M2E on Redeem.",
        ),
    ]

    manifest = []
    sep_comp = pd.DataFrame(
        {
            "report_date": SEP_DATES.strftime("%Y-%m-%d"),
            "chuanyu_ols_p": sep_p_map["chuanyu_ols"],
            "chuanyu_ols_r": sep_r_map["chuanyu_ols"],
            "stage52_p": sep_p_map["stage52"],
            "stage52_r": sep_r_map["stage52"],
        }
    )
    sum_by_model = summary_df.set_index("model").to_dict(orient="index")

    for cand_id, eval_model, pw, rw, rationale in candidate_specs:
        p_sep = blend_target_arrays(sep_p_map, pw)
        r_sep = blend_target_arrays(sep_r_map, rw)
        info = write_candidate_csv(SUB_DIR / f"{cand_id}.csv", p_sep, r_sep)
        sep_comp[f"{cand_id}_p"] = p_sep
        sep_comp[f"{cand_id}_r"] = r_sep
        manifest.append(
            {
                "candidate_id": cand_id,
                "eval_model": eval_model,
                "purchase_weights": pw,
                "redeem_weights": rw,
                "rationale": rationale,
                "offline_metrics": sum_by_model[eval_model],
                **info,
            }
        )

    sep_comp.to_csv(OUT_DIR / "september_candidates_comparison.csv", index=False)
    (OUT_DIR / "candidates_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Final guard: canonical 143.5028 submission untouched
    assert hashlib.sha256(canonical_path.read_bytes()).hexdigest() == OFFICIAL_SHA256

    print("=== UNIFIED 11-FOLD OPTIMIZATION SUMMARY ===")
    cols = [
        "model", "track", "selection_cliff", "selection_p_cliff", "selection_r_cliff",
        "aug_month_cliff", "cliff_month_mean", "cliff_weekly_mean", "worst_fold_cliff",
        "std_11f", "purchase_bias_11f", "redeem_bias_11f", "zero_total_days_11f",
    ]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== 5 SELECTED SEPTEMBER 2014 CANDIDATES ===")
    for item in manifest:
        m = item["offline_metrics"]
        print(
            f"- {item['candidate_id']}: sel={m['selection_cliff']:.2f} (P {m['selection_p_cliff']:.2f} / R {m['selection_r_cliff']:.2f}), "
            f"aug={m['aug_month_cliff']:.2f}, worst={m['worst_fold_cliff']:.2f}, std={m['std_11f']:.2f}, "
            f"Sep mean P={item['sep_p_mean_yi']:.3f}亿分 / R={item['sep_r_mean_yi']:.3f}亿分, "
            f"09-08={item['sep_0908_p_yi']:.2f}/{item['sep_0908_r_yi']:.2f}亿分, "
            f"09-28={item['sep_0928_p_yi']:.2f}/{item['sep_0928_r_yi']:.2f}亿分, sha={item['sha256'][:12]}..."
        )


if __name__ == "__main__":
    main()
