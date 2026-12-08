"""Stage 6.5: Official & small-sample adapted iTransformer (ICLR 2024) standalone study.

Reuses the repository's point-in-time data interfaces (`src.data.reference`),
11 rolling evaluation windows (`experiments.stage4.fold_windows`), and
strict pre-2014-07-31 development selection protocol (50% 3 mature month folds +
50% 2 mature weekly folds) with August holdout.
Includes Stage 5.2, Gemini V1, ReferenceBaseline (orig/repair), Chronos-2 (LB 99.1412),
TabPFN-TS (LB 112.2319), CI/PRReg (LB 104.7471), SOFTS (LB 97.0927), and pure statistical
bases as fixed controls.

Single-command reproduction:
    python3 -m experiments.itransformer --raw "Purchase Redemption Data"

Runs both the single-seed (seed=42) full ablation sweep and the 3-seed (42, 1024, 2024)
verification study, saving clearly separated single-seed and multi-seed metrics & daily
backtest predictions, then selects the final standalone model without cross-model ensembling.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.data.reference import calendar_inputs, daily_panel, load_ledger
from src.models.chronos2 import load_macro_series
from src.models.itransformer import ITransformerConfig, ITransformerForecaster
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/itransformer"
RAW = ROOT / "Purchase Redemption Data"
SUB = ROOT / "results/submissions/itransformer/best.csv"

MULTISEED_SEEDS: tuple[int, ...] = (42, 1024, 2024)
MULTISEED_MODELS: tuple[str, ...] = (
    "base_periodic_only",
    "a4_resid_periodic_nonorm",
    "a4_resid_periodic",
    "a4_resid_periodic_nonorm_no_cross_target",
    "a4_resid_periodic_nonorm_diag",
)

# Pure statistical bases (zero-residual controls to isolate iTransformer residual contribution)
BASE_ONLY_SPECS: dict[str, tuple[ITransformerConfig, str | None, str]] = {
    "base_periodic_only": (
        ITransformerConfig(transform="resid_periodic", base_only=True),
        None,
        "stat_base",
    ),
    "base_champion_only": (
        ITransformerConfig(transform="resid_champion", base_only=True),
        None,
        "stat_base",
    ),
}

# Paired ablations & controlled comparisons (config, parent_for_paired_delta, stage_group)
EXPERIMENT_SPECS: dict[str, tuple[ITransformerConfig, str | None, str]] = {
    # 1. Core baselines: Official-architecture baseline vs Lightweight small-sample vs No-Attention control
    "m1_official_base": (
        ITransformerConfig(
            d_model=128, n_heads=4, e_layers=2, d_ff=256, dropout=0.1,
            weight_decay=1e-4, lr=1e-3, epochs=35, batch_size=16,
            history_window="all", use_norm=True, use_attention=True, transform="direct",
        ),
        None,
        "baseline_official",
    ),
    "m2_light_base": (
        ITransformerConfig(
            d_model=32, n_heads=2, e_layers=1, d_ff=64, dropout=0.2,
            weight_decay=1e-2, lr=3e-3, epochs=35, batch_size=16,
            history_window="stable", use_norm=True, use_attention=True, transform="direct",
        ),
        "m1_official_base",
        "baseline_light",
    ),
    "m3_light_no_attn": (
        ITransformerConfig(
            d_model=32, n_heads=2, e_layers=1, d_ff=64, dropout=0.2,
            weight_decay=1e-2, lr=3e-3, epochs=35, batch_size=16,
            history_window="stable", use_norm=True, use_attention=False, transform="direct",
        ),
        "m2_light_base",
        "ablation_attention",
    ),
    # 2. History window paired ablation (only history_window changes vs m2_light_base)
    "a1_win_all": (
        ITransformerConfig(history_window="all", transform="direct"),
        "m2_light_base",
        "ablation_window",
    ),
    "a1_win_recent120": (
        ITransformerConfig(history_window="recent120", transform="direct"),
        "m2_light_base",
        "ablation_window",
    ),
    # 3. Covariate paired ablation (future calendar, past business, past macro)
    "a2_cov_cal": (
        ITransformerConfig(use_calendar=True, transform="direct"),
        "m2_light_base",
        "ablation_covariates",
    ),
    "a2_cov_cal_biz": (
        ITransformerConfig(use_calendar=True, use_business=True, transform="direct"),
        "a2_cov_cal",
        "ablation_covariates",
    ),
    "a2_cov_cal_macro": (
        ITransformerConfig(use_calendar=True, use_macro=True, transform="direct"),
        "a2_cov_cal",
        "ablation_covariates",
    ),
    "a2_cov_cal_biz_macro": (
        ITransformerConfig(use_calendar=True, use_business=True, use_macro=True, transform="direct"),
        "a2_cov_cal_biz",
        "ablation_covariates",
    ),
    # 4. Business decomposition paired ablation (split redeem, large/small user groups)
    "a3_decomp_split": (
        ITransformerConfig(use_calendar=True, mode="split_redeem", transform="direct"),
        "a2_cov_cal",
        "ablation_decomp",
    ),
    "a3_decomp_grouped": (
        ITransformerConfig(use_calendar=True, grouped=True, transform="direct"),
        "a2_cov_cal",
        "ablation_decomp",
    ),
    "a3_decomp_grouped_split": (
        ITransformerConfig(use_calendar=True, grouped=True, mode="split_redeem", transform="direct"),
        "a3_decomp_grouped",
        "ablation_decomp",
    ),
    # 5. Direct vs Statistical base residuals (paired vs pure stat bases, norm & attention controls)
    "a4_resid_periodic": (
        ITransformerConfig(use_calendar=True, transform="resid_periodic"),
        "base_periodic_only",
        "ablation_residual",
    ),
    "a4_resid_periodic_no_attn": (
        ITransformerConfig(use_calendar=True, transform="resid_periodic", use_attention=False),
        "a4_resid_periodic",
        "ablation_attention",
    ),
    "a4_resid_periodic_nonorm": (
        ITransformerConfig(use_calendar=True, transform="resid_periodic", use_norm=False),
        "a4_resid_periodic",
        "ablation_norm",
    ),
    "a4_resid_periodic_nonorm_no_cross_target": (
        ITransformerConfig(
            use_calendar=True, transform="resid_periodic", use_norm=False, attention_mode="no_cross_target"
        ),
        "a4_resid_periodic_nonorm",
        "ablation_attention_matched",
    ),
    "a4_resid_periodic_nonorm_diag": (
        ITransformerConfig(
            use_calendar=True, transform="resid_periodic", use_norm=False, attention_mode="diagonal"
        ),
        "a4_resid_periodic_nonorm",
        "ablation_attention_diag",
    ),
    "a4_resid_champion": (
        ITransformerConfig(use_calendar=True, transform="resid_champion"),
        "base_champion_only",
        "ablation_residual",
    ),
    "a4_resid_periodic_grouped_split": (
        ITransformerConfig(use_calendar=True, grouped=True, mode="split_redeem", transform="resid_periodic"),
        "a4_resid_periodic",
        "ablation_residual",
    ),
    # 6. Model capacity, regularization & loss paired ablations (on a4_resid_periodic)
    "a5_cap_small": (
        ITransformerConfig(
            d_model=16, n_heads=2, e_layers=1, d_ff=32,
            use_calendar=True, transform="resid_periodic",
        ),
        "a4_resid_periodic",
        "ablation_capacity",
    ),
    "a5_cap_large": (
        ITransformerConfig(
            d_model=64, n_heads=4, e_layers=2, d_ff=128,
            use_calendar=True, transform="resid_periodic",
        ),
        "a4_resid_periodic",
        "ablation_capacity",
    ),
    "a5_reg_low": (
        ITransformerConfig(
            dropout=0.05, weight_decay=1e-4,
            use_calendar=True, transform="resid_periodic",
        ),
        "a4_resid_periodic",
        "ablation_regularization",
    ),
    "a5_reg_high": (
        ITransformerConfig(
            dropout=0.35, weight_decay=5e-2,
            use_calendar=True, transform="resid_periodic",
        ),
        "a4_resid_periodic",
        "ablation_regularization",
    ),
    "a5_loss_huber": (
        ITransformerConfig(
            loss="huber", use_calendar=True, transform="resid_periodic",
        ),
        "a4_resid_periodic",
        "ablation_loss",
    ),
    # 7. Enhanced standalone iTransformer (effective features + split_redeem + residual + strong reg)
    "a6_enhanced": (
        ITransformerConfig(
            d_model=32, n_heads=2, e_layers=1, d_ff=64,
            dropout=0.30, weight_decay=3e-2, loss="huber",
            use_calendar=True, use_business=True, use_macro=True,
            mode="split_redeem", transform="resid_periodic",
        ),
        "a4_resid_periodic",
        "enhanced",
    ),
    "a6_enhanced_no_attn": (
        ITransformerConfig(
            d_model=32, n_heads=2, e_layers=1, d_ff=64,
            dropout=0.30, weight_decay=3e-2, loss="huber",
            use_calendar=True, use_business=True, use_macro=True,
            mode="split_redeem", transform="resid_periodic",
            use_attention=False,
        ),
        "a6_enhanced",
        "ablation_attention",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_reproducibility(raw_dir: Path) -> dict:
    pkgs = ["torch", "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "pytest"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not-installed"
    data_files = [
        "user_balance_table.csv",
        "mfd_day_share_interest.csv",
        "mfd_bank_shibor.csv",
        "comp_predict_table.csv",
    ]
    return {
        "deterministic": True,
        "torch_required": True,
        "device": "cpu",
        "reproduce_command": 'python3 -m experiments.itransformer --raw "Purchase Redemption Data"',
        "requirements_file": "requirements-itransformer.txt",
        "multiseed_seeds": list(MULTISEED_SEEDS),
        "dependencies": versions,
        "data_sha256": {fn: sha256_file(raw_dir / fn) for fn in data_files if (raw_dir / fn).exists()},
    }


def development_scores(metrics: pd.DataFrame, windows: dict, col: str = "cliff") -> pd.Series:
    mature = [key for key, (_, dates) in windows.items() if dates[-1] <= pd.Timestamp("2014-07-31")]
    return metrics.loc[metrics.fold.isin(mature)].groupby(["model", "family"])[col].mean().groupby("model").mean()


def load_fixed_controls(windows: dict, cols: list[str], out_dir: Path = OUT) -> pd.DataFrame:
    """Load all 8 fixed controls: Stage 5.2, Gemini V1, Champion (orig/repair), Chronos-2, TabPFN-TS, CI/PRReg, SOFTS."""
    frames = []
    valid_keys = {(f, fam) for f, (fam, _) in windows.items()}

    def _align(df: pd.DataFrame, model_src: str, alias: str) -> pd.DataFrame:
        sub = df.loc[df["model"] == model_src].copy()
        sub["model"] = alias
        for c in cols:
            if c not in sub.columns:
                sub[c] = np.nan
        sub = sub[cols]
        if len(sub) != len(windows) or set(zip(sub.fold, sub.family)) != valid_keys:
            raise ValueError(f"Control fold mismatch for {alias}: got {len(sub)} rows")
        return sub

    s52 = pd.read_csv(ROOT / "results/metrics/stage52/hybrid_fold_metrics.csv")
    frames.append(_align(s52, "masked_p_v1_r_hybrid", "ref_stage52_hybrid"))

    s52_all = pd.read_csv(ROOT / "results/metrics/stage52/fold_metrics.csv")
    frames.append(_align(s52_all, "v1", "ref_gemini_v1"))

    cr = pd.read_csv(ROOT / "results/metrics/reference_repair/fold_metrics.csv")
    frames.append(_align(cr, "original", "ref_champion_orig"))
    frames.append(_align(cr, "repair_recent28_amount_scale_purchase", "ref_champion_repair"))

    c2 = pd.read_csv(ROOT / "results/metrics/chronos2/fold_metrics.csv")
    frames.append(_align(c2, "e6_target_specific_best", "ref_chronos2"))

    s61 = pd.read_csv(ROOT / "results/metrics/stage61/fold_metrics.csv")
    frames.append(_align(s61, "history_route_residual_ensemble4", "ref_tabpfn_ts"))

    cip = pd.read_csv(ROOT / "results/metrics/ci_prreg/fold_metrics.csv")
    frames.append(_align(cip, "a5_prreg_resid_L14", "ref_ci_prreg"))

    softs_path = out_dir / "softs_pr12_ref.csv"
    if not softs_path.exists():
        softs_path = OUT / "softs_pr12_ref.csv"
    if softs_path.exists():
        sft = pd.read_csv(softs_path)
        frames.append(_align(sft, "ref_softs", "ref_softs"))

    return pd.concat(frames, ignore_index=True)


def run_backtest(
    ledger: pd.DataFrame,
    actual: pd.DataFrame,
    macro: pd.DataFrame,
    windows: dict,
    specs: dict[str, tuple[ITransformerConfig, str | None, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores, predictions, logs = [], [], []
    for fold, (family, dates) in windows.items():
        t_fold = time.time()
        cutoff = dates[0] - pd.Timedelta(days=1)
        truth = actual.loc[dates, ["purchase", "redeem"]]
        panels: dict[tuple[bool, bool], pd.DataFrame] = {}

        for name, (cfg, _, _) in specs.items():
            key = (cfg.grouped, cfg.clean)
            if key not in panels:
                panel = daily_panel(ledger, cutoff, grouped=cfg.grouped, clean=cfg.clean)
                np.testing.assert_array_equal(
                    panel.groupby(level="report_date")[["purchase", "redeem"]].sum(),
                    actual.loc[:cutoff, ["purchase", "redeem"]],
                )
                panels[key] = panel
            forecaster = ITransformerForecaster(cfg, macro_df=macro)
            pred, _ = forecaster.predict(panels[key], dates)
            err = (pred / truth - 1.0).abs()
            scores.append(
                dict(
                    fold=fold,
                    family=family,
                    model=name,
                    purchase_mape=float(err["purchase"].mean()),
                    redeem_mape=float(err["redeem"].mean()),
                    **summarize_fold(truth.to_numpy(), pred.to_numpy()),
                )
            )
            predictions.append(pred.join(truth, rsuffix="_actual").assign(fold=fold, model=name))
            logs.append(
                dict(
                    fold=fold,
                    family=family,
                    model=name,
                    **forecaster.last_train_stats,
                )
            )
        print(f"[FOLD] {fold:18s} ({len(specs)} variants) done in {time.time() - t_fold:.1f}s", flush=True)
    return pd.DataFrame(scores), pd.concat(predictions), pd.DataFrame(logs)


def run_multiseed_study(
    ledger: pd.DataFrame,
    actual: pd.DataFrame,
    macro: pd.DataFrame,
    windows: dict,
    out_dir: Path = OUT,
    seeds: tuple[int, ...] = MULTISEED_SEEDS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run multi-seed verification (42, 1024, 2024) on core models.

    Saves per-seed and seed-averaged fold metrics (`multiseed_fold_metrics.csv`),
    summary (`multiseed_summary.csv`), complete daily backtest predictions
    (`multiseed_daily_backtest.csv`), and September forecasts (`multiseed_september.csv`).
    """
    all_specs = {**BASE_ONLY_SPECS, **EXPERIMENT_SPECS}
    fold_rows = []
    daily_frames = []
    pred_store: dict[tuple[str, str], list[pd.DataFrame]] = {}

    for fold, (family, dates) in windows.items():
        t_fold = time.time()
        cutoff = dates[0] - pd.Timedelta(days=1)
        truth = actual.loc[dates, ["purchase", "redeem"]]
        panel = daily_panel(ledger, cutoff, grouped=False, clean=True)

        for mname in MULTISEED_MODELS:
            base_cfg = all_specs[mname][0]
            seed_list = (seeds[0],) if base_cfg.base_only else seeds
            for sd in seed_list:
                cfg = replace(base_cfg, seed=sd)
                f = ITransformerForecaster(cfg, macro_df=macro)
                pred, _ = f.predict(panel, dates)
                err = (pred / truth - 1.0).abs()
                fold_rows.append(
                    dict(
                        fold=fold,
                        family=family,
                        model=mname,
                        seed=str(sd),
                        purchase_mape=float(err["purchase"].mean()),
                        redeem_mape=float(err["redeem"].mean()),
                        **summarize_fold(truth.to_numpy(), pred.to_numpy()),
                        **f.last_train_stats,
                    )
                )
                daily_frames.append(
                    pred.join(truth, rsuffix="_actual").assign(fold=fold, model=mname, seed=str(sd))
                )
                pred_store.setdefault((mname, fold), []).append(pred)

            # Seed-averaged prediction for learned models (same architecture averaged over seeds)
            if not base_cfg.base_only:
                avg_pred = sum(pred_store[(mname, fold)]) / len(seed_list)
                err = (avg_pred / truth - 1.0).abs()
                fold_rows.append(
                    dict(
                        fold=fold,
                        family=family,
                        model=mname,
                        seed="seed_avg",
                        purchase_mape=float(err["purchase"].mean()),
                        redeem_mape=float(err["redeem"].mean()),
                        **summarize_fold(truth.to_numpy(), avg_pred.to_numpy()),
                        param_count=fold_rows[-1]["param_count"],
                        train_samples=fold_rows[-1]["train_samples"],
                        final_loss=float(np.mean([r["final_loss"] for r in fold_rows[-len(seed_list):]])),
                        cpu_seconds=float(np.sum([r["cpu_seconds"] for r in fold_rows[-len(seed_list):]])),
                    )
                )
                daily_frames.append(
                    avg_pred.join(truth, rsuffix="_actual").assign(fold=fold, model=mname, seed="seed_avg")
                )
        print(f"[MULTISEED FOLD] {fold:18s} done in {time.time() - t_fold:.1f}s", flush=True)

    ms_folds = pd.DataFrame(fold_rows)
    ms_daily = pd.concat(daily_frames)
    ms_folds.to_csv(out_dir / "multiseed_fold_metrics.csv", index=False, float_format="%.6f")
    ms_daily.to_csv(out_dir / "multiseed_daily_backtest.csv", float_format="%.4f")

    mature = [k for k, (_, d) in windows.items() if d[-1] <= pd.Timestamp("2014-07-31")]
    sum_rows = []
    for (mname, sd), grp in ms_folds.groupby(["model", "seed"], sort=False):
        mat_grp = grp.loc[grp["fold"].isin(mature)]
        sel_c = float(mat_grp.groupby("family")["cliff"].mean().mean())
        sel_p = float(mat_grp.groupby("family")["purchase_cliff"].mean().mean())
        sel_r = float(mat_grp.groupby("family")["redeem_cliff"].mean().mean())
        aug_m = float(grp.loc[grp["fold"] == "month_2014-08", "cliff"].iloc[0])
        aug_w = float(grp.loc[grp["fold"] == "weekly_2014-08-02", "cliff"].iloc[0])
        mon_m = float(grp.loc[grp["family"] == "month", "cliff"].mean())
        wk_m = float(grp.loc[grp["family"] == "weekly", "cliff"].mean())
        sum_rows.append(
            dict(
                model=mname,
                seed=sd,
                param_count=int(grp["param_count"].max()),
                selection_cliff=sel_c,
                selection_p_cliff=sel_p,
                selection_r_cliff=sel_r,
                aug_month_cliff=aug_m,
                aug_weekly_cliff=aug_w,
                cliff_month=mon_m,
                cliff_weekly=wk_m,
                total_cpu_seconds=round(float(grp["cpu_seconds"].sum()), 3),
            )
        )
    ms_summary = pd.DataFrame(sum_rows)
    ms_summary.to_csv(out_dir / "multiseed_summary.csv", index=False, float_format="%.6f")

    # September predictions for each seed + seed_avg
    cutoff_sep = actual.index[-1]
    panel_sep = daily_panel(ledger, cutoff_sep, grouped=False, clean=True)
    sep_frames: dict[str, pd.DataFrame] = {}
    sep_out = pd.DataFrame(index=SUBMISSION_DATES)
    sep_out.index.name = "report_date"
    for mname in MULTISEED_MODELS:
        base_cfg = all_specs[mname][0]
        seed_list = (seeds[0],) if base_cfg.base_only else seeds
        preds_m = []
        for sd in seed_list:
            cfg = replace(base_cfg, seed=sd)
            pred, _ = ITransformerForecaster(cfg, macro_df=macro).predict(panel_sep, SUBMISSION_DATES)
            preds_m.append(pred)
            sep_out[f"{mname}_s{sd}_purchase"] = pred["purchase"]
            sep_out[f"{mname}_s{sd}_redeem"] = pred["redeem"]
        if base_cfg.base_only:
            sep_frames[f"{mname}__single"] = preds_m[0]
        else:
            avg_sep = sum(preds_m) / len(preds_m)
            sep_out[f"{mname}_avg_purchase"] = avg_sep["purchase"]
            sep_out[f"{mname}_avg_redeem"] = avg_sep["redeem"]
            sep_frames[f"{mname}__s42"] = preds_m[0]
            sep_frames[f"{mname}__avg"] = avg_sep
    sep_out.to_csv(out_dir / "multiseed_september.csv", float_format="%.2f")
    return ms_folds, ms_summary, ms_daily, sep_frames


def run(raw_dir: Path = RAW, out_dir: Path = OUT, sub_path: Path = SUB):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)

    repro = collect_reproducibility(raw_dir)
    ledger, actual = load_ledger(raw_dir)
    macro = load_macro_series(raw_dir)
    windows = fold_windows()

    # Phase A: Full single-seed (seed=42) 11-fold ablation sweep
    all_specs = {**BASE_ONLY_SPECS, **EXPERIMENT_SPECS}
    all_m, all_d, train_log = run_backtest(ledger, actual, macro, windows, all_specs)
    train_log.to_csv(out_dir / "train_log.csv", index=False)

    learned_m = all_m.loc[all_m["model"].isin(EXPERIMENT_SPECS.keys())].copy()
    dev_total = development_scores(learned_m, windows, col="cliff")
    best_single_model = str(dev_total.idxmax())
    best_single_score = float(dev_total[best_single_model])
    print(f"[SINGLE-SEED SELECT] Best seed=42 model: {best_single_model} (selection_cliff={best_single_score:.2f})", flush=True)

    controls = load_fixed_controls(windows, list(all_m.columns), out_dir=out_dir)
    full_metrics = pd.concat([all_m, controls], ignore_index=True)
    full_metrics.to_csv(out_dir / "fold_metrics.csv", index=False, float_format="%.6f")
    all_d.to_csv(out_dir / "daily_backtest.csv", float_format="%.4f")

    summary = full_metrics.groupby(["model", "family"]).mean(numeric_only=True).unstack("family")
    summary.columns = ["_".join(k) for k in summary.columns]
    summary["selection_cliff"] = development_scores(full_metrics, windows, col="cliff")
    summary["selection_p_cliff"] = development_scores(full_metrics, windows, col="purchase_cliff")
    summary["selection_r_cliff"] = development_scores(full_metrics, windows, col="redeem_cliff")

    aug_m = full_metrics.loc[full_metrics["fold"] == "month_2014-08"].set_index("model")
    aug_w = full_metrics.loc[full_metrics["fold"] == "weekly_2014-08-02"].set_index("model")
    summary["aug_month_cliff"] = aug_m["cliff"]
    summary["aug_month_p_cliff"] = aug_m["purchase_cliff"]
    summary["aug_month_r_cliff"] = aug_m["redeem_cliff"]
    summary["aug_weekly_cliff"] = aug_w["cliff"]

    log_agg = train_log.groupby("model").agg(
        param_count=("param_count", "max"),
        mean_train_samples=("train_samples", "mean"),
        mean_final_loss=("final_loss", "mean"),
        total_cpu_seconds=("cpu_seconds", "sum"),
    )
    summary = summary.join(log_agg)

    # Phase B: Multi-seed (42, 1024, 2024) verification & seed-averaged prediction study
    _, ms_summary, _, sep_frames = run_multiseed_study(ledger, actual, macro, windows, out_dir=out_dir)
    ms_avg_only = ms_summary[ms_summary["seed"] == "seed_avg"].set_index("model")
    best_ms_model = str(ms_avg_only["selection_cliff"].idxmax())
    best_ms_score = float(ms_avg_only.loc[best_ms_model, "selection_cliff"])
    print(f"[MULTISEED SELECT] Best 3-seed-avg model: {best_ms_model} (selection_cliff={best_ms_score:.2f})", flush=True)

    # Final unified selection (strictly on <= 2014-07-31 mature windows, no cross-model ensembling)
    cutoff_sep = actual.index[-1]
    panels_sep: dict[tuple[bool, bool], pd.DataFrame] = {}

    def _predict_sep_single(model_name: str) -> pd.DataFrame:
        cfg = all_specs[model_name][0]
        key = (cfg.grouped, cfg.clean)
        if key not in panels_sep:
            panels_sep[key] = daily_panel(ledger, cutoff_sep, grouped=cfg.grouped, clean=cfg.clean)
        pred, _ = ITransformerForecaster(cfg, macro_df=macro).predict(panels_sep[key], SUBMISSION_DATES)
        return pred

    if best_ms_score >= best_single_score:
        final_model = best_ms_model
        final_mode = "3seed_avg"
        final_sep = sep_frames[f"{best_ms_model}__avg"]
        final_sel = best_ms_score
        final_aug = float(ms_avg_only.loc[best_ms_model, "aug_month_cliff"])
        final_aug_w = float(ms_avg_only.loc[best_ms_model, "aug_weekly_cliff"])
        final_mon = float(ms_avg_only.loc[best_ms_model, "cliff_month"])
        final_wk = float(ms_avg_only.loc[best_ms_model, "cliff_weekly"])
    else:
        final_model = best_single_model
        final_mode = "single_seed42"
        final_sep = _predict_sep_single(best_single_model)
        final_sel = best_single_score
        final_aug = float(summary.loc[best_single_model, "aug_month_cliff"])
        final_aug_w = float(summary.loc[best_single_model, "aug_weekly_cliff"])
        final_mon = float(summary.loc[best_single_model, "cliff_month"])
        final_wk = float(summary.loc[best_single_model, "cliff_weekly"])

    summary["selected_single_seed42"] = summary.index == best_single_model
    summary["selected"] = summary.index == final_model
    summary = summary.sort_values("selection_cliff", ascending=False)
    summary.to_csv(out_dir / "summary.csv", float_format="%.6f")

    ab_rows = []
    for name, (_, parent, group) in EXPERIMENT_SPECS.items():
        if parent is None:
            continue
        ab_rows.append(
            {
                "model": name,
                "parent": parent,
                "group": group,
                "param_count": int(log_agg.loc[name, "param_count"]),
                "parent_param_count": int(log_agg.loc[parent, "param_count"]) if parent in log_agg.index else 0,
                "total_cpu_seconds": round(float(log_agg.loc[name, "total_cpu_seconds"]), 3),
                "delta_selection_cliff": float(summary.loc[name, "selection_cliff"] - summary.loc[parent, "selection_cliff"]),
                "delta_aug_month": float(summary.loc[name, "aug_month_cliff"] - summary.loc[parent, "aug_month_cliff"]),
                "delta_month_mean": float(summary.loc[name, "cliff_month"] - summary.loc[parent, "cliff_month"]),
                "delta_weekly_mean": float(summary.loc[name, "cliff_weekly"] - summary.loc[parent, "cliff_weekly"]),
            }
        )
    pd.DataFrame(ab_rows).to_csv(out_dir / "ablation.csv", index=False, float_format="%.4f")

    # Write final September submission & comparison table
    write_submission(final_sep.reset_index(), sub_path, raw_dir / "comp_predict_table.csv")

    panel_base = daily_panel(ledger, cutoff_sep, grouped=False, clean=True)
    comp = calendar_inputs(panel_base, SUBMISSION_DATES)[1][
        ["weekday", "is_workday", "is_holiday", "is_makeup_workday", "days_to_holiday"]
    ].copy()

    def _load_sub_col(path: Path, prefix: str) -> pd.DataFrame:
        df = pd.read_csv(path, header=None, names=["report_date", f"{prefix}_purchase", f"{prefix}_redeem"])
        df["report_date"] = pd.to_datetime(df["report_date"], format="%Y%m%d")
        return df.set_index("report_date")

    comp = comp.join(_load_sub_col(ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv", "stage52"))
    comp = comp.join(_load_sub_col(ROOT / "results/submissions/stage61/tabpfn_ts.csv", "tabpfn_ts"))
    comp = comp.join(_load_sub_col(ROOT / "results/submissions/ci_prreg/best.csv", "ci_prreg"))
    comp = comp.join(_load_sub_col(ROOT / "results/submissions/chronos2/best.csv", "chronos2"))
    comp = comp.join(sep_frames["base_periodic_only__single"].add_prefix("base_periodic_"))
    comp = comp.join(_predict_sep_single("m1_official_base").add_prefix("official_base_"))
    comp = comp.join(_predict_sep_single("m2_light_base").add_prefix("light_base_"))
    comp = comp.join(_predict_sep_single("a6_enhanced").add_prefix("enhanced_"))
    comp = comp.join(sep_frames["a4_resid_periodic_nonorm__s42"].add_prefix("itransformer_pre_fix_s42_"))
    comp = comp.join(sep_frames["a4_resid_periodic_nonorm_no_cross_target__avg"].add_prefix("nonorm_no_cross_target_avg_"))
    comp = comp.join(final_sep.add_prefix("itransformer_best_"))
    comp.to_csv(out_dir / "september_comparison.csv", float_format="%.2f")

    repro["submission_sha256"] = sha256_file(sub_path)
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False))

    best_cfg_payload = {
        "selected_model": final_model,
        "selection_mode": final_mode,
        "seeds": list(MULTISEED_SEEDS) if final_mode == "3seed_avg" else [42],
        "selected_config": asdict(EXPERIMENT_SPECS[final_model][0]),
        "param_count": int(log_agg.loc[final_model, "param_count"]),
        "selection_cliff": final_sel,
        "aug_month_cliff": final_aug,
        "aug_weekly_cliff": final_aug_w,
        "month_mean_cliff": final_mon,
        "weekly_mean_cliff": final_wk,
        "single_seed42_best_model": best_single_model,
        "single_seed42_selection_cliff": best_single_score,
        "pre_fix_selected_model": "a4_resid_periodic_nonorm",
        "pre_fix_selection_cliff_seed42": float(summary.loc["a4_resid_periodic_nonorm", "selection_cliff"]),
        "submission_sha256": repro["submission_sha256"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_cfg_payload, indent=2, ensure_ascii=False))
    print(
        f"[DONE] Selected {final_model} ({final_mode}, selection_cliff={final_sel:.2f}) | "
        f"sha256={repro['submission_sha256'][:12]} | Total elapsed: {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sub", type=Path, default=SUB)
    args = parser.parse_args()
    run(args.raw, args.out, args.sub)
