"""Stage 6.3: CI-NLinear / CI-DLinear / CI-RLinear, fair CD controls & PRReg study.

Reuses the repository's point-in-time data interfaces (`src.data.reference`),
11 rolling evaluation windows (`experiments.stage4.fold_windows`), and
strict pre-2014-07-31 development selection protocol with August holdout.
Includes Stage 5.2, Gemini V1, ReferenceBaseline, Chronos-2 (LB 99.1412),
TabPFN-TS (LB 112.2319), and pure statistical bases as fixed controls.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.data.reference import calendar_inputs, daily_panel, load_ledger
from src.models.chronos2 import load_macro_series
from src.models.ci_prreg import CIPRRegConfig, CIPRRegForecaster
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/ci_prreg"
RAW = ROOT / "Purchase Redemption Data"
SUB = ROOT / "results/submissions/ci_prreg/best.csv"

# Pure statistical bases (zero-residual controls to isolate linear residual contribution)
BASE_ONLY_SPECS: dict[str, tuple[CIPRRegConfig, str | None, str]] = {
    "base_periodic_only": (
        CIPRRegConfig(backbone="base_only", transform="resid_periodic", causal_base=True),
        None,
        "stat_base",
    ),
    "base_champion_only": (
        CIPRRegConfig(backbone="base_only", transform="resid_champion", causal_base=True),
        None,
        "stat_base",
    ),
}

# (config, parent_name_for_paired_ablation, stage_group)
EXPERIMENT_SPECS: dict[str, tuple[CIPRRegConfig, str | None, str]] = {
    # Phase 1A: Fair CI vs CD comparison under IDENTICAL backbone and IDENTICAL alpha=10.0
    "b1_ci_nlinear": (CIPRRegConfig(backbone="nlinear", strategy="ci", alpha=10.0), None, "baseline_ci"),
    "b1_ci_dlinear": (CIPRRegConfig(backbone="dlinear", strategy="ci", alpha=10.0), None, "baseline_ci"),
    "b1_ci_rlinear": (CIPRRegConfig(backbone="rlinear", strategy="ci", alpha=10.0), None, "baseline_ci"),
    "b2_cd_nlinear": (CIPRRegConfig(backbone="nlinear", strategy="cd", alpha=10.0), "b1_ci_nlinear", "baseline_cd_fair"),
    "b2_cd_dlinear": (CIPRRegConfig(backbone="dlinear", strategy="cd", alpha=10.0), "b1_ci_dlinear", "baseline_cd_fair"),
    "b2_cd_rlinear": (CIPRRegConfig(backbone="rlinear", strategy="cd", alpha=10.0), "b1_ci_rlinear", "baseline_cd_fair"),
    # Phase 1B: 2x2 independent ablation of PRReg (last-value residual x L2 regularization on flattened CD Linear)
    "b3_cd_raw_a01": (CIPRRegConfig(backbone="linear", strategy="cd", alpha=0.1), None, "prreg_2x2"),
    "b3_cd_raw_a20": (CIPRRegConfig(backbone="linear", strategy="cd", alpha=20.0), "b3_cd_raw_a01", "prreg_2x2"),
    "b3_cd_res_a01": (CIPRRegConfig(backbone="linear", strategy="prreg", alpha=0.1), "b3_cd_raw_a01", "prreg_2x2"),
    "b3_prreg_base": (CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0), "b3_cd_res_a01", "prreg_2x2"),
    # Phase 2A: History window & 2014-03 stationary regime ablation
    "a1_win_all_prreg": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, history_window="all"),
        "b3_prreg_base",
        "ablation_window",
    ),
    "a1_win_120_prreg": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, history_window="recent120"),
        "b3_prreg_base",
        "ablation_window",
    ),
    "a1_win_all_ci_rlinear": (
        CIPRRegConfig(backbone="rlinear", strategy="ci", alpha=10.0, history_window="all"),
        "b1_ci_rlinear",
        "ablation_window",
    ),
    # Phase 2B: Fair calendar ablation under IDENTICAL pooled decoder + lag/trend & financial covariates
    "a2_prreg_pooled_nocal": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=False),
        "b3_prreg_base",
        "ablation_decoder",
    ),
    "a2_prreg_cal": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=True),
        "a2_prreg_pooled_nocal",
        "ablation_calendar_fair",
    ),
    "a2_prreg_cal_lag_trend": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=True, use_lag_trend=True),
        "a2_prreg_cal",
        "ablation_features",
    ),
    "a2_prreg_cal_fin": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=True, use_macro=True),
        "a2_prreg_cal",
        "ablation_features",
    ),
    "a2_ci_rlinear_pooled_nocal": (
        CIPRRegConfig(backbone="rlinear", strategy="ci", alpha=10.0, decoder="pooled", use_calendar=False),
        "b1_ci_rlinear",
        "ablation_decoder",
    ),
    "a2_ci_rlinear_cal": (
        CIPRRegConfig(backbone="rlinear", strategy="ci", alpha=10.0, decoder="pooled", use_calendar=True),
        "a2_ci_rlinear_pooled_nocal",
        "ablation_calendar_fair",
    ),
    # Phase 2C: Business decomposition (consume/transfer split, large/small user segments)
    "a3_prreg_split": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=True, mode="split_redeem"),
        "a2_prreg_cal",
        "ablation_decomp",
    ),
    "a3_prreg_grouped": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=True, grouped=True),
        "a2_prreg_cal",
        "ablation_decomp",
    ),
    "a3_prreg_grouped_split": (
        CIPRRegConfig(
            backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled",
            use_calendar=True, grouped=True, mode="split_redeem",
        ),
        "a3_prreg_grouped",
        "ablation_decomp",
    ),
    # Phase 2D: Statistical residual forecasting (strictly causal forward-origin periodic base; RevIN preserved for RLinear)
    "a4_ci_rlinear_resid": (
        CIPRRegConfig(backbone="rlinear", strategy="ci", alpha=10.0, decoder="pooled", use_calendar=True, transform="resid_periodic"),
        "base_periodic_only",
        "ablation_residual",
    ),
    "a4_ci_linear_resid": (
        CIPRRegConfig(backbone="linear", strategy="ci", alpha=10.0, decoder="pooled", use_calendar=True, transform="resid_periodic"),
        "base_periodic_only",
        "ablation_residual",
    ),
    "a4_prreg_resid_periodic": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=True, transform="resid_periodic"),
        "base_periodic_only",
        "ablation_residual",
    ),
    "a4_prreg_resid_champion": (
        CIPRRegConfig(backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled", use_calendar=True, transform="resid_champion"),
        "base_champion_only",
        "ablation_residual",
    ),
    "a4_prreg_resid_grouped_split": (
        CIPRRegConfig(
            backbone="linear", strategy="prreg", alpha=20.0, decoder="pooled",
            use_calendar=True, grouped=True, mode="split_redeem", transform="resid_periodic",
        ),
        "a4_prreg_resid_periodic",
        "ablation_residual",
    ),
    # Phase 3: Small-sample regularization, capacity (lookback L) & robust loss (bounded tuning)
    "a5_prreg_resid_L14": (
        CIPRRegConfig(backbone="linear", strategy="prreg", lookback=14, alpha=20.0, decoder="pooled", use_calendar=True, transform="resid_periodic"),
        "a4_prreg_resid_periodic",
        "tuning_capacity",
    ),
    "a5_prreg_resid_L42": (
        CIPRRegConfig(backbone="linear", strategy="prreg", lookback=42, alpha=20.0, decoder="pooled", use_calendar=True, transform="resid_periodic"),
        "a4_prreg_resid_periodic",
        "tuning_capacity",
    ),
    "a5_prreg_resid_alpha_low": (
        CIPRRegConfig(backbone="linear", strategy="prreg", lookback=28, alpha=1.0, decoder="pooled", use_calendar=True, transform="resid_periodic"),
        "a4_prreg_resid_periodic",
        "tuning_reg",
    ),
    "a5_prreg_resid_alpha_high": (
        CIPRRegConfig(backbone="linear", strategy="prreg", lookback=28, alpha=100.0, decoder="pooled", use_calendar=True, transform="resid_periodic"),
        "a4_prreg_resid_periodic",
        "tuning_reg",
    ),
    "a5_prreg_resid_huber": (
        CIPRRegConfig(
            backbone="linear", strategy="prreg", lookback=28, alpha=20.0, loss="huber",
            decoder="pooled", use_calendar=True, transform="resid_periodic",
        ),
        "a4_prreg_resid_periodic",
        "tuning_loss",
    ),
    "a5_prreg_resid_L14_alpha100_fin": (
        CIPRRegConfig(
            backbone="linear", strategy="prreg", lookback=14, alpha=100.0,
            decoder="pooled", use_calendar=True, use_macro=True, transform="resid_periodic",
        ),
        "a5_prreg_resid_L14",
        "tuning_combo",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_reproducibility(raw_dir: Path) -> dict:
    pkgs = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels"]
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
        "torch_required": False,
        "dependencies": versions,
        "data_sha256": {fn: sha256_file(raw_dir / fn) for fn in data_files if (raw_dir / fn).exists()},
    }


def development_scores(metrics: pd.DataFrame, windows: dict, col: str = "cliff") -> pd.Series:
    mature = [key for key, (_, dates) in windows.items() if dates[-1] <= pd.Timestamp("2014-07-31")]
    return metrics.loc[metrics.fold.isin(mature)].groupby(["model", "family"])[col].mean().groupby("model").mean()


def load_fixed_controls(windows: dict, cols: list[str]) -> pd.DataFrame:
    """Load Stage 5.2, Gemini V1, ReferenceBaseline (orig/repair), Chronos-2, and TabPFN-TS controls."""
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
            raise ValueError(f"Control fold mismatch for {alias}")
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

    return pd.concat(frames, ignore_index=True)


def run_backtest(
    ledger: pd.DataFrame,
    actual: pd.DataFrame,
    macro: pd.DataFrame,
    windows: dict,
    specs: dict[str, tuple[CIPRRegConfig, str | None, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores, predictions = [], []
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
            pred, _ = CIPRRegForecaster(cfg, macro_df=macro).predict(panels[key], dates)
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
        print(f"[FOLD] {fold:18s} ({len(specs)} variants) done in {time.time() - t_fold:.1f}s", flush=True)
    return pd.DataFrame(scores), pd.concat(predictions)


def build_target_specific_best(
    daily_bt: pd.DataFrame,
    actual: pd.DataFrame,
    windows: dict,
    best_p_model: str,
    best_r_model: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores, preds = [], []
    for fold, (family, dates) in windows.items():
        truth = actual.loc[dates, ["purchase", "redeem"]]
        p_df = daily_bt.loc[(daily_bt["fold"] == fold) & (daily_bt["model"] == best_p_model), ["purchase"]]
        r_df = daily_bt.loc[(daily_bt["fold"] == fold) & (daily_bt["model"] == best_r_model), ["redeem"]]
        pred = p_df.join(r_df).loc[dates]
        err = (pred / truth - 1.0).abs()
        scores.append(
            dict(
                fold=fold,
                family=family,
                model="a6_target_specific_best",
                purchase_mape=float(err["purchase"].mean()),
                redeem_mape=float(err["redeem"].mean()),
                **summarize_fold(truth.to_numpy(), pred.to_numpy()),
            )
        )
        preds.append(pred.join(truth, rsuffix="_actual").assign(fold=fold, model="a6_target_specific_best"))
    return pd.DataFrame(scores), pd.concat(preds)


def run(raw_dir: Path = RAW, out_dir: Path = OUT, sub_path: Path = SUB):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)

    repro = collect_reproducibility(raw_dir)
    ledger, actual = load_ledger(raw_dir)
    macro = load_macro_series(raw_dir)
    windows = fold_windows()

    all_specs = {**BASE_ONLY_SPECS, **EXPERIMENT_SPECS}
    all_raw_m, all_raw_d = run_backtest(ledger, actual, macro, windows, all_specs)

    # Select best CI/PRReg candidate strictly among non-base_only learned models on mature windows
    learned_m = all_raw_m.loc[all_raw_m["model"].isin(EXPERIMENT_SPECS.keys())].copy()
    dev_p = development_scores(learned_m, windows, col="purchase_cliff")
    dev_r = development_scores(learned_m, windows, col="redeem_cliff")
    best_p_model = str(dev_p.idxmax())
    best_r_model = str(dev_r.idxmax())
    print(f"[DEV SELECT] Best Purchase: {best_p_model} ({dev_p[best_p_model]:.2f}) | Best Redeem: {best_r_model} ({dev_r[best_r_model]:.2f})", flush=True)

    hyb_m, hyb_d = build_target_specific_best(all_raw_d, actual, windows, best_p_model, best_r_model)
    all_m = pd.concat([all_raw_m, hyb_m], ignore_index=True)
    all_d = pd.concat([all_raw_d, hyb_d])

    learned_with_hyb = pd.concat([learned_m, hyb_m], ignore_index=True)
    dev_total = development_scores(learned_with_hyb, windows, col="cliff")
    best_model = str(dev_total.idxmax())
    print(f"[DEV SELECT] Best Overall CI/PRReg: {best_model} (selection_cliff={dev_total[best_model]:.2f})", flush=True)

    controls = load_fixed_controls(windows, list(all_m.columns))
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
    summary["selected"] = summary.index == best_model
    summary = summary.sort_values("selection_cliff", ascending=False)
    summary.to_csv(out_dir / "summary.csv", float_format="%.6f")

    # Paired ablation table relative to parent (including stat base deltas)
    ab_rows = []
    for name, (_, parent, group) in EXPERIMENT_SPECS.items():
        if parent is None:
            continue
        ab_rows.append(
            {
                "model": name,
                "parent": parent,
                "group": group,
                "delta_selection_cliff": float(summary.loc[name, "selection_cliff"] - summary.loc[parent, "selection_cliff"]),
                "delta_aug_month": float(summary.loc[name, "aug_month_cliff"] - summary.loc[parent, "aug_month_cliff"]),
                "delta_month_mean": float(summary.loc[name, "cliff_month"] - summary.loc[parent, "cliff_month"]),
                "delta_weekly_mean": float(summary.loc[name, "cliff_weekly"] - summary.loc[parent, "cliff_weekly"]),
            }
        )
    pd.DataFrame(ab_rows).to_csv(out_dir / "ablation.csv", index=False, float_format="%.4f")

    # Generate September 2014 predictions
    cutoff_sep = actual.index[-1]
    panels_sep: dict[tuple[bool, bool], pd.DataFrame] = {}

    def _predict_sep(model_name: str) -> pd.DataFrame:
        if model_name == "a6_target_specific_best":
            return _predict_sep(best_p_model)[["purchase"]].join(_predict_sep(best_r_model)[["redeem"]])
        cfg = all_specs[model_name][0]
        key = (cfg.grouped, cfg.clean)
        if key not in panels_sep:
            panels_sep[key] = daily_panel(ledger, cutoff_sep, grouped=cfg.grouped, clean=cfg.clean)
        pred, _ = CIPRRegForecaster(cfg, macro_df=macro).predict(panels_sep[key], SUBMISSION_DATES)
        return pred

    best_sep = _predict_sep(best_model)
    base_per_sep = _predict_sep("base_periodic_only")
    prreg_base_sep = _predict_sep("b3_prreg_base")
    write_submission(best_sep.reset_index(), sub_path, raw_dir / "comp_predict_table.csv")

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
    comp = comp.join(_load_sub_col(ROOT / "results/submissions/chronos2/best.csv", "chronos2"))
    comp = comp.join(base_per_sep.add_prefix("base_periodic_"))
    comp = comp.join(prreg_base_sep.add_prefix("prreg_base_"))
    comp = comp.join(best_sep.add_prefix("ci_prreg_best_"))
    comp.to_csv(out_dir / "september_comparison.csv", float_format="%.2f")

    repro["submission_sha256"] = sha256_file(sub_path)
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False))

    best_cfg_payload = {
        "selected_model": best_model,
        "best_purchase_model": best_p_model,
        "best_redeem_model": best_r_model,
        "selected_config": (
            {
                "purchase": asdict(EXPERIMENT_SPECS[best_p_model][0]),
                "redeem": asdict(EXPERIMENT_SPECS[best_r_model][0]),
            }
            if best_model == "a6_target_specific_best"
            else asdict(EXPERIMENT_SPECS[best_model][0])
        ),
        "selection_cliff": float(summary.loc[best_model, "selection_cliff"]),
        "aug_month_cliff": float(summary.loc[best_model, "aug_month_cliff"]),
        "aug_weekly_cliff": float(summary.loc[best_model, "aug_weekly_cliff"]),
        "month_mean_cliff": float(summary.loc[best_model, "cliff_month"]),
        "weekly_mean_cliff": float(summary.loc[best_model, "cliff_weekly"]),
        "submission_sha256": repro["submission_sha256"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_cfg_payload, indent=2, ensure_ascii=False))
    print(f"[DONE] Total elapsed: {time.time() - t0:.1f}s | Submission saved to {sub_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sub", type=Path, default=SUB)
    args = parser.parse_args()
    run(args.raw, args.out, args.sub)
