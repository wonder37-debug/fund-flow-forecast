"""Stage A: Ledger Bottom-Up 11-fold backtest & paired ablation runner.

Evaluates three strictly point-in-time (`<= cutoff`) modules on the 2.84M-row
`user_balance_table.csv` ledger:
  1. Exact Accounting Identity Decomposition (`share_amt` yield propagation + sub-flows)
  2. Dynamic User Periodic Behavior Cohorts (`balance_tier x periodic_dom`) & Balance Turnover
  3. Cross-Holiday Normalized Multiplier Table (`2013-07..cutoff` per sub-component)

Strictly selects on <= 2014-07-31 mature windows (50% 3 month folds + 50% 2 weekly folds),
evaluates August as holdout, and outputs a full September audit against Stage 5.2 (LB 141.0157).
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
from src.models.ledger_bottom_up import (
    LedgerBottomUpForecaster,
    LedgerConfig,
    load_full_ledger,
)
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/ledger_bottom_up"
RAW = ROOT / "Purchase Redemption Data"
SUB = ROOT / "results/submissions/ledger_bottom_up/best.csv"

# (config, parent_for_paired_delta, group)
EXPERIMENT_SPECS: dict[str, tuple[LedgerConfig, str | None, str]] = {
    # Base aggregate periodic + DOM control (no accounting split, no cohorts, no turnover, no cross-holiday)
    "m0_agg_base": (
        LedgerConfig(decomp_mode="aggregate", use_cohorts=False, use_turnover=False, use_cross_holiday=False),
        None,
        "baseline_agg",
    ),
    # Module 1: Exact Accounting Identity Decomposition (ONLY decomp_mode changes vs m0)
    "m1_accounting": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=False, use_turnover=False, use_cross_holiday=False),
        "m0_agg_base",
        "module1_accounting",
    ),
    # Module 2A: User Periodic Behavior Cohorts (ONLY use_cohorts changes vs m0 / m1)
    "m2a_agg_cohorts": (
        LedgerConfig(decomp_mode="aggregate", use_cohorts=True, use_turnover=False, use_cross_holiday=False),
        "m0_agg_base",
        "module2_cohorts",
    ),
    "m2b_accounting_cohorts": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=True, use_turnover=False, use_cross_holiday=False),
        "m1_accounting",
        "module2_cohorts",
    ),
    # Module 2B: Balance Turnover Modeling for Redemption (ONLY use_turnover changes vs m0 / m1)
    "m2c_agg_turnover": (
        LedgerConfig(decomp_mode="aggregate", use_cohorts=False, use_turnover=True, use_cross_holiday=False),
        "m0_agg_base",
        "module2_turnover",
    ),
    "m2d_accounting_turnover": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=False, use_turnover=True, use_cross_holiday=False),
        "m1_accounting",
        "module2_turnover",
    ),
    "m2e_accounting_cohorts_turnover": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=True, use_turnover=True, use_cross_holiday=False),
        "m2b_accounting_cohorts",
        "module2_turnover",
    ),
    # Module 3: Cross-Holiday Normalized Multiplier Table (ONLY use_cross_holiday changes)
    "m3a_agg_cross_hol": (
        LedgerConfig(decomp_mode="aggregate", use_cohorts=False, use_turnover=False, use_cross_holiday=True),
        "m0_agg_base",
        "module3_cross_holiday",
    ),
    "m3b_accounting_cross_hol": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=False, use_turnover=False, use_cross_holiday=True),
        "m1_accounting",
        "module3_cross_holiday",
    ),
    "m3c_accounting_turnover_cross_hol": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=False, use_turnover=True, use_cross_holiday=True),
        "m2d_accounting_turnover",
        "module3_cross_holiday",
    ),
    "m3d_accounting_cohorts_cross_hol": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=True, use_turnover=False, use_cross_holiday=True),
        "m2b_accounting_cohorts",
        "module3_cross_holiday",
    ),
    "m3e_full_bottom_up": (
        LedgerConfig(decomp_mode="accounting", use_cohorts=True, use_turnover=True, use_cross_holiday=True),
        "m2e_accounting_cohorts_turnover",
        "module3_full",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def development_scores(metrics: pd.DataFrame, windows: dict, col: str = "cliff") -> pd.Series:
    mature = [key for key, (_, dates) in windows.items() if dates[-1] <= pd.Timestamp("2014-07-31")]
    return metrics.loc[metrics.fold.isin(mature)].groupby(["model", "family"])[col].mean().groupby("model").mean()


def load_fixed_controls(windows: dict, cols: list[str]) -> pd.DataFrame:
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

    s4_path = ROOT / "results/metrics/stage4/fold_metrics.csv"
    if s4_path.exists():
        s4 = pd.read_csv(s4_path)
        if "mixed_base_lgbm_leaf12" in set(s4["model"]):
            frames.append(_align(s4, "mixed_base_lgbm_leaf12", "ref_stage4_lgbm"))

    it_ms = ROOT / "results/metrics/itransformer/multiseed_fold_metrics.csv"
    if it_ms.exists():
        it_df = pd.read_csv(it_ms)
        it_sub = it_df[(it_df["model"] == "a4_resid_periodic_nonorm_no_cross_target") & (it_df["seed"].astype(str) == "seed_avg")]
        frames.append(_align(it_sub, "a4_resid_periodic_nonorm_no_cross_target", "ref_itransformer"))

    s61 = pd.read_csv(ROOT / "results/metrics/stage61/fold_metrics.csv")
    frames.append(_align(s61, "history_route_residual_ensemble4", "ref_tabpfn_ts"))

    cip = pd.read_csv(ROOT / "results/metrics/ci_prreg/fold_metrics.csv")
    frames.append(_align(cip, "a5_prreg_resid_L14", "ref_ci_prreg"))

    c2 = pd.read_csv(ROOT / "results/metrics/chronos2/fold_metrics.csv")
    frames.append(_align(c2, "e6_target_specific_best", "ref_chronos2"))

    return pd.concat(frames, ignore_index=True)


def run(raw_dir: Path = RAW, out_dir: Path = OUT, sub_path: Path = SUB):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)

    ub, yi, actual = load_full_ledger(raw_dir)
    windows = fold_windows()

    # Run 11-fold backtest (strictly <= cutoff per fold)
    scores, preds = [], []
    for fold, (family, dates) in windows.items():
        t_f = time.time()
        cutoff = dates[0] - pd.Timedelta(days=1)
        truth = actual.loc[dates, ["purchase", "redeem"]]
        ub_cut = ub.loc[ub["date"] <= cutoff]
        yi_cut = yi.loc[yi.index <= cutoff]

        for name, (cfg, _, _) in EXPERIMENT_SPECS.items():
            f = LedgerBottomUpForecaster(cfg)
            pred, _ = f.predict(ub_cut, yi_cut, cutoff, dates)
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
            preds.append(pred.join(truth, rsuffix="_actual").assign(fold=fold, model=name))
        print(f"[FOLD] {fold:18s} ({len(EXPERIMENT_SPECS)} variants) done in {time.time() - t_f:.1f}s", flush=True)

    all_m = pd.DataFrame(scores)
    all_d = pd.concat(preds)

    dev_total = development_scores(all_m, windows, col="cliff")
    best_model = str(dev_total.idxmax())
    print(f"[DEV SELECT] Best Stage A model: {best_model} (selection_cliff={dev_total[best_model]:.2f})", flush=True)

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

    # Paired ablation table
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
                "delta_selection_p": float(summary.loc[name, "selection_p_cliff"] - summary.loc[parent, "selection_p_cliff"]),
                "delta_selection_r": float(summary.loc[name, "selection_r_cliff"] - summary.loc[parent, "selection_r_cliff"]),
                "delta_aug_month": float(summary.loc[name, "aug_month_cliff"] - summary.loc[parent, "aug_month_cliff"]),
                "delta_month_mean": float(summary.loc[name, "cliff_month"] - summary.loc[parent, "cliff_month"]),
                "delta_weekly_mean": float(summary.loc[name, "cliff_weekly"] - summary.loc[parent, "cliff_weekly"]),
            }
        )
    pd.DataFrame(ab_rows).to_csv(out_dir / "ablation.csv", index=False, float_format="%.4f")

    # September 2014 predictions
    cutoff_sep = actual.index[-1]
    sep_preds = {}
    sep_diag = {}
    for mname in [best_model, "m0_agg_base", "m1_accounting", "m3b_accounting_cross_hol", "m3c_accounting_turnover_cross_hol", "m3e_full_bottom_up"]:
        if mname in sep_preds:
            continue
        f = LedgerBottomUpForecaster(EXPERIMENT_SPECS[mname][0])
        p_df, _ = f.predict(ub, yi, cutoff_sep, SUBMISSION_DATES)
        sep_preds[mname] = p_df
        sep_diag[mname] = f.last_diagnostics

    best_sep = sep_preds[best_model]
    write_submission(best_sep.reset_index(), sub_path, raw_dir / "comp_predict_table.csv")

    ledger_c, _ = load_ledger(raw_dir)
    panel_base = daily_panel(ledger_c, cutoff_sep, grouped=False, clean=True)
    comp = calendar_inputs(panel_base, SUBMISSION_DATES)[1][
        ["weekday", "is_workday", "is_holiday", "is_makeup_workday", "days_to_holiday"]
    ].copy()

    def _load_sub_col(path: Path, prefix: str) -> pd.DataFrame:
        df = pd.read_csv(path, header=None, names=["report_date", f"{prefix}_purchase", f"{prefix}_redeem"])
        df["report_date"] = pd.to_datetime(df["report_date"], format="%Y%m%d")
        return df.set_index("report_date")

    comp = comp.join(_load_sub_col(ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv", "stage52"))
    comp = comp.join(_load_sub_col(ROOT / "results/submissions/itransformer/best.csv", "itransformer"))
    for k, df_p in sep_preds.items():
        comp = comp.join(df_p.add_prefix(f"{k}_"))
    comp = comp.join(best_sep.add_prefix("ledger_best_"))
    comp.to_csv(out_dir / "september_comparison.csv", float_format="%.2f")

    # Save cross-holiday multiplier table from September cutoff for transparency
    if sep_diag.get("m3b_accounting_cross_hol", {}).get("cross_mults"):
        pd.DataFrame(sep_diag["m3b_accounting_cross_hol"]["cross_mults"]).to_csv(
            out_dir / "cross_holiday_multipliers_sep.csv", float_format="%.4f"
        )

    sub_sha = sha256_file(sub_path)
    best_cfg = {
        "selected_model": best_model,
        "selected_config": asdict(EXPERIMENT_SPECS[best_model][0]),
        "selection_cliff": float(summary.loc[best_model, "selection_cliff"]),
        "selection_p_cliff": float(summary.loc[best_model, "selection_p_cliff"]),
        "selection_r_cliff": float(summary.loc[best_model, "selection_r_cliff"]),
        "aug_month_cliff": float(summary.loc[best_model, "aug_month_cliff"]),
        "aug_weekly_cliff": float(summary.loc[best_model, "aug_weekly_cliff"]),
        "month_mean_cliff": float(summary.loc[best_model, "cliff_month"]),
        "weekly_mean_cliff": float(summary.loc[best_model, "cliff_weekly"]),
        "submission_sha256": sub_sha,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_cfg, indent=2, ensure_ascii=False))

    pkgs = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels"]
    repro = {
        "deterministic": True,
        "reproduce_command": 'python3 -m experiments.ledger_bottom_up --raw "Purchase Redemption Data"',
        "dependencies": {p: importlib.metadata.version(p) for p in pkgs},
        "submission_sha256": sub_sha,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False))
    print(f"[DONE] Selected {best_model} (sel={best_cfg['selection_cliff']:.2f}, aug={best_cfg['aug_month_cliff']:.2f}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sub", type=Path, default=SUB)
    args = parser.parse_args()
    run(args.raw, args.out, args.sub)
