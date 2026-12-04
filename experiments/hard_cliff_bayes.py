"""Stage B: Bayes-Optimal Hard-Cliff Decoder & Smooth Hard-Cliff LightGBM Ablation Runner.

Evaluates on the repository's 11 rolling folds (strictly <= cutoff causal residual
estimation, <= 2014-07-31 mature window selection, August holdout):
  1. Module B1 (Bayes-Optimal Hard-Cliff Decoder):
     - Pure variance-aware (`use_bias=False`) and bias+variance (`use_bias=True`)
       tested universally on Stage 5.2 (LB 141.0157), Stage A `m2e_accounting_cohorts_turnover`,
       and Stage 6.5 `iTransformer` (LB 125.5343).
  2. Module B2 (Smooth Differentiable Hard-Cliff Custom Objective in LightGBM):
     - Strict single-factor loss ablation (`l2` vs `l1` vs `hard_cliff`) on identical
       features & tree capacity, plus `hard_cliff + bayes_decoder`.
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
from src.features.calendar import build_calendar
from src.models.hard_cliff_bayes import (
    BayesDecoderConfig,
    fit_causal_bayes_multipliers,
    train_residual_lgbm,
)
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/hard_cliff_bayes"
RAW = ROOT / "Purchase Redemption Data"
SUB = ROOT / "results/submissions/hard_cliff_bayes/best.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_zero_cliff_days(truth: np.ndarray, pred: np.ndarray, cliff: float = 0.3) -> tuple[int, int]:
    ep = np.abs(pred[:, 0] / truth[:, 0] - 1.0)
    er = np.abs(pred[:, 1] / truth[:, 1] - 1.0)
    return int((ep > cliff).sum()), int((er > cliff).sum())


def development_scores(metrics: pd.DataFrame, windows: dict, col: str = "cliff") -> pd.Series:
    mature = [key for key, (_, dates) in windows.items() if dates[-1] <= pd.Timestamp("2014-07-31")]
    return metrics.loc[metrics.fold.isin(mature)].groupby(["model", "family"])[col].mean().groupby("model").mean()


def _load_daily_backtest_sources() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Load 11-fold daily backtest & September CSV for Stage 5.2, Stage A (m2e), and Stage 6.5 (iTransformer)."""
    sources: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def _load_sep(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, header=None, names=["report_date", "purchase", "redeem"])
        df["report_date"] = pd.to_datetime(df["report_date"], format="%Y%m%d")
        return df.set_index("report_date")

    # 1. Stage A selected model: m2e_accounting_cohorts_turnover
    la = pd.read_csv(ROOT / "results/metrics/ledger_bottom_up/daily_backtest.csv")
    la["report_date"] = pd.to_datetime(la["report_date"])
    la = la[la["model"] == "m2e_accounting_cohorts_turnover"].copy()
    sources["ledger_m2e"] = (la, _load_sep(ROOT / "results/submissions/ledger_bottom_up/best.csv"))

    # 2. Stage 6.5 selected model: iTransformer (3-seed avg)
    it = pd.read_csv(ROOT / "results/metrics/itransformer/multiseed_daily_backtest.csv")
    it["report_date"] = pd.to_datetime(it["report_date"])
    it = it[(it["model"] == "a4_resid_periodic_nonorm_no_cross_target") & (it["seed"].astype(str) == "seed_avg")].copy()
    sources["itransformer"] = (it, _load_sep(ROOT / "results/submissions/itransformer/best.csv"))

    # 3. Stage 5.2 Hybrid (LB 141.0157)
    s52_p = ROOT / "results/metrics/stage52/hybrid_daily_predictions.csv"
    if not s52_p.exists():
        # Check alternative stage52 daily file names
        for cand in sorted((ROOT / "results/metrics/stage52").glob("*daily*.csv")):
            s52_p = cand
            break
    if s52_p.exists():
        s52 = pd.read_csv(s52_p)
        date_col = "report_date" if "report_date" in s52.columns else s52.columns[0]
        s52["report_date"] = pd.to_datetime(s52[date_col])
        if "model" in s52.columns and "masked_p_v1_r_hybrid" in set(s52["model"]):
            s52 = s52[s52["model"] == "masked_p_v1_r_hybrid"].copy()
        if {"purchase", "redeem", "purchase_actual", "redeem_actual", "fold"}.issubset(s52.columns):
            sources["stage52"] = (s52, _load_sep(ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv"))

    return sources


def run(raw_dir: Path = RAW, out_dir: Path = OUT, sub_path: Path = SUB):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)

    windows = fold_windows()
    sources = _load_daily_backtest_sources()
    cal = build_calendar(pd.Timestamp("2014-01-01"), pd.Timestamp("2014-09-30"))
    cal["report_date"] = pd.to_datetime(cal["report_date"])
    cal = cal.set_index("report_date").sort_index()

    score_rows, daily_frames = [], []
    sep_preds: dict[str, pd.DataFrame] = {}

    def _record(fold: str, family: str, model: str, dates: pd.DatetimeIndex, pred: pd.DataFrame, truth: pd.DataFrame):
        t_arr = truth.to_numpy(dtype=float)
        p_arr = pred.to_numpy(dtype=float)
        err = np.abs(p_arr / t_arr - 1.0)
        zp, zr = count_zero_cliff_days(t_arr, p_arr)
        score_rows.append(
            dict(
                fold=fold,
                family=family,
                model=model,
                purchase_mape=float(err[:, 0].mean()),
                redeem_mape=float(err[:, 1].mean()),
                zero_p_days=zp,
                zero_r_days=zr,
                zero_total_days=zp + zr,
                **summarize_fold(t_arr, p_arr),
            )
        )
        daily_frames.append(pred.join(truth, rsuffix="_actual").assign(fold=fold, model=model))

    # --- Module B1: Strictly Causal Bayes-Optimal Hard-Cliff Decoder across base models ---
    b_var_cfg = BayesDecoderConfig(use_bias=False, sigma_shrink=12.0, sigma_scale=1.0)
    b_full_cfg = BayesDecoderConfig(use_bias=True, sigma_shrink=12.0, bias_shrink=25.0, sigma_scale=1.0)
    parents: dict[str, tuple[str | None, str]] = {}

    for src_name, (db_df, sep_df) in sources.items():
        parents[f"{src_name}_raw"] = (None, f"b1_base_{src_name}")
        parents[f"{src_name}_bayes_var"] = (f"{src_name}_raw", "b1_bayes_var")
        parents[f"{src_name}_bayes_full"] = (f"{src_name}_raw", "b1_bayes_full")

        for fold, (family, dates) in windows.items():
            cutoff = dates[0] - pd.Timedelta(days=1)
            f_df = db_df[db_df["fold"] == fold].set_index("report_date").reindex(dates)
            pred_raw = f_df[["purchase", "redeem"]].copy()
            truth = f_df[["purchase_actual", "redeem_actual"]].rename(
                columns={"purchase_actual": "purchase", "redeem_actual": "redeem"}
            )
            _record(fold, family, f"{src_name}_raw", dates, pred_raw, truth)

            # Strictly causal historical residuals: ONLY rows with report_date <= cutoff
            hist_df = db_df[db_df["report_date"] <= cutoff].copy()
            fut_cal = cal.loc[dates]
            for tag, cfg in [("bayes_var", b_var_cfg), ("bayes_full", b_full_cfg)]:
                kp, kr, _ = fit_causal_bayes_multipliers(hist_df, cal, fut_cal, cutoff, cfg)
                pred_b = pd.DataFrame(
                    {"purchase": pred_raw["purchase"].to_numpy() * kp, "redeem": pred_raw["redeem"].to_numpy() * kr},
                    index=dates,
                )
                pred_b.index.name = "report_date"
                _record(fold, family, f"{src_name}_{tag}", dates, pred_b, truth)

        # September predictions using all historical residuals <= 2014-08-31
        cutoff_sep = pd.Timestamp("2014-08-31")
        hist_sep = db_df[db_df["report_date"] <= cutoff_sep].copy()
        fut_cal_sep = cal.loc[SUBMISSION_DATES]
        sep_preds[f"{src_name}_raw"] = sep_df.copy()
        for tag, cfg in [("bayes_var", b_var_cfg), ("bayes_full", b_full_cfg)]:
            kp, kr, _ = fit_causal_bayes_multipliers(hist_sep, cal, fut_cal_sep, cutoff_sep, cfg)
            sep_preds[f"{src_name}_{tag}"] = pd.DataFrame(
                {"purchase": sep_df["purchase"].to_numpy() * kp, "redeem": sep_df["redeem"].to_numpy() * kr},
                index=SUBMISSION_DATES,
            )
            sep_preds[f"{src_name}_{tag}"].index.name = "report_date"

    # --- Module B2: Smooth Differentiable Hard-Cliff Loss Ablation in LightGBM (on Stage A ledger_m2e) ---
    base_db, base_sep = sources["ledger_m2e"]
    loss_variants = [
        ("b2_lgbm_l2", "l2", "ledger_m2e_raw", "b2_loss_ablation"),
        ("b2_lgbm_l1", "l1", "b2_lgbm_l2", "b2_loss_ablation"),
        ("b2_lgbm_hard_cliff", "hard_cliff", "b2_lgbm_l1", "b2_loss_ablation"),
        ("b2_lgbm_hard_cliff_bayes", "hard_cliff", "b2_lgbm_hard_cliff", "b2_combined"),
    ]
    for mname, _, par, grp in loss_variants:
        parents[mname] = (par, grp)

    # First compute per-fold LightGBM predictions for l2, l1, hard_cliff
    lgbm_daily_store: dict[str, list[pd.DataFrame]] = {k: [] for k in ("b2_lgbm_l2", "b2_lgbm_l1", "b2_lgbm_hard_cliff")}
    for fold, (family, dates) in windows.items():
        cutoff = dates[0] - pd.Timedelta(days=1)
        f_df = base_db[base_db["fold"] == fold].set_index("report_date").reindex(dates)
        pred_base = f_df[["purchase", "redeem"]].copy()
        truth = f_df[["purchase_actual", "redeem_actual"]].rename(
            columns={"purchase_actual": "purchase", "redeem_actual": "redeem"}
        )
        # Deduplicated strictly causal <= cutoff historical out-of-sample rows
        hist_dedup = (
            base_db[base_db["report_date"] <= cutoff]
            .groupby("report_date")[["purchase", "redeem", "purchase_actual", "redeem_actual"]]
            .mean()
            .sort_index()
        )
        fut_cal = cal.loc[dates]
        for mname, lmode in [("b2_lgbm_l2", "l2"), ("b2_lgbm_l1", "l1"), ("b2_lgbm_hard_cliff", "hard_cliff")]:
            mp = train_residual_lgbm(hist_dedup, cal, fut_cal, "purchase", loss_mode=lmode, seed=42)
            mr = train_residual_lgbm(hist_dedup, cal, fut_cal, "redeem", loss_mode=lmode, seed=42)
            pred_l = pd.DataFrame(
                {"purchase": pred_base["purchase"].to_numpy() * mp, "redeem": pred_base["redeem"].to_numpy() * mr},
                index=dates,
            )
            pred_l.index.name = "report_date"
            _record(fold, family, mname, dates, pred_l, truth)
            lgbm_daily_store[mname].append(pred_l.join(truth, rsuffix="_actual").assign(fold=fold))

    # Apply strictly causal Bayes-optimal decoder on top of b2_lgbm_hard_cliff
    hc_db = pd.concat(lgbm_daily_store["b2_lgbm_hard_cliff"]).reset_index()
    for fold, (family, dates) in windows.items():
        cutoff = dates[0] - pd.Timedelta(days=1)
        f_df = hc_db[hc_db["fold"] == fold].set_index("report_date").reindex(dates)
        pred_raw = f_df[["purchase", "redeem"]].copy()
        truth = f_df[["purchase_actual", "redeem_actual"]].rename(
            columns={"purchase_actual": "purchase", "redeem_actual": "redeem"}
        )
        hist_hc = hc_db[hc_db["report_date"] <= cutoff].copy()
        kp, kr, _ = fit_causal_bayes_multipliers(hist_hc, cal, cal.loc[dates], cutoff, b_var_cfg)
        pred_cb = pd.DataFrame(
            {"purchase": pred_raw["purchase"].to_numpy() * kp, "redeem": pred_raw["redeem"].to_numpy() * kr},
            index=dates,
        )
        pred_cb.index.name = "report_date"
        _record(fold, family, "b2_lgbm_hard_cliff_bayes", dates, pred_cb, truth)

    # September predictions for Module B2
    cutoff_sep = pd.Timestamp("2014-08-31")
    hist_sep_dedup = (
        base_db[base_db["report_date"] <= cutoff_sep]
        .groupby("report_date")[["purchase", "redeem", "purchase_actual", "redeem_actual"]]
        .mean()
        .sort_index()
    )
    fut_cal_sep = cal.loc[SUBMISSION_DATES]
    for mname, lmode in [("b2_lgbm_l2", "l2"), ("b2_lgbm_l1", "l1"), ("b2_lgbm_hard_cliff", "hard_cliff")]:
        mp = train_residual_lgbm(hist_sep_dedup, cal, fut_cal_sep, "purchase", loss_mode=lmode, seed=42)
        mr = train_residual_lgbm(hist_sep_dedup, cal, fut_cal_sep, "redeem", loss_mode=lmode, seed=42)
        sep_preds[mname] = pd.DataFrame(
            {"purchase": base_sep["purchase"].to_numpy() * mp, "redeem": base_sep["redeem"].to_numpy() * mr},
            index=SUBMISSION_DATES,
        )
        sep_preds[mname].index.name = "report_date"

    kp_hc, kr_hc, _ = fit_causal_bayes_multipliers(hc_db[hc_db["report_date"] <= cutoff_sep], cal, fut_cal_sep, cutoff_sep, b_var_cfg)
    sep_preds["b2_lgbm_hard_cliff_bayes"] = pd.DataFrame(
        {
            "purchase": sep_preds["b2_lgbm_hard_cliff"]["purchase"].to_numpy() * kp_hc,
            "redeem": sep_preds["b2_lgbm_hard_cliff"]["redeem"].to_numpy() * kr_hc,
        },
        index=SUBMISSION_DATES,
    )
    sep_preds["b2_lgbm_hard_cliff_bayes"].index.name = "report_date"

    # Save fold metrics, daily backtest, summary & paired ablations
    all_m = pd.DataFrame(score_rows)
    all_d = pd.concat(daily_frames)
    all_m.to_csv(out_dir / "fold_metrics.csv", index=False, float_format="%.6f")
    all_d.to_csv(out_dir / "daily_backtest.csv", float_format="%.4f")

    summary = all_m.groupby(["model", "family"]).mean(numeric_only=True).unstack("family")
    summary.columns = ["_".join(k) for k in summary.columns]
    summary["selection_cliff"] = development_scores(all_m, windows, col="cliff")
    summary["selection_p_cliff"] = development_scores(all_m, windows, col="purchase_cliff")
    summary["selection_r_cliff"] = development_scores(all_m, windows, col="redeem_cliff")
    summary["total_zero_days_11f"] = all_m.groupby("model")["zero_total_days"].sum()
    aug_m = all_m.loc[all_m["fold"] == "month_2014-08"].set_index("model")
    aug_w = all_m.loc[all_m["fold"] == "weekly_2014-08-02"].set_index("model")
    summary["aug_month_cliff"] = aug_m["cliff"]
    summary["aug_weekly_cliff"] = aug_w["cliff"]

    # Select best Stage B transformed/trained candidate (excluding *_raw controls)
    b_candidates = [m for m in summary.index if not m.endswith("_raw")]
    best_model = str(summary.loc[b_candidates, "selection_cliff"].idxmax())
    summary["selected"] = summary.index == best_model
    summary = summary.sort_values("selection_cliff", ascending=False)
    summary.to_csv(out_dir / "summary.csv", float_format="%.6f")

    ab_rows = []
    for mname, (par, grp) in parents.items():
        if par is None or mname not in summary.index or par not in summary.index:
            continue
        ab_rows.append(
            {
                "model": mname,
                "parent": par,
                "group": grp,
                "delta_selection_cliff": float(summary.loc[mname, "selection_cliff"] - summary.loc[par, "selection_cliff"]),
                "delta_aug_month": float(summary.loc[mname, "aug_month_cliff"] - summary.loc[par, "aug_month_cliff"]),
                "delta_month_mean": float(summary.loc[mname, "cliff_month"] - summary.loc[par, "cliff_month"]),
                "delta_weekly_mean": float(summary.loc[mname, "cliff_weekly"] - summary.loc[par, "cliff_weekly"]),
                "delta_zero_days_11f": int(summary.loc[mname, "total_zero_days_11f"] - summary.loc[par, "total_zero_days_11f"]),
            }
        )
    pd.DataFrame(ab_rows).to_csv(out_dir / "ablation.csv", index=False, float_format="%.4f")

    # Write September submission & comparison table
    best_sep = sep_preds[best_model]
    write_submission(best_sep.reset_index(), sub_path, raw_dir / "comp_predict_table.csv")

    comp = pd.DataFrame(index=SUBMISSION_DATES)
    comp.index.name = "report_date"
    for k, df_p in sep_preds.items():
        comp = comp.join(df_p.add_prefix(f"{k}_"))
    comp.to_csv(out_dir / "september_comparison.csv", float_format="%.2f")

    sub_sha = sha256_file(sub_path)
    best_cfg = {
        "selected_model": best_model,
        "selection_cliff": float(summary.loc[best_model, "selection_cliff"]),
        "aug_month_cliff": float(summary.loc[best_model, "aug_month_cliff"]),
        "month_mean_cliff": float(summary.loc[best_model, "cliff_month"]),
        "weekly_mean_cliff": float(summary.loc[best_model, "cliff_weekly"]),
        "total_zero_days_11f": int(summary.loc[best_model, "total_zero_days_11f"]),
        "bayes_var_config": asdict(b_var_cfg),
        "bayes_full_config": asdict(b_full_cfg),
        "submission_sha256": sub_sha,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_cfg, indent=2, ensure_ascii=False))
    print(f"[DONE] Stage B selected {best_model} (sel={best_cfg['selection_cliff']:.2f}, aug={best_cfg['aug_month_cliff']:.2f}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sub", type=Path, default=SUB)
    args = parser.parse_args()
    run(args.raw, args.out, args.sub)
