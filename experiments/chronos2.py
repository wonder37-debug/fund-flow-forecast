"""Stage 6.2: Chronos-2 independent forecasting & ablation experiments.

Reuses the repository's point-in-time data interfaces (`src.data.reference`),
11 rolling evaluation windows (`experiments.stage4.fold_windows`), and
strict pre-2014-07-31 development selection protocol with August holdout.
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
from src.models.chronos2 import (
    MODEL_ID,
    MODEL_REVISION,
    Chronos2Config,
    Chronos2Forecaster,
    load_chronos2_pipeline,
    load_macro_series,
)
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/chronos2"
RAW = ROOT / "Purchase Redemption Data"
SUB = ROOT / "results/submissions/chronos2/best.csv"

EXPERIMENTS: dict[str, Chronos2Config] = {
    # Group 1: Univariate direct forecasting
    "e1_uni_all": Chronos2Config(mode="univariate", history_window="all"),
    "e1_uni_stable": Chronos2Config(mode="univariate", history_window="stable"),
    # Group 2: Multivariate joint (purchase + redeem)
    "e2_mv_stable": Chronos2Config(mode="multivariate", history_window="stable"),
    "e2_mv_all": Chronos2Config(mode="multivariate", history_window="all"),
    # Group 3: Future known calendar + past business / macro covariates
    "e3_mv_cal": Chronos2Config(mode="multivariate", use_calendar=True),
    "e3_mv_biz": Chronos2Config(mode="multivariate", use_business=True),
    "e3_mv_cal_biz": Chronos2Config(mode="multivariate", use_calendar=True, use_business=True),
    "e3_mv_cal_biz_macro": Chronos2Config(mode="multivariate", use_calendar=True, use_business=True, use_macro=True),
    # Group 4: Decomposition (consume/transfer split, large/small user segments, per-capita)
    "e4_split_redeem": Chronos2Config(mode="split_redeem", use_calendar=True),
    "e4_grouped": Chronos2Config(mode="multivariate", grouped=True, use_calendar=True),
    "e4_grouped_cross": Chronos2Config(mode="multivariate", grouped=True, use_calendar=True, cross_learning=True),
    "e4_per_capita": Chronos2Config(mode="multivariate", per_capita=True, use_calendar=True),
    "e4_grouped_split": Chronos2Config(mode="split_redeem", grouped=True, use_calendar=True),
    # Group 5: Direct amount vs log vs statistical base residual
    "e5_log_cal": Chronos2Config(mode="multivariate", use_calendar=True, transform="log"),
    "e5_resid_periodic": Chronos2Config(mode="multivariate", use_calendar=True, transform="resid_periodic"),
    "e5_resid_periodic_biz": Chronos2Config(
        mode="multivariate", use_calendar=True, use_business=True, use_macro=True, transform="resid_periodic"
    ),
    "e5_resid_champion": Chronos2Config(mode="multivariate", use_calendar=True, transform="resid_champion"),
    # Group 6: History window, decoding (q=0.45 / true expected mean) & effective feature combinations
    "e6_win_all_cal_biz": Chronos2Config(
        mode="multivariate", history_window="all", use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_win_120_cal_biz": Chronos2Config(
        mode="multivariate", history_window="recent120", use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_win_90_cal_biz": Chronos2Config(
        mode="multivariate", history_window="recent90", use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_q45_cal_biz": Chronos2Config(
        mode="multivariate", quantile=0.45, point_method="quantile", use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_mean_cal_biz": Chronos2Config(
        mode="multivariate", quantile=-1.0, point_method="expected_mean", use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_split_cal_biz_macro": Chronos2Config(
        mode="split_redeem", use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_win_all_split_cal_biz": Chronos2Config(
        mode="split_redeem", history_window="all", use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_grouped_split_biz": Chronos2Config(
        mode="split_redeem", grouped=True, use_calendar=True, use_business=True, use_macro=True
    ),
    "e6_grouped_split_q45": Chronos2Config(
        mode="split_redeem", grouped=True, use_calendar=True, quantile=0.45, point_method="quantile"
    ),
    "e6_grouped_cross_q45": Chronos2Config(
        mode="multivariate", grouped=True, use_calendar=True, cross_learning=True, quantile=0.45, point_method="quantile"
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_reproducibility(raw_dir: Path, device: str) -> dict:
    pkgs = ["chronos-forecasting", "torch", "transformers", "huggingface-hub", "safetensors", "numpy", "pandas", "scipy"]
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
    fingerprints = {
        fn: sha256_file(raw_dir / fn) for fn in data_files if (raw_dir / fn).exists()
    }
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": device,
        "dependencies": versions,
        "data_sha256": fingerprints,
    }


def development_scores(metrics: pd.DataFrame, windows: dict, col: str = "cliff") -> pd.Series:
    """Compute equal-weighted mean across mature (end <= 2014-07-31) month and weekly families."""
    mature = [key for key, (_, dates) in windows.items() if dates[-1] <= pd.Timestamp("2014-07-31")]
    return metrics.loc[metrics.fold.isin(mature)].groupby(["model", "family"])[col].mean().groupby("model").mean()


def load_fixed_controls(windows: dict, cols: list[str]) -> pd.DataFrame:
    """Load frozen Stage 5.2, Gemini V1, and ReferenceBaseline (orig/repair) 11-fold metrics."""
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
    return pd.concat(frames, ignore_index=True)


def run_backtest(
    ledger: pd.DataFrame,
    actual: pd.DataFrame,
    macro: pd.DataFrame,
    pipeline,
    windows: dict,
    variants: dict[str, Chronos2Config],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores, predictions = [], []
    for fold, (family, dates) in windows.items():
        t_fold = time.time()
        cutoff = dates[0] - pd.Timedelta(days=1)
        truth = actual.loc[dates, ["purchase", "redeem"]]
        panels: dict[tuple[bool, bool], pd.DataFrame] = {}

        for name, cfg in variants.items():
            key = (cfg.grouped, cfg.clean)
            if key not in panels:
                panel = daily_panel(ledger, cutoff, grouped=cfg.grouped, clean=cfg.clean)
                np.testing.assert_array_equal(
                    panel.groupby(level="report_date")[["purchase", "redeem"]].sum(),
                    actual.loc[:cutoff, ["purchase", "redeem"]],
                )
                panels[key] = panel
            model = Chronos2Forecaster(pipeline, cfg, macro_df=macro)
            pred, _ = model.predict(panels[key], dates)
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
        print(f"[FOLD] {fold:18s} ({len(variants)} variants) done in {time.time() - t_fold:.1f}s", flush=True)
    return pd.DataFrame(scores), pd.concat(predictions)


def build_target_specific_hybrid(
    daily_bt: pd.DataFrame,
    actual: pd.DataFrame,
    windows: dict,
    best_p_model: str,
    best_r_model: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine best development-selected Purchase model + Redeem model without leakage."""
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
                model="e6_target_specific_best",
                purchase_mape=float(err["purchase"].mean()),
                redeem_mape=float(err["redeem"].mean()),
                **summarize_fold(truth.to_numpy(), pred.to_numpy()),
            )
        )
        preds.append(pred.join(truth, rsuffix="_actual").assign(fold=fold, model="e6_target_specific_best"))
    return pd.DataFrame(scores), pd.concat(preds)


def run(raw_dir: Path = RAW, out_dir: Path = OUT, sub_path: Path = SUB):
    import torch

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    repro = collect_reproducibility(raw_dir, device)
    print(f"[INIT] Loading ledger & macro from {raw_dir}, Chronos-2 ({MODEL_ID}@{MODEL_REVISION[:8]}) on {device}...", flush=True)
    ledger, actual = load_ledger(raw_dir)
    macro = load_macro_series(raw_dir)
    pipeline = load_chronos2_pipeline(MODEL_ID, revision=MODEL_REVISION, device=device)
    windows = fold_windows()

    c2_metrics, c2_daily = run_backtest(ledger, actual, macro, pipeline, windows, EXPERIMENTS)

    dev_p = development_scores(c2_metrics, windows, col="purchase_cliff")
    dev_r = development_scores(c2_metrics, windows, col="redeem_cliff")
    best_p_model = str(dev_p.idxmax())
    best_r_model = str(dev_r.idxmax())
    print(f"[DEV SELECT] Best Purchase: {best_p_model} ({dev_p[best_p_model]:.2f}) | Best Redeem: {best_r_model} ({dev_r[best_r_model]:.2f})", flush=True)

    hyb_metrics, hyb_daily = build_target_specific_hybrid(c2_daily, actual, windows, best_p_model, best_r_model)
    all_c2_metrics = pd.concat([c2_metrics, hyb_metrics], ignore_index=True)
    all_c2_daily = pd.concat([c2_daily, hyb_daily])

    dev_total = development_scores(all_c2_metrics, windows, col="cliff")
    best_model = str(dev_total.idxmax())
    print(f"[DEV SELECT] Best Overall Chronos-2: {best_model} (selection_cliff={dev_total[best_model]:.2f})", flush=True)

    controls = load_fixed_controls(windows, list(all_c2_metrics.columns))
    full_metrics = pd.concat([all_c2_metrics, controls], ignore_index=True)
    full_metrics.to_csv(out_dir / "fold_metrics.csv", index=False, float_format="%.6f")
    all_c2_daily.to_csv(out_dir / "daily_backtest.csv", float_format="%.4f")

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

    cutoff_sep = actual.index[-1]
    panels_sep: dict[tuple[bool, bool], pd.DataFrame] = {}

    def _predict_sep(model_name: str) -> pd.DataFrame:
        if model_name == "e6_target_specific_best":
            return _predict_sep(best_p_model)[["purchase"]].join(_predict_sep(best_r_model)[["redeem"]])
        cfg = EXPERIMENTS[model_name]
        key = (cfg.grouped, cfg.clean)
        if key not in panels_sep:
            panels_sep[key] = daily_panel(ledger, cutoff_sep, grouped=cfg.grouped, clean=cfg.clean)
        pred, _ = Chronos2Forecaster(pipeline, cfg, macro_df=macro).predict(panels_sep[key], SUBMISSION_DATES)
        return pred

    best_sep = _predict_sep(best_model)
    uni_sep = _predict_sep("e1_uni_stable")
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
    comp = comp.join(_load_sub_col(ROOT / "results/submissions/reference_repair/best.csv", "champ_repair"))
    comp = comp.join(uni_sep.add_prefix("c2_uni_"))
    comp = comp.join(best_sep.add_prefix("c2_best_"))
    comp.to_csv(out_dir / "september_comparison.csv", float_format="%.2f")

    repro["submission_sha256"] = sha256_file(sub_path)
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False))

    best_cfg_payload = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": device,
        "selected_model": best_model,
        "best_purchase_model": best_p_model,
        "best_redeem_model": best_r_model,
        "selected_config": (
            {
                "purchase": asdict(EXPERIMENTS[best_p_model]),
                "redeem": asdict(EXPERIMENTS[best_r_model]),
            }
            if best_model == "e6_target_specific_best"
            else asdict(EXPERIMENTS[best_model])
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
