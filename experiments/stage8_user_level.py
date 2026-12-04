"""Stage 8: Full 11-Fold Backtest, Chronological OOS Selection, Ablations & Sep Drift Audit.

Evaluates strictly Point-in-Time direct multi-horizon (h=1..30) user-level models:
  - Simple User-Behavior Baseline
  - Two-Part LGBM (Classifier x Poisson Regressor) [DP+share & TP-direct]
  - Two-Part LGBM (Classifier x Regularized Gamma Regressor)
  - Single-Stage LGBM Tweedie Regressor (p=1.5)
against Stage 5.2 Hybrid (LB 141.0157) and Stage A (`m2e_accounting_cohorts_turnover`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import resource
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, SPECIAL, cliff_points, fold_windows, summarize_fold
from src.models.stage8_user_level import (
    ALL_FEATURE_GROUPS,
    Stage8ModelConfig,
    UserLedgerBundle,
    forecast_fold,
    load_ledger_bundle,
)
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/stage8"
SUB_DIR = ROOT / "results/submissions/stage8"
RAW_DEFAULT = ROOT / "data/raw"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def core_model_configs() -> list[Stage8ModelConfig]:
    """Core model structures evaluated across all 11 folds."""
    return [
        Stage8ModelConfig(name="s8_simple_user_baseline", model_type="simple_baseline"),
        Stage8ModelConfig(
            name="s8_two_part_poisson",
            model_type="two_part_poisson",
            decompose_purchase=True,
            neg_sample_rate=0.10,
            n_estimators=100,
        ),
        Stage8ModelConfig(
            name="s8_two_part_gamma",
            model_type="two_part_gamma",
            decompose_purchase=True,
            neg_sample_rate=0.10,
            n_estimators=100,
            reg_lambda=10.0,
        ),
        Stage8ModelConfig(
            name="s8_tweedie_1stage",
            model_type="tweedie",
            decompose_purchase=True,
            neg_sample_rate=0.10,
            n_estimators=100,
        ),
        Stage8ModelConfig(
            name="s8_two_part_poisson_tp_direct",
            model_type="two_part_poisson",
            decompose_purchase=False,
            neg_sample_rate=0.10,
            n_estimators=100,
        ),
    ]


def ablation_configs() -> list[Stage8ModelConfig]:
    """Feature-group and user-cohort ablations anchored on Two-Part Poisson (4 monthly folds)."""
    base = dict(model_type="two_part_poisson", decompose_purchase=True, neg_sample_rate=0.10, n_estimators=100)
    return [
        Stage8ModelConfig(
            name="abl_no_periodicity",
            feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "periodicity"),
            **base,
        ),
        Stage8ModelConfig(
            name="abl_no_rates",
            feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "rates"),
            **base,
        ),
        Stage8ModelConfig(
            name="abl_no_profile",
            feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "profile"),
            **base,
        ),
        Stage8ModelConfig(
            name="abl_no_rfm_turnover",
            feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g not in ("rfm", "turnover")),
            **base,
        ),
        Stage8ModelConfig(
            name="abl_active30_only",
            cohort_filter="active_30d",
            **base,
        ),
        Stage8ModelConfig(
            name="abl_plus_new_user",
            include_new_user_module=True,
            **base,
        ),
    ]


def extended_fold_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    """Compute Stage 4 fold metrics plus per-target MAPE and exact zero-cliff day counts."""
    m = summarize_fold(actual, forecast)
    err = np.abs(forecast - actual) / actual
    m["purchase_mape"] = float(err[:, 0].mean())
    m["redeem_mape"] = float(err[:, 1].mean())
    m["zero_p_days"] = int((err[:, 0] > 0.30).sum())
    m["zero_r_days"] = int((err[:, 1] > 0.30).sum())
    m["zero_total_days"] = int(m["zero_p_days"] + m["zero_r_days"])
    return m


def load_reference_backtests() -> dict[str, pd.DataFrame]:
    """Load aligned 11-fold daily backtests for Stage 5.2 Hybrid and Stage A m2e."""
    refs: dict[str, pd.DataFrame] = {}
    for key, path, model_name in [
        ("ref_stage52_hybrid", ROOT / "results/metrics/stage71/daily_backtest.csv", "champion_stage52"),
        ("ref_stage_a_m2e", ROOT / "results/metrics/ledger_bottom_up/daily_backtest.csv", "m2e_accounting_cohorts_turnover"),
    ]:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "report_date" not in df.columns and "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "report_date"})
        sub = df[df["model"] == model_name].copy()
        sub["report_date"] = pd.to_datetime(sub["report_date"])
        sub["family"] = np.where(sub["fold"].str.startswith("month_"), "month", "weekly")
        refs[key] = sub[["fold", "family", "report_date", "purchase", "redeem", "purchase_actual", "redeem_actual"]]
    return refs


def summarize_horizon_performance(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Break down Cliff proxy, MAPE, Bias, and zero-cliff rate across forecast horizons."""
    df = daily_df.copy()
    df["horizon_bin"] = pd.cut(
        df["horizon"],
        bins=[0, 7, 14, 21, 31],
        labels=["h01_07", "h08_14", "h15_21", "h22_31"],
    )
    rows = []
    for (model, hbin), g in df.groupby(["model", "horizon_bin"], observed=True):
        act = g[["purchase_actual", "redeem_actual"]].to_numpy(dtype=np.float64)
        fc = g[["purchase", "redeem"]].to_numpy(dtype=np.float64)
        m = extended_fold_metrics(act, fc)
        rows.append({
            "model": model,
            "horizon_bin": str(hbin),
            "n_days": int(len(g)),
            "cliff": m["cliff"],
            "purchase_cliff": m["purchase_cliff"],
            "redeem_cliff": m["redeem_cliff"],
            "purchase_mape": m["purchase_mape"],
            "redeem_mape": m["redeem_mape"],
            "purchase_bias": m["purchase_bias"],
            "redeem_bias": m["redeem_bias"],
            "zero_p_days": m["zero_p_days"],
            "zero_r_days": m["zero_r_days"],
            "zero_total_days": m["zero_total_days"],
        })
    return pd.DataFrame(rows)


def aggregate_model_summary(fold_df: pd.DataFrame, windows: dict[str, tuple[str, pd.DatetimeIndex]]) -> pd.DataFrame:
    """Summarize 11-fold metrics with pre-August mature selection and August reused-validation separation."""
    mature_folds = [k for k, (_, d) in windows.items() if d[-1] <= pd.Timestamp("2014-07-31")]
    rows = []
    for model, g in fold_df.groupby("model", sort=False):
        row: dict[str, Any] = {"model": model, "n_folds": int(len(g))}
        for fam in ("month", "weekly"):
            gf = g[g["family"] == fam]
            if gf.empty:
                continue
            for col in (
                "cliff", "purchase_cliff", "redeem_cliff", "linear_cliff",
                "weighted_mape", "purchase_mape", "redeem_mape",
                "purchase_bias", "redeem_bias", "bad_day_rate",
                "zero_p_days", "zero_r_days", "zero_total_days",
            ):
                row[f"{col}_{fam}"] = float(gf[col].mean())
        gm = g[g["fold"].isin(mature_folds)]
        if not gm.empty:
            # 50% monthly mature + 50% weekly mature (exact repo convention)
            row["selection_cliff"] = float(gm.groupby("family")["cliff"].mean().mean())
            row["selection_p_cliff"] = float(gm.groupby("family")["purchase_cliff"].mean().mean())
            row["selection_r_cliff"] = float(gm.groupby("family")["redeem_cliff"].mean().mean())
            row["mature_zero_days"] = int(gm["zero_total_days"].sum())
            row["mature_zero_p_days"] = int(gm["zero_p_days"].sum())
            row["mature_zero_r_days"] = int(gm["zero_r_days"].sum())
        else:
            row["selection_cliff"] = np.nan
            row["selection_p_cliff"] = np.nan
            row["selection_r_cliff"] = np.nan
            row["mature_zero_days"] = -1
            row["mature_zero_p_days"] = -1
            row["mature_zero_r_days"] = -1

        g_aug = g[g["fold"] == "month_2014-08"]
        if not g_aug.empty:
            row["aug_reused_cliff"] = float(g_aug["cliff"].iloc[0])
            row["aug_reused_p_cliff"] = float(g_aug["purchase_cliff"].iloc[0])
            row["aug_reused_r_cliff"] = float(g_aug["redeem_cliff"].iloc[0])
            row["aug_reused_zero_days"] = int(g_aug["zero_total_days"].iloc[0])
        row["total_zero_days_all_folds"] = int(g["zero_total_days"].sum())
        row["mean_runtime_sec"] = float(g["runtime_sec"].mean()) if "runtime_sec" in g else 0.0
        rows.append(row)
    out = pd.DataFrame(rows)
    if "selection_cliff" in out.columns:
        out = out.sort_values("selection_cliff", ascending=False, na_position="last").reset_index(drop=True)
    return out


def chronological_oos_selection(
    fold_df: pd.DataFrame,
    windows: dict[str, tuple[str, pd.DatetimeIndex]],
    candidate_models: list[str],
    benchmark_model: str = "ref_stage52_hybrid",
) -> pd.DataFrame:
    """Strict chronological expanding-window OOS model selection.

    For each target fold `f` with cutoff `c_f`, select the candidate with highest
    mean Cliff score strictly over completed folds whose `end_date <= c_f`.
    """
    fold_meta = sorted(
        [(k, fam, d[0] - pd.Timedelta(days=1), d[-1]) for k, (fam, d) in windows.items()],
        key=lambda x: (x[3], x[2], x[0]),
    )
    rows = []
    for fname, fam, cutoff, end_dt in fold_meta:
        past_folds = [k for k, _, _, e in fold_meta if e <= cutoff]
        if not past_folds:
            continue
        hist = fold_df[(fold_df["fold"].isin(past_folds)) & (fold_df["model"].isin(candidate_models))]
        if hist.empty:
            continue
        scores = hist.groupby("model")["cliff"].mean()
        chosen = str(scores.idxmax())
        eval_chosen = fold_df[(fold_df["fold"] == fname) & (fold_df["model"] == chosen)]
        eval_bench = fold_df[(fold_df["fold"] == fname) & (fold_df["model"] == benchmark_model)]
        if eval_chosen.empty or eval_bench.empty:
            continue
        c_cliff = float(eval_chosen["cliff"].iloc[0])
        b_cliff = float(eval_bench["cliff"].iloc[0])
        rows.append({
            "target_fold": fname,
            "family": fam,
            "cutoff": str(cutoff.date()),
            "end_date": str(end_dt.date()),
            "n_past_folds": len(past_folds),
            "selected_model": chosen,
            "past_mean_cliff": float(scores[chosen]),
            "oos_cliff": c_cliff,
            "benchmark_cliff": b_cliff,
            "delta_vs_benchmark": c_cliff - b_cliff,
            "oos_zero_days": int(eval_chosen["zero_total_days"].iloc[0]),
            "benchmark_zero_days": int(eval_bench["zero_total_days"].iloc[0]),
            "is_reused_august": bool(end_dt >= pd.Timestamp("2014-08-01")),
        })
    return pd.DataFrame(rows)


def compute_residual_correlations(
    daily_df: pd.DataFrame,
    cutoff: pd.Timestamp = pd.Timestamp("2014-07-31"),
) -> pd.DataFrame:
    """Compute daily percentage-error correlation vs Stage 5.2 Hybrid strictly on <= cutoff."""
    sub = daily_df[daily_df["report_date"] <= cutoff].copy()
    dedup = (
        sub.groupby(["model", "report_date"], as_index=False)[["purchase", "redeem", "purchase_actual", "redeem_actual"]]
        .mean()
    )
    s52 = dedup[dedup["model"] == "ref_stage52_hybrid"].set_index("report_date")
    if s52.empty:
        return pd.DataFrame()
    s52_p_err = (s52["purchase"] - s52["purchase_actual"]) / s52["purchase_actual"]
    s52_r_err = (s52["redeem"] - s52["redeem_actual"]) / s52["redeem_actual"]

    rows = []
    for model, g in dedup.groupby("model"):
        if model == "ref_stage52_hybrid":
            continue
        gm = g.set_index("report_date").reindex(s52.index).dropna()
        if len(gm) < 10:
            continue
        p_err = (gm["purchase"] - gm["purchase_actual"]) / gm["purchase_actual"]
        r_err = (gm["redeem"] - gm["redeem_actual"]) / gm["redeem_actual"]
        rows.append({
            "model": model,
            "n_dates": int(len(gm)),
            "corr_purchase_resid_vs_s52": float(p_err.corr(s52_p_err.reindex(gm.index))),
            "corr_redeem_resid_vs_s52": float(r_err.corr(s52_r_err.reindex(gm.index))),
        })
    return pd.DataFrame(rows)


def evaluate_low_complexity_blends(
    daily_df: pd.DataFrame,
    windows: dict[str, tuple[str, pd.DatetimeIndex]],
    stage8_models: list[str],
    weights: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test low-complexity linear blends with Stage 5.2 Hybrid (P-only, R-only, Both)."""
    s52 = daily_df[daily_df["model"] == "ref_stage52_hybrid"].set_index(["fold", "report_date"])
    fold_rows = []
    daily_rows = []
    for mname in stage8_models:
        sm = daily_df[daily_df["model"] == mname].set_index(["fold", "report_date"]).reindex(s52.index)
        if sm["purchase"].isna().any():
            continue
        for mode in ("p_only", "r_only", "both"):
            for w in weights:
                bname = f"blend_{mname}_{mode}_w{int(round(w * 100)):02d}"
                wp = w if mode in ("p_only", "both") else 0.0
                wr = w if mode in ("r_only", "both") else 0.0
                p_bl = (1.0 - wp) * s52["purchase"] + wp * sm["purchase"]
                r_bl = (1.0 - wr) * s52["redeem"] + wr * sm["redeem"]
                bdf = pd.DataFrame({
                    "fold": s52.index.get_level_values(0),
                    "report_date": s52.index.get_level_values(1),
                    "family": s52["family"].to_numpy(),
                    "model": bname,
                    "purchase": p_bl.to_numpy(),
                    "redeem": r_bl.to_numpy(),
                    "purchase_actual": s52["purchase_actual"].to_numpy(),
                    "redeem_actual": s52["redeem_actual"].to_numpy(),
                })
                daily_rows.append(bdf)
                for fname, g in bdf.groupby("fold"):
                    act = g[["purchase_actual", "redeem_actual"]].to_numpy(dtype=np.float64)
                    fc = g[["purchase", "redeem"]].to_numpy(dtype=np.float64)
                    met = extended_fold_metrics(act, fc)
                    met.update({"fold": fname, "family": g["family"].iloc[0], "model": bname, "runtime_sec": 0.0})
                    fold_rows.append(met)
    return pd.DataFrame(fold_rows), pd.concat(daily_rows, ignore_index=True) if daily_rows else pd.DataFrame()


def september_drift_audit(
    cand_sep: pd.DataFrame,
    s52_sep: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Read-only September drift risk audit vs Stage 5.2 Hybrid (ZERO reverse tuning)."""
    ref = s52_sep.sort_values("report_date").reset_index(drop=True)
    cand = cand_sep.sort_values("report_date").reset_index(drop=True)
    p_rel = cand["purchase"].to_numpy() / ref["purchase"].to_numpy() - 1.0
    r_rel = cand["redeem"].to_numpy() / ref["redeem"].to_numpy() - 1.0
    special_mask = pd.DatetimeIndex(cand["report_date"]).isin(SPECIAL)

    detail = pd.DataFrame({
        "report_date": cand["report_date"],
        "is_special": special_mask,
        "purchase_cand": cand["purchase"],
        "purchase_s52": ref["purchase"],
        "purchase_rel_delta": p_rel,
        "redeem_cand": cand["redeem"],
        "redeem_s52": ref["redeem"],
        "redeem_rel_delta": r_rel,
    })
    p_mean_drift = float(cand["purchase"].mean() / ref["purchase"].mean() - 1.0)
    r_mean_drift = float(cand["redeem"].mean() / ref["redeem"].mean() - 1.0)
    max_spec_p = float(np.abs(p_rel[special_mask]).max())
    max_spec_r = float(np.abs(r_rel[special_mask]).max())
    passes = (
        abs(p_mean_drift) <= 0.10
        and abs(r_mean_drift) <= 0.10
        and max_spec_p <= 0.15
        and max_spec_r <= 0.15
    )
    summary = {
        "purchase_mean_cand": float(cand["purchase"].mean()),
        "purchase_mean_s52": float(ref["purchase"].mean()),
        "purchase_mean_rel_drift": p_mean_drift,
        "redeem_mean_cand": float(cand["redeem"].mean()),
        "redeem_mean_s52": float(ref["redeem"].mean()),
        "redeem_mean_rel_drift": r_mean_drift,
        "max_special_day_p_abs_delta": max_spec_p,
        "max_special_day_r_abs_delta": max_spec_r,
        "passes_drift_risk_audit": bool(passes),
    }
    return summary, detail


def run_experiments(raw_dir: Path = RAW_DEFAULT, out_dir: Path = OUT) -> dict[str, Any]:
    """Execute full Stage 8 experiment pipeline and write all result artifacts."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw ledger bundle...")
    bundle = load_ledger_bundle(raw_dir)
    windows = fold_windows()
    refs = load_reference_backtests()

    core_cfgs = core_model_configs()
    abl_cfgs = ablation_configs()

    fold_records: list[dict[str, Any]] = []
    daily_records: list[pd.DataFrame] = []

    # 1. Include aligned reference models (Stage 5.2 Hybrid, Stage A m2e)
    for rname, rdf in refs.items():
        r_copy = rdf.copy()
        r_copy["model"] = rname
        # Attach horizon per fold
        horizons = []
        for _, row in r_copy.iterrows():
            _, fdates = windows[row["fold"]]
            horizons.append(int((row["report_date"] - fdates[0]).days) + 1)
        r_copy["horizon"] = horizons
        daily_records.append(r_copy)
        for fname, g in r_copy.groupby("fold"):
            act = g[["purchase_actual", "redeem_actual"]].to_numpy(dtype=np.float64)
            fc = g[["purchase", "redeem"]].to_numpy(dtype=np.float64)
            met = extended_fold_metrics(act, fc)
            met.update({"fold": fname, "family": g["family"].iloc[0], "model": rname, "runtime_sec": 0.0})
            fold_records.append(met)

    # 2. Run Core Stage 8 models + Monthly Ablations (fold-outer so panels cache-hit 100%)
    print(f"Running {len(core_cfgs)} core models x {len(windows)} folds + {len(abl_cfgs)} ablations x 4 monthly folds...", flush=True)
    abl_records: list[dict[str, Any]] = []
    for fname, (fam, fdates) in windows.items():
        t_fold = time.time()
        cutoff = fdates[0] - pd.Timedelta(days=1)
        act_df = bundle.daily_actual.loc[fdates, ["total_purchase_amt", "total_redeem_amt"]]
        act = act_df.to_numpy(dtype=np.float64)

        for cfg in core_cfgs:
            tf = time.time()
            pred_df, diag = forecast_fold(bundle, cutoff, fdates, cfg)
            dt_sec = time.time() - tf
            fc = pred_df[["purchase", "redeem"]].to_numpy(dtype=np.float64)
            met = extended_fold_metrics(act, fc)
            met.update({
                "fold": fname,
                "family": fam,
                "model": cfg.name,
                "runtime_sec": round(dt_sec, 2),
                "n_infer_users": diag.get("n_infer_users", 0),
            })
            fold_records.append(met)

            pred_df["fold"] = fname
            pred_df["family"] = fam
            pred_df["model"] = cfg.name
            pred_df["horizon"] = np.arange(1, len(fdates) + 1, dtype=np.int16)
            pred_df["purchase_actual"] = act[:, 0]
            pred_df["redeem_actual"] = act[:, 1]
            daily_records.append(pred_df)

        if fam == "month":
            for cfg in abl_cfgs:
                tf = time.time()
                pred_df, diag = forecast_fold(bundle, cutoff, fdates, cfg)
                fc = pred_df[["purchase", "redeem"]].to_numpy(dtype=np.float64)
                met = extended_fold_metrics(act, fc)
                met.update({
                    "fold": fname,
                    "family": fam,
                    "model": cfg.name,
                    "runtime_sec": round(time.time() - tf, 2),
                    "n_infer_users": diag.get("n_infer_users", 0),
                })
                abl_records.append(met)
        print(f"  Finished fold {fname} ({fam}) in {time.time() - t_fold:.1f}s", flush=True)

    core_fold_df = pd.DataFrame(fold_records)
    core_daily_df = pd.concat(daily_records, ignore_index=True)

    abl_fold_df = pd.DataFrame(abl_records)
    # Compare ablations against anchor `s8_two_part_poisson` on the 4 monthly folds
    anchor_m = core_fold_df[(core_fold_df["model"] == "s8_two_part_poisson") & (core_fold_df["family"] == "month")]
    abl_all = pd.concat([anchor_m, abl_fold_df], ignore_index=True)
    abl_summary_rows = []
    anchor_pre_aug = float(anchor_m[anchor_m["fold"] != "month_2014-08"]["cliff"].mean())
    anchor_aug = float(anchor_m[anchor_m["fold"] == "month_2014-08"]["cliff"].iloc[0])
    for mname, g in abl_all.groupby("model", sort=False):
        pre = g[g["fold"] != "month_2014-08"]
        aug = g[g["fold"] == "month_2014-08"]
        pre_cliff = float(pre["cliff"].mean())
        aug_cliff = float(aug["cliff"].iloc[0])
        abl_summary_rows.append({
            "model": mname,
            "pre_aug_3m_cliff": pre_cliff,
            "delta_pre_aug_vs_anchor": pre_cliff - anchor_pre_aug,
            "pre_aug_p_cliff": float(pre["purchase_cliff"].mean()),
            "pre_aug_r_cliff": float(pre["redeem_cliff"].mean()),
            "pre_aug_p_mape": float(pre["purchase_mape"].mean()),
            "pre_aug_r_mape": float(pre["redeem_mape"].mean()),
            "pre_aug_p_bias": float(pre["purchase_bias"].mean()),
            "pre_aug_r_bias": float(pre["redeem_bias"].mean()),
            "pre_aug_zero_days": int(pre["zero_total_days"].sum()),
            "aug_reused_cliff": aug_cliff,
            "delta_aug_vs_anchor": aug_cliff - anchor_aug,
            "mean_runtime_sec": float(g["runtime_sec"].mean()),
        })
    abl_summary = pd.DataFrame(abl_summary_rows)

    # 4. Standalone Summary, Horizon Breakdown, Residual Correlation, Chronological OOS
    standalone_summary = aggregate_model_summary(core_fold_df, windows)
    horizon_summary = summarize_horizon_performance(core_daily_df)
    resid_corr = compute_residual_correlations(core_daily_df)

    s8_standalone_names = [c.name for c in core_cfgs]
    chrono_standalone = chronological_oos_selection(core_fold_df, windows, s8_standalone_names)

    # 5. Low-complexity blends with Stage 5.2 Hybrid (only top 2 standalone Stage 8 models: two_part_poisson & tweedie)
    blend_fold_df, blend_daily_df = evaluate_low_complexity_blends(
        core_daily_df, windows, ["s8_two_part_poisson", "s8_tweedie_1stage"]
    )
    all_fold_df = pd.concat([core_fold_df, blend_fold_df], ignore_index=True)
    blend_summary = aggregate_model_summary(
        pd.concat([core_fold_df[core_fold_df["model"] == "ref_stage52_hybrid"], blend_fold_df], ignore_index=True),
        windows,
    )

    s52_row = standalone_summary[standalone_summary["model"] == "ref_stage52_hybrid"].iloc[0]
    s52_sel = float(s52_row["selection_cliff"])
    s52_mature_zero = int(s52_row["mature_zero_days"])
    blend_summary["delta_sel_vs_s52"] = blend_summary["selection_cliff"] - s52_sel
    blend_summary["delta_mature_zero_vs_s52"] = blend_summary["mature_zero_days"] - s52_mature_zero

    blend_names = sorted(blend_fold_df["model"].unique().tolist())
    chrono_blend = chronological_oos_selection(all_fold_df, windows, blend_names)

    # 6. September 2014 Forecast & Read-Only Drift Risk Audit
    s52_sub_path = ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv"
    s52_sep = pd.read_csv(s52_sub_path, header=None, names=["report_date", "purchase", "redeem"])
    s52_sep["report_date"] = pd.to_datetime(s52_sep["report_date"].astype(str), format="%Y%m%d")

    sep_cutoff = pd.Timestamp("2014-08-31")
    sep_preds: dict[str, pd.DataFrame] = {}
    sep_audits: dict[str, dict[str, Any]] = {}
    for cfg in [c for c in core_cfgs if c.name in ("s8_two_part_poisson", "s8_tweedie_1stage")]:
        sp, _ = forecast_fold(bundle, sep_cutoff, SUBMISSION_DATES, cfg)
        sep_preds[cfg.name] = sp
        aud, det = september_drift_audit(sp, s52_sep)
        sep_audits[cfg.name] = aud
        det.to_csv(out_dir / f"sep_audit_{cfg.name}.csv", index=False)

    # Check top blend candidate on pre-August mature selection
    best_blend_row = blend_summary[blend_summary["model"] != "ref_stage52_hybrid"].iloc[0]
    best_blend_name = str(best_blend_row["model"])
    # Reconstruct September forecast for best_blend_name
    parts = best_blend_name.split("_")
    w_val = int(parts[-1][1:]) / 100.0
    mode_val = "both" if parts[-2] == "both" else f"{parts[-3]}_{parts[-2]}"
    base_mname = best_blend_name.replace("blend_", "").replace(f"_{mode_val}_w{int(round(w_val * 100)):02d}", "")
    wp = w_val if mode_val in ("p_only", "both") else 0.0
    wr = w_val if mode_val in ("r_only", "both") else 0.0
    best_blend_sep = pd.DataFrame({
        "report_date": SUBMISSION_DATES,
        "purchase": (1.0 - wp) * s52_sep["purchase"].to_numpy() + wp * sep_preds[base_mname]["purchase"].to_numpy(),
        "redeem": (1.0 - wr) * s52_sep["redeem"].to_numpy() + wr * sep_preds[base_mname]["redeem"].to_numpy(),
    })
    best_blend_audit, best_blend_det = september_drift_audit(best_blend_sep, s52_sep)
    sep_audits[best_blend_name] = best_blend_audit
    best_blend_det.to_csv(out_dir / f"sep_audit_{best_blend_name}.csv", index=False)

    # 7. Acceptance Decision Gate
    best_s8_row = standalone_summary[standalone_summary["model"].isin(s8_standalone_names)].iloc[0]
    best_s8_name = str(best_s8_row["model"])
    best_s8_delta_sel = float(best_s8_row["selection_cliff"] - s52_sel)
    best_s8_chrono_pre_aug = float(
        chrono_standalone.loc[~chrono_standalone["is_reused_august"], "delta_vs_benchmark"].mean()
    ) if not chrono_standalone.empty else -999.0

    best_blend_delta_sel = float(best_blend_row["delta_sel_vs_s52"])
    best_blend_delta_zero = int(best_blend_row["delta_mature_zero_vs_s52"])
    best_blend_chrono_pre_aug = float(
        chrono_blend.loc[~chrono_blend["is_reused_august"], "delta_vs_benchmark"].mean()
    ) if not chrono_blend.empty else -999.0
    best_blend_chrono_all = float(chrono_blend["delta_vs_benchmark"].mean()) if not chrono_blend.empty else -999.0

    # Strict acceptance: require genuine positive gain on BOTH mature pre-Aug selection AND chronological OOS,
    # non-increasing mature zero-cliff days, AND passing Sep drift audit.
    blend_qualifies = (
        best_blend_delta_sel > 0.5
        and best_blend_chrono_pre_aug > 0.0
        and best_blend_delta_zero <= 0
        and best_blend_audit["passes_drift_risk_audit"]
    )
    standalone_qualifies = (
        best_s8_delta_sel > 0.5
        and best_s8_chrono_pre_aug > 0.0
        and int(best_s8_row["mature_zero_days"] - s52_mature_zero) <= 0
        and sep_audits.get(best_s8_name, {}).get("passes_drift_risk_audit", False)
    )

    challenger_path = None
    challenger_sha = None
    if standalone_qualifies:
        decision = "promote_stage8_standalone_challenger"
        recommended_model = best_s8_name
        challenger_path = SUB_DIR / f"recommended_{best_s8_name}.csv"
        write_submission(sep_preds[best_s8_name], challenger_path, s52_sub_path)
        challenger_sha = sha256_file(challenger_path)
    elif blend_qualifies:
        decision = "promote_stage8_blend_challenger"
        recommended_model = best_blend_name
        challenger_path = SUB_DIR / f"recommended_{best_blend_name}.csv"
        write_submission(best_blend_sep, challenger_path, s52_sub_path)
        challenger_sha = sha256_file(challenger_path)
    else:
        decision = "retain_stage52_champion"
        recommended_model = "ref_stage52_hybrid"

    # Save all experiment tables
    core_fold_df.to_csv(out_dir / "core_fold_metrics.csv", index=False)
    core_daily_df.to_csv(out_dir / "core_daily_backtest.csv", index=False)
    standalone_summary.to_csv(out_dir / "standalone_summary.csv", index=False)
    abl_fold_df.to_csv(out_dir / "ablation_fold_metrics.csv", index=False)
    abl_summary.to_csv(out_dir / "ablation_summary.csv", index=False)
    horizon_summary.to_csv(out_dir / "horizon_breakdown.csv", index=False)
    resid_corr.to_csv(out_dir / "residual_correlations.csv", index=False)
    chrono_standalone.to_csv(out_dir / "chrono_oos_standalone.csv", index=False)
    blend_summary.to_csv(out_dir / "blend_summary.csv", index=False)
    chrono_blend.to_csv(out_dir / "chrono_oos_blend.csv", index=False)

    peak_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    decision_payload = {
        "decision": decision,
        "recommended_model": recommended_model,
        "challenger_csv_path": str(challenger_path.relative_to(ROOT)) if challenger_path else None,
        "challenger_csv_sha256": challenger_sha,
        "champion_reference": {
            "model": "stage52_hybrid",
            "online_lb_score": 141.0157,
            "selection_cliff": s52_sel,
            "aug_reused_cliff": float(s52_row["aug_reused_cliff"]),
            "mature_zero_days": s52_mature_zero,
        },
        "best_standalone_stage8": {
            "model": best_s8_name,
            "selection_cliff": float(best_s8_row["selection_cliff"]),
            "delta_sel_vs_s52": best_s8_delta_sel,
            "aug_reused_cliff": float(best_s8_row["aug_reused_cliff"]),
            "mature_zero_days": int(best_s8_row["mature_zero_days"]),
            "chrono_oos_pre_aug_mean_delta": best_s8_chrono_pre_aug,
            "qualifies": bool(standalone_qualifies),
        },
        "best_low_complexity_blend": {
            "model": best_blend_name,
            "selection_cliff": float(best_blend_row["selection_cliff"]),
            "delta_sel_vs_s52": best_blend_delta_sel,
            "aug_reused_cliff": float(best_blend_row["aug_reused_cliff"]),
            "mature_zero_days": int(best_blend_row["mature_zero_days"]),
            "delta_mature_zero_vs_s52": best_blend_delta_zero,
            "chrono_oos_pre_aug_mean_delta": best_blend_chrono_pre_aug,
            "chrono_oos_all_mean_delta": best_blend_chrono_all,
            "qualifies": bool(blend_qualifies),
        },
        "september_drift_audits": sep_audits,
        "compute_cost": {
            "total_elapsed_seconds": round(time.time() - t_start, 2),
            "peak_rss_mb": round(peak_mem / 1e6, 2),
            "cached_snapshots": len(bundle._snapshot_cache),
        },
    }
    (out_dir / "decision_summary.json").write_text(
        json.dumps(decision_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== STAGE 8 COMPLETE ===")
    print(json.dumps(decision_payload, indent=2, ensure_ascii=False))
    return decision_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 8 user-level behavior forecasting experiments.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    run_experiments(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
