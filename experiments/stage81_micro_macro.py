"""Stage 8.1: User-Level Tweedie Optimization & Micro-Macro Collaborative Experiments.

Runs:
  1. Controlled single-factor ablations on 4 monthly folds (snapshot density, recency,
     Tweedie feature groups, variance power, neg sampling, capital weighting, segmentation,
     PIT macro features, interactions, hierarchical decomposition, OOS aggregate calibration,
     Stage A interest propagation).
  2. Full 11-fold backtest of 5 core Stage 8.1 standalone models vs Stage 8 base, Stage A,
     and Stage 5.2 Hybrid (online LB 141.0157).
  3. True nested chronological OOS selection, macro-bias & special-day regime diagnostics,
     horizon breakdown, residual correlation audit, small preset blend check (w in {0.10, 0.20}),
     and read-only September 2014 drift risk audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, SPECIAL, fold_windows
from experiments.stage8_user_level import (
    aggregate_model_summary,
    chronological_oos_selection,
    compute_residual_correlations,
    extended_fold_metrics,
    load_reference_backtests,
    september_drift_audit,
    summarize_horizon_performance,
)
from src.models.stage8_user_level import ALL_FEATURE_GROUPS, load_ledger_bundle
from src.models.stage81_micro_macro import (
    ALL_STAGE81_GROUPS,
    Stage81Config,
    Stage81Context,
    forecast_fold_stage81,
)
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/stage81"
SUB_DIR = ROOT / "results/submissions/stage81"
RAW_DEFAULT = ROOT / "data/raw"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def core_stage81_configs() -> list[Stage81Config]:
    """5 core standalone Stage 8.1 models evaluated across all 11 folds."""
    return [
        Stage81Config(name="s8_tweedie_base"),
        Stage81Config(
            name="s81_macro_inter",
            feature_groups=ALL_STAGE81_GROUPS,
        ),
        Stage81Config(
            name="s81_hierarchical",
            feature_groups=ALL_STAGE81_GROUPS,
            hierarchical_mode=True,
        ),
        Stage81Config(
            name="s81_hier_cap05_biweekly",
            feature_groups=ALL_STAGE81_GROUPS,
            train_snapshot_offsets=(31, 45, 59, 73, 87, 101),
            recency_half_life_days=45.0,
            capital_weight_alpha=0.5,
            hierarchical_mode=True,
            interest_mode="stage_a_yield_prop",
        ),
        Stage81Config(
            name="s81_hier_cap05_aggcal",
            feature_groups=ALL_STAGE81_GROUPS,
            train_snapshot_offsets=(31, 45, 59, 73, 87, 101),
            recency_half_life_days=45.0,
            capital_weight_alpha=0.5,
            hierarchical_mode=True,
            agg_calibration=True,
            interest_mode="stage_a_yield_prop",
        ),
        Stage81Config(
            name="s81_weekly8_noprof",
            feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "profile"),
            train_snapshot_offsets=(31, 38, 45, 52, 59, 66, 73, 80),
        ),
        Stage81Config(
            name="s81_weekly8_noprof_macro",
            feature_groups=tuple(g for g in ALL_STAGE81_GROUPS if g != "profile"),
            train_snapshot_offsets=(31, 38, 45, 52, 59, 66, 73, 80),
        ),
    ]


def single_factor_ablation_configs() -> list[tuple[str, Stage81Config]]:
    """Controlled single-factor ablations vs `s8_tweedie_base` on 4 monthly folds."""
    return [
        # 1. Snapshot density & recency
        ("snapshot_density", Stage81Config(name="a1_biweekly_6", train_snapshot_offsets=(31, 45, 59, 73, 87, 101))),
        ("snapshot_density", Stage81Config(name="a2_weekly_8", train_snapshot_offsets=(31, 38, 45, 52, 59, 66, 73, 80))),
        (
            "snapshot_density",
            Stage81Config(
                name="a3_biweekly_6_rec45",
                train_snapshot_offsets=(31, 45, 59, 73, 87, 101),
                recency_half_life_days=45.0,
            ),
        ),
        # 2. Tweedie-specific feature ablations
        ("feature_ablation", Stage81Config(name="f1_no_rfm", feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "rfm"))),
        ("feature_ablation", Stage81Config(name="f2_no_balance", feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "balance"))),
        ("feature_ablation", Stage81Config(name="f3_no_turnover", feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "turnover"))),
        ("feature_ablation", Stage81Config(name="f4_no_periodicity", feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "periodicity"))),
        ("feature_ablation", Stage81Config(name="f5_no_profile", feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "profile"))),
        ("feature_ablation", Stage81Config(name="f6_no_rates", feature_groups=tuple(g for g in ALL_FEATURE_GROUPS if g != "rates"))),
        # 3. Tweedie power, neg sampling, capital weighting, segmentation
        ("tweedie_objective", Stage81Config(name="t1_tweedie_p13", tweedie_variance_power=1.3)),
        ("tweedie_objective", Stage81Config(name="t2_tweedie_p17", tweedie_variance_power=1.7)),
        ("tweedie_objective", Stage81Config(name="t3_neg_rate_20", neg_sample_rate=0.20)),
        ("alignment_weight", Stage81Config(name="t4_cap_weight_05", capital_weight_alpha=0.5)),
        ("alignment_weight", Stage81Config(name="t5_cap_weight_10", capital_weight_alpha=1.0)),
        ("alignment_weight", Stage81Config(name="t6_segmented_hl", segmented_high_low=True)),
        # 4. Micro-macro & objective alignment single-factor switches
        ("micro_macro", Stage81Config(name="m1_plus_macro", feature_groups=(*ALL_FEATURE_GROUPS, "macro"))),
        ("alignment_cal", Stage81Config(name="m5_agg_calibration", agg_calibration=True)),
        ("alignment_interest", Stage81Config(name="m6_stage_a_interest", interest_mode="stage_a_yield_prop")),
    ]


def summarize_regime_performance(daily_df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Evaluate standalone models by calendar regime (holiday, makeup, month_edge, weekend, workday)."""
    cal = calendar
    tags = {}
    for dt, row in cal.iterrows():
        if int(row["is_holiday"]) == 1:
            tags[dt] = "holiday"
        elif int(row["is_makeup_workday"]) == 1:
            tags[dt] = "makeup"
        elif int(row["weekday"]) >= 5:
            tags[dt] = "weekend"
        elif dt.day <= 3 or dt.day >= 28:
            tags[dt] = "month_edge"
        else:
            tags[dt] = "workday"

    df = daily_df.copy()
    df["regime"] = df["report_date"].map(tags)
    rows = []
    for (model, reg), g in df.groupby(["model", "regime"]):
        act = g[["purchase_actual", "redeem_actual"]].to_numpy(dtype=np.float64)
        fc = g[["purchase", "redeem"]].to_numpy(dtype=np.float64)
        m = extended_fold_metrics(act, fc)
        rows.append({
            "model": model,
            "regime": reg,
            "n_days": int(len(g)),
            "cliff": m["cliff"],
            "purchase_cliff": m["purchase_cliff"],
            "redeem_cliff": m["redeem_cliff"],
            "purchase_bias": m["purchase_bias"],
            "redeem_bias": m["redeem_bias"],
            "zero_total_days": m["zero_total_days"],
        })
    return pd.DataFrame(rows)


def preset_blend_comparison(
    daily_df: pd.DataFrame,
    windows: dict[str, tuple[str, pd.DatetimeIndex]],
    challenger_models: list[str],
    preset_weights: tuple[float, ...] = (0.10, 0.20),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small preset blend check (w in {0.10, 0.20}, both & r_only) — no large grid search."""
    s52 = daily_df[daily_df["model"] == "ref_stage52_hybrid"].set_index(["fold", "report_date"])
    fold_rows = []
    daily_rows = []
    for mname in challenger_models:
        sm = daily_df[daily_df["model"] == mname].set_index(["fold", "report_date"]).reindex(s52.index)
        if sm["purchase"].isna().any():
            continue
        for mode in ("both", "r_only"):
            for w in preset_weights:
                bname = f"blend_{mname}_{mode}_w{int(round(w * 100)):02d}"
                wp = w if mode == "both" else 0.0
                wr = w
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


def run_stage81(raw_dir: Path = RAW_DEFAULT, out_dir: Path = OUT) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw ledger bundle for Stage 8.1...", flush=True)
    bundle = load_ledger_bundle(raw_dir)
    ctx = Stage81Context(bundle)
    windows = fold_windows()
    refs = load_reference_backtests()

    core_cfgs = core_stage81_configs()
    abl_specs = single_factor_ablation_configs()

    fold_records: list[dict[str, Any]] = []
    daily_records: list[pd.DataFrame] = []
    abl_records: list[dict[str, Any]] = []

    # 1. Aligned reference backtests (Stage 5.2 Hybrid, Stage A m2e)
    for rname, rdf in refs.items():
        r_copy = rdf.copy()
        r_copy["model"] = rname
        r_copy["horizon"] = [int((row["report_date"] - windows[row["fold"]][1][0]).days) + 1 for _, row in r_copy.iterrows()]
        daily_records.append(r_copy)
        for fname, g in r_copy.groupby("fold"):
            act = g[["purchase_actual", "redeem_actual"]].to_numpy(dtype=np.float64)
            fc = g[["purchase", "redeem"]].to_numpy(dtype=np.float64)
            met = extended_fold_metrics(act, fc)
            met.update({"fold": fname, "family": g["family"].iloc[0], "model": rname, "runtime_sec": 0.0})
            fold_records.append(met)

    # 2. Fold-outer loop so PIT macro & panel caches hit cleanly
    print(f"Running {len(core_cfgs)} core models x 11 folds + {len(abl_specs)} single-factor ablations x 4 monthly folds...", flush=True)
    for fname, (fam, fdates) in windows.items():
        t_fold = time.time()
        cutoff = fdates[0] - pd.Timedelta(days=1)
        act = bundle.daily_actual.loc[fdates, ["total_purchase_amt", "total_redeem_amt"]].to_numpy(dtype=np.float64)

        for cfg in core_cfgs:
            tf = time.time()
            pred_df, diag = forecast_fold_stage81(ctx, cutoff, fdates, cfg)
            dt_sec = time.time() - tf
            fc = pred_df[["purchase", "redeem"]].to_numpy(dtype=np.float64)
            met = extended_fold_metrics(act, fc)
            met.update({
                "fold": fname,
                "family": fam,
                "model": cfg.name,
                "runtime_sec": round(dt_sec, 2),
                "cal_kappa_dp": round(diag["cal_kappa_dp"], 4),
                "cal_kappa_r": round(diag["cal_kappa_r"], 4),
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
            for group_name, cfg in abl_specs:
                tf = time.time()
                pred_df, diag = forecast_fold_stage81(ctx, cutoff, fdates, cfg)
                fc = pred_df[["purchase", "redeem"]].to_numpy(dtype=np.float64)
                met = extended_fold_metrics(act, fc)
                met.update({
                    "fold": fname,
                    "family": fam,
                    "model": cfg.name,
                    "ablation_group": group_name,
                    "runtime_sec": round(time.time() - tf, 2),
                })
                abl_records.append(met)
        print(f"  Finished fold {fname} ({fam}) in {time.time() - t_fold:.1f}s", flush=True)

    core_fold_df = pd.DataFrame(fold_records)
    core_daily_df = pd.concat(daily_records, ignore_index=True)
    abl_fold_df = pd.DataFrame(abl_records)

    # Save raw fold & daily predictions immediately
    core_fold_df.to_csv(out_dir / "core_fold_metrics.csv", index=False)
    core_daily_df.to_csv(out_dir / "core_daily_backtest.csv", index=False)
    abl_fold_df.to_csv(out_dir / "ablation_fold_metrics.csv", index=False)

    # 3. Single-Factor Ablation Summary (anchored on s8_tweedie_base across 4 monthly folds)
    anchor_m = core_fold_df[(core_fold_df["model"] == "s8_tweedie_base") & (core_fold_df["family"] == "month")].copy()
    anchor_m["ablation_group"] = "anchor"
    # Also include core micro-macro models on 4 monthly folds for unified comparison
    core_m = core_fold_df[(core_fold_df["model"].isin([c.name for c in core_cfgs if c.name != "s8_tweedie_base"])) & (core_fold_df["family"] == "month")].copy()
    core_m["ablation_group"] = "micro_macro_core"

    abl_all = pd.concat([anchor_m, abl_fold_df, core_m], ignore_index=True)
    anchor_pre = float(anchor_m[anchor_m["fold"] != "month_2014-08"]["cliff"].mean())
    anchor_aug = float(anchor_m[anchor_m["fold"] == "month_2014-08"]["cliff"].iloc[0])
    abl_rows = []
    for (grp, mname), g in abl_all.groupby(["ablation_group", "model"], sort=False):
        pre = g[g["fold"] != "month_2014-08"]
        aug = g[g["fold"] == "month_2014-08"]
        pre_cliff = float(pre["cliff"].mean())
        aug_cliff = float(aug["cliff"].iloc[0])
        abl_rows.append({
            "ablation_group": grp,
            "model": mname,
            "pre_aug_3m_cliff": pre_cliff,
            "delta_pre_aug_vs_s8base": pre_cliff - anchor_pre,
            "pre_aug_p_cliff": float(pre["purchase_cliff"].mean()),
            "pre_aug_r_cliff": float(pre["redeem_cliff"].mean()),
            "pre_aug_p_mape": float(pre["purchase_mape"].mean()),
            "pre_aug_r_mape": float(pre["redeem_mape"].mean()),
            "pre_aug_p_bias": float(pre["purchase_bias"].mean()),
            "pre_aug_r_bias": float(pre["redeem_bias"].mean()),
            "pre_aug_zero_days": int(pre["zero_total_days"].sum()),
            "aug_reused_cliff": aug_cliff,
            "delta_aug_vs_s8base": aug_cliff - anchor_aug,
            "mean_runtime_sec": float(g["runtime_sec"].mean()),
        })
    abl_summary = pd.DataFrame(abl_rows).sort_values("pre_aug_3m_cliff", ascending=False).reset_index(drop=True)
    abl_summary.to_csv(out_dir / "ablation_summary.csv", index=False)

    # 4. Standalone Summary, Horizon, Regime, Residual Correlation, Nested Chronological OOS
    standalone_summary = aggregate_model_summary(core_fold_df, windows)
    horizon_summary = summarize_horizon_performance(core_daily_df)
    regime_summary = summarize_regime_performance(core_daily_df, bundle.calendar)
    resid_corr = compute_residual_correlations(core_daily_df)

    s81_names = [c.name for c in core_cfgs]
    chrono_standalone = chronological_oos_selection(core_fold_df, windows, s81_names)

    standalone_summary.to_csv(out_dir / "standalone_summary.csv", index=False)
    horizon_summary.to_csv(out_dir / "horizon_breakdown.csv", index=False)
    regime_summary.to_csv(out_dir / "regime_breakdown.csv", index=False)
    resid_corr.to_csv(out_dir / "residual_correlations.csv", index=False)
    chrono_standalone.to_csv(out_dir / "chrono_oos_standalone.csv", index=False)

    # 5. Small Preset Blend Comparison (only top 2 Stage 8.1 standalone models, w in {0.10, 0.20})
    top2_s81 = standalone_summary[standalone_summary["model"].isin(s81_names)]["model"].head(2).tolist()
    blend_fold_df, _ = preset_blend_comparison(core_daily_df, windows, top2_s81, preset_weights=(0.10, 0.20))
    blend_summary = aggregate_model_summary(
        pd.concat([core_fold_df[core_fold_df["model"] == "ref_stage52_hybrid"], blend_fold_df], ignore_index=True),
        windows,
    )
    s52_row = standalone_summary[standalone_summary["model"] == "ref_stage52_hybrid"].iloc[0]
    s52_sel = float(s52_row["selection_cliff"])
    s52_mature_zero = int(s52_row["mature_zero_days"])
    blend_summary["delta_sel_vs_s52"] = blend_summary["selection_cliff"] - s52_sel
    blend_summary["delta_mature_zero_vs_s52"] = blend_summary["mature_zero_days"] - s52_mature_zero
    blend_summary.to_csv(out_dir / "blend_summary.csv", index=False)

    all_blend_folds = pd.concat([core_fold_df, blend_fold_df], ignore_index=True)
    chrono_blend = chronological_oos_selection(all_blend_folds, windows, sorted(blend_fold_df["model"].unique().tolist()))
    chrono_blend.to_csv(out_dir / "chrono_oos_blend.csv", index=False)

    # 6. September 2014 Forecast & Read-Only Drift Risk Audit (ZERO reverse tuning)
    s52_sub_path = ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv"
    s52_sep = pd.read_csv(s52_sub_path, header=None, names=["report_date", "purchase", "redeem"])
    s52_sep["report_date"] = pd.to_datetime(s52_sep["report_date"].astype(str), format="%Y%m%d")

    sep_cutoff = pd.Timestamp("2014-08-31")
    sep_preds: dict[str, pd.DataFrame] = {}
    sep_audits: dict[str, dict[str, Any]] = {}
    for cfg in core_cfgs:
        sp, _ = forecast_fold_stage81(ctx, sep_cutoff, SUBMISSION_DATES, cfg)
        sep_preds[cfg.name] = sp
        aud, det = september_drift_audit(sp, s52_sep)
        sep_audits[cfg.name] = aud
        det.to_csv(out_dir / f"sep_audit_{cfg.name}.csv", index=False)

    # Audit top preset blend candidate
    best_blend_row = blend_summary[blend_summary["model"] != "ref_stage52_hybrid"].iloc[0]
    best_blend_name = str(best_blend_row["model"])
    parts = best_blend_name.split("_")
    w_val = int(parts[-1][1:]) / 100.0
    mode_val = "both" if parts[-2] == "both" else f"{parts[-3]}_{parts[-2]}"
    base_mname = best_blend_name.replace("blend_", "").replace(f"_{mode_val}_w{int(round(w_val * 100)):02d}", "")
    wp = w_val if mode_val == "both" else 0.0
    wr = w_val
    best_blend_sep = pd.DataFrame({
        "report_date": SUBMISSION_DATES,
        "purchase": (1.0 - wp) * s52_sep["purchase"].to_numpy() + wp * sep_preds[base_mname]["purchase"].to_numpy(),
        "redeem": (1.0 - wr) * s52_sep["redeem"].to_numpy() + wr * sep_preds[base_mname]["redeem"].to_numpy(),
    })
    best_blend_audit, best_blend_det = september_drift_audit(best_blend_sep, s52_sep)
    sep_audits[best_blend_name] = best_blend_audit
    best_blend_det.to_csv(out_dir / f"sep_audit_{best_blend_name}.csv", index=False)

    # 7. Strict Acceptance Gate
    best_s81_row = standalone_summary[standalone_summary["model"].isin([c.name for c in core_cfgs if c.name != "s8_tweedie_base"])].iloc[0]
    best_s81_name = str(best_s81_row["model"])
    s8_base_row = standalone_summary[standalone_summary["model"] == "s8_tweedie_base"].iloc[0]

    best_s81_delta_s52 = float(best_s81_row["selection_cliff"] - s52_sel)
    best_s81_delta_s8 = float(best_s81_row["selection_cliff"] - float(s8_base_row["selection_cliff"]))
    chrono_s81_pre = float(chrono_standalone.loc[~chrono_standalone["is_reused_august"], "delta_vs_benchmark"].mean())
    chrono_s81_all = float(chrono_standalone["delta_vs_benchmark"].mean())

    best_blend_delta_s52 = float(best_blend_row["delta_sel_vs_s52"])
    best_blend_delta_zero = int(best_blend_row["delta_mature_zero_vs_s52"])
    chrono_bl_pre = float(chrono_blend.loc[~chrono_blend["is_reused_august"], "delta_vs_benchmark"].mean())
    chrono_bl_all = float(chrono_blend["delta_vs_benchmark"].mean())

    # Require genuine improvement over BOTH Stage 5.2 AND original Stage 8 (bias/drift), plus clean Sep audit
    standalone_qualifies = (
        best_s81_delta_s52 > 0.5
        and best_s81_delta_s8 > 0.0
        and chrono_s81_pre > 0.0
        and int(best_s81_row["mature_zero_days"] - s52_mature_zero) <= 0
        and sep_audits[best_s81_name]["passes_drift_risk_audit"]
    )
    blend_qualifies = (
        best_blend_delta_s52 > 0.5
        and float(best_blend_row["selection_cliff"]) > 156.254607  # must strictly beat failed Stage 8 online blend
        and float(best_blend_row["aug_reused_cliff"]) >= float(s52_row["aug_reused_cliff"])
        and chrono_bl_pre > 0.0
        and chrono_bl_all > 0.0
        and best_blend_delta_zero <= 0
        and best_blend_audit["passes_drift_risk_audit"]
        and base_mname != "s8_tweedie_base"
    )

    challenger_path = None
    challenger_sha = None
    if standalone_qualifies:
        decision = "promote_stage81_standalone_challenger"
        recommended_model = best_s81_name
        challenger_path = SUB_DIR / f"recommended_{best_s81_name}.csv"
        write_submission(sep_preds[best_s81_name], challenger_path, s52_sub_path)
        challenger_sha = sha256_file(challenger_path)
    elif blend_qualifies:
        decision = "promote_stage81_blend_challenger"
        recommended_model = best_blend_name
        challenger_path = SUB_DIR / f"recommended_{best_blend_name}.csv"
        write_submission(best_blend_sep, challenger_path, s52_sub_path)
        challenger_sha = sha256_file(challenger_path)
    else:
        decision = "retain_stage52_champion"
        recommended_model = "ref_stage52_hybrid"

    peak_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    payload = {
        "decision": decision,
        "recommended_model": recommended_model,
        "challenger_csv_path": str(challenger_path.relative_to(ROOT)) if challenger_path else None,
        "challenger_csv_sha256": challenger_sha,
        "verified_online_benchmarks": {
            "stage52_hybrid": 141.0157,
            "stage71_p_only_itransformer_w10": 140.8667,
            "stage8_blend_tweedie_both_w25": 139.0858,
        },
        "best_stage81_standalone": {
            "model": best_s81_name,
            "selection_cliff": float(best_s81_row["selection_cliff"]),
            "delta_vs_s52": best_s81_delta_s52,
            "delta_vs_s8_base": best_s81_delta_s8,
            "aug_reused_cliff": float(best_s81_row["aug_reused_cliff"]),
            "mature_zero_days": int(best_s81_row["mature_zero_days"]),
            "chrono_oos_pre_aug_mean_delta": chrono_s81_pre,
            "chrono_oos_all_mean_delta": chrono_s81_all,
            "qualifies": bool(standalone_qualifies),
        },
        "best_preset_blend": {
            "model": best_blend_name,
            "base_stage81_model": base_mname,
            "selection_cliff": float(best_blend_row["selection_cliff"]),
            "delta_vs_s52": best_blend_delta_s52,
            "aug_reused_cliff": float(best_blend_row["aug_reused_cliff"]),
            "mature_zero_days": int(best_blend_row["mature_zero_days"]),
            "delta_mature_zero_vs_s52": best_blend_delta_zero,
            "chrono_oos_pre_aug_mean_delta": chrono_bl_pre,
            "chrono_oos_all_mean_delta": chrono_bl_all,
            "qualifies": bool(blend_qualifies),
        },
        "september_drift_audits": sep_audits,
        "compute_cost": {
            "total_elapsed_seconds": round(time.time() - t_start, 2),
            "peak_rss_mb": round(peak_mem / 1e6, 2),
        },
    }
    (out_dir / "decision_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE 8.1 COMPLETE ===", flush=True)
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 8.1 Tweedie optimization & micro-macro experiments.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    run_stage81(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
