"""Reproduce Roge-hyj v105 (167.3019) via exact expert-rule replay and end-to-end reconstruction.

Usage:
    python3 -m experiments.rog_v105
    python3 -m experiments.rog_v105 --reference-v105 /path/to/v105_restore_22_purchase.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.evaluation import build_folds
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.models.rog_v105 import (
    EXPERT_RULE_STEPS,
    MILESTONE_END_STEP,
    MILESTONE_SHA256_PREFIXES,
    RogV40AEndToEndModel,
    RogV40AEnsembleConfig,
    SUBMISSION_DATES_INT,
    apply_expert_rules,
    canonical_csv_sha256,
    compute_proxy_metrics,
    get_frozen_v40a_base,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EDA_DAILY = ROOT / "results/eda/daily_activity.csv"
DEFAULT_CAHE_CSV = ROOT / "results/submissions/cahe_purchase_huber/cahe_cp_huber_201409_NO-GO.csv"
DEFAULT_SUBMISSION_DIR = ROOT / "results/submissions/rog_v105"
DEFAULT_METRICS_DIR = ROOT / "results/metrics/rog_v105"

SEPTEMBER_DATES = pd.date_range("2014-09-01", "2014-09-30")

VERIFIED_TIANCHI_SCORES: dict[str, float] = {
    "v53": 148.5329,
    "v56": 149.2324,
    "v58": 152.7669,
    "v60": 153.2967,
    "v71": 153.9821,
    "v73": 157.4080,
    "v93": 160.8975,
    "v94": 163.7188,
    "v100": 165.2303,
    "v103": 166.0424,
    "v105": 167.3019,
    "cahe_cp_huber": 158.6410,
}


def load_daily_history(daily_csv: Path = DEFAULT_EDA_DAILY) -> pd.DataFrame:
    """Load daily purchase/redeem totals (in fen) indexed by report_date."""
    df = pd.read_csv(daily_csv, usecols=["report_date", "purchase", "redeem"])
    df[DATE_COLUMN] = pd.to_datetime(df["report_date"])
    df = df.set_index(DATE_COLUMN).loc[:, list(TARGET_COLUMNS)].sort_index()
    return df


def write_tianchi_csv(frame: pd.DataFrame, output_path: Path) -> Path:
    """Write a 30-row headerless Tianchi submission CSV and validate its format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.loc[:, ["date", "purchase", "redeem"]].copy()
    out["date"] = out["date"].astype(int)
    out["purchase"] = np.rint(out["purchase"].to_numpy(dtype=float)).astype(np.int64)
    out["redeem"] = np.rint(out["redeem"].to_numpy(dtype=float)).astype(np.int64)
    out.to_csv(output_path, header=False, index=False, lineterminator="\n")
    validate_tianchi_csv(output_path)
    return output_path


def validate_tianchi_csv(csv_path: Path) -> None:
    """Strictly verify Tianchi format: 30 rows, 20140901-20140930, no header, nonnegative int fen."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) != 30:
        raise ValueError(f"{csv_path}: expected 30 rows, got {len(rows)}")
    for idx, (row, expected_date) in enumerate(zip(rows, SUBMISSION_DATES_INT)):
        if len(row) != 3:
            raise ValueError(f"{csv_path} row {idx}: expected 3 columns, got {len(row)}")
        if row[0] != str(expected_date):
            raise ValueError(f"{csv_path} row {idx}: expected date {expected_date}, got {row[0]}")
        if any(re.fullmatch(r"[0-9]+", val) is None for val in row[1:]):
            raise ValueError(f"{csv_path} row {idx}: purchase/redeem must be nonnegative integers, got {row[1:]}")


def run_rolling_backtest(daily: pd.DataFrame, config: RogV40AEnsembleConfig) -> pd.DataFrame:
    """Run 5-fold chronological rolling backtest (2014-04 through 2014-08)."""
    folds = build_folds("calendar-month")
    rows: list[dict[str, object]] = []
    for fold in folds:
        history = daily.loc[daily.index <= fold.cutoff]
        actual = daily.loc[fold.future_dates]
        model = RogV40AEndToEndModel(config).fit(history)
        components = model.predict_components(fold.future_dates)
        for model_name in ("stat_cal", "ridge", "lgbm", "rf", "ensemble"):
            metrics = compute_proxy_metrics(actual, components[model_name])
            rows.append({
                "fold": f"{fold.future_dates[0]:%Y-%m}",
                "role": fold.role,
                "cutoff": f"{fold.cutoff:%Y-%m-%d}",
                "days": len(fold.future_dates),
                "model": model_name,
                "weighted_mape": metrics["weighted_mape"],
                "purchase_mape": metrics["purchase_mape"],
                "redeem_mape": metrics["redeem_mape"],
                "purchase_wape": metrics["purchase_wape"],
                "redeem_wape": metrics["redeem_wape"],
                "purchase_bad_day_rate": metrics["purchase_bad_day_rate"],
                "redeem_bad_day_rate": metrics["redeem_bad_day_rate"],
                "exp_proxy_300": metrics["exp_proxy_300"],
                "lin_proxy_300": metrics["lin_proxy_300"],
            })
    return pd.DataFrame(rows)


def run_rule_ablation(base_v40a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run cumulative milestone replay and leave-one-rule-out ablation on frozen v40a."""
    full_v105 = apply_expert_rules(base_v40a, up_to_step=16)

    # 1. Cumulative milestones
    milestone_rows = []
    prev_df = None
    for milestone in ("v40a", "v53", "v56", "v58", "v60", "v71", "v73", "v93", "v94", "v100", "v103", "v105"):
        if milestone == "v93":
            cur_df = apply_expert_rules(base_v40a, up_to_step=13, stop_after_v93=True)
            step_end = 13
        else:
            step_end = MILESTONE_END_STEP[milestone]
            cur_df = apply_expert_rules(base_v40a, up_to_step=step_end)
        sha_prefix = canonical_csv_sha256(cur_df)[:16]
        expected_prefix = MILESTONE_SHA256_PREFIXES.get(milestone)
        changed_days = 0 if prev_df is None else int(
            ((cur_df["purchase"] != prev_df["purchase"]) | (cur_df["redeem"] != prev_df["redeem"])).sum()
        )
        p_delta = 0 if prev_df is None else int(cur_df["purchase"].sum() - prev_df["purchase"].sum())
        r_delta = 0 if prev_df is None else int(cur_df["redeem"].sum() - prev_df["redeem"].sum())
        milestone_rows.append({
            "milestone": milestone,
            "up_to_step": step_end,
            "purchase_sum": int(cur_df["purchase"].sum()),
            "redeem_sum": int(cur_df["redeem"].sum()),
            "delta_purchase_sum": p_delta,
            "delta_redeem_sum": r_delta,
            "changed_days_vs_prev": changed_days,
            "sha256_prefix": sha_prefix,
            "matches_ref_sha256": sha_prefix == expected_prefix,
            "verified_tianchi_score": VERIFIED_TIANCHI_SCORES.get(milestone),
        })
        prev_df = cur_df

    # 2. Leave-one-step-out ablation relative to v105
    loo_rows = []
    for meta in EXPERT_RULE_STEPS:
        ablated = apply_expert_rules(base_v40a, up_to_step=16, skip_steps=(meta.step,))
        p_diff = ablated["purchase"] - full_v105["purchase"]
        r_diff = ablated["redeem"] - full_v105["redeem"]
        changed = int(((p_diff != 0) | (r_diff != 0)).sum())
        p_rel = float((p_diff.abs() / full_v105["purchase"]).mean())
        r_rel = float((r_diff.abs() / full_v105["redeem"]).mean())
        loo_rows.append({
            "skipped_step": meta.step,
            "milestone": meta.milestone,
            "rule_name": meta.name,
            "conserves_sum": meta.conserves_sum,
            "changed_days": changed,
            "mean_abs_rel_diff_p": p_rel,
            "mean_abs_rel_diff_r": r_rel,
            "weighted_rel_diff": 0.45 * p_rel + 0.55 * r_rel,
            "max_abs_diff_p": int(p_diff.abs().max()),
            "max_abs_diff_r": int(r_diff.abs().max()),
            "net_sum_diff_p": int(p_diff.sum()),
            "net_sum_diff_r": int(r_diff.sum()),
        })

    return pd.DataFrame(milestone_rows), pd.DataFrame(loo_rows)


def _pairwise_diff_metrics(cand: pd.DataFrame, ref: pd.DataFrame, cand_name: str, ref_name: str) -> dict[str, object]:
    m = cand.merge(ref, on="date", suffixes=("_cand", "_ref"))
    p_rel = np.abs(m["purchase_cand"] - m["purchase_ref"]) / np.maximum(m["purchase_ref"], 1)
    r_rel = np.abs(m["redeem_cand"] - m["redeem_ref"]) / np.maximum(m["redeem_ref"], 1)
    return {
        "candidate": cand_name,
        "reference": ref_name,
        "purchase_mape_vs_ref": float(p_rel.mean()),
        "redeem_mape_vs_ref": float(r_rel.mean()),
        "weighted_mape_vs_ref": float(0.45 * p_rel.mean() + 0.55 * r_rel.mean()),
        "purchase_median_rel_diff": float(p_rel.median()),
        "redeem_median_rel_diff": float(r_rel.median()),
        "purchase_max_rel_diff": float(p_rel.max()),
        "redeem_max_rel_diff": float(r_rel.max()),
        "purchase_sum_ratio": float(m["purchase_cand"].sum() / m["purchase_ref"].sum()),
        "redeem_sum_ratio": float(m["redeem_cand"].sum() / m["redeem_ref"].sum()),
        "exact_match_cells": int(
            (m["purchase_cand"] == m["purchase_ref"]).sum() + (m["redeem_cand"] == m["redeem_ref"]).sum()
        ),
    }


def _to_int_sub_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if DATE_COLUMN in out.columns:
        dates = pd.to_datetime(out[DATE_COLUMN])
    else:
        dates = pd.DatetimeIndex(out.index)
    return pd.DataFrame({
        "date": dates.strftime("%Y%m%d").astype(int),
        "purchase": np.rint(out["purchase"].to_numpy(dtype=float)).astype(np.int64),
        "redeem": np.rint(out["redeem"].to_numpy(dtype=float)).astype(np.int64),
    }).reset_index(drop=True)


def run_all(
    *,
    daily_csv: Path = DEFAULT_EDA_DAILY,
    cahe_csv: Path = DEFAULT_CAHE_CSV,
    reference_v105_csv: Path | None = None,
    submission_dir: Path = DEFAULT_SUBMISSION_DIR,
    metrics_dir: Path = DEFAULT_METRICS_DIR,
) -> dict[str, object]:
    """Execute exact reproduction, end-to-end reconstruction, rolling backtest, and ablations."""
    submission_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact reproduction from frozen v40a_moderate
    v40a_frozen = get_frozen_v40a_base()
    v105_exact = apply_expert_rules(v40a_frozen, up_to_step=16)
    exact_csv_path = write_tianchi_csv(v105_exact, submission_dir / "v105_exact.csv")
    exact_sha256 = canonical_csv_sha256(v105_exact)

    exact_ref_diff_cells = 0
    if reference_v105_csv is not None and reference_v105_csv.exists():
        ref_v105 = pd.read_csv(reference_v105_csv, header=None, names=["date", "purchase", "redeem"])
        merged_ref = v105_exact.merge(ref_v105, on="date", suffixes=("_exact", "_orig"))
        exact_ref_diff_cells = int(
            (merged_ref["purchase_exact"] != merged_ref["purchase_orig"]).sum()
            + (merged_ref["redeem_exact"] != merged_ref["redeem_orig"]).sum()
        )
        if exact_ref_diff_cells != 0:
            raise AssertionError(f"v105_exact differed from original v105 on {exact_ref_diff_cells} cells")

    # 2. End-to-end reconstruction from daily historical flows
    daily = load_daily_history(daily_csv)
    config = RogV40AEnsembleConfig()
    full_model = RogV40AEndToEndModel(config).fit(daily)
    sep_components = full_model.predict_components(SEPTEMBER_DATES)

    v40a_e2e_raw = _to_int_sub_df(sep_components["ensemble_raw"])
    v40a_e2e = _to_int_sub_df(sep_components["ensemble"])
    v105_e2e = apply_expert_rules(v40a_e2e, up_to_step=16)
    e2e_csv_path = write_tianchi_csv(v105_e2e, submission_dir / "v105_end_to_end.csv")
    e2e_sha256 = canonical_csv_sha256(v105_e2e)

    # 3. 5-fold historical rolling backtest (2014-04 through 2014-08)
    backtest_df = run_rolling_backtest(daily, config)
    backtest_df.to_csv(metrics_dir / "rolling_backtest.csv", index=False)

    # 4. Ablation studies
    milestones_df, loo_df = run_rule_ablation(v40a_frozen)
    milestones_df.to_csv(metrics_dir / "ablation_milestones.csv", index=False)
    loo_df.to_csv(metrics_dir / "ablation_leave_one_rule_out.csv", index=False)

    # End-to-end September component comparison against frozen v40a and v105_exact
    comp_rows = []
    for name in ("stat_cal", "ridge", "lgbm", "rf", "ensemble_raw", "ensemble"):
        cand = _to_int_sub_df(sep_components[name])
        comp_rows.append(_pairwise_diff_metrics(cand, v40a_frozen, f"e2e_{name}", "v40a_moderate"))
    comp_rows.append(_pairwise_diff_metrics(v105_e2e, v105_exact, "v105_end_to_end", "v105_exact"))
    comp_rows.append(_pairwise_diff_metrics(v105_exact, v40a_frozen, "v105_exact", "v40a_moderate"))

    cahe_df = None
    if cahe_csv.exists():
        cahe_df = pd.read_csv(cahe_csv, header=None, names=["date", "purchase", "redeem"])
        comp_rows.append(_pairwise_diff_metrics(v105_exact, cahe_df, "v105_exact", "cahe_cp_huber"))
        comp_rows.append(_pairwise_diff_metrics(v105_e2e, cahe_df, "v105_end_to_end", "cahe_cp_huber"))
        comp_rows.append(_pairwise_diff_metrics(v40a_frozen, cahe_df, "v40a_moderate", "cahe_cp_huber"))

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(metrics_dir / "september_comparison.csv", index=False)

    # Daily September side-by-side table
    daily_sep = v40a_frozen.rename(columns={"purchase": "v40a_p", "redeem": "v40a_r"})
    daily_sep = daily_sep.merge(
        v105_exact.rename(columns={"purchase": "v105_exact_p", "redeem": "v105_exact_r"}), on="date"
    ).merge(
        v40a_e2e.rename(columns={"purchase": "v40a_e2e_p", "redeem": "v40a_e2e_r"}), on="date"
    ).merge(
        v105_e2e.rename(columns={"purchase": "v105_e2e_p", "redeem": "v105_e2e_r"}), on="date"
    )
    if cahe_df is not None:
        daily_sep = daily_sep.merge(
            cahe_df.rename(columns={"purchase": "cahe_p", "redeem": "cahe_r"}), on="date"
        )
    daily_sep.to_csv(metrics_dir / "september_daily_comparison.csv", index=False)

    # Summary JSON
    dev = backtest_df[backtest_df["role"] == "selection"]
    holdout = backtest_df[backtest_df["role"] == "holdout"]
    summary = {
        "exact_reproduction": {
            "output_csv": str(exact_csv_path.relative_to(ROOT) if exact_csv_path.is_relative_to(ROOT) else exact_csv_path),
            "sha256": exact_sha256,
            "matches_builtin_v105_sha256": exact_sha256[:16] == MILESTONE_SHA256_PREFIXES["v105"],
            "external_ref_diff_cells": exact_ref_diff_cells,
            "purchase_sum": int(v105_exact["purchase"].sum()),
            "redeem_sum": int(v105_exact["redeem"].sum()),
            "verified_tianchi_score": VERIFIED_TIANCHI_SCORES["v105"],
        },
        "end_to_end_reproduction": {
            "output_csv": str(e2e_csv_path.relative_to(ROOT) if e2e_csv_path.is_relative_to(ROOT) else e2e_csv_path),
            "sha256": e2e_sha256,
            "purchase_sum": int(v105_e2e["purchase"].sum()),
            "redeem_sum": int(v105_e2e["redeem"].sum()),
        },
        "rolling_backtest_summary": {
            model_name: {
                "dev_4fold_weighted_mape": float(dev.loc[dev["model"] == model_name, "weighted_mape"].mean()),
                "dev_4fold_exp_proxy_300": float(dev.loc[dev["model"] == model_name, "exp_proxy_300"].mean()),
                "aug_holdout_weighted_mape": float(holdout.loc[holdout["model"] == model_name, "weighted_mape"].iloc[0]),
                "aug_holdout_exp_proxy_300": float(holdout.loc[holdout["model"] == model_name, "exp_proxy_300"].iloc[0]),
                "aug_holdout_lin_proxy_300": float(holdout.loc[holdout["model"] == model_name, "lin_proxy_300"].iloc[0]),
            }
            for model_name in ("stat_cal", "ridge", "lgbm", "rf", "ensemble")
        },
        "september_pairwise_summary": comp_rows,
    }
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Roge-hyj v105 (167.3019) solution")
    parser.add_argument("--daily-csv", type=Path, default=DEFAULT_EDA_DAILY)
    parser.add_argument("--cahe-csv", type=Path, default=DEFAULT_CAHE_CSV)
    parser.add_argument("--reference-v105", type=Path, default=None)
    parser.add_argument("--submission-dir", type=Path, default=DEFAULT_SUBMISSION_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    args = parser.parse_args()

    summary = run_all(
        daily_csv=args.daily_csv,
        cahe_csv=args.cahe_csv,
        reference_v105_csv=args.reference_v105,
        submission_dir=args.submission_dir,
        metrics_dir=args.metrics_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
