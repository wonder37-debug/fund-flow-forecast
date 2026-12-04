"""Reproduce and evaluate ChuanyuXue reconstructed OLS (real online LB 143.5028).

Runs the unified 11-fold backtest (4 monthly + 7 weekly rolling windows, strictly
<= cutoff zero-leakage), compares against Stage 5.2 Hybrid and prior benchmarks,
generates `results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv`,
and verifies bit-exact SHA256 match against the official 143.5028 submission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.models.chuanyu_reconstructed import (
    PURCHASE_FEATURES_19,
    PURCHASE_FEATURES_24,
    REDEEM_FEATURES_19,
    ChuanyuConfig,
    P_COL,
    R_COL,
    predict_chuanyu_window,
)

OFFICIAL_SHA256 = "290b8060129fc008c6371bb2bbe3f76083fe0337d245bb475e6838c4c368803e"
OUT_DIR = ROOT / "results/metrics/chuanyu_reconstructed"
SUB_DIR = ROOT / "results/submissions/chuanyu_reconstructed"


def load_daily_series(raw_dir: Path) -> pd.DataFrame:
    """Aggregate daily purchase/redeem totals from raw user_balance_table.csv."""
    bal_path = raw_dir / "user_balance_table.csv"
    df = (
        pd.read_csv(bal_path, usecols=["report_date", P_COL, R_COL])
        .groupby("report_date", as_index=True)
        .sum()
    )
    df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
    return df.sort_index()


def evaluate_variants(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run unified 11-fold backtest for ChuanyuXue variants and load fixed references."""
    variants = [
        ChuanyuConfig(
            name="chuanyu_reconstructed",
            feature_start="2014-03-31",
            train_start="2014-04-01",
            purchase_features=tuple(PURCHASE_FEATURES_24),
            redeem_features=tuple(REDEEM_FEATURES_19),
        ),
        ChuanyuConfig(
            name="chuanyu_p19",
            feature_start="2014-03-31",
            train_start="2014-04-01",
            purchase_features=tuple(PURCHASE_FEATURES_19),
            redeem_features=tuple(REDEEM_FEATURES_19),
        ),
        ChuanyuConfig(
            name="chuanyu_start_mar01",
            feature_start="2014-03-01",
            train_start="2014-04-01",
            purchase_features=tuple(PURCHASE_FEATURES_24),
            redeem_features=tuple(REDEEM_FEATURES_19),
        ),
    ]

    windows = fold_windows()
    fold_rows: list[dict] = []
    daily_rows: list[pd.DataFrame] = []

    for cfg in variants:
        for fold_name, (kind, pred_dates) in windows.items():
            cutoff = pred_dates[0] - pd.Timedelta(days=1)
            pred_df = predict_chuanyu_window(
                daily_df, cutoff=cutoff, pred_dates=pred_dates, config=cfg
            )
            actual = daily_df.loc[pred_dates, [P_COL, R_COL]].to_numpy(dtype=float)
            preds = pred_df[[P_COL, R_COL]].to_numpy(dtype=float)

            metrics = summarize_fold(actual, preds)
            ep = np.abs(preds[:, 0] - actual[:, 0]) / np.maximum(actual[:, 0], 1.0)
            er = np.abs(preds[:, 1] - actual[:, 1]) / np.maximum(actual[:, 1], 1.0)
            fold_rows.append(
                {
                    "model": cfg.name,
                    "fold": fold_name,
                    "kind": kind,
                    "train_end": str(cutoff.date()),
                    "test_start": str(pred_dates[0].date()),
                    "test_end": str(pred_dates[-1].date()),
                    "zero_p_days": int((ep >= 0.3).sum()),
                    "zero_r_days": int((er >= 0.3).sum()),
                    "zero_total_days": int((ep >= 0.3).sum() + (er >= 0.3).sum()),
                    "purchase_mape": float(ep.mean()),
                    "redeem_mape": float(er.mean()),
                    **metrics,
                }
            )
            daily_rows.append(
                pd.DataFrame(
                    {
                        "model": cfg.name,
                        "fold": fold_name,
                        "kind": kind,
                        "report_date": pred_dates.strftime("%Y-%m-%d"),
                        "purchase_actual": actual[:, 0],
                        "redeem_actual": actual[:, 1],
                        "purchase": preds[:, 0],
                        "redeem": preds[:, 1],
                    }
                )
            )

    # Append fixed reference models from Stage 7.1 / Stage A for direct 11-fold comparison
    s71_fm = pd.read_csv(ROOT / "results/metrics/stage71/fold_metrics.csv")
    s52_fm = s71_fm[s71_fm["model"] == "champion_stage52"].copy()
    s52_fm["model"] = "ref_stage52_hybrid"

    sa_fm = pd.read_csv(ROOT / "results/metrics/ledger_bottom_up/fold_metrics.csv")
    ref_list = [s52_fm]
    for src_name, alias in [
        ("m2e_accounting_cohorts_turnover", "ref_ledger_m2e"),
        ("ref_itransformer", "ref_itransformer"),
        ("ref_gemini_v1", "ref_gemini_v1"),
    ]:
        sub = sa_fm[sa_fm["model"] == src_name].copy()
        if not sub.empty:
            sub["model"] = alias
            ref_list.append(sub)

    fold_df = pd.concat([pd.DataFrame(fold_rows)] + ref_list, ignore_index=True)
    daily_df_out = pd.concat(daily_rows, ignore_index=True)

    # Summarize using the exact repository selection protocol (<= 2014-07-31 mature folds)
    mature_months = {"month_2014-05", "month_2014-06", "month_2014-07"}
    mature_weeks = {"weekly_2014-06-21", "weekly_2014-06-28"}
    sum_rows = []
    for model, grp in fold_df.groupby("model"):
        m_grp = grp[grp["fold"].str.startswith("month_")]
        w_grp = grp[grp["fold"].str.startswith("weekly_")]
        mat_m = grp[grp["fold"].isin(mature_months)]
        mat_w = grp[grp["fold"].isin(mature_weeks)]
        sel_cliff = 0.5 * float(mat_m["cliff"].mean()) + 0.5 * float(mat_w["cliff"].mean())
        sel_p = 0.5 * float(mat_m["purchase_cliff"].mean()) + 0.5 * float(mat_w["purchase_cliff"].mean())
        sel_r = 0.5 * float(mat_m["redeem_cliff"].mean()) + 0.5 * float(mat_w["redeem_cliff"].mean())
        aug_m = float(grp.loc[grp["fold"] == "month_2014-08", "cliff"].iloc[0])
        aug_w = float(grp.loc[grp["fold"] == "weekly_2014-08-02", "cliff"].iloc[0])
        zero_total = int(grp["zero_total_days"].sum()) if "zero_total_days" in grp and grp["zero_total_days"].notna().all() else -1
        sum_rows.append(
            {
                "model": model,
                "selection_cliff": sel_cliff,
                "selection_p_cliff": sel_p,
                "selection_r_cliff": sel_r,
                "aug_month_cliff": aug_m,
                "aug_weekly_cliff": aug_w,
                "cliff_month_mean": float(m_grp["cliff"].mean()),
                "cliff_weekly_mean": float(w_grp["cliff"].mean()),
                "purchase_mape_11f": float(grp["purchase_mape"].mean()) if "purchase_mape" in grp and grp["purchase_mape"].notna().all() else np.nan,
                "redeem_mape_11f": float(grp["redeem_mape"].mean()) if "redeem_mape" in grp and grp["redeem_mape"].notna().all() else np.nan,
                "purchase_bias_11f": float(grp["purchase_bias"].mean()),
                "redeem_bias_11f": float(grp["redeem_bias"].mean()),
                "zero_total_days_11f": zero_total,
            }
        )

    summary_df = pd.DataFrame(sum_rows).sort_values("aug_month_cliff", ascending=False).reset_index(drop=True)
    return summary_df, fold_df, daily_df_out


def generate_september_submission(daily_df: pd.DataFrame, out_csv: Path) -> tuple[pd.DataFrame, str]:
    """Generate September 2014 submission and verify bit-exact match with 143.5028 CSV."""
    cfg = ChuanyuConfig(name="chuanyu_reconstructed")
    sep_dates = pd.date_range("2014-09-01", "2014-09-30")
    pred = predict_chuanyu_window(
        daily_df, cutoff="2014-08-31", pred_dates=sep_dates, config=cfg
    )
    out = pd.DataFrame(
        {
            "date": pred["report_date"].dt.strftime("%Y%m%d"),
            P_COL: pred[P_COL],
            R_COL: pred[R_COL],
        }
    )
    assert len(out) == 30 and np.isfinite(out[[P_COL, R_COL]]).all().all() and (out[[P_COL, R_COL]] >= 0).all().all()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, header=False)
    sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    return out, sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce and evaluate ChuanyuXue 143.5028 model.")
    parser.add_argument("--raw", type=Path, default=ROOT / "Purchase Redemption Data")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    daily_df = load_daily_series(args.raw)
    summary_df, fold_df, daily_bt = evaluate_variants(daily_df)

    sub_path = SUB_DIR / "chuanyu_reconstructed.csv"
    sep_df, sha = generate_september_submission(daily_df, sub_path)
    if sha != OFFICIAL_SHA256:
        raise RuntimeError(f"SHA256 mismatch! Got {sha}, expected {OFFICIAL_SHA256}")

    # Build September comparison table against Stage 5.2 Hybrid
    s52 = pd.read_csv(
        ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv",
        header=None,
        names=["date", "s52_purchase", "s52_redeem"],
    )
    comp = pd.DataFrame(
        {
            "report_date": pd.to_datetime(sep_df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d"),
            "chuanyu_purchase": sep_df[P_COL].to_numpy(dtype=float),
            "chuanyu_redeem": sep_df[R_COL].to_numpy(dtype=float),
            "stage52_purchase": s52["s52_purchase"].to_numpy(dtype=float),
            "stage52_redeem": s52["s52_redeem"].to_numpy(dtype=float),
        }
    )
    comp["purchase_diff_pct"] = (comp["chuanyu_purchase"] / comp["stage52_purchase"] - 1.0) * 100.0
    comp["redeem_diff_pct"] = (comp["chuanyu_redeem"] / comp["stage52_redeem"] - 1.0) * 100.0

    summary_df.to_csv(OUT_DIR / "summary.csv", index=False)
    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    daily_bt.to_csv(OUT_DIR / "daily_backtest.csv", index=False)
    comp.to_csv(OUT_DIR / "september_comparison.csv", index=False)

    repro = {
        "model": "chuanyu_reconstructed",
        "submission_path": "results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv",
        "submission_sha256": sha,
        "official_reference_sha256": OFFICIAL_SHA256,
        "exact_bit_match": sha == OFFICIAL_SHA256,
        "official_online_score": 143.5028,
        "sep_purchase_mean_yi": float(sep_df[P_COL].mean() / 1e8),
        "sep_redeem_mean_yi": float(sep_df[R_COL].mean() / 1e8),
        "sep_net_yi": float((sep_df[P_COL].sum() - sep_df[R_COL].sum()) / 1e8),
    }
    (OUT_DIR / "reproducibility.json").write_text(
        json.dumps(repro, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("Exact bit-for-bit SHA256 match verified:", sha)
    print("\n=== 11-FOLD EVALUATION SUMMARY ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
