"""Redeem-focused Round 2 Experiment Runner (70% Redeem P0/P1 + Full CAHE-CP-Huber Alignment).

Evaluates all 6 new Redeem mechanisms (R1-R6) + prior Round 2 winners on:
1. Primary Protocol: Full CAHE-CP-Huber 4-fold fixed 30-day windows (100% Codex PR #33 aligned).
2. Leave-One-Holiday-Out (LOHO) historical event validation across Qingming, Labor Day, Dragon Boat.
3. Supplementary 11-fold component-backbone check.
4. Generates final Round 2 September 2014 candidates (4 distinct Redeem-only + 1 Purchase-only).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from experiments.cahe_purchase_huber import EDA
from experiments.chuanyu_reconstructed import load_daily_series_from_eda
from experiments.stage4 import ROOT, cliff_points
from experiments.verify_cahe import DATES as SEP_DATES
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_HUBER_SEP_CSV
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_gemini_round2.protocol import (
    P_WEIGHT,
    R_WEIGHT,
    load_full_cahe_anchors,
    load_raw_tables,
    score_pair,
)
from src.models.highscore_gemini_round2.redeem_mechanisms import (
    predict_r1_three_tier_pot,
    predict_r2_channel_size_cross,
    predict_r3_balance_tier_hazard,
    predict_r4_freq_channel_cross,
    predict_r5_oos_reconciled_redeem,
    predict_r6_channel_event_pos_cal,
    run_loho_holiday_validation,
)
from src.models.highscore_gemini_round2.stock_flow_models import (
    predict_g1_stock_flow_turnover,
    predict_g2_state_space_ucm,
)
from src.models.highscore_gemini_round2.user_behavior_models import predict_e3_whale_separation


def _write_submission_preserving_frozen(
    out_path: Path,
    base_csv: Path,
    pred_p: np.ndarray | None,
    pred_r: np.ndarray | None,
) -> None:
    lines = base_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 30
    out_lines = []
    for i, line in enumerate(lines):
        d_str, p_str, r_str = line.split(",")
        new_p = f"{int(round(float(pred_p[i])))}" if pred_p is not None else p_str
        new_r = f"{int(round(float(pred_r[i])))}" if pred_r is not None else r_str
        out_lines.append(f"{d_str},{new_p},{new_r}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")


def run_redeem_round2(raw_dir: Path, metrics_dir: Path, subs_dir: Path) -> None:
    t0 = time.time()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    subs_dir.mkdir(parents=True, exist_ok=True)

    daily = load_daily_series_from_eda(EDA)
    ub, interest, _ = load_raw_tables(raw_dir)
    anchors = load_full_cahe_anchors()

    # 1. P1 Leave-One-Holiday-Out (LOHO) event validation
    print("=== P1: Leave-One-Holiday-Out (LOHO) Redeem Event Validation ===")
    loho_df = run_loho_holiday_validation(ub)
    loho_df.to_csv(metrics_dir / "loho_holiday_validation.csv", index=False)
    loho_sum = loho_df.groupby("bucket")[["base_err", "cal_err"]].mean()
    loho_sum["err_reduction"] = loho_sum["base_err"] - loho_sum["cal_err"]
    print(loho_sum.round(4).to_string())
    print(f"Overall LOHO MAPE: base={loho_df['base_err'].mean():.4f} -> cal={loho_df['cal_err'].mean():.4f}")

    # 2. Primary Protocol: Full CAHE-CP-Huber 4-fold fixed 30-day evaluation
    print("\n=== P0: Full CAHE-CP-Huber 4-Fold Fixed 30-Day Redeem Evaluation ===")
    fold_rows: List[dict] = []
    daily_rows: List[dict] = []

    for fold, anc in anchors.items():
        top_p = anc.cahe_huber_p.to_numpy(dtype=float)
        top_r = anc.cahe_r.to_numpy(dtype=float)
        act_p = anc.actual_p.to_numpy(dtype=float)
        act_r = anc.actual_r.to_numpy(dtype=float)

        r1 = predict_r1_three_tier_pot(ub, anc.cutoff, anc.dates)
        r2_dict = predict_r2_channel_size_cross(ub, anc.cutoff, anc.dates)
        r2 = r2_dict["total_redeem"]
        r3 = predict_r3_balance_tier_hazard(ub, anc.cutoff, anc.dates)
        r4 = predict_r4_freq_channel_cross(ub, anc.cutoff, anc.dates)
        r5 = predict_r5_oos_reconciled_redeem(ub, anc.cutoff, anc.dates, top_r)
        r6 = predict_r6_channel_event_pos_cal(ub, anc.cutoff, anc.dates, base_r_channels=r2_dict)
        e3_10k = predict_e3_whale_separation(ub, anc.cutoff, anc.dates, threshold_fen=1_000_000)[R_COL].to_numpy(dtype=float)
        g1_r = predict_g1_stock_flow_turnover(ub, interest, anc.cutoff, anc.dates)["total_redeem"]
        g2_p = predict_g2_state_space_ucm(daily, anc.cutoff, anc.dates)[P_COL].to_numpy(dtype=float)

        eval_map: Dict[str, tuple[str, np.ndarray, np.ndarray]] = {
            "anchor_full_cahe_cp_huber": ("anchor", top_p, top_r),
            "standalone_r1_three_tier_pot": ("standalone_r", top_p, r1),
            "standalone_r2_channel_size_cross": ("standalone_r", top_p, r2),
            "standalone_r3_balance_tier_hazard": ("standalone_r", top_p, r3),
            "standalone_r4_freq_channel_cross": ("standalone_r", top_p, r4),
            "standalone_r5_oos_reconciled": ("oos_reconcile_r", top_p, r5),
            "standalone_r6_channel_event_pos": ("standalone_r", top_p, r6),
            "standalone_e3_catfood10k": ("standalone_r", top_p, e3_10k),
            "standalone_g1_stock_flow": ("standalone_r", top_p, g1_r),
            "integ_P_g2_ucm25": ("integ_p", 0.75 * top_p + 0.25 * g2_p, top_r),
        }

        for rname, rvec in [
            ("r1_three_tier_pot", r1),
            ("r2_channel_size_cross", r2),
            ("r3_balance_tier_hazard", r3),
            ("r4_freq_channel_cross", r4),
            ("r6_channel_event_pos", r6),
            ("e3_catfood10k", e3_10k),
            ("g1_stock_flow", g1_r),
        ]:
            for w in (0.25, 0.50):
                wt = int(round(w * 100))
                eval_map[f"integ_R_{rname}_{wt}"] = ("integ_r", top_p, (1.0 - w) * top_r + w * rvec)

        # Cross-mechanism Redeem ensemble (OOS-diverse: TNE+WHC 40% + R1 3-tier POT 30% + R3 Balance-Tier Hazard 30%)
        eval_map["integ_R_ens_tne40_r1_30_r3_30"] = ("integ_r_ens", top_p, 0.40 * top_r + 0.30 * r1 + 0.30 * r3)
        eval_map["integ_R_ens_tne40_e310k_30_g1_30"] = ("integ_r_ens", top_p, 0.40 * top_r + 0.30 * e3_10k + 0.30 * g1_r)
        eval_map["integ_R_ens_tne40_r2cross_30_r3bal_30"] = ("integ_r_ens", top_p, 0.40 * top_r + 0.30 * r2 + 0.30 * r3)

        for mname, (fam, pp, rr) in eval_map.items():
            sc = score_pair(act_p, pp, act_r, rr, ref_p=top_p, ref_r=top_r)
            fold_rows.append(
                {
                    "fold": fold,
                    "cutoff": anc.cutoff.strftime("%Y-%m-%d"),
                    "model": mname,
                    "family": fam,
                    "scope": "full_cahe_fixed30",
                    **sc,
                }
            )
            if fam in ("anchor", "oos_reconcile_r", "integ_r_ens", "integ_p") or mname.endswith("_50"):
                p_err = np.abs(pp - act_p) / act_p
                r_err = np.abs(rr - act_r) / act_r
                comp_day = P_WEIGHT * cliff_points(p_err) + R_WEIGHT * cliff_points(r_err)
                for i, dt in enumerate(anc.dates):
                    daily_rows.append(
                        {
                            "fold": fold,
                            "cutoff": anc.cutoff.strftime("%Y-%m-%d"),
                            "date": dt.strftime("%Y-%m-%d"),
                            "model": mname,
                            "family": fam,
                            "actual_p": float(act_p[i]),
                            "pred_p": float(pp[i]),
                            "actual_r": float(act_r[i]),
                            "pred_r": float(rr[i]),
                            "p_err": float(p_err[i]),
                            "r_err": float(r_err[i]),
                            "comp_exp_day": float(comp_day[i]),
                        }
                    )

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(metrics_dir / "redeem_fixed30_folds.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(metrics_dir / "redeem_fixed30_daily.csv", index=False)

    sum_rows = []
    for (mname, fam), grp in folds_df.groupby(["model", "family"]):
        grp = grp.set_index("fold")
        aug = grp.loc["month_2014-08"]
        dev = grp.loc[["month_2014-06", "month_2014-07"]]
        sum_rows.append(
            {
                "model": mname,
                "family": fam,
                "comp_exp_4f": float(grp["comp_exp"].mean()),
                "delta_4f": float(grp["delta_comp_exp"].mean()),
                "delta_dev_67": float(dev["delta_comp_exp"].mean()),
                "comp_exp_aug": float(aug["comp_exp"]),
                "delta_aug": float(aug["delta_comp_exp"]),
                "delta_aug_no_max": float(aug["delta_no_max_day"]),
                "r_exp_4f": float(grp["r_exp"].mean()),
                "r_wape_4f": float(grp["r_wape"].mean()),
                "r_bias_4f": float(grp["r_bias"].mean()),
                "r_bad_4f": float(grp["r_bad"].mean()),
                "folds_beating_anchor": int((grp["delta_comp_exp"] > 0).sum()),
            }
        )
    sum_df = pd.DataFrame(sum_rows).sort_values("comp_exp_4f", ascending=False)
    sum_df.to_csv(metrics_dir / "redeem_fixed30_summary.csv", index=False)

    cols = ["model", "family", "comp_exp_4f", "delta_4f", "delta_dev_67", "comp_exp_aug", "delta_aug", "delta_aug_no_max", "r_exp_4f", "r_bias_4f", "folds_beating_anchor"]
    print(sum_df[cols].head(22).to_string(index=False))

    # 3. Generate September 2014 Redeem-Focused Candidates (4 Redeem-only + 1 Purchase-only)
    print("\n=== Generating Final Redeem-Focused September 2014 Candidates ===")
    sep_cut = pd.Timestamp("2014-08-31")
    sep_dates = pd.DatetimeIndex(SEP_DATES)
    base_sep = pd.read_csv(CAHE_HUBER_SEP_CSV, header=None, names=["date", "p", "r"])
    base_p = base_sep["p"].to_numpy(dtype=float)
    base_r = base_sep["r"].to_numpy(dtype=float)

    sep_r1 = predict_r1_three_tier_pot(ub, sep_cut, sep_dates)
    sep_r2_d = predict_r2_channel_size_cross(ub, sep_cut, sep_dates)
    sep_r2 = sep_r2_d["total_redeem"]
    sep_r3 = predict_r3_balance_tier_hazard(ub, sep_cut, sep_dates)
    sep_r4 = predict_r4_freq_channel_cross(ub, sep_cut, sep_dates)
    sep_r5 = predict_r5_oos_reconciled_redeem(ub, sep_cut, sep_dates, base_r)
    sep_r6 = predict_r6_channel_event_pos_cal(ub, sep_cut, sep_dates, base_r_channels=sep_r2_d)
    sep_e3_10k = predict_e3_whale_separation(ub, sep_cut, sep_dates, threshold_fen=1_000_000)[R_COL].to_numpy(dtype=float)
    sep_g1_r = predict_g1_stock_flow_turnover(ub, interest, sep_cut, sep_dates)["total_redeem"]
    sep_g2_p = predict_g2_state_space_ucm(daily, sep_cut, sep_dates)[P_COL].to_numpy(dtype=float)

    # Save diagnostic raw September predictions for all new redeem models
    pd.DataFrame(
        {
            "date": [d.strftime("%Y%m%d") for d in sep_dates],
            "base_r": base_r,
            "r1_three_tier_pot": sep_r1,
            "r2_channel_size_cross": sep_r2,
            "r3_balance_tier_hazard": sep_r3,
            "r4_freq_channel_cross": sep_r4,
            "r5_oos_reconciled": sep_r5,
            "r6_channel_event_pos": sep_r6,
            "e3_catfood10k": sep_e3_10k,
            "g1_stock_flow": sep_g1_r,
        }
    ).to_csv(metrics_dir / "redeem_september_all_models.csv", index=False)

    # Emit 5 final candidates under results/submissions/highscore_gemini_round2_redeem/
    # (4 distinct Redeem-only mechanisms keeping Purchase frozen + 1 Purchase-only UCM)
    cands = [
        ("redeem_cand1_e3_catfood10k_50.csv", None, 0.50 * base_r + 0.50 * sep_e3_10k),
        ("redeem_cand2_r3_balance_tier_hazard_50.csv", None, 0.50 * base_r + 0.50 * sep_r3),
        ("redeem_cand3_r2_channel_size_cross_50.csv", None, 0.50 * base_r + 0.50 * sep_r2),
        ("redeem_cand4_ens_tne40_e310k30_g1stock30.csv", None, 0.40 * base_r + 0.30 * sep_e3_10k + 0.30 * sep_g1_r),
        ("purchase_cand5_g2_ucm25_R_frozen.csv", 0.75 * base_p + 0.25 * sep_g2_p, None),
    ]
    comp_rows = [
        {
            "candidate": "baseline_cahe_cp_huber_158.6410",
            "p_mean_m": float(base_p.mean() / 1e8),
            "r_mean_m": float(base_r.mean() / 1e8),
            "r_sep08_hol3": float(base_r[7] / 1e8),
            "r_sep09_post1": float(base_r[8] / 1e8),
            "r_sep28_makeup": float(base_r[27] / 1e8),
            "r_sep30_pre": float(base_r[29] / 1e8),
            "max_p_diff_pct": 0.0,
            "max_r_diff_pct": 0.0,
        }
    ]
    for fname, cp, cr in cands:
        _write_submission_preserving_frozen(subs_dir / fname, CAHE_HUBER_SEP_CSV, cp, cr)
        ep = cp if cp is not None else base_p
        er = cr if cr is not None else base_r
        comp_rows.append(
            {
                "candidate": fname,
                "p_mean_m": float(ep.mean() / 1e8),
                "r_mean_m": float(er.mean() / 1e8),
                "r_sep08_hol3": float(er[7] / 1e8),
                "r_sep09_post1": float(er[8] / 1e8),
                "r_sep28_makeup": float(er[27] / 1e8),
                "r_sep30_pre": float(er[29] / 1e8),
                "max_p_diff_pct": float(np.max(np.abs(ep - base_p) / base_p) * 100.0),
                "max_r_diff_pct": float(np.max(np.abs(er - base_r) / base_r) * 100.0),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(metrics_dir / "redeem_september_comparison.csv", index=False)
    print(comp_df.to_string(index=False))

    meta = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_evaluated_models": int(len(sum_df)),
        "loho_base_mape": round(float(loho_df["base_err"].mean()), 4),
        "loho_cal_mape": round(float(loho_df["cal_err"].mean()), 4),
        "candidates": [c[0] for c in cands],
    }
    (metrics_dir / "redeem_run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted Redeem-Focused Round 2 in {meta['elapsed_seconds']}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("/tmp/raw_tianchi"))
    parser.add_argument("--metrics-dir", type=Path, default=ROOT / "results/metrics/highscore_gemini_round2")
    parser.add_argument("--subs-dir", type=Path, default=ROOT / "results/submissions/highscore_gemini_round2_redeem")
    args = parser.parse_args()
    run_redeem_round2(args.raw_dir, args.metrics_dir, args.subs_dir)


if __name__ == "__main__":
    main()
