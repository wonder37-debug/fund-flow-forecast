"""Round 2 Independent High-Score Research Runner (Directions D, E, F, G).

Evaluates:
1. Primary Protocol: Full CAHE-CP-Huber (with frozen neural pair + TNE+WHC) on the 4 fixed
   30-day windows (2014-05..08 first 30 days), 100% aligned with Codex PR #33.
2. Supplementary Protocol: 11-fold rolling backtest (4 natural months + 7 weekly 30-day windows),
   explicitly labeled as scope="component_backbone".
3. September 2014 candidate CSV generation (distinct mechanisms, exact frozen non-target preservation).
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
from experiments.stage4 import ROOT, cliff_points, fold_windows
from experiments.verify_cahe import DATES as SEP_DATES
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_HUBER_SEP_CSV
from src.models.cahe_purchase_huber import predict_purchase_pair
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_gemini_round2.channel_models import (
    PURCHASE_CHANNELS,
    REDEEM_CHANNELS,
    mint_shrink_reconcile,
    predict_d2_heterogeneous_6ch,
    predict_d2_tree_hybrid_6ch,
)
from src.models.highscore_gemini_round2.protocol import (
    P_WEIGHT,
    R_WEIGHT,
    load_full_cahe_anchors,
    load_raw_tables,
    score_pair,
)
from src.models.highscore_gemini_round2.stock_flow_models import (
    predict_g1_stock_flow_turnover,
    predict_g2_state_space_ucm,
)
from src.models.highscore_gemini_round2.user_behavior_models import (
    predict_e1_dynamic_cohorts,
    predict_e2_channel_hurdle,
    predict_e3_whale_separation,
)


def _compute_top_insample_resid(
    ch_daily: pd.DataFrame,
    hist_dates: pd.DatetimeIndex,
    cutoff: pd.Timestamp,
    col: str,
    as_purchase: bool,
) -> np.ndarray:
    """Strictly causal in-sample residuals for top-level aggregate model (for MinT covariance)."""
    from src.models.highscore_gemini_round2.channel_models import _fit_cp_huber_channel

    dummy_next = pd.DatetimeIndex([cutoff + pd.Timedelta(days=1)])
    _, insample = _fit_cp_huber_channel(ch_daily, col, cutoff, dummy_next, as_purchase=as_purchase)
    actual = ch_daily.loc[hist_dates, col].to_numpy(dtype=float)
    return actual - insample


def _run_all_models_for_window(
    ub: pd.DataFrame,
    interest: pd.DataFrame,
    daily: pd.DataFrame,
    cutoff: pd.Timestamp,
    dates: pd.DatetimeIndex,
    top_p: np.ndarray,
    top_r: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Run all Round 2 standalone & MinT-reconciled models for a single (cutoff, dates) window."""
    out: Dict[str, Dict[str, np.ndarray]] = {}

    # Direction D2 + F
    d2 = predict_d2_heterogeneous_6ch(ub, interest, cutoff, dates, apply_channel_holiday_shrink=False)
    out["d2_hetero_6ch"] = {"p": d2["total_purchase"], "r": d2["total_redeem"]}

    d2_f = predict_d2_heterogeneous_6ch(ub, interest, cutoff, dates, apply_channel_holiday_shrink=True)
    out["d2_hetero_6ch_f_event"] = {"p": d2_f["total_purchase"], "r": d2_f["total_redeem"]}

    d2_tree = predict_d2_tree_hybrid_6ch(ub, interest, cutoff, dates)
    out["d2_tree_hybrid_6ch"] = {"p": d2_tree["total_purchase"], "r": d2_tree["total_redeem"]}

    # Direction D3: MinT-Shrink hierarchical reconciliation combining Full CAHE-CP-Huber top + D2 bottom
    hist_dates = d2["hist_dates"]
    ch_daily = d2["ch_daily"]
    top_p_res = _compute_top_insample_resid(ch_daily, hist_dates, cutoff, "total_purchase_amt", as_purchase=True)
    top_r_res = _compute_top_insample_resid(ch_daily, hist_dates, cutoff, "total_redeem_amt", as_purchase=False)

    bot_p_preds = np.column_stack([d2[c] for c in PURCHASE_CHANNELS])
    bot_p_resids = np.column_stack([ch_daily.loc[hist_dates, c].to_numpy(dtype=float) - d2["insamples"][c] for c in PURCHASE_CHANNELS])
    rec_p_top, _ = mint_shrink_reconcile(top_p, bot_p_preds, top_p_res, bot_p_resids, shrinkage=0.6)

    bot_r_preds = np.column_stack([d2[c] for c in REDEEM_CHANNELS])
    bot_r_resids = np.column_stack([ch_daily.loc[hist_dates, c].to_numpy(dtype=float) - d2["insamples"][c] for c in REDEEM_CHANNELS])
    rec_r_top, _ = mint_shrink_reconcile(top_r, bot_r_preds, top_r_res, bot_r_resids, shrinkage=0.6)

    out["d3_mint_shrink_p_only"] = {"p": rec_p_top, "r": top_r.copy()}
    out["d3_mint_shrink_r_only"] = {"p": top_p.copy(), "r": rec_r_top}
    out["d3_mint_shrink_both"] = {"p": rec_p_top, "r": rec_r_top}

    # Direction E: User behavior & heavy-tail
    e1 = predict_e1_dynamic_cohorts(ub, cutoff, dates)
    out["e1_dynamic_cohorts"] = {"p": e1[P_COL].to_numpy(dtype=float), "r": e1[R_COL].to_numpy(dtype=float)}

    e2 = predict_e2_channel_hurdle(ub, interest, cutoff, dates)
    out["e2_channel_hurdle"] = {"p": e2["total_purchase"], "r": e2["total_redeem"]}

    e3_50k = predict_e3_whale_separation(ub, cutoff, dates, threshold_fen=5_000_000)
    out["e3_whale_split_50k"] = {"p": e3_50k[P_COL].to_numpy(dtype=float), "r": e3_50k[R_COL].to_numpy(dtype=float)}

    e3_10k = predict_e3_whale_separation(ub, cutoff, dates, threshold_fen=1_000_000)
    out["e3_catfood_10k_split"] = {"p": e3_10k[P_COL].to_numpy(dtype=float), "r": e3_10k[R_COL].to_numpy(dtype=float)}

    # Direction G: Stock-Flow Turnover & State-Space UCM
    g1 = predict_g1_stock_flow_turnover(ub, interest, cutoff, dates)
    out["g1_stock_flow_turnover"] = {"p": g1["total_purchase"], "r": g1["total_redeem"]}

    g2 = predict_g2_state_space_ucm(daily, cutoff, dates)
    out["g2_state_space_ucm"] = {"p": g2[P_COL].to_numpy(dtype=float), "r": g2[R_COL].to_numpy(dtype=float)}

    return out


def _build_integration_variants(
    top_p: np.ndarray,
    top_r: np.ndarray,
    models: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Construct single-target and joint integrations on top of FULL CAHE-CP-Huber."""
    integ: Dict[str, Dict[str, np.ndarray]] = {}
    # MinT-Shrink already integrates top + bottom natively
    integ["integ_P_d3_mint_shrink"] = models["d3_mint_shrink_p_only"]
    integ["integ_R_d3_mint_shrink"] = models["d3_mint_shrink_r_only"]
    integ["integ_both_d3_mint_shrink"] = models["d3_mint_shrink_both"]

    for name in [
        "d2_hetero_6ch",
        "d2_hetero_6ch_f_event",
        "d2_tree_hybrid_6ch",
        "e1_dynamic_cohorts",
        "e2_channel_hurdle",
        "e3_whale_split_50k",
        "e3_catfood_10k_split",
        "g1_stock_flow_turnover",
        "g2_state_space_ucm",
    ]:
        for w in (0.25, 0.50):
            w_tag = int(round(w * 100))
            integ[f"integ_P_{name}_{w_tag}"] = {
                "p": (1.0 - w) * top_p + w * models[name]["p"],
                "r": top_r.copy(),
            }
            integ[f"integ_R_{name}_{w_tag}"] = {
                "p": top_p.copy(),
                "r": (1.0 - w) * top_r + w * models[name]["r"],
            }

    # Joint mechanism combinations (orthogonal P + R mechanisms)
    integ["joint_P_g1stock50_R_d2hetero50"] = {
        "p": 0.50 * top_p + 0.50 * models["g1_stock_flow_turnover"]["p"],
        "r": 0.50 * top_r + 0.50 * models["d2_hetero_6ch"]["r"],
    }
    integ["joint_P_e2hurdle50_R_d2hetero50"] = {
        "p": 0.50 * top_p + 0.50 * models["e2_channel_hurdle"]["p"],
        "r": 0.50 * top_r + 0.50 * models["d2_hetero_6ch"]["r"],
    }
    integ["joint_P_d3mint_R_e3whale50k_50"] = {
        "p": models["d3_mint_shrink_p_only"]["p"],
        "r": 0.50 * top_r + 0.50 * models["e3_whale_split_50k"]["r"],
    }
    integ["joint_P_g2_ucm25_R_e3_catfood10k_50"] = {
        "p": 0.75 * top_p + 0.25 * models["g2_state_space_ucm"]["p"],
        "r": 0.50 * top_r + 0.50 * models["e3_catfood_10k_split"]["r"],
    }
    integ["joint_P_g2_ucm25_R_g1_stockflow50"] = {
        "p": 0.75 * top_p + 0.25 * models["g2_state_space_ucm"]["p"],
        "r": 0.50 * top_r + 0.50 * models["g1_stock_flow_turnover"]["r"],
    }
    return integ


def _write_submission_preserving_frozen(
    out_path: Path,
    base_csv: Path,
    pred_p: np.ndarray | None,
    pred_r: np.ndarray | None,
) -> None:
    """Write 30-row headerless CSV preserving non-target column byte-for-byte with frozen 158.6410 CSV."""
    lines = base_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 30, f"Expected 30 rows in {base_csv}, got {len(lines)}"
    out_lines = []
    for i, line in enumerate(lines):
        d_str, p_str, r_str = line.split(",")
        new_p = f"{int(round(float(pred_p[i])))}" if pred_p is not None else p_str
        new_r = f"{int(round(float(pred_r[i])))}" if pred_r is not None else r_str
        out_lines.append(f"{d_str},{new_p},{new_r}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")


def run_round2(raw_dir: Path, metrics_dir: Path, subs_dir: Path) -> None:
    t0 = time.time()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    subs_dir.mkdir(parents=True, exist_ok=True)

    daily = load_daily_series_from_eda(EDA)
    ub, interest, _ = load_raw_tables(raw_dir)
    anchors = load_full_cahe_anchors()

    fold_rows: List[dict] = []
    daily_rows: List[dict] = []

    print("=== Running Primary Protocol: FULL CAHE-CP-Huber on 4 Fixed 30-Day Windows ===")
    for fold, anc in anchors.items():
        top_p = anc.cahe_huber_p.to_numpy(dtype=float)
        top_r = anc.cahe_r.to_numpy(dtype=float)
        act_p = anc.actual_p.to_numpy(dtype=float)
        act_r = anc.actual_r.to_numpy(dtype=float)

        # Evaluate both frozen full anchors first
        base_models = {
            "anchor_full_cahe_ols": {"p": anc.cahe_ols_p.to_numpy(dtype=float), "r": top_r},
            "anchor_full_cahe_cp_huber": {"p": top_p, "r": top_r},
        }
        r2_models = _run_all_models_for_window(ub, interest, daily, anc.cutoff, anc.dates, top_p, top_r)
        integ_models = _build_integration_variants(top_p, top_r, r2_models)

        all_eval = {}
        for k, v in base_models.items():
            all_eval[(k, "full_cahe_anchor")] = v
        for k, v in r2_models.items():
            all_eval[(k, "standalone")] = v
        for k, v in integ_models.items():
            all_eval[(k, "full_cahe_integration")] = v

        for (mname, family), preds in all_eval.items():
            pp = preds["p"]
            rr = preds["r"]
            sc = score_pair(act_p, pp, act_r, rr, ref_p=top_p, ref_r=top_r)
            fold_rows.append(
                {
                    "fold": fold,
                    "cutoff": anc.cutoff.strftime("%Y-%m-%d"),
                    "model": mname,
                    "family": family,
                    "scope": "full_cahe_fixed30",
                    **sc,
                }
            )
            # Save daily rows for anchors, standalone models, and top integrations
            if family in ("full_cahe_anchor", "standalone") or mname.startswith(("integ_P_d3_", "integ_R_d3_", "integ_both_d3_", "joint_", "integ_R_e3_catfood_10k_split_50", "integ_P_g2_state_space_ucm_25", "integ_R_g1_stock_flow_turnover_50", "integ_R_e2_channel_hurdle_25")):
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
                            "family": family,
                            "scope": "full_cahe_fixed30",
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
    folds_df.to_csv(metrics_dir / "fixed30_folds.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(metrics_dir / "fixed30_daily.csv", index=False)

    # Aggregate 4-fold summary + Jun-Jul dev + Aug holdout
    summary_rows = []
    for (mname, family), grp in folds_df.groupby(["model", "family"]):
        grp = grp.set_index("fold")
        aug = grp.loc["month_2014-08"]
        dev = grp.loc[["month_2014-06", "month_2014-07"]]
        n_beat = int((grp["delta_comp_exp"] > 0).sum())
        summary_rows.append(
            {
                "model": mname,
                "family": family,
                "comp_exp_4f": float(grp["comp_exp"].mean()),
                "delta_4f": float(grp["delta_comp_exp"].mean()),
                "delta_dev_67": float(dev["delta_comp_exp"].mean()),
                "comp_exp_aug": float(aug["comp_exp"]),
                "delta_aug": float(aug["delta_comp_exp"]),
                "delta_aug_no_max": float(aug["delta_no_max_day"]),
                "p_exp_4f": float(grp["p_exp"].mean()),
                "r_exp_4f": float(grp["r_exp"].mean()),
                "comp_lin_4f": float(grp["comp_lin"].mean()),
                "p_wape_4f": float(grp["p_wape"].mean()),
                "r_wape_4f": float(grp["r_wape"].mean()),
                "p_bias_4f": float(grp["p_bias"].mean()),
                "r_bias_4f": float(grp["r_bias"].mean()),
                "p_bad_4f": float(grp["p_bad"].mean()),
                "r_bad_4f": float(grp["r_bad"].mean()),
                "folds_beating_anchor": n_beat,
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("comp_exp_4f", ascending=False)
    summary_df.to_csv(metrics_dir / "fixed30_summary.csv", index=False)

    print("\n=== Top 15 Models on FULL CAHE-CP-Huber 4-Fold Fixed 30-Day Protocol ===")
    cols_show = ["model", "family", "comp_exp_4f", "delta_4f", "delta_dev_67", "comp_exp_aug", "delta_aug", "delta_aug_no_max", "folds_beating_anchor"]
    print(summary_df[cols_show].head(20).to_string(index=False))

    # Supplementary 11-fold component-backbone check for key standalone mechanisms (explicitly labeled)
    print("\n=== Running Supplementary 11-Fold Component-Backbone Check ===")
    supp_rows = []
    for fold_name, (kind, dates) in fold_windows().items():
        cutoff = dates[0] - pd.Timedelta(days=1)
        truth = daily.loc[dates]
        act_p = truth[P_COL].to_numpy(dtype=float)
        act_r = truth[R_COL].to_numpy(dtype=float)
        pair, _ = predict_purchase_pair(daily.loc[:cutoff], cutoff=cutoff, pred_dates=dates)
        lin_p = pair["cp_huber"].to_numpy(dtype=float)
        # Component redeem anchor (CP-Huber+WHC for uniform 11f comparison)
        d2 = predict_d2_heterogeneous_6ch(ub, interest, cutoff, dates, apply_channel_holiday_shrink=False)
        e2 = predict_e2_channel_hurdle(ub, interest, cutoff, dates)
        e3 = predict_e3_whale_separation(ub, cutoff, dates, threshold_fen=5_000_000)
        g1 = predict_g1_stock_flow_turnover(ub, interest, cutoff, dates)
        g2 = predict_g2_state_space_ucm(daily, cutoff, dates)
        for mname, pp, rr in [
            ("d2_hetero_6ch", d2["total_purchase"], d2["total_redeem"]),
            ("e2_channel_hurdle", e2["total_purchase"], e2["total_redeem"]),
            ("e3_whale_split_50k", e3[P_COL].to_numpy(dtype=float), e3[R_COL].to_numpy(dtype=float)),
            ("g1_stock_flow_turnover", g1["total_purchase"], g1["total_redeem"]),
            ("g2_state_space_ucm", g2[P_COL].to_numpy(dtype=float), g2[R_COL].to_numpy(dtype=float)),
            ("component_cp_huber_p_only", lin_p, d2["total_redeem"]),
        ]:
            sc = score_pair(act_p, pp, act_r, rr)
            supp_rows.append({"fold": fold_name, "kind": kind, "model": mname, "scope": "component_backbone_11f", **sc})
    supp_df = pd.DataFrame(supp_rows)
    supp_df.to_csv(metrics_dir / "supplement_11f_folds.csv", index=False)
    supp_sum = supp_df.groupby("model")[["comp_exp", "p_exp", "r_exp", "comp_lin", "p_wape", "r_wape"]].mean().sort_values("comp_exp", ascending=False)
    supp_sum.to_csv(metrics_dir / "supplement_11f_summary.csv")
    print(supp_sum.to_string())

    # Generate September 2014 predictions & 5 distinct-mechanism candidates
    print("\n=== Generating September 2014 Candidates ===")
    sep_cutoff = pd.Timestamp("2014-08-31")
    sep_dates = pd.DatetimeIndex(SEP_DATES)
    base_sep = pd.read_csv(CAHE_HUBER_SEP_CSV, header=None, names=["date", "p", "r"])
    base_p = base_sep["p"].to_numpy(dtype=float)
    base_r = base_sep["r"].to_numpy(dtype=float)

    sep_models = _run_all_models_for_window(ub, interest, daily, sep_cutoff, sep_dates, base_p, base_r)
    sep_integ = _build_integration_variants(base_p, base_r, sep_models)

    # Save 5 distinct-mechanism candidates (selected across D2/D3, E2, E3, G1)
    candidate_specs = [
        ("r2_cand1_P_frozen_R_e3_catfood10k_50.csv", None, sep_integ["integ_R_e3_catfood_10k_split_50"]["r"]),
        ("r2_cand2_P_g2_ucm25_R_frozen.csv", sep_integ["integ_P_g2_state_space_ucm_25"]["p"], None),
        (
            "r2_cand3_joint_P_g2_ucm25_R_e3_catfood10k_50.csv",
            sep_integ["joint_P_g2_ucm25_R_e3_catfood10k_50"]["p"],
            sep_integ["joint_P_g2_ucm25_R_e3_catfood10k_50"]["r"],
        ),
        ("r2_cand4_P_frozen_R_g1_stock_flow50.csv", None, sep_integ["integ_R_g1_stock_flow_turnover_50"]["r"]),
        ("r2_cand5_P_frozen_R_e2_hurdle25.csv", None, sep_integ["integ_R_e2_channel_hurdle_25"]["r"]),
    ]

    sep_comp_rows = [
        {
            "candidate": "baseline_cahe_cp_huber_158.6410",
            "p_mean_m_yuan": float(base_p.mean() / 1e8),
            "r_mean_m_yuan": float(base_r.mean() / 1e8),
            "p_sep08_m_yuan": float(base_p[7] / 1e8),
            "r_sep08_m_yuan": float(base_r[7] / 1e8),
            "r_sep28_m_yuan": float(base_r[27] / 1e8),
            "r_sep30_m_yuan": float(base_r[29] / 1e8),
            "max_p_rel_diff_pct": 0.0,
            "max_r_rel_diff_pct": 0.0,
        }
    ]
    for fname, cp, cr in candidate_specs:
        _write_submission_preserving_frozen(subs_dir / fname, CAHE_HUBER_SEP_CSV, cp, cr)
        eff_p = cp if cp is not None else base_p
        eff_r = cr if cr is not None else base_r
        sep_comp_rows.append(
            {
                "candidate": fname,
                "p_mean_m_yuan": float(eff_p.mean() / 1e8),
                "r_mean_m_yuan": float(eff_r.mean() / 1e8),
                "p_sep08_m_yuan": float(eff_p[7] / 1e8),
                "r_sep08_m_yuan": float(eff_r[7] / 1e8),
                "r_sep28_m_yuan": float(eff_r[27] / 1e8),
                "r_sep30_m_yuan": float(eff_r[29] / 1e8),
                "max_p_rel_diff_pct": float(np.max(np.abs(eff_p - base_p) / base_p) * 100.0),
                "max_r_rel_diff_pct": float(np.max(np.abs(eff_r - base_r) / base_r) * 100.0),
            }
        )
    sep_comp_df = pd.DataFrame(sep_comp_rows)
    sep_comp_df.to_csv(metrics_dir / "september_comparison.csv", index=False)
    print(sep_comp_df.to_string(index=False))

    meta = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "raw_rows": int(len(ub)),
        "primary_protocol": "full_cahe_cp_huber_fixed30_4folds (aligned with Codex PR #33)",
        "supplement_protocol": "component_backbone_11folds",
        "n_evaluated_models": int(len(summary_df)),
        "candidates": [c[0] for c in candidate_specs],
    }
    (metrics_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted Round 2 in {meta['elapsed_seconds']}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("/tmp/raw_tianchi"))
    parser.add_argument("--metrics-dir", type=Path, default=ROOT / "results/metrics/highscore_gemini_round2")
    parser.add_argument("--subs-dir", type=Path, default=ROOT / "results/submissions/highscore_gemini_round2")
    args = parser.parse_args()
    run_round2(args.raw_dir, args.metrics_dir, args.subs_dir)


if __name__ == "__main__":
    main()
