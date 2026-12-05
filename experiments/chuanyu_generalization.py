"""Unified generalization research runner targeting >154.1104 real online score.

Runs:
1. Single-factor ablations separating Ridge regularization vs June-2014 outlier
   downweighting (2x2 factorial + causal top-10% + May/July placebos + Purchase
   Ridge alpha sweep).
2. Joint 2D independent (delta_P, delta_R) regime-aware 11-fold evaluation and
   purely causal pre-cutoff macro envelope diagnostics.
3. Generation of 2 controlled single-target candidates anchored directly to the
   154.1104 champion (`ctrl1_p_only_ridge5P_s52R`, `ctrl2_r_only_chP_gen1R`) plus
   4 joint generalization candidates (`gen1`–`gen4`) under
   `results/submissions/chuanyu_generalization/` without modifying any existing
   historical high-score submission files.

Monetary unit convention: raw amounts are integer fen (分); 1e8 fen = 1 百万元.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.chuanyu_reconstructed import OFFICIAL_SHA256, load_daily_series_from_eda
from experiments.stage4 import ROOT, fold_windows
from src.models.chuanyu_generalization import (
    FEN_PER_MILLION_YUAN,
    causal_macro_level_diagnostic,
    evaluate_joint_regime_aware,
    evaluate_target_regime_aware,
    level_shape_decoupled_blend,
    predict_chuanyu_causal_outlier_r,
    predict_chuanyu_june_deweighted_r,
    predict_chuanyu_per_capita_p,
    predict_chuanyu_ridge_p,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL

OUT_DIR = ROOT / "results/metrics/chuanyu_generalization"
SUB_DIR = ROOT / "results/submissions/chuanyu_generalization"
SEP_DATES = pd.date_range("2014-09-01", "2014-09-30")


def _load_aligned_backtests() -> dict[str, pd.DataFrame]:
    ch_db = pd.read_csv(ROOT / "results/metrics/chuanyu_reconstructed/daily_backtest.csv")
    ch = ch_db[ch_db["model"] == "chuanyu_reconstructed"].copy()
    ch["report_date"] = pd.to_datetime(ch["report_date"])
    ch = ch[["fold", "report_date", "purchase_actual", "redeem_actual", "purchase", "redeem"]].sort_values(
        ["fold", "report_date"]
    ).reset_index(drop=True)

    s7_db = pd.read_csv(ROOT / "results/metrics/stage7/daily_backtest.csv").rename(
        columns={"Unnamed: 0": "report_date"}
    )
    s7_db["report_date"] = pd.to_datetime(s7_db["report_date"])

    opt_db = pd.read_csv(ROOT / "results/metrics/chuanyu_optimization/daily_backtest.csv")
    opt_db["report_date"] = pd.to_datetime(opt_db["report_date"])

    out = {"chuanyu_ols": ch}
    for src, alias in [
        ("member_stage52_hybrid", "stage52"),
        ("member_ledger_m2e", "ledger_m2e"),
        ("member_itransformer", "itransformer"),
    ]:
        sub = (
            s7_db[s7_db["model"] == src][
                ["fold", "report_date", "purchase_actual", "redeem_actual", "purchase", "redeem"]
            ]
            .sort_values(["fold", "report_date"])
            .reset_index(drop=True)
        )
        assert (sub["fold"] == ch["fold"]).all() and (sub["report_date"] == ch["report_date"]).all()
        out[alias] = sub

    opt_clean = (
        opt_db[opt_db["model"] == "CD_chuanyu_opt_clean"][
            ["fold", "report_date", "purchase_actual", "redeem_actual", "purchase", "redeem"]
        ]
        .sort_values(["fold", "report_date"])
        .reset_index(drop=True)
    )
    assert (opt_clean["fold"] == ch["fold"]).all() and (opt_clean["report_date"] == ch["report_date"]).all()
    out["opt_clean"] = opt_clean
    return out


def _load_september_refs() -> dict[str, pd.DataFrame]:
    paths = {
        "chuanyu_ols": ROOT / "results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv",
        "stage52": ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv",
        "ledger_m2e": ROOT / "results/submissions/ledger_bottom_up/best.csv",
        "itransformer": ROOT / "results/submissions/itransformer/best.csv",
        "opt_clean": ROOT / "results/submissions/chuanyu_optimization/cand3_chuanyu_opt_clean_standalone.csv",
    }
    return {k: pd.read_csv(p, header=None, names=["date", P_COL, R_COL]) for k, p in paths.items()}


def _run_per_fold(fn, ref_tpl: pd.DataFrame) -> np.ndarray:
    windows = fold_windows()
    rows = []
    for fold_name in sorted(windows.keys()):
        _, pdates = windows[fold_name]
        cutoff = pdates[0] - pd.Timedelta(days=1)
        preds = fn(cutoff, pdates)
        for dt, val in zip(pdates, preds):
            rows.append((fold_name, dt, float(val)))
    df = pd.DataFrame(rows, columns=["fold", "report_date", "val"]).sort_values(["fold", "report_date"]).reset_index(drop=True)
    assert (df["fold"] == ref_tpl["fold"]).all() and (df["report_date"] == ref_tpl["report_date"]).all()
    return df["val"].to_numpy(dtype=float)


def _fold_decoupled_blend(
    folds: pd.Series,
    anchor_bt: np.ndarray,
    anchor_sep: np.ndarray,
    comp_bt: dict[str, np.ndarray],
    comp_sep: dict[str, np.ndarray],
    weights: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    out_bt = np.zeros_like(anchor_bt, dtype=float)
    for _, idx in folds.groupby(folds).groups.items():
        sub_comp = {k: v[idx] for k, v in comp_bt.items()}
        out_bt[idx] = level_shape_decoupled_blend(anchor_bt[idx], sub_comp, weights)
    out_sep = level_shape_decoupled_blend(anchor_sep, comp_sep, weights)
    return out_bt, out_sep


def _write_candidate_csv(path: Path, p_vals: np.ndarray, r_vals: np.ndarray) -> dict:
    out = pd.DataFrame(
        {
            "date": SEP_DATES.strftime("%Y%m%d"),
            P_COL: np.asarray(p_vals, dtype=float),
            R_COL: np.asarray(r_vals, dtype=float),
        }
    )
    assert len(out) == 30 and np.isfinite(out[[P_COL, R_COL]].to_numpy()).all() and (out[[P_COL, R_COL]].to_numpy() > 0).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, header=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha,
        "sep_p_mean_m_yuan": float(out[P_COL].mean() / FEN_PER_MILLION_YUAN),
        "sep_r_mean_m_yuan": float(out[R_COL].mean() / FEN_PER_MILLION_YUAN),
        "sep_net_m_yuan": float((out[P_COL].sum() - out[R_COL].sum()) / FEN_PER_MILLION_YUAN),
        "sep_0908_p_m_yuan": float(out.loc[out["date"] == "20140908", P_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0908_r_m_yuan": float(out.loc[out["date"] == "20140908", R_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0927_p_m_yuan": float(out.loc[out["date"] == "20140927", P_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0928_r_m_yuan": float(out.loc[out["date"] == "20140928", R_COL].iloc[0] / FEN_PER_MILLION_YUAN),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chuanyu generalization experiments targeting >154.1104.")
    parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    # Guard existing verified high-score files
    ch_path = ROOT / "results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv"
    champ_path = ROOT / "results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv"
    assert hashlib.sha256(ch_path.read_bytes()).hexdigest() == OFFICIAL_SHA256
    champ_sha_before = hashlib.sha256(champ_path.read_bytes()).hexdigest()

    eda_path = ROOT / "results/eda/daily_activity.csv"
    da = pd.read_csv(eda_path)
    da["dt"] = pd.to_datetime(da["report_date"])
    da_idx = da.set_index("dt").sort_index()
    daily_df = load_daily_series_from_eda(eda_path)
    users_s = da_idx["observed_users"]

    bt = _load_aligned_backtests()
    sep = _load_september_refs()
    tpl = bt["chuanyu_ols"]
    folds = tpl["fold"]

    # 1. Single-factor ablations: Redeem 2x2 (Ridge vs June-deweight) + Causal Q90 + Placebos + Purchase Ridge alpha sweep
    abl_rows = []
    r_abl_specs = [
        ("R_1_baseline_OLS_w1.0", lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, alpha=0.0, downweight_month=None)),
        ("R_2_pure_Ridge10_w1.0", lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, alpha=10.0, downweight_month=None)),
        ("R_3_pure_JuneW0.25_OLS", lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, alpha=0.0, downweight_month=6, june_weight=0.25)),
        ("R_4_combined_Ridge10_JuneW0.25", lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, alpha=10.0, downweight_month=6, june_weight=0.25)),
        ("R_5_combined_Ridge10_JuneW0.50", lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, alpha=10.0, downweight_month=6, june_weight=0.50)),
        ("R_6_causal_top10pct_W0.25_Ridge10", lambda c, d: predict_chuanyu_causal_outlier_r(daily_df, cutoff=c, pred_dates=d, upper_quantile=0.90, outlier_weight=0.25, alpha=10.0)),
        ("R_7_placebo_MayW0.25_Ridge10", lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, alpha=10.0, downweight_month=5, june_weight=0.25)),
        ("R_8_placebo_JulW0.25_Ridge10", lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, alpha=10.0, downweight_month=7, june_weight=0.25)),
    ]
    r_cache_bt, r_cache_sep = {}, {}
    for name, fn in r_abl_specs:
        b_arr = _run_per_fold(fn, tpl)
        s_arr = fn(pd.Timestamp("2014-08-31"), SEP_DATES)
        r_cache_bt[name], r_cache_sep[name] = b_arr, s_arr
        m = evaluate_target_regime_aware(folds, tpl["redeem_actual"].to_numpy(float), b_arr)
        abl_rows.append(
            {
                "target": "redeem",
                "variant": name,
                "sep_mean_m_yuan": float(s_arr.mean() / FEN_PER_MILLION_YUAN),
                "sep_0908_m_yuan": float(s_arr[7] / FEN_PER_MILLION_YUAN),
                "sep_0928_m_yuan": float(s_arr[27] / FEN_PER_MILLION_YUAN),
                **m,
            }
        )

    p_cache_bt, p_cache_sep = {}, {}
    for alpha in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]:
        name = "P_OLS" if alpha == 0.0 else f"P_Ridge_a{alpha:g}"
        fn = lambda c, d, a=alpha: predict_chuanyu_ridge_p(daily_df, cutoff=c, pred_dates=d, alpha=a)
        b_arr = _run_per_fold(fn, tpl)
        s_arr = fn(pd.Timestamp("2014-08-31"), SEP_DATES)
        p_cache_bt[name], p_cache_sep[name] = b_arr, s_arr
        m = evaluate_target_regime_aware(folds, tpl["purchase_actual"].to_numpy(float), b_arr)
        abl_rows.append(
            {
                "target": "purchase",
                "variant": name,
                "sep_mean_m_yuan": float(s_arr.mean() / FEN_PER_MILLION_YUAN),
                "sep_0908_m_yuan": float(s_arr[7] / FEN_PER_MILLION_YUAN),
                "sep_0928_m_yuan": float(s_arr[27] / FEN_PER_MILLION_YUAN),
                **m,
            }
        )
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(OUT_DIR / "ablation_single_factor.csv", index=False)

    # Core components for target diagnostics & joint models
    p_ridge5_bt, p_ridge5_sep = p_cache_bt["P_Ridge_a5"], p_cache_sep["P_Ridge_a5"]
    r_junew_bt, r_junew_sep = r_cache_bt["R_4_combined_Ridge10_JuneW0.25"], r_cache_sep["R_4_combined_Ridge10_JuneW0.25"]
    p_percap_bt = _run_per_fold(lambda c, d: predict_chuanyu_per_capita_p(daily_df, users_s, cutoff=c, pred_dates=d, alpha=5.0), tpl)
    p_percap_sep = predict_chuanyu_per_capita_p(daily_df, users_s, cutoff="2014-08-31", pred_dates=SEP_DATES, alpha=5.0)

    p_bt = {k: v["purchase"].to_numpy(float) for k, v in bt.items()}
    p_bt.update({"ridge5": p_ridge5_bt, "per_capita_neg": p_percap_bt})
    p_sep = {k: v[P_COL].to_numpy(float) for k, v in sep.items()}
    p_sep.update({"ridge5": p_ridge5_sep, "per_capita_neg": p_percap_sep})

    r_bt = {k: v["redeem"].to_numpy(float) for k, v in bt.items()}
    r_bt.update({"june_deweight": r_junew_bt})
    r_sep = {k: v[R_COL].to_numpy(float) for k, v in sep.items()}
    r_sep.update({"june_deweight": r_junew_sep})

    # Decoupled Level-Shape blends
    p_dec1_bt, p_dec1_sep = _fold_decoupled_blend(folds, p_bt["chuanyu_ols"], p_sep["chuanyu_ols"], p_bt, p_sep, {"ridge5": 0.55, "opt_clean": 0.25, "stage52": 0.20})
    r_dec1_bt, r_dec1_sep = _fold_decoupled_blend(folds, r_bt["stage52"], r_sep["stage52"], r_bt, r_sep, {"stage52": 0.60, "opt_clean": 0.25, "ledger_m2e": 0.15})

    p_dec4_bt, p_dec4_sep = _fold_decoupled_blend(folds, p_bt["chuanyu_ols"], p_sep["chuanyu_ols"], p_bt, p_sep, {"chuanyu_ols": 0.50, "opt_clean": 0.30, "stage52": 0.20})
    r_dec4_bt, r_dec4_sep = _fold_decoupled_blend(folds, r_bt["stage52"], r_sep["stage52"], r_bt, r_sep, {"stage52": 0.50, "chuanyu_ols": 0.50})

    r_dec3_bt, r_dec3_sep = _fold_decoupled_blend(folds, r_bt["stage52"], r_sep["stage52"], r_bt, r_sep, {"stage52": 0.70, "opt_clean": 0.30})
    r_blend2_bt = 0.60 * r_bt["stage52"] + 0.40 * r_bt["june_deweight"]
    r_blend2_sep = 0.60 * r_sep["stage52"] + 0.40 * r_sep["june_deweight"]

    # 2. Single-target diagnostics table (units: million yuan = 1e8 fen)
    td_rows = []
    for name, arr, s_arr in [
        ("P_chuanyu_ols", p_bt["chuanyu_ols"], p_sep["chuanyu_ols"]),
        ("P_stage52", p_bt["stage52"], p_sep["stage52"]),
        ("P_ledger_m2e", p_bt["ledger_m2e"], p_sep["ledger_m2e"]),
        ("P_opt_clean", p_bt["opt_clean"], p_sep["opt_clean"]),
        ("P_ridge5_level_preserving", p_bt["ridge5"], p_sep["ridge5"]),
        ("P_per_capita_neg_result", p_bt["per_capita_neg"], p_sep["per_capita_neg"]),
        ("P_decoupled_ChLvl_55R5_25Opt_20S52", p_dec1_bt, p_dec1_sep),
        ("P_decoupled_ChLvl_50Ch_30Opt_20S52", p_dec4_bt, p_dec4_sep),
    ]:
        m = evaluate_target_regime_aware(folds, tpl["purchase_actual"].to_numpy(float), arr)
        td_rows.append({"target": "purchase", "model": name, "sep_mean_m_yuan": float(s_arr.mean() / FEN_PER_MILLION_YUAN), **m})

    for name, arr, s_arr in [
        ("R_stage52", r_bt["stage52"], r_sep["stage52"]),
        ("R_chuanyu_ols", r_bt["chuanyu_ols"], r_sep["chuanyu_ols"]),
        ("R_ledger_m2e", r_bt["ledger_m2e"], r_sep["ledger_m2e"]),
        ("R_opt_clean", r_bt["opt_clean"], r_sep["opt_clean"]),
        ("R_pure_Ridge10_w1.0", r_cache_bt["R_2_pure_Ridge10_w1.0"], r_cache_sep["R_2_pure_Ridge10_w1.0"]),
        ("R_pure_JuneW0.25_OLS", r_cache_bt["R_3_pure_JuneW0.25_OLS"], r_cache_sep["R_3_pure_JuneW0.25_OLS"]),
        ("R_chuanyu_june_deweight_0.25_R10", r_bt["june_deweight"], r_sep["june_deweight"]),
        ("R_causal_top10pct_W0.25_R10", r_cache_bt["R_6_causal_top10pct_W0.25_Ridge10"], r_cache_sep["R_6_causal_top10pct_W0.25_Ridge10"]),
        ("R_blend_60S52_40JuneDeW", r_blend2_bt, r_blend2_sep),
        ("R_decoupled_S52Lvl_60S52_25Opt_15M2E", r_dec1_bt, r_dec1_sep),
        ("R_decoupled_S52Lvl_70S52_30Opt", r_dec3_bt, r_dec3_sep),
        ("R_decoupled_S52Lvl_50S52_50Ch", r_dec4_bt, r_dec4_sep),
    ]:
        m = evaluate_target_regime_aware(folds, tpl["redeem_actual"].to_numpy(float), arr)
        td_rows.append({"target": "redeem", "model": name, "sep_mean_m_yuan": float(s_arr.mean() / FEN_PER_MILLION_YUAN), **m})
    pd.DataFrame(td_rows).to_csv(OUT_DIR / "target_diagnostics.csv", index=False)

    # 3. Joint models evaluation (including 2 controlled single-target candidates!)
    joint_registry = [
        ("ref_champion_154.11_chP_s52R", p_bt["chuanyu_ols"], r_bt["stage52"], p_sep["chuanyu_ols"], r_sep["stage52"]),
        ("ref_chuanyu_ols_143.50", p_bt["chuanyu_ols"], r_bt["chuanyu_ols"], p_sep["chuanyu_ols"], r_sep["chuanyu_ols"]),
        ("ref_stage52_hybrid_141.02", p_bt["stage52"], r_bt["stage52"], p_sep["stage52"], r_sep["stage52"]),
        ("ref_opt_clean_120.49", p_bt["opt_clean"], r_bt["opt_clean"], p_sep["opt_clean"], r_sep["opt_clean"]),
        ("neg_per_capita_P_s52R", p_bt["per_capita_neg"], r_bt["stage52"], p_sep["per_capita_neg"], r_sep["stage52"]),
        # Controlled single-target candidates anchored to 154.1104 champion
        ("ctrl1_p_only_ridge5P_s52R", p_bt["ridge5"], r_bt["stage52"], p_sep["ridge5"], r_sep["stage52"]),
        ("ctrl2_r_only_chP_gen1R", p_bt["chuanyu_ols"], r_blend2_bt, p_sep["chuanyu_ols"], r_blend2_sep),
        # 4 joint generalization candidates
        ("gen1_ridge5P_blend_s52_juneDeW_R", p_bt["ridge5"], r_blend2_bt, p_sep["ridge5"], r_blend2_sep),
        ("gen2_decoupled_chLvlP_s52LvlR", p_dec1_bt, r_dec1_bt, p_dec1_sep, r_dec1_sep),
        ("gen3_conservative_ridge5P_s52OptShapeR", p_bt["ridge5"], r_dec3_bt, p_sep["ridge5"], r_dec3_sep),
        ("gen4_symmetric_decoupled_chS52Opt", p_dec4_bt, r_dec4_bt, p_dec4_sep, r_dec4_sep),
    ]

    sum_rows, fold_dfs, daily_dfs = [], [], []
    for name, pb, rb, ps, rs in joint_registry:
        s, fdf = evaluate_joint_regime_aware(
            folds,
            tpl["purchase_actual"].to_numpy(float),
            tpl["redeem_actual"].to_numpy(float),
            pb,
            rb,
        )
        fdf["model"] = name
        dp = np.abs(ps - p_sep["chuanyu_ols"]) / p_sep["chuanyu_ols"] * 100.0
        dr = np.abs(rs - r_sep["stage52"]) / r_sep["stage52"] * 100.0
        causal_diag = causal_macro_level_diagnostic(daily_df, cutoff="2014-08-31", pred_p=ps, pred_r=rs)
        sum_rows.append(
            {
                "model": name,
                **s,
                "sep_p_mean_m_yuan": float(ps.mean() / FEN_PER_MILLION_YUAN),
                "sep_r_mean_m_yuan": float(rs.mean() / FEN_PER_MILLION_YUAN),
                "sep_p_diff_vs_154_pct": float(dp.mean()),
                "sep_r_diff_vs_154_pct": float(dr.mean()),
                "p_within_causal_env": causal_diag["p_within_causal_envelope"],
                "r_within_causal_env": causal_diag["r_within_causal_envelope"],
            }
        )
        fold_dfs.append(fdf)
        daily_dfs.append(
            pd.DataFrame(
                {
                    "model": name,
                    "fold": tpl["fold"],
                    "report_date": tpl["report_date"].dt.strftime("%Y-%m-%d"),
                    "purchase_actual": tpl["purchase_actual"],
                    "redeem_actual": tpl["redeem_actual"],
                    "purchase": pb,
                    "redeem": rb,
                }
            )
        )

    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(OUT_DIR / "summary.csv", index=False)
    pd.concat(fold_dfs, ignore_index=True).to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    pd.concat(daily_dfs, ignore_index=True).to_csv(OUT_DIR / "daily_backtest.csv", index=False)

    # 4. Generate 2 controlled single-target candidates + 4 joint generalization candidates
    cand_defs = [
        (
            "ctrl1_p_only_ridge5P_s52R",
            "control_purchase_only",
            p_sep["ridge5"],
            r_sep["stage52"],
            "P: Chuanyu additive Ridge(alpha=5); R: 100% Stage 5.2 Hybrid R (identical to 154.1104 champion Redeem)",
            "Controlled Purchase-only experiment isolating the exact online marginal effect of Ridge(alpha=5) over Chuanyu OLS Purchase.",
        ),
        (
            "ctrl2_r_only_chP_gen1R",
            "control_redeem_only",
            p_sep["chuanyu_ols"],
            r_blend2_sep,
            "P: 100% Chuanyu OLS P (identical to 154.1104 champion Purchase); R: 0.60 Stage 5.2 R + 0.40 June-deweighted Chuanyu Ridge(alpha=10, w_june=0.25)",
            "Controlled Redeem-only experiment isolating the exact online marginal effect of Gen1 Redeem blend over Stage 5.2 Redeem.",
        ),
        (
            "gen1_ridge5P_blend_s52_juneDeW_R",
            "joint_candidate",
            p_sep["ridge5"],
            r_blend2_sep,
            "P: Chuanyu additive Ridge(alpha=5); R: 0.60 Stage 5.2 R + 0.40 June-deweighted Chuanyu Ridge(alpha=10, w_june=0.25)",
            "Joint combination of ctrl1 Purchase + ctrl2 Redeem (exact Tianchi additivity: Score(gen1) = Score(ctrl1) + Score(ctrl2) - 154.1104); highest 2D independent stress resilience.",
        ),
        (
            "gen2_decoupled_chLvlP_s52LvlR",
            "joint_candidate",
            p_dec1_sep,
            r_dec1_sep,
            "P: Chuanyu OLS level * (0.55 Ridge5 + 0.25 OptClean + 0.20 Stage 5.2) unit shape; R: Stage 5.2 level * (0.60 Stage 5.2 + 0.25 OptClean + 0.15 Ledger M2E) unit shape",
            "Exact macro-level preservation (2.723 / 2.624 百万元) paired with +7.28 pure-shape gain via multi-family shape variance reduction.",
        ),
        (
            "gen3_conservative_ridge5P_s52OptShapeR",
            "joint_candidate",
            p_sep["ridge5"],
            r_dec3_sep,
            "P: Chuanyu additive Ridge(alpha=5); R: Stage 5.2 level * (0.70 Stage 5.2 + 0.30 OptClean) unit shape",
            "Minimal-perturbation upgrade (P diff 2.61%, R diff 1.61% vs 154.1104) with highest August Holdout (167.86) and +5.66 pure-shape gain.",
        ),
        (
            "gen4_symmetric_decoupled_chS52Opt",
            "joint_candidate",
            p_dec4_sep,
            r_dec4_sep,
            "P: Chuanyu OLS level * (0.50 Chuanyu OLS + 0.30 OptClean + 0.20 Stage 5.2) unit shape; R: Stage 5.2 level * (0.50 Stage 5.2 + 0.50 Chuanyu OLS) unit shape",
            "Highest pure shape score (166.93) and worst-fold floor (136.95), injecting Chuanyu holiday structure into Stage 5.2 Redeem level.",
        ),
    ]

    sum_by_model = summary_df.set_index("model").to_dict(orient="index")
    manifest = []
    sep_comp = pd.DataFrame(
        {
            "report_date": SEP_DATES.strftime("%Y-%m-%d"),
            "champ_154_p": p_sep["chuanyu_ols"],
            "champ_154_r": r_sep["stage52"],
        }
    )
    for cid, role, ps, rs, structure, rationale in cand_defs:
        info = _write_candidate_csv(SUB_DIR / f"{cid}.csv", ps, rs)
        sep_comp[f"{cid}_p"] = ps
        sep_comp[f"{cid}_r"] = rs
        manifest.append(
            {
                "candidate_id": cid,
                "role": role,
                "structure": structure,
                "rationale": rationale,
                "offline_metrics": sum_by_model[cid],
                **info,
            }
        )

    sep_comp.to_csv(OUT_DIR / "september_candidates_comparison.csv", index=False)
    (OUT_DIR / "candidates_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Final integrity guards
    assert hashlib.sha256(ch_path.read_bytes()).hexdigest() == OFFICIAL_SHA256
    assert hashlib.sha256(champ_path.read_bytes()).hexdigest() == champ_sha_before

    # Print causal envelope reference + summary + candidate SHA256s
    env = causal_macro_level_diagnostic(daily_df, cutoff="2014-08-31", pred_p=p_sep["chuanyu_ols"], pred_r=r_sep["stage52"])
    print(
        f"=== CAUSAL PRE-CUTOFF ENVELOPE (cutoff 2014-08-31, unit: 百万元 = 1e8 fen) ===\n"
        f"  Purchase: Apr-Aug={env['p_apr_mean_m_yuan']:.3f}, Rec28={env['p_rec28_mean_m_yuan']:.3f}, Envelope=[{env['p_causal_lo_m_yuan']:.3f}, {env['p_causal_hi_m_yuan']:.3f}]\n"
        f"  Redeem  : Apr-Aug={env['r_apr_mean_m_yuan']:.3f}, Rec28={env['r_rec28_mean_m_yuan']:.3f}, Envelope=[{env['r_causal_lo_m_yuan']:.3f}, {env['r_causal_hi_m_yuan']:.3f}]"
    )
    print("\n=== JOINT SUMMARY (2D INDEPENDENT STRESS GRID, unit: 百万元) ===")
    cols = [
        "model", "raw_11f", "shape_11f", "stress_mean_2d_11f", "stress_min_2d_11f",
        "stress_opp_shock_11f", "aug_month_cliff", "worst_fold_cliff",
        "sep_p_mean_m_yuan", "sep_r_mean_m_yuan", "sep_p_diff_vs_154_pct", "sep_r_diff_vs_154_pct",
    ]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n=== 6 CANDIDATE SHA256 FINGERPRINTS (2 CONTROLS + 4 JOINT) ===")
    for item in manifest:
        print(
            f"- [{item['role']}] {item['candidate_id']}: {item['sha256']} "
            f"(Sep P={item['sep_p_mean_m_yuan']:.3f}百万元, R={item['sep_r_mean_m_yuan']:.3f}百万元)"
        )


if __name__ == "__main__":
    main()
