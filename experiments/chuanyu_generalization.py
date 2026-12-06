"""Unified generalization research runner targeting >154.1104 real online score.

Round 1 (archived): single-factor Ridge/June-deweight ablations, decoupled Level-Shape
blends, and controlled single-target tests (`ctrl1`=149.6935, `ctrl2`=150.2156).
Round 2 (financial-mechanism surgical upgrades):
- Purchase: Yu'e Bao T+1 interest-cutoff indicator (`is_t1_before_holiday`) added to
  unshrunk Chuanyu OLS (preserving rare holiday/workday-distance coefficients).
- Redeem: strictly causal statutory weekday-holiday calibration on Stage 5.2 R
  (fixing 4/6 zero-score historical holiday days while leaving 29/30 September days
  numerically identical to the 154.1104 champion).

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
    apply_causal_weekday_holiday_calibration_r,
    causal_macro_level_diagnostic,
    evaluate_joint_regime_aware,
    evaluate_target_regime_aware,
    level_shape_decoupled_blend,
    predict_chuanyu_causal_outlier_r,
    predict_chuanyu_june_deweighted_r,
    predict_chuanyu_per_capita_p,
    predict_chuanyu_ridge_p,
    predict_chuanyu_t1_cutoff_p,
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
    payload = out.to_csv(index=False, header=False, lineterminator="\n").encode("ascii")
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Reproduction differs from archived candidate: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha,
        "sep_p_mean_m_yuan": float(out[P_COL].mean() / FEN_PER_MILLION_YUAN),
        "sep_r_mean_m_yuan": float(out[R_COL].mean() / FEN_PER_MILLION_YUAN),
        "sep_net_m_yuan": float((out[P_COL].sum() - out[R_COL].sum()) / FEN_PER_MILLION_YUAN),
        "sep_0905_p_m_yuan": float(out.loc[out["date"] == "20140905", P_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0908_p_m_yuan": float(out.loc[out["date"] == "20140908", P_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0908_r_m_yuan": float(out.loc[out["date"] == "20140908", R_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0930_p_m_yuan": float(out.loc[out["date"] == "20140930", P_COL].iloc[0] / FEN_PER_MILLION_YUAN),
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

    # 1. Single-factor ablations (Round 1 + Round 2 financial mechanisms)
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

    # Round 2 Redeem: Causal statutory weekday-holiday calibration on Stage 5.2 R
    windows = fold_windows()
    s52_r_bt = bt["stage52"]["redeem"].to_numpy(float)
    s52_r_sep = sep["stage52"][R_COL].to_numpy(float)
    r_whol_bt = s52_r_bt.copy()
    for fn, (_, pdates) in windows.items():
        mask = (folds == fn).to_numpy()
        r_whol_bt[mask] = apply_causal_weekday_holiday_calibration_r(
            daily_df,
            cutoff=pdates[0] - pd.Timedelta(days=1),
            pred_dates=pdates,
            base_redeem_pred=r_whol_bt[mask],
            blend_alpha=0.75,
            only_weekday_holiday=True,
        )
    r_whol_sep = apply_causal_weekday_holiday_calibration_r(
        daily_df,
        cutoff="2014-08-31",
        pred_dates=SEP_DATES,
        base_redeem_pred=s52_r_sep,
        blend_alpha=0.75,
        only_weekday_holiday=True,
    )
    m_whol = evaluate_target_regime_aware(folds, tpl["redeem_actual"].to_numpy(float), r_whol_bt)
    abl_rows.append(
        {
            "target": "redeem",
            "variant": "R_9_s52_causal_weekday_holiday_a0.75",
            "sep_mean_m_yuan": float(r_whol_sep.mean() / FEN_PER_MILLION_YUAN),
            "sep_0908_m_yuan": float(r_whol_sep[7] / FEN_PER_MILLION_YUAN),
            "sep_0928_m_yuan": float(r_whol_sep[27] / FEN_PER_MILLION_YUAN),
            **m_whol,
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

    # Round 2 Purchase: Yu'e Bao T-1 interest cutoff (and T-1+T-2 negative ablation)
    for name, inc_t2 in [("P_T1_interest_cutoff_OLS", False), ("P_T1_T2_interest_cutoff_OLS_neg", True)]:
        fn = lambda c, d, t2=inc_t2: predict_chuanyu_t1_cutoff_p(daily_df, cutoff=c, pred_dates=d, include_t2=t2)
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

    pd.DataFrame(abl_rows).to_csv(OUT_DIR / "ablation_single_factor.csv", index=False)

    # Core components
    p_ridge5_bt, p_ridge5_sep = p_cache_bt["P_Ridge_a5"], p_cache_sep["P_Ridge_a5"]
    p_t1_bt, p_t1_sep = p_cache_bt["P_T1_interest_cutoff_OLS"], p_cache_sep["P_T1_interest_cutoff_OLS"]
    r_junew_bt, r_junew_sep = r_cache_bt["R_4_combined_Ridge10_JuneW0.25"], r_cache_sep["R_4_combined_Ridge10_JuneW0.25"]
    p_percap_bt = _run_per_fold(lambda c, d: predict_chuanyu_per_capita_p(daily_df, users_s, cutoff=c, pred_dates=d, alpha=5.0), tpl)
    p_percap_sep = predict_chuanyu_per_capita_p(daily_df, users_s, cutoff="2014-08-31", pred_dates=SEP_DATES, alpha=5.0)

    p_bt = {k: v["purchase"].to_numpy(float) for k, v in bt.items()}
    p_bt.update({"ridge5": p_ridge5_bt, "t1_cutoff": p_t1_bt, "per_capita_neg": p_percap_bt})
    p_sep = {k: v[P_COL].to_numpy(float) for k, v in sep.items()}
    p_sep.update({"ridge5": p_ridge5_sep, "t1_cutoff": p_t1_sep, "per_capita_neg": p_percap_sep})

    r_bt = {k: v["redeem"].to_numpy(float) for k, v in bt.items()}
    r_bt.update({"june_deweight": r_junew_bt, "s52_whol": r_whol_bt})
    r_sep = {k: v[R_COL].to_numpy(float) for k, v in sep.items()}
    r_sep.update({"june_deweight": r_junew_sep, "s52_whol": r_whol_sep})

    p_dec1_bt, p_dec1_sep = _fold_decoupled_blend(folds, p_bt["chuanyu_ols"], p_sep["chuanyu_ols"], p_bt, p_sep, {"ridge5": 0.55, "opt_clean": 0.25, "stage52": 0.20})
    r_dec1_bt, r_dec1_sep = _fold_decoupled_blend(folds, r_bt["stage52"], r_sep["stage52"], r_bt, r_sep, {"stage52": 0.60, "opt_clean": 0.25, "ledger_m2e": 0.15})
    p_dec4_bt, p_dec4_sep = _fold_decoupled_blend(folds, p_bt["chuanyu_ols"], p_sep["chuanyu_ols"], p_bt, p_sep, {"chuanyu_ols": 0.50, "opt_clean": 0.30, "stage52": 0.20})
    r_dec4_bt, r_dec4_sep = _fold_decoupled_blend(folds, r_bt["stage52"], r_sep["stage52"], r_bt, r_sep, {"stage52": 0.50, "chuanyu_ols": 0.50})
    r_dec3_bt, r_dec3_sep = _fold_decoupled_blend(folds, r_bt["stage52"], r_sep["stage52"], r_bt, r_sep, {"stage52": 0.70, "opt_clean": 0.30})
    r_blend2_bt = 0.60 * r_bt["stage52"] + 0.40 * r_bt["june_deweight"]
    r_blend2_sep = 0.60 * r_sep["stage52"] + 0.40 * r_sep["june_deweight"]

    # 2. Target diagnostics
    td_rows = []
    for name, arr, s_arr in [
        ("P_chuanyu_ols", p_bt["chuanyu_ols"], p_sep["chuanyu_ols"]),
        ("P_t1_interest_cutoff_OLS", p_bt["t1_cutoff"], p_sep["t1_cutoff"]),
        ("P_ridge5_online_149.69", p_bt["ridge5"], p_sep["ridge5"]),
        ("P_stage52", p_bt["stage52"], p_sep["stage52"]),
        ("P_opt_clean", p_bt["opt_clean"], p_sep["opt_clean"]),
        ("P_per_capita_neg_result", p_bt["per_capita_neg"], p_sep["per_capita_neg"]),
    ]:
        m = evaluate_target_regime_aware(folds, tpl["purchase_actual"].to_numpy(float), arr)
        td_rows.append({"target": "purchase", "model": name, "sep_mean_m_yuan": float(s_arr.mean() / FEN_PER_MILLION_YUAN), **m})

    for name, arr, s_arr in [
        ("R_stage52", r_bt["stage52"], r_sep["stage52"]),
        ("R_s52_causal_weekday_holiday_a0.75", r_bt["s52_whol"], r_sep["s52_whol"]),
        ("R_blend_60S52_40JuneDeW_online_150.22", r_blend2_bt, r_blend2_sep),
        ("R_chuanyu_ols", r_bt["chuanyu_ols"], r_sep["chuanyu_ols"]),
        ("R_causal_top10pct_W0.25_R10", r_cache_bt["R_6_causal_top10pct_W0.25_Ridge10"], r_cache_sep["R_6_causal_top10pct_W0.25_Ridge10"]),
    ]:
        m = evaluate_target_regime_aware(folds, tpl["redeem_actual"].to_numpy(float), arr)
        td_rows.append({"target": "redeem", "model": name, "sep_mean_m_yuan": float(s_arr.mean() / FEN_PER_MILLION_YUAN), **m})
    pd.DataFrame(td_rows).to_csv(OUT_DIR / "target_diagnostics.csv", index=False)

    # 3. Joint models evaluation
    joint_registry = [
        ("ref_champion_154.11_chP_s52R", p_bt["chuanyu_ols"], r_bt["stage52"], p_sep["chuanyu_ols"], r_sep["stage52"]),
        ("ref_chuanyu_ols_143.50", p_bt["chuanyu_ols"], r_bt["chuanyu_ols"], p_sep["chuanyu_ols"], r_sep["chuanyu_ols"]),
        ("ref_stage52_hybrid_141.02", p_bt["stage52"], r_bt["stage52"], p_sep["stage52"], r_sep["stage52"]),
        ("ref_opt_clean_120.49", p_bt["opt_clean"], r_bt["opt_clean"], p_sep["opt_clean"], r_sep["opt_clean"]),
        ("neg_per_capita_P_s52R", p_bt["per_capita_neg"], r_bt["stage52"], p_sep["per_capita_neg"], r_sep["stage52"]),
        # Round 1 archived candidates (ctrl1=149.6935, ctrl2=150.2156)
        ("ctrl1_p_only_ridge5P_s52R", p_bt["ridge5"], r_bt["stage52"], p_sep["ridge5"], r_sep["stage52"]),
        ("ctrl2_r_only_chP_gen1R", p_bt["chuanyu_ols"], r_blend2_bt, p_sep["chuanyu_ols"], r_blend2_sep),
        ("gen1_ridge5P_blend_s52_juneDeW_R", p_bt["ridge5"], r_blend2_bt, p_sep["ridge5"], r_blend2_sep),
        ("gen2_decoupled_chLvlP_s52LvlR", p_dec1_bt, r_dec1_bt, p_dec1_sep, r_dec1_sep),
        ("gen3_conservative_ridge5P_s52OptShapeR", p_bt["ridge5"], r_dec3_bt, p_sep["ridge5"], r_dec3_sep),
        ("gen4_symmetric_decoupled_chS52Opt", p_dec4_bt, r_dec4_bt, p_dec4_sep, r_dec4_sep),
        # Round 2 financial-mechanism surgical candidates
        ("mech1_chP_s52R_weekdayHolidayCal", p_bt["chuanyu_ols"], r_bt["s52_whol"], p_sep["chuanyu_ols"], r_sep["s52_whol"]),
        ("mech2_chP_T1cutoff_s52R_weekdayHolidayCal", p_bt["t1_cutoff"], r_bt["s52_whol"], p_sep["t1_cutoff"], r_sep["s52_whol"]),
        ("mech3_chP_T1cutoff_s52R_orig", p_bt["t1_cutoff"], r_bt["stage52"], p_sep["t1_cutoff"], r_sep["stage52"]),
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

    # 4. Write Round 1 archived + Round 2 surgical mechanism CSVs (never overwrite historical champions!)
    cand_defs = [
        # Round 2 active surgical candidates (highest priority)
        (
            "mech1_chP_s52R_weekdayHolidayCal",
            "round2_surgical_redeem_only",
            p_sep["chuanyu_ols"],
            r_sep["s52_whol"],
            "P: 100% Chuanyu OLS P (identical to 154.1104); R: Stage 5.2 R with causal statutory weekday-holiday calibration (alpha=0.75, changes ONLY 2014-09-08 from 2.31 -> 1.66 百万元)",
            "Fixes Stage 5.2 R's structural weekday-holiday failure (+79% Labor Thu, +77% Labor Fri, +34% Dragon Boat Mon -> 0 pts) while leaving 29/30 days of Stage 5.2 R and 30/30 days of Chuanyu P 100% untouched.",
        ),
        (
            "mech2_chP_T1cutoff_s52R_weekdayHolidayCal",
            "round2_surgical_joint",
            p_sep["t1_cutoff"],
            r_sep["s52_whol"],
            "P: Chuanyu OLS P + 1 Yu'e Bao T-1 holiday interest-cutoff indicator (`is_t1_before_holiday`); R: Stage 5.2 R + causal statutory weekday-holiday calibration (alpha=0.75)",
            "Combines both verified financial mechanisms without L2 shrinkage: Yu'e Bao T-1 interest cutoff (6/6 historical holidays; 05-30 err -43.7% -> -4.7%) + Stage 5.2 R weekday-holiday cliff repair.",
        ),
        (
            "mech3_chP_T1cutoff_s52R_orig",
            "round2_surgical_purchase_only",
            p_sep["t1_cutoff"],
            r_sep["stage52"],
            "P: Chuanyu OLS P + `is_t1_before_holiday` (unshrunk OLS); R: 100% Stage 5.2 R (identical to 154.1104)",
            "Controlled Purchase-only test of Yu'e Bao T-1 interest-cutoff rule; by exact Tianchi additivity Score(mech2) = Score(mech1) + Score(mech3) - 154.1104.",
        ),
        # Round 1 archived candidates (retained for reproducibility)
        (
            "ctrl1_p_only_ridge5P_s52R",
            "round1_archived_online_149.6935",
            p_sep["ridge5"],
            r_sep["stage52"],
            "P: Chuanyu additive Ridge(alpha=5); R: 100% Stage 5.2 R",
            "Verified online 149.6935 (-4.4169 vs 154.1104; -9.815 on Purchase). Proved L2 shrinkage damages rare holiday/pre-holiday OLS coefficients on Sep 6 & Sep 27-30.",
        ),
        (
            "ctrl2_r_only_chP_gen1R",
            "round1_archived_online_150.2156",
            p_sep["chuanyu_ols"],
            r_blend2_sep,
            "P: 100% Chuanyu OLS P; R: 0.60 Stage 5.2 R + 0.40 June-deweighted Chuanyu Ridge10",
            "Verified online 150.2156 (-3.8948 vs 154.1104; -7.081 on Redeem). Proved blending Chuanyu R into ordinary/month-end days hurts Stage 5.2 R's superior day-of-month profile.",
        ),
        (
            "gen1_ridge5P_blend_s52_juneDeW_R",
            "round1_archived_superseded",
            p_sep["ridge5"],
            r_blend2_sep,
            "P: Ridge(alpha=5); R: 0.60 Stage 5.2 R + 0.40 June-deweighted Ridge10",
            "Superseded by Ctrl1/Ctrl2 online results (exact additivity implies 149.6935 + 150.2156 - 154.1104 = 145.7987).",
        ),
        (
            "gen2_decoupled_chLvlP_s52LvlR",
            "round1_archived_superseded",
            p_dec1_sep,
            r_dec1_sep,
            "Decoupled Level-Shape blend (archived Round 1)",
            "Archived Round 1 candidate.",
        ),
        (
            "gen3_conservative_ridge5P_s52OptShapeR",
            "round1_archived_superseded",
            p_sep["ridge5"],
            r_dec3_sep,
            "Conservative Ridge5 P + S52/OptClean shape R (archived Round 1)",
            "Archived Round 1 candidate.",
        ),
        (
            "gen4_symmetric_decoupled_chS52Opt",
            "round1_archived_superseded",
            p_dec4_sep,
            r_dec4_sep,
            "Symmetric Decoupled Level-Shape blend (archived Round 1)",
            "Archived Round 1 candidate.",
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

    assert hashlib.sha256(ch_path.read_bytes()).hexdigest() == OFFICIAL_SHA256
    assert hashlib.sha256(champ_path.read_bytes()).hexdigest() == champ_sha_before

    print("=== ROUND 2 FINANCIAL-MECHANISM CANDIDATES vs 154.1104 CHAMPION ===")
    show_models = [
        "ref_champion_154.11_chP_s52R",
        "mech1_chP_s52R_weekdayHolidayCal",
        "mech2_chP_T1cutoff_s52R_weekdayHolidayCal",
        "mech3_chP_T1cutoff_s52R_orig",
        "ctrl1_p_only_ridge5P_s52R",
        "ctrl2_r_only_chP_gen1R",
    ]
    cols = [
        "model", "raw_11f", "shape_11f", "stress_mean_2d_11f", "stress_min_2d_11f",
        "aug_month_cliff", "m4_raw", "sep_p_mean_m_yuan", "sep_r_mean_m_yuan",
        "sep_p_diff_vs_154_pct", "sep_r_diff_vs_154_pct",
    ]
    print(summary_df[summary_df["model"].isin(show_models)][cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n=== ROUND 2 SURGICAL CANDIDATE SHA256 FINGERPRINTS ===")
    for item in manifest[:3]:
        print(
            f"- [{item['role']}] {item['candidate_id']}: {item['sha256']} "
            f"(Sep P={item['sep_p_mean_m_yuan']:.3f}, R={item['sep_r_mean_m_yuan']:.3f} 百万元; "
            f"09-05P={item['sep_0905_p_m_yuan']:.2f}, 09-08R={item['sep_0908_r_m_yuan']:.2f}, 09-30P={item['sep_0930_p_m_yuan']:.2f})"
        )


if __name__ == "__main__":
    main()
