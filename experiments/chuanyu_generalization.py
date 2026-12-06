"""Unified generalization research runner targeting >156.8797 real online score.

Round 1 (archived): Ridge/June-deweight ablations (`ctrl1`=149.6935, `ctrl2`=150.2156).
Round 2 (archived): `mech1_chP_s52R_weekdayHolidayCal.csv` achieved **156.8797** (NEW
ALL-TIME CHAMPION, +2.7693 vs 154.1104) by fixing ONLY 2014-09-08 Redeem while keeping
all other 59 cells numerically identical (max abs diff 0) to the 154.1104 baseline;
`mech3` (OLS refit with T-1) scored 151.7936 (-2.3168), proving global refit hurts.
Round 3 (LOEO + Clean Non-Holiday Placebo verified surgical local calibrations built
directly on the frozen 156.8797 `Mech1` champion, zero global refitting):
- `surg1_mech1_plus_postHolDay1R`: fixes 2014-09-09 Redeem (Post-holiday Day+1 surge)
- `surg2_mech1_plus_T1localP`: local Yu'e Bao T-1 Purchase calibration on 09-05 & 09-30
- `surg3_mech1_plus_postHolDay1R_7dT1R`: fixes 2014-09-09 & 2014-09-30 Redeem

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
from experiments.stage4 import ROOT, cliff_points, fold_windows
from src.models.chuanyu_generalization import (
    FEN_PER_MILLION_YUAN,
    GOLDEN_WEEK_7D_T1_DATES,
    MULTIDAY_HOLIDAY_T1_DATES,
    POST_HOLIDAY_DAY1_DATES,
    apply_causal_local_event_calibration,
    apply_causal_weekday_holiday_calibration_r,
    causal_macro_level_diagnostic,
    compute_lead_time_drift_audit,
    evaluate_joint_regime_aware,
    evaluate_target_regime_aware,
    level_shape_decoupled_blend,
    predict_chuanyu_causal_outlier_r,
    predict_chuanyu_june_deweighted_r,
    predict_chuanyu_per_capita_p,
    predict_chuanyu_ridge_p,
    predict_chuanyu_t1_cutoff_p,
    run_strict_causal_event_audit,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL

OUT_DIR = ROOT / "results/metrics/chuanyu_generalization"
SUB_DIR = ROOT / "results/submissions/chuanyu_generalization"
SEP_DATES = pd.date_range("2014-09-01", "2014-09-30")
MECH1_CHAMPION_SHA256 = "b904b981e9f361fd7fd18d9d131c3bf8342dfbacfc0ee99fa345957546f4929f"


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


def _run_loeo_placebo_audit(
    daily_df: pd.DataFrame,
    m1_bt_months: pd.DataFrame,
    m1_sep_df: pd.DataFrame,
) -> pd.DataFrame:
    """Run Leave-One-Event-Out (LOEO) and uncontaminated non-holiday placebo audit across all 8 event hypotheses."""
    da = daily_df.copy()
    da["p_m28"] = da[P_COL].shift(1).rolling(28, min_periods=14).mean()
    da["r_m28"] = da[R_COL].shift(1).rolling(28, min_periods=14).mean()
    for col, pre in [(P_COL, "p"), (R_COL, "r")]:
        lags = pd.concat([da[col].shift(7 * k) for k in (1, 2, 3, 4)], axis=1)
        da[pre + "_wd4"] = lags.median(axis=1)

    cal = json.loads((ROOT / "configs/holiday_calendar.json").read_text(encoding="utf-8"))
    special_days = set(pd.to_datetime(cal["makeup_workdays"]))
    for h in cal["holidays"]:
        special_days.update(pd.date_range(h["start"], h["end"]))

    specs = [
        ("E1_7day_T1_Purchase_a0.60", "P", ["2013-09-30", "2014-01-30"], ["2014-09-30"], 0.60),
        ("E2_7day_T1_Redeem_a0.60", "R", ["2013-09-30", "2014-01-30"], ["2014-09-30"], 0.60),
        ("E3_AllMultiDay_T1_Purchase_a0.50", "P", ["2013-09-18", "2013-09-30", "2014-01-30", "2014-04-04", "2014-04-30", "2014-05-30"], ["2014-09-05", "2014-09-30"], 0.50),
        ("E4_PostHoliday_Day1_Redeem_a0.50", "R", ["2013-09-22", "2013-10-08", "2014-01-02", "2014-02-07", "2014-04-08", "2014-05-04", "2014-06-03"], ["2014-09-09"], 0.50),
        ("E5_PostHoliday_TueOnly_Redeem_a0.50", "R", ["2013-10-08", "2014-04-08", "2014-06-03"], ["2014-09-09"], 0.50),
        ("E6_Holiday_SatDay1_Purchase_a0.50", "P", ["2014-04-05", "2014-05-31"], ["2014-09-06"], 0.50),
        ("E7_MonthStart_Workday1_Purchase_a0.50", "P", ["2014-04-01", "2014-07-01", "2014-08-01"], ["2014-09-01"], 0.50),
    ]

    rows = []
    for name, tgt, ev_strs, sep_strs, alpha in specs:
        col = P_COL if tgt == "P" else R_COL
        bt_col = "purchase" if tgt == "P" else "redeem"
        mcol = "p_m28" if tgt == "P" else "r_m28"
        wcol = "p_wd4" if tgt == "P" else "r_wd4"
        dts = [pd.Timestamp(d) for d in ev_strs]
        ratios = {d: float(da.loc[d, col] / da.loc[d, mcol]) for d in dts}

        loeo_b, loeo_n, plac_b, plac_n = [], [], [], []
        for d in dts:
            med_r = float(np.median([ratios[x] for x in dts if x != d]))
            act = float(da.loc[d, col])
            bp = float(m1_bt_months.loc[d, bt_col]) if d in m1_bt_months.index else float(da.loc[d, wcol])
            np_val = (1.0 - alpha) * bp + alpha * (med_r * float(da.loc[d, mcol]))
            loeo_b.append(float(cliff_points(abs(bp - act) / act)))
            loeo_n.append(float(cliff_points(abs(np_val - act) / act)))

            for shift in (-14, -7, 14):
                pd_dt = d + pd.Timedelta(days=shift)
                if pd_dt in da.index and pd_dt not in special_days and pd.notna(da.loc[pd_dt, mcol]) and pd.notna(da.loc[pd_dt, wcol]):
                    pa = float(da.loc[pd_dt, col])
                    pb = float(m1_bt_months.loc[pd_dt, bt_col]) if pd_dt in m1_bt_months.index else float(da.loc[pd_dt, wcol])
                    pn = (1.0 - alpha) * pb + alpha * (med_r * float(da.loc[pd_dt, mcol]))
                    plac_b.append(float(cliff_points(abs(pb - pa) / pa)))
                    plac_n.append(float(cliff_points(abs(pn - pa) / pa)))

        ld = float(np.mean(loeo_n) - np.mean(loeo_b))
        pd_d = float(np.mean(plac_n) - np.mean(plac_b))
        rows.append(
            {
                "rule": name,
                "target": tgt,
                "n_events": len(dts),
                "alpha": alpha,
                "median_ratio_to_pre28d": float(np.median(list(ratios.values()))),
                "loeo_base_pts": float(np.mean(loeo_b)),
                "loeo_new_pts": float(np.mean(loeo_n)),
                "loeo_delta": ld,
                "n_placebo": len(plac_b),
                "clean_placebo_delta": pd_d,
                "gate_passed": bool(ld > 0.5 and pd_d <= 0.0),
                "sep_dates": ",".join(sep_strs),
            }
        )
    return pd.DataFrame(rows)


def _write_candidate_csv(path: Path, p_vals: np.ndarray, r_vals: np.ndarray, *, skip_if_frozen: bool = False) -> dict:
    """Write a candidate CSV unless frozen (preserving historical champion SHA256), returning stats."""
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
        "sep_0908_r_m_yuan": float(out.loc[out["date"] == "20140908", R_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0909_r_m_yuan": float(out.loc[out["date"] == "20140909", R_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0930_p_m_yuan": float(out.loc[out["date"] == "20140930", P_COL].iloc[0] / FEN_PER_MILLION_YUAN),
        "sep_0930_r_m_yuan": float(out.loc[out["date"] == "20140930", R_COL].iloc[0] / FEN_PER_MILLION_YUAN),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chuanyu generalization experiments targeting >156.8797.")
    parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    # Guard existing verified high-score champions (143.5028, 154.1104, and 156.8797 Mech1!)
    ch_path = ROOT / "results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv"
    champ154_path = ROOT / "results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv"
    mech1_path = SUB_DIR / "mech1_chP_s52R_weekdayHolidayCal.csv"
    assert hashlib.sha256(ch_path.read_bytes()).hexdigest() == OFFICIAL_SHA256
    champ154_sha_before = hashlib.sha256(champ154_path.read_bytes()).hexdigest()
    assert hashlib.sha256(mech1_path.read_bytes()).hexdigest() == MECH1_CHAMPION_SHA256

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
    windows = fold_windows()

    # Build Round 1 & Round 2 components
    p_ridge5_bt = _run_per_fold(lambda c, d: predict_chuanyu_ridge_p(daily_df, cutoff=c, pred_dates=d, alpha=5.0), tpl)
    p_ridge5_sep = predict_chuanyu_ridge_p(daily_df, cutoff="2014-08-31", pred_dates=SEP_DATES, alpha=5.0)
    p_t1_bt = _run_per_fold(lambda c, d: predict_chuanyu_t1_cutoff_p(daily_df, cutoff=c, pred_dates=d), tpl)
    p_t1_sep = predict_chuanyu_t1_cutoff_p(daily_df, cutoff="2014-08-31", pred_dates=SEP_DATES)
    r_junew_bt = _run_per_fold(lambda c, d: predict_chuanyu_june_deweighted_r(daily_df, cutoff=c, pred_dates=d, june_weight=0.25, alpha=10.0), tpl)
    r_junew_sep = predict_chuanyu_june_deweighted_r(daily_df, cutoff="2014-08-31", pred_dates=SEP_DATES, june_weight=0.25, alpha=10.0)
    p_percap_bt = _run_per_fold(lambda c, d: predict_chuanyu_per_capita_p(daily_df, users_s, cutoff=c, pred_dates=d, alpha=5.0), tpl)
    p_percap_sep = predict_chuanyu_per_capita_p(daily_df, users_s, cutoff="2014-08-31", pred_dates=SEP_DATES, alpha=5.0)

    s52_r_bt = bt["stage52"]["redeem"].to_numpy(float)
    s52_r_sep = sep["stage52"][R_COL].to_numpy(float)
    ch_p_bt = bt["chuanyu_ols"]["purchase"].to_numpy(float)
    ch_p_sep = sep["chuanyu_ols"][P_COL].to_numpy(float)

    # Mech1 (156.8797 champion) Redeem
    r_mech1_bt = s52_r_bt.copy()
    for fn, (_, pdates) in windows.items():
        mask = (folds == fn).to_numpy()
        r_mech1_bt[mask] = apply_causal_weekday_holiday_calibration_r(
            daily_df, cutoff=pdates[0] - pd.Timedelta(days=1), pred_dates=pdates, base_redeem_pred=r_mech1_bt[mask], blend_alpha=0.75, only_weekday_holiday=True
        )
    r_mech1_sep = apply_causal_weekday_holiday_calibration_r(
        daily_df, cutoff="2014-08-31", pred_dates=SEP_DATES, base_redeem_pred=s52_r_sep, blend_alpha=0.75, only_weekday_holiday=True
    )

    # Round 3 Surgical Local Calibrations built directly on frozen 156.8797 Mech1 (ZERO global refitting!)
    # Surg1: Post-holiday Day+1 Redeem backlog surge (E4, n=7, alpha=0.50 -> changes ONLY 2014-09-09 R)
    r_surg1_bt = r_mech1_bt.copy()
    for fn, (_, pdates) in windows.items():
        mask = (folds == fn).to_numpy()
        r_surg1_bt[mask] = apply_causal_local_event_calibration(
            daily_df, target_col=R_COL, cutoff=pdates[0] - pd.Timedelta(days=1), pred_dates=pdates, base_pred=r_surg1_bt[mask], event_dates=POST_HOLIDAY_DAY1_DATES, blend_alpha=0.50
        )
    r_surg1_sep = apply_causal_local_event_calibration(
        daily_df, target_col=R_COL, cutoff="2014-08-31", pred_dates=SEP_DATES, base_pred=r_mech1_sep, event_dates=POST_HOLIDAY_DAY1_DATES, blend_alpha=0.50
    )

    # Surg2: Local multi-day Holiday T-1 Purchase interest cutoff (E3, n=6, alpha=0.50 -> changes ONLY 09-05 & 09-30 P)
    p_surg2_bt = ch_p_bt.copy()
    for fn, (_, pdates) in windows.items():
        mask = (folds == fn).to_numpy()
        p_surg2_bt[mask] = apply_causal_local_event_calibration(
            daily_df, target_col=P_COL, cutoff=pdates[0] - pd.Timedelta(days=1), pred_dates=pdates, base_pred=p_surg2_bt[mask], event_dates=MULTIDAY_HOLIDAY_T1_DATES, blend_alpha=0.50
        )
    p_surg2_sep = apply_causal_local_event_calibration(
        daily_df, target_col=P_COL, cutoff="2014-08-31", pred_dates=SEP_DATES, base_pred=ch_p_sep, event_dates=MULTIDAY_HOLIDAY_T1_DATES, blend_alpha=0.50
    )

    # Surg3: Post-holiday Day+1 Redeem (09-09) + 7-day Golden Week T-1 Redeem (09-30, E2, n=2, alpha=0.60)
    r_surg3_bt = r_surg1_bt.copy()
    for fn, (_, pdates) in windows.items():
        mask = (folds == fn).to_numpy()
        r_surg3_bt[mask] = apply_causal_local_event_calibration(
            daily_df, target_col=R_COL, cutoff=pdates[0] - pd.Timedelta(days=1), pred_dates=pdates, base_pred=r_surg3_bt[mask], event_dates=GOLDEN_WEEK_7D_T1_DATES, blend_alpha=0.60
        )
    r_surg3_sep = apply_causal_local_event_calibration(
        daily_df, target_col=R_COL, cutoff="2014-08-31", pred_dates=SEP_DATES, base_pred=r_surg1_sep, event_dates=GOLDEN_WEEK_7D_T1_DATES, blend_alpha=0.60
    )

    # Save LOEO + Clean Placebo audit CSV
    m1_bt_months = pd.DataFrame(
        {"report_date": tpl["report_date"], "fold": folds, "purchase": ch_p_bt, "redeem": r_mech1_bt}
    )
    m1_bt_months = m1_bt_months[m1_bt_months["fold"].str.startswith("month_")].set_index("report_date").sort_index()
    m1_sep_df = pd.DataFrame({"p": ch_p_sep, "r": r_mech1_sep}, index=SEP_DATES)
    loeo_df = _run_loeo_placebo_audit(daily_df, m1_bt_months, m1_sep_df)
    loeo_df.to_csv(OUT_DIR / "event_loeo_placebo_audit.csv", index=False)

    # Strict chronological, forecast-origin-frozen event audit + strengthened placebos + lead-time drift
    prev_bt_months = pd.DataFrame(
        {"report_date": tpl["report_date"], "fold": folds, "purchase": ch_p_bt, "redeem": s52_r_bt}
    )
    prev_bt_months = prev_bt_months[prev_bt_months["fold"].str.startswith("month_")].set_index("report_date").sort_index()
    cal_raw = json.loads((ROOT / "configs/holiday_calendar.json").read_text(encoding="utf-8"))
    hol_set: set[pd.Timestamp] = set()
    for h in cal_raw["holidays"]:
        hol_set.update(pd.date_range(h["start"], h["end"]))
    makeup_set = set(pd.to_datetime(cal_raw["makeup_workdays"]))
    from src.models.chuanyu_generalization import _holiday_date_set

    mech1_hol_pool_2014 = sorted(
        d.strftime("%Y-%m-%d")
        for d in _holiday_date_set()
        if pd.Timestamp("2014-04-01") <= d <= pd.Timestamp("2014-08-31")
    )
    mech1_wd_hol_2014 = sorted(
        d.strftime("%Y-%m-%d")
        for d in _holiday_date_set()
        if pd.Timestamp("2014-04-01") <= d <= pd.Timestamp("2014-08-31") and d.dayofweek < 5
    )
    strict_specs = [
        (
            "PosCtrl_Mech1_Production_R_a0.75",
            "R",
            mech1_wd_hol_2014,
            ["2014-09-08"],
            0.75,
            True,
            mech1_hol_pool_2014,
            "2014-04-01",
        ),
        ("E4_PostHoliday_Day1_Redeem_a0.50", "R", ["2013-09-22", "2013-10-08", "2014-01-02", "2014-02-07", "2014-04-08", "2014-05-04", "2014-06-03"], ["2014-09-09"], 0.50, False),
        ("E3_AllMultiDay_T1_Purchase_a0.50", "P", ["2013-09-18", "2013-09-30", "2014-01-30", "2014-04-04", "2014-04-30", "2014-05-30"], ["2014-09-05", "2014-09-30"], 0.50, False),
        ("E2_7day_T1_Redeem_a0.60", "R", ["2013-09-30", "2014-01-30"], ["2014-09-30"], 0.60, False),
        ("E1_7day_T1_Purchase_a0.60", "P", ["2013-09-30", "2014-01-30"], ["2014-09-30"], 0.60, False),
        ("E5_PostHoliday_TueOnly_Redeem_a0.50", "R", ["2013-10-08", "2014-04-08", "2014-06-03"], ["2014-09-09"], 0.50, False),
        ("E6_Holiday_SatDay1_Purchase_a0.50", "P", ["2014-04-05", "2014-05-31"], ["2014-09-06"], 0.50, False),
        ("E7_MonthStart_Workday1_Purchase_a0.50", "P", ["2014-04-01", "2014-07-01", "2014-08-01"], ["2014-09-01"], 0.50, False),
    ]
    strict_sum, strict_det = run_strict_causal_event_audit(
        daily_df,
        m1_bt_months,
        prev_bt_months,
        holidays=hol_set,
        makeup_workdays=makeup_set,
        specs=strict_specs,
    )
    strict_sum.to_csv(OUT_DIR / "event_strict_causal_audit.csv", index=False)
    strict_det.to_csv(OUT_DIR / "event_strict_causal_details.csv", index=False)
    drift_df = compute_lead_time_drift_audit(daily_df)
    drift_df.to_csv(OUT_DIR / "lead_time_drift_audit.csv", index=False)

    # Joint evaluation registry
    r_blend2_bt = 0.60 * s52_r_bt + 0.40 * r_junew_bt
    r_blend2_sep = 0.60 * s52_r_sep + 0.40 * r_junew_sep
    p_bt = {k: v["purchase"].to_numpy(float) for k, v in bt.items()}
    p_bt.update({"ridge5": p_ridge5_bt})
    p_sep = {k: v[P_COL].to_numpy(float) for k, v in sep.items()}
    p_sep.update({"ridge5": p_ridge5_sep})
    r_bt = {k: v["redeem"].to_numpy(float) for k, v in bt.items()}
    r_sep = {k: v[R_COL].to_numpy(float) for k, v in sep.items()}
    p_dec1_bt, p_dec1_sep = _fold_decoupled_blend(folds, ch_p_bt, ch_p_sep, p_bt, p_sep, {"ridge5": 0.55, "opt_clean": 0.25, "stage52": 0.20})
    r_dec1_bt, r_dec1_sep = _fold_decoupled_blend(folds, s52_r_bt, s52_r_sep, r_bt, r_sep, {"stage52": 0.60, "opt_clean": 0.25, "ledger_m2e": 0.15})
    p_dec4_bt, p_dec4_sep = _fold_decoupled_blend(folds, ch_p_bt, ch_p_sep, p_bt, p_sep, {"chuanyu_ols": 0.50, "opt_clean": 0.30, "stage52": 0.20})
    r_dec4_bt, r_dec4_sep = _fold_decoupled_blend(folds, s52_r_bt, s52_r_sep, r_bt, r_sep, {"stage52": 0.50, "chuanyu_ols": 0.50})
    r_dec3_bt, r_dec3_sep = _fold_decoupled_blend(folds, s52_r_bt, s52_r_sep, r_bt, r_sep, {"stage52": 0.70, "opt_clean": 0.30})

    joint_registry = [
        ("ref_champion_156.88_mech1", ch_p_bt, r_mech1_bt, ch_p_sep, r_mech1_sep),
        ("ref_prev_champion_154.11_chP_s52R", ch_p_bt, s52_r_bt, ch_p_sep, s52_r_sep),
        ("ref_chuanyu_ols_143.50", ch_p_bt, r_bt["chuanyu_ols"], ch_p_sep, r_sep["chuanyu_ols"]),
        ("ref_stage52_hybrid_141.02", p_bt["stage52"], s52_r_bt, p_sep["stage52"], s52_r_sep),
        ("neg_per_capita_P_s52R", p_percap_bt, s52_r_bt, p_percap_sep, s52_r_sep),
        # Round 1 & 2 archived
        ("ctrl1_p_only_ridge5P_s52R", p_ridge5_bt, s52_r_bt, p_ridge5_sep, s52_r_sep),
        ("ctrl2_r_only_chP_gen1R", ch_p_bt, r_blend2_bt, ch_p_sep, r_blend2_sep),
        ("gen1_ridge5P_blend_s52_juneDeW_R", p_ridge5_bt, r_blend2_bt, p_ridge5_sep, r_blend2_sep),
        ("gen2_decoupled_chLvlP_s52LvlR", p_dec1_bt, r_dec1_bt, p_dec1_sep, r_dec1_sep),
        ("gen3_conservative_ridge5P_s52OptShapeR", p_ridge5_bt, r_dec3_bt, p_ridge5_sep, r_dec3_sep),
        ("gen4_symmetric_decoupled_chS52Opt", p_dec4_bt, r_dec4_bt, p_dec4_sep, r_dec4_sep),
        ("mech1_chP_s52R_weekdayHolidayCal", ch_p_bt, r_mech1_bt, ch_p_sep, r_mech1_sep),
        ("mech2_chP_T1cutoff_s52R_weekdayHolidayCal", p_t1_bt, r_mech1_bt, p_t1_sep, r_mech1_sep),
        ("mech3_chP_T1cutoff_s52R_orig", p_t1_bt, s52_r_bt, p_t1_sep, s52_r_sep),
        # Round 3 LOEO + Clean Placebo surgical candidates on top of 156.8797 Mech1
        ("surg1_mech1_plus_postHolDay1R", ch_p_bt, r_surg1_bt, ch_p_sep, r_surg1_sep),
        ("surg2_mech1_plus_T1localP", p_surg2_bt, r_mech1_bt, p_surg2_sep, r_mech1_sep),
        ("surg3_mech1_plus_postHolDay1R_7dT1R", ch_p_bt, r_surg3_bt, ch_p_sep, r_surg3_sep),
    ]

    sum_rows, fold_dfs, daily_dfs = [], [], []
    for name, pb, rb, ps, rs in joint_registry:
        s, fdf = evaluate_joint_regime_aware(
            folds, tpl["purchase_actual"].to_numpy(float), tpl["redeem_actual"].to_numpy(float), pb, rb
        )
        fdf["model"] = name
        dp = np.abs(ps - ch_p_sep) / ch_p_sep * 100.0
        dr = np.abs(rs - r_mech1_sep) / r_mech1_sep * 100.0
        causal_diag = causal_macro_level_diagnostic(daily_df, cutoff="2014-08-31", pred_p=ps, pred_r=rs)
        sum_rows.append(
            {
                "model": name,
                **s,
                "sep_p_mean_m_yuan": float(ps.mean() / FEN_PER_MILLION_YUAN),
                "sep_r_mean_m_yuan": float(rs.mean() / FEN_PER_MILLION_YUAN),
                "sep_p_diff_vs_mech1_pct": float(dp.mean()),
                "sep_r_diff_vs_mech1_pct": float(dr.mean()),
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

    # Candidate manifest (Round 3 surgical + frozen 156.8797 Mech1 + archived Round 1/2)
    cand_defs = [
        (
            "surg1_mech1_plus_postHolDay1R",
            "round3_downgraded_low_confidence_hold_mech1",
            ch_p_sep,
            r_surg1_sep,
            False,
            "Mech1 (156.8797) + causal Post-Holiday Day+1 Redeem calibration (alpha=0.50); changes ONLY 2014-09-09 Redeem (2.99 -> 3.55 百万元), all other 59 cells numerically identical to Mech1.",
            "DOWNGRADED under strict forecast-origin-frozen audit: chronological dPts=+2.36 [90% CI +0.69, +4.04] (n=6), but same-weekday placebo separation is weak (P1=-0.21, P3_Mech1=-0.09), 1.598x pre28 ratio is growth-confounded (detrended same-month median is only 1.13x, matching Mech1's existing 2.99=1.14x prediction), and failed strict promotion gate. Recommend holding Mech1 (156.8797).",
        ),
        (
            "surg2_mech1_plus_T1localP",
            "round3_rejected_not_recommended",
            p_surg2_sep,
            r_mech1_sep,
            False,
            "Mech1 (156.8797) + causal local Multi-Day Holiday T-1 Purchase calibration (alpha=0.50, ZERO OLS refit); changes ONLY 2014-09-05 P (2.62 -> 2.27) & 2014-09-30 P (3.29 -> 2.60 百万元), all other 58 cells numerically identical to Mech1.",
            "REJECTED under strict forecast-origin-frozen audit: chronological n=4 90% CI [-0.78, +5.79] crosses zero, P1_SameWD=-0.12 (noise), 2014-01-30 lost -3.69 pts due to lead=30 baseline drift, and its ONLY Mech1 fold event (2014-05-30) moved UPWARD (+0.32) — opposite to September's downward edits.",
        ),
        (
            "surg3_mech1_plus_postHolDay1R_7dT1R",
            "round3_rejected_not_recommended",
            ch_p_sep,
            r_surg3_sep,
            False,
            "Mech1 (156.8797) + Post-Holiday Day+1 Redeem (09-09: 2.99 -> 3.55) + 7-Day Golden Week T-1 Redeem (09-30: 3.10 -> 2.24 百万元); changes ONLY 2 Redeem cells.",
            "REJECTED under strict forecast-origin-frozen audit: E2 (09-30 R) has n_eval=1 (n_prior=1, n_Mech1=0), lead=30 suffers 13.9%-22.5% baseline drift, and 2013-09-30/2014-01-30 hyper-growth ratios are not comparable to Q3-end 2014-09-30.",
        ),
        (
            "mech1_chP_s52R_weekdayHolidayCal",
            "round2_online_champion_156.8797_frozen",
            ch_p_sep,
            r_mech1_sep,
            True,
            "NEW ALL-TIME CHAMPION (156.8797): Chuanyu OLS P + Stage 5.2 R with causal weekday-holiday calibration (changes ONLY 2014-09-08 R: 2.31 -> 1.66 百万元; remaining 59 cells numerically identical to 154.1104).",
            "Verified online 156.8797 (+2.7693 vs 154.1104). File frozen byte-for-byte.",
        ),
        (
            "mech3_chP_T1cutoff_s52R_orig",
            "round2_archived_online_151.7936",
            p_t1_sep,
            s52_r_sep,
            False,
            "Chuanyu OLS P refitted with is_t1_before_holiday + Stage 5.2 R.",
            "Verified online 151.7936 (-2.3168 vs 154.1104); proved global OLS refitting hurts.",
        ),
        (
            "mech2_chP_T1cutoff_s52R_weekdayHolidayCal",
            "round2_archived_theoretical_154.5629",
            p_t1_sep,
            r_mech1_sep,
            False,
            "Combined Mech3 P + Mech1 R (theoretical 154.5629, not submitted).",
            "Superseded by Mech1 (156.8797).",
        ),
        (
            "ctrl1_p_only_ridge5P_s52R",
            "round1_archived_online_149.6935",
            p_ridge5_sep,
            s52_r_sep,
            False,
            "Chuanyu Ridge(alpha=5) P + Stage 5.2 R.",
            "Verified online 149.6935 (-4.4169 vs 154.1104).",
        ),
        (
            "ctrl2_r_only_chP_gen1R",
            "round1_archived_online_150.2156",
            ch_p_sep,
            r_blend2_sep,
            False,
            "Chuanyu OLS P + 0.60 Stage 5.2 R + 0.40 June-deweighted Ridge10 R.",
            "Verified online 150.2156 (-3.8948 vs 154.1104).",
        ),
    ]

    sum_by_model = summary_df.set_index("model").to_dict(orient="index")
    manifest = []
    sep_comp = pd.DataFrame(
        {"report_date": SEP_DATES.strftime("%Y-%m-%d"), "mech1_156_p": ch_p_sep, "mech1_156_r": r_mech1_sep}
    )
    for cid, role, ps, rs, frozen, structure, rationale in cand_defs:
        info = _write_candidate_csv(SUB_DIR / f"{cid}.csv", ps, rs, skip_if_frozen=frozen)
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

    # Final integrity guards on ALL 3 historical champions
    assert hashlib.sha256(ch_path.read_bytes()).hexdigest() == OFFICIAL_SHA256
    assert hashlib.sha256(champ154_path.read_bytes()).hexdigest() == champ154_sha_before
    assert hashlib.sha256(mech1_path.read_bytes()).hexdigest() == MECH1_CHAMPION_SHA256

    print("=== LOEO + CLEAN PLACEBO AUDIT ===")
    print(loeo_df[["rule", "n_events", "loeo_base_pts", "loeo_new_pts", "loeo_delta", "clean_placebo_delta", "gate_passed"]].to_string(index=False, float_format=lambda x: f"{x:+.2f}" if abs(x) < 10 else f"{x:.2f}"))
    print("\n=== ROUND 3 SURGICAL CANDIDATES vs 156.8797 MECH1 CHAMPION ===")
    show = ["ref_champion_156.88_mech1", "surg1_mech1_plus_postHolDay1R", "surg2_mech1_plus_T1localP", "surg3_mech1_plus_postHolDay1R_7dT1R"]
    print(summary_df[summary_df["model"].isin(show)][["model", "raw_11f", "m4_raw", "shape_11f", "stress_mean_2d_11f", "aug_month_cliff", "sep_p_mean_m_yuan", "sep_r_mean_m_yuan"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n=== ROUND 3 CANDIDATE SHA256 FINGERPRINTS ===")
    for item in manifest[:3]:
        print(f"- {item['candidate_id']}: {item['sha256']} (09-05P={item['sep_0905_p_m_yuan']:.2f}, 09-08R={item['sep_0908_r_m_yuan']:.2f}, 09-09R={item['sep_0909_r_m_yuan']:.2f}, 09-30P={item['sep_0930_p_m_yuan']:.2f}, 09-30R={item['sep_0930_r_m_yuan']:.2f})")


if __name__ == "__main__":
    main()
