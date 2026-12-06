"""Anti-leakage, 2D stress, frozen-champion guards, LOEO audit & Round-3 surgical isolation tests."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments.chuanyu_generalization import MECH1_CHAMPION_SHA256, OUT_DIR, SUB_DIR
from experiments.chuanyu_reconstructed import OFFICIAL_SHA256, SUB_DIR as BASE_SUB_DIR
from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.models.chuanyu_generalization import (
    POST_HOLIDAY_DAY1_DATES,
    apply_causal_local_event_calibration,
    apply_causal_weekday_holiday_calibration_r,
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


@pytest.mark.parametrize(
    ("cutoff_str", "pred_start", "pred_end"),
    [
        ("2014-04-30", "2014-05-01", "2014-05-31"),
        ("2014-06-30", "2014-07-01", "2014-07-31"),
        ("2014-07-31", "2014-08-01", "2014-08-31"),
    ],
)
def test_generalization_models_strict_cutoff_anti_leakage(cutoff_str: str, pred_start: str, pred_end: str):
    """Perturbing all target labels and user counts strictly after cutoff must not change predictions."""
    rng = np.random.default_rng(41)
    dates = pd.date_range("2014-03-01", "2014-08-31")
    base = pd.DataFrame(
        {
            P_COL: rng.uniform(1.8e8, 3.6e8, size=len(dates)),
            R_COL: rng.uniform(1.8e8, 3.6e8, size=len(dates)),
        },
        index=dates,
    )
    users = pd.Series(np.linspace(9000.0, 12500.0, len(dates)), index=dates)

    pert = base.copy()
    users_pert = users.copy()
    cutoff = pd.Timestamp(cutoff_str)
    pert.loc[pert.index > cutoff, [P_COL, R_COL]] *= 6.0
    users_pert.loc[users_pert.index > cutoff] *= 3.0

    pred_dates = pd.date_range(pred_start, pred_end)
    dummy_base_r = np.full(len(pred_dates), 2.5e8)

    np.testing.assert_allclose(
        apply_causal_local_event_calibration(
            base, target_col=R_COL, cutoff=cutoff, pred_dates=pred_dates, base_pred=dummy_base_r, event_dates=POST_HOLIDAY_DAY1_DATES
        ),
        apply_causal_local_event_calibration(
            pert, target_col=R_COL, cutoff=cutoff, pred_dates=pred_dates, base_pred=dummy_base_r, event_dates=POST_HOLIDAY_DAY1_DATES
        ),
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        apply_causal_weekday_holiday_calibration_r(base, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=dummy_base_r),
        apply_causal_weekday_holiday_calibration_r(pert, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=dummy_base_r),
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        predict_chuanyu_ridge_p(base, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
        predict_chuanyu_ridge_p(pert, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        predict_chuanyu_t1_cutoff_p(base, cutoff=cutoff, pred_dates=pred_dates),
        predict_chuanyu_t1_cutoff_p(pert, cutoff=cutoff, pred_dates=pred_dates),
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        predict_chuanyu_june_deweighted_r(base, cutoff=cutoff, pred_dates=pred_dates, june_weight=0.25, alpha=10.0),
        predict_chuanyu_june_deweighted_r(pert, cutoff=cutoff, pred_dates=pred_dates, june_weight=0.25, alpha=10.0),
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        predict_chuanyu_causal_outlier_r(base, cutoff=cutoff, pred_dates=pred_dates, upper_quantile=0.90, outlier_weight=0.25, alpha=10.0),
        predict_chuanyu_causal_outlier_r(pert, cutoff=cutoff, pred_dates=pred_dates, upper_quantile=0.90, outlier_weight=0.25, alpha=10.0),
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        predict_chuanyu_per_capita_p(base, users, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
        predict_chuanyu_per_capita_p(pert, users_pert, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
        rtol=0.0,
        atol=1e-9,
    )


def test_2d_independent_stress_grid_additivity_and_bounds():
    """Verify 2D independent (delta_P, delta_R) stress grid equals exact 0.45/0.55 combination of marginals."""
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    sub = db[db["model"] == "surg1_mech1_plus_postHolDay1R"].reset_index(drop=True)
    folds = sub["fold"]
    ap = sub["purchase_actual"].to_numpy(float)
    ar = sub["redeem_actual"].to_numpy(float)
    pp = sub["purchase"].to_numpy(float)
    pr = sub["redeem"].to_numpy(float)

    j_sum, _ = evaluate_joint_regime_aware(folds, ap, ar, pp, pr)
    p_sum = evaluate_target_regime_aware(folds, ap, pp)
    r_sum = evaluate_target_regime_aware(folds, ar, pr)

    assert abs(j_sum["stress_mean_2d_11f"] - (0.45 * p_sum["stress_mean_11f"] + 0.55 * r_sum["stress_mean_11f"])) < 1e-9
    assert abs(j_sum["stress_min_2d_11f"] - (0.45 * p_sum["stress_min_11f"] + 0.55 * r_sum["stress_min_11f"])) < 1e-9
    assert j_sum["stress_min_2d_11f"] <= j_sum["stress_opp_shock_11f"] <= j_sum["stress_mean_2d_11f"] + 1e-6


def test_level_shape_decoupled_blend_preserves_exact_anchor_mean():
    anchor = np.array([2.0, 3.0, 4.0]) * 1e8
    c1 = np.array([1.0, 2.0, 3.0]) * 1e8
    c2 = np.array([3.0, 3.0, 3.0]) * 1e8
    out = level_shape_decoupled_blend(anchor, {"c1": c1, "c2": c2}, {"c1": 0.5, "c2": 0.5})
    assert abs(float(out.mean()) - float(anchor.mean())) < 1e-6


def test_frozen_champions_ledger_loeo_audit_and_round3_surgical_isolation():
    """Verify frozen champions (143.5028, 154.1104, 156.8797), online ledger, LOEO audit, and Round-3 surgical isolation."""
    assert hashlib.sha256((BASE_SUB_DIR / "chuanyu_reconstructed.csv").read_bytes()).hexdigest() == OFFICIAL_SHA256
    mech1_path = SUB_DIR / "mech1_chP_s52R_weekdayHolidayCal.csv"
    assert hashlib.sha256(mech1_path.read_bytes()).hexdigest() == MECH1_CHAMPION_SHA256
    mech1_df = pd.read_csv(mech1_path, header=None, names=["date", "p", "r"])
    champ_df = pd.read_csv(ROOT / "results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv", header=None, names=["date", "p", "r"])

    # Verify all PR #23 online scores archived in online_submissions.json
    ledger = json.loads((ROOT / "results/submissions/online_submissions.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in ledger["submissions"]}
    assert by_id["mech1_chP_s52R_weekdayHolidayCal"]["online"]["score"] == 156.8797
    assert by_id["mech1_chP_s52R_weekdayHolidayCal"]["csv_sha256"] == MECH1_CHAMPION_SHA256
    assert by_id["mech3_chP_T1cutoff_s52R_orig"]["online"]["score"] == 151.7936
    assert by_id["ctrl1_p_only_ridge5P_s52R"]["online"]["score"] == 149.6935
    assert by_id["ctrl2_r_only_chP_gen1R"]["online"]["score"] == 150.2156

    mech1 = by_id["mech1_chP_s52R_weekdayHolidayCal"]
    mech3 = by_id["mech3_chP_T1cutoff_s52R_orig"]
    assert by_id[ledger["champion_submission_id"]]["online"]["score"] >= mech1["online"]["score"]
    assert mech1["online"]["score"] == 156.8797 and mech3["online"]["score"] == 151.7936
    assert mech1["csv_sha256"] == "b904b981e9f361fd7fd18d9d131c3bf8342dfbacfc0ee99fa345957546f4929f"
    assert hashlib.sha256((ROOT / mech1["csv_path"]).read_bytes()).hexdigest() == mech1["csv_sha256"]
    inferred, = (r for r in ledger["derived_scores_without_submission"] if r["id"].startswith("mech2_"))
    assert inferred["id"] not in by_id and inferred["theoretical_score"] == 154.5629
    assert round(mech1["online"]["score"] + mech3["online"]["score"] - 154.1104, 4) == inferred["theoretical_score"]

    # Verify LOEO + clean placebo audit artifact
    loeo = pd.read_csv(OUT_DIR / "event_loeo_placebo_audit.csv")
    assert len(loeo) == 7
    assert bool(loeo.loc[loeo["rule"] == "E4_PostHoliday_Day1_Redeem_a0.50", "gate_passed"].iloc[0])
    assert bool(loeo.loc[loeo["rule"] == "E3_AllMultiDay_T1_Purchase_a0.50", "gate_passed"].iloc[0])
    assert not bool(loeo.loc[loeo["rule"] == "E6_Holiday_SatDay1_Purchase_a0.50", "gate_passed"].iloc[0])

    # Verify complete 11-fold/date coverage and SHA256 for all manifest entries
    expected_windows = fold_windows()
    expected_folds = set(expected_windows.keys())
    fm = pd.read_csv(OUT_DIR / "fold_metrics.csv")
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    manifest = json.loads((OUT_DIR / "candidates_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 8

    for item in manifest:
        cid = item["candidate_id"]
        fm_m = fm[fm["model"] == cid].set_index("fold")
        db_m = db[db["model"] == cid]
        assert set(fm_m.index) == expected_folds
        assert set(db_m["fold"].unique()) == expected_folds
        for fold, grp in db_m.groupby("fold"):
            expected_dates = [str(d.date()) for d in expected_windows[fold][1]]
            assert sorted(grp["report_date"].astype(str).tolist()) == expected_dates
            recomp = summarize_fold(
                grp[["purchase_actual", "redeem_actual"]].to_numpy(dtype=float),
                grp[["purchase", "redeem"]].to_numpy(dtype=float),
            )
            assert abs(float(fm_m.loc[fold, "cliff"]) - float(recomp["cliff"])) < 1e-3

        csv_path = ROOT / item["path"]
        assert csv_path.exists()
        assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == item["sha256"]

    # Round-3 exact surgical isolation checks against frozen 156.8797 Mech1 champion
    s1 = pd.read_csv(SUB_DIR / "surg1_mech1_plus_postHolDay1R.csv", header=None, names=["date", "p", "r"])
    s2 = pd.read_csv(SUB_DIR / "surg2_mech1_plus_T1localP.csv", header=None, names=["date", "p", "r"])
    s3 = pd.read_csv(SUB_DIR / "surg3_mech1_plus_postHolDay1R_7dT1R.csv", header=None, names=["date", "p", "r"])

    # surg1 changes ONLY 2014-09-09 Redeem
    np.testing.assert_allclose(s1["p"].to_numpy(), mech1_df["p"].to_numpy(), rtol=0.0, atol=1e-9)
    mask_0909 = s1["date"].astype(str) == "20140909"
    np.testing.assert_allclose(s1.loc[~mask_0909, "r"].to_numpy(), mech1_df.loc[~mask_0909, "r"].to_numpy(), rtol=0.0, atol=1e-9)
    assert s1.loc[mask_0909, "r"].iloc[0] > mech1_df.loc[mask_0909, "r"].iloc[0]

    # surg2 changes ONLY 2014-09-05 & 2014-09-30 Purchase
    np.testing.assert_allclose(s2["r"].to_numpy(), mech1_df["r"].to_numpy(), rtol=0.0, atol=1e-9)
    mask_t1 = s2["date"].astype(str).isin(["20140905", "20140930"])
    np.testing.assert_allclose(s2.loc[~mask_t1, "p"].to_numpy(), mech1_df.loc[~mask_t1, "p"].to_numpy(), rtol=0.0, atol=1e-9)
    assert (s2.loc[mask_t1, "p"].to_numpy() < mech1_df.loc[mask_t1, "p"].to_numpy()).all()

    # surg3 changes ONLY 2014-09-09 & 2014-09-30 Redeem
    np.testing.assert_allclose(s3["p"].to_numpy(), mech1_df["p"].to_numpy(), rtol=0.0, atol=1e-9)
    mask_s3 = s3["date"].astype(str).isin(["20140909", "20140930"])
    np.testing.assert_allclose(s3.loc[~mask_s3, "r"].to_numpy(), mech1_df.loc[~mask_s3, "r"].to_numpy(), rtol=0.0, atol=1e-9)


    # Exact Round-2 surgical alignment: mech1 changes ONLY 2014-09-08 Redeem (29/30 R & 30/30 P identical to 154.1104)
    m1 = pd.read_csv(SUB_DIR / "mech1_chP_s52R_weekdayHolidayCal.csv", header=None, names=["date", "p", "r"])
    m2 = pd.read_csv(SUB_DIR / "mech2_chP_T1cutoff_s52R_weekdayHolidayCal.csv", header=None, names=["date", "p", "r"])
    m3 = pd.read_csv(SUB_DIR / "mech3_chP_T1cutoff_s52R_orig.csv", header=None, names=["date", "p", "r"])
    np.testing.assert_allclose(m1["p"].to_numpy(), champ_df["p"].to_numpy(), rtol=0.0, atol=1e-9)
    non_0908 = m1["date"].astype(str) != "20140908"
    np.testing.assert_allclose(m1.loc[non_0908, "r"].to_numpy(), champ_df.loc[non_0908, "r"].to_numpy(), rtol=0.0, atol=1e-9)
    assert m1.loc[~non_0908, "r"].iloc[0] < champ_df.loc[~non_0908, "r"].iloc[0]
    # Additivity alignment: mech2 = (mech3 P, mech1 R)
    np.testing.assert_allclose(m2["p"].to_numpy(), m3["p"].to_numpy(), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(m2["r"].to_numpy(), m1["r"].to_numpy(), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(m3["r"].to_numpy(), champ_df["r"].to_numpy(), rtol=0.0, atol=1e-9)


def test_strict_causal_event_audit_zero_future_leakage():
    """Mutating all data strictly after an event's month-start cutoff must NOT change its causal prediction."""
    from experiments.chuanyu_reconstructed import load_daily_series_from_eda
    from src.models.chuanyu_generalization import run_strict_causal_event_audit

    daily = load_daily_series_from_eda(ROOT / "results/eda/daily_activity.csv")
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    m1 = db[(db["model"] == "ref_champion_156.88_mech1") & (db["fold"].str.startswith("month_"))].copy()
    m1["report_date"] = pd.to_datetime(m1["report_date"])
    m1 = m1.set_index("report_date").sort_index()
    prev = db[(db["model"] == "ref_prev_champion_154.11_chP_s52R") & (db["fold"].str.startswith("month_"))].copy()
    prev["report_date"] = pd.to_datetime(prev["report_date"])
    prev = prev.set_index("report_date").sort_index()

    cal = json.loads((ROOT / "configs/holiday_calendar.json").read_text(encoding="utf-8"))
    hols = set()
    for h in cal["holidays"]:
        hols.update(pd.date_range(h["start"], h["end"]))
    makeups = set(pd.to_datetime(cal["makeup_workdays"]))

    specs = [
        ("E4_PostHoliday_Day1_Redeem_a0.50", "R", ["2013-09-22", "2013-10-08", "2014-01-02", "2014-02-07", "2014-04-08", "2014-05-04", "2014-06-03"], ["2014-09-09"], 0.50, False),
    ]
    _, det_orig = run_strict_causal_event_audit(daily, m1, prev, holidays=hols, makeup_workdays=makeups, specs=specs)

    # Corrupt all rows strictly after 2014-05-31 (the month-start cutoff for 2014-06-03)
    mutated = daily.copy()
    mutated.loc[mutated.index > pd.Timestamp("2014-05-31"), [P_COL, R_COL]] *= 7
    _, det_mut = run_strict_causal_event_audit(mutated, m1, prev, holidays=hols, makeup_workdays=makeups, specs=specs)

    r_orig = det_orig.loc[det_orig["event_date"] == "2014-06-03"].iloc[0]
    r_mut = det_mut.loc[det_mut["event_date"] == "2014-06-03"].iloc[0]
    for col in ("prior_med_ratio", "pre28_cutoff_m_yuan", "base_pred_m_yuan", "new_pred_m_yuan"):
        assert abs(float(r_orig[col]) - float(r_mut[col])) < 1e-12


def test_strict_causal_audit_and_lead_time_drift_artifacts():
    """Verify strict chronological audit, exact Mech1 production positive control, and gate verdicts."""
    from experiments.chuanyu_reconstructed import load_daily_series_from_eda
    from src.models.chuanyu_generalization import FEN_PER_MILLION_YUAN, apply_causal_weekday_holiday_calibration_r

    strict = pd.read_csv(OUT_DIR / "event_strict_causal_audit.csv").set_index("rule")
    assert len(strict) == 8

    # Positive control must evaluate the ACTUAL Mech1 production rule (train_start=2014-04-01, all holiday days pool)
    pc = strict.loc["PosCtrl_Mech1_Production_R_a0.75"]
    assert int(pc["n_eval_chronological"]) == 3
    assert int(pc["n_eval_episodes"]) == 2
    assert int(pc["causal_wins"]) == 3 and int(pc["causal_losses"]) == 0
    assert float(pc["p1_same_wd_delta_pts"]) < -5.0
    assert float(pc["p2_same_lead_delta_pts"]) < -5.0
    # Only 2 correlated episodes -> no fake i.i.d. bootstrap CI, and offline >=4-episode gate stays False
    assert pd.isna(pc["episode_ci90_lo"]) and not bool(pc["strict_promotion_gate_passed"])

    # Verify exact numerical identity with apply_causal_weekday_holiday_calibration_r on evaluated dates
    daily = load_daily_series_from_eda(ROOT / "results/eda/daily_activity.csv")
    details = pd.read_csv(OUT_DIR / "event_strict_causal_details.csv")
    pc_det = details[(details["rule"] == "PosCtrl_Mech1_Production_R_a0.75") & (details["evaluated"])]
    assert len(pc_det) == 3
    for _, row in pc_det.iterrows():
        prod_val = float(
            apply_causal_weekday_holiday_calibration_r(
                daily,
                cutoff=row["cutoff"],
                pred_dates=[pd.Timestamp(row["event_date"])],
                base_redeem_pred=np.array([float(row["base_pred_m_yuan"]) * FEN_PER_MILLION_YUAN]),
                blend_alpha=0.75,
                only_weekday_holiday=True,
                train_start="2014-04-01",
            )[0]
        ) / FEN_PER_MILLION_YUAN
        assert abs(float(row["new_pred_m_yuan"]) - prod_val) < 1e-9

    # All Round-3 Surg candidates fail strict promotion gate under forecast-origin-frozen audit
    for rule in (
        "E4_PostHoliday_Day1_Redeem_a0.50",
        "E3_AllMultiDay_T1_Purchase_a0.50",
        "E2_7day_T1_Redeem_a0.60",
    ):
        assert not bool(strict.loc[rule, "strict_promotion_gate_passed"])

    assert (details["cutoff"] < details["event_date"]).all()
    assert (details["lead_days"] >= 1).all()

    drift = pd.read_csv(OUT_DIR / "lead_time_drift_audit.csv")
    assert len(drift) == 4
    assert (drift["long_lead_median_drift_pct"] > drift["short_lead_median_drift_pct"]).all()


def test_candidate_writer_preserves_existing_archive(tmp_path, monkeypatch):
    from experiments import chuanyu_generalization as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    path = tmp_path / "candidate.csv"
    values = np.arange(1, 31, dtype=float)
    first = runner._write_candidate_csv(path, values, values)
    original = path.read_bytes()
    assert runner._write_candidate_csv(path, values, values) == first
    with np.testing.assert_raises(ValueError):
        runner._write_candidate_csv(path, values + 1, values)
    assert path.read_bytes() == original
