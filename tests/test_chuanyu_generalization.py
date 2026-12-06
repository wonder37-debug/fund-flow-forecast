"""Anti-leakage, 2D stress, Round-1 online archive & Round-2 surgical mechanism tests for chuanyu_generalization."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments.chuanyu_generalization import OUT_DIR, SUB_DIR
from experiments.chuanyu_reconstructed import OFFICIAL_SHA256, SUB_DIR as BASE_SUB_DIR
from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.models.chuanyu_generalization import (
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
        apply_causal_weekday_holiday_calibration_r(base, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=dummy_base_r),
        apply_causal_weekday_holiday_calibration_r(pert, cutoff=cutoff, pred_dates=pred_dates, base_redeem_pred=dummy_base_r),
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
    sub = db[db["model"] == "mech1_chP_s52R_weekdayHolidayCal"].reset_index(drop=True)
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


def test_generalization_artifacts_round1_archive_and_round2_surgical_alignment():
    """Verify complete 11-fold/date consistency, Round 1 online ledger, Round 2 surgical alignment, and untouched champions."""
    assert hashlib.sha256((BASE_SUB_DIR / "chuanyu_reconstructed.csv").read_bytes()).hexdigest() == OFFICIAL_SHA256
    champ_path = ROOT / "results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv"
    assert champ_path.exists()
    champ_df = pd.read_csv(champ_path, header=None, names=["date", "p", "r"])

    # Verify Round 1 online scores recorded in online_submissions.json
    ledger = json.loads((ROOT / "results/submissions/online_submissions.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in ledger["submissions"]}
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

    expected_windows = fold_windows()
    expected_folds = set(expected_windows.keys())

    fm = pd.read_csv(OUT_DIR / "fold_metrics.csv")
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    manifest = json.loads((OUT_DIR / "candidates_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 9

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
        sub = pd.read_csv(csv_path, header=None, names=["date", "p", "r"])
        assert sub.shape == (30, 3)
        assert sub["date"].astype(str).tolist() == [f"201409{d:02d}" for d in range(1, 31)]
        assert np.isfinite(sub[["p", "r"]].to_numpy()).all()
        assert (sub[["p", "r"]].to_numpy() > 0).all()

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
