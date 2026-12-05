"""Anti-leakage, mathematical property, 11-fold consistency, and candidate integrity tests for chuanyu_generalization."""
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
    level_shape_decoupled_blend,
    predict_chuanyu_june_deweighted_r,
    predict_chuanyu_per_capita_p,
    predict_chuanyu_ridge_p,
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

    np.testing.assert_allclose(
        predict_chuanyu_ridge_p(base, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
        predict_chuanyu_ridge_p(pert, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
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
        predict_chuanyu_per_capita_p(base, users, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
        predict_chuanyu_per_capita_p(pert, users_pert, cutoff=cutoff, pred_dates=pred_dates, alpha=5.0),
        rtol=0.0,
        atol=1e-9,
    )


def test_level_shape_decoupled_blend_preserves_exact_anchor_mean():
    anchor = np.array([2.0, 3.0, 4.0]) * 1e8
    c1 = np.array([1.0, 2.0, 3.0]) * 1e8
    c2 = np.array([3.0, 3.0, 3.0]) * 1e8
    out = level_shape_decoupled_blend(anchor, {"c1": c1, "c2": c2}, {"c1": 0.5, "c2": 0.5})
    assert abs(float(out.mean()) - float(anchor.mean())) < 1e-6


def test_generalization_artifacts_candidates_and_champions_untouched():
    """Verify complete 11-fold/date consistency, 4 candidate CSVs + SHA256, and untouched historical champions."""
    # Canonical 143.5028 baseline and 154.1104 champion must remain untouched
    assert hashlib.sha256((BASE_SUB_DIR / "chuanyu_reconstructed.csv").read_bytes()).hexdigest() == OFFICIAL_SHA256
    champ_path = ROOT / "results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv"
    assert champ_path.exists()

    expected_windows = fold_windows()
    expected_folds = set(expected_windows.keys())

    fm = pd.read_csv(OUT_DIR / "fold_metrics.csv")
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    manifest = json.loads((OUT_DIR / "candidates_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 4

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
