"""Unit, anti-leakage, artifact & candidate integrity tests for chuanyu_optimization."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments.chuanyu_optimization import OUT_DIR, SUB_DIR
from experiments.chuanyu_reconstructed import OFFICIAL_SHA256, SUB_DIR as BASE_SUB_DIR
from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.models.chuanyu_optimized import (
    PURCHASE_FEATURES_24_CLEAN,
    REDEEM_FEATURES_19_CLEAN,
    ChuanyuOptConfig,
    TargetSpec,
    blend_target_arrays,
    build_clean_causal_chuanyu_features,
    predict_chuanyu_opt_window,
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
def test_chuanyu_opt_strict_cutoff_anti_leakage(cutoff_str: str, pred_start: str, pred_end: str):
    """Perturbing all target labels strictly after cutoff must not change clean features or predictions."""
    rng = np.random.default_rng(19)
    dates = pd.date_range("2014-03-01", "2014-08-31")
    base = pd.DataFrame(
        {
            P_COL: rng.uniform(1.8e8, 3.6e8, size=len(dates)),
            R_COL: rng.uniform(1.8e8, 3.6e8, size=len(dates)),
        },
        index=dates,
    )
    perturbed = base.copy()
    cutoff = pd.Timestamp(cutoff_str)
    perturbed.loc[perturbed.index > cutoff, [P_COL, R_COL]] *= 5.5

    cfg = ChuanyuOptConfig(
        name="test_clean_opt",
        purchase=TargetSpec(
            PURCHASE_FEATURES_24_CLEAN,
            model_type="log_ridge",
            alpha=15.0,
            detrend_mode="ewma28",
            detrend_damp=0.70,
            use_clean_rates=True,
        ),
        redeem=TargetSpec(
            REDEEM_FEATURES_19_CLEAN,
            model_type="log_ridge",
            alpha=40.0,
            detrend_mode="none",
            use_clean_rates=True,
        ),
    )
    pred_dates = pd.date_range(pred_start, pred_end)
    out_clean = predict_chuanyu_opt_window(base, cutoff=cutoff, pred_dates=pred_dates, config=cfg)
    out_pert = predict_chuanyu_opt_window(perturbed, cutoff=cutoff, pred_dates=pred_dates, config=cfg)

    np.testing.assert_allclose(out_clean[P_COL].to_numpy(), out_pert[P_COL].to_numpy(), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(out_clean[R_COL].to_numpy(), out_pert[R_COL].to_numpy(), rtol=0.0, atol=1e-9)


def test_clean_causal_rates_no_nan_inf_and_no_within_train_lookahead():
    """Clean causal periodic rates must be finite everywhere and invariant to future within-train labels."""
    rng = np.random.default_rng(23)
    dates = pd.date_range("2014-03-31", "2014-08-31")
    base = pd.DataFrame(
        {
            P_COL: rng.uniform(2.0e8, 3.5e8, size=len(dates)),
            R_COL: rng.uniform(2.0e8, 3.5e8, size=len(dates)),
        },
        index=dates,
    )
    pert = base.copy()
    # Perturb July-August labels; May rows' clean causal rates must stay identical
    pert.loc["2014-07-01":, [P_COL, R_COL]] *= 4.0

    d1 = build_clean_causal_chuanyu_features(base, cutoff="2014-08-31")
    d2 = build_clean_causal_chuanyu_features(pert, cutoff="2014-08-31")
    cols = ["purchase_weekdayrate_clean", "redeem_weekdayrate_clean", "purchase_dayrate_clean", "redeem_dayrate_clean"]
    assert np.isfinite(d1.loc["2014-04-01":"2014-09-30", cols].to_numpy()).all()
    np.testing.assert_allclose(
        d1.loc["2014-04-01":"2014-06-30", cols].to_numpy(),
        d2.loc["2014-04-01":"2014-06-30", cols].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_blend_target_arrays_modes():
    comps = {"a": np.array([100.0, 200.0]), "b": np.array([400.0, 200.0])}
    np.testing.assert_allclose(blend_target_arrays(comps, {"a": 0.5, "b": 0.5}, mode="arithmetic"), [250.0, 200.0])
    np.testing.assert_allclose(blend_target_arrays(comps, {"a": 0.5, "b": 0.5}, mode="geometric"), [200.0, 200.0])


def test_optimization_artifacts_and_five_candidates_integrity():
    """Verify complete 11-fold backtest consistency, all 5 candidate CSVs, and untouched baseline SHA256."""
    # Canonical 143.5028 submission must remain byte-for-byte untouched
    base_sub = BASE_SUB_DIR / "chuanyu_reconstructed.csv"
    assert hashlib.sha256(base_sub.read_bytes()).hexdigest() == OFFICIAL_SHA256

    expected_windows = fold_windows()
    expected_folds = set(expected_windows.keys())

    fm = pd.read_csv(OUT_DIR / "fold_metrics.csv")
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    manifest = json.loads((OUT_DIR / "candidates_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 5

    for item in manifest:
        eval_model = item["eval_model"]
        fm_m = fm[fm["model"] == eval_model].set_index("fold")
        db_m = db[db["model"] == eval_model]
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


def test_chuanyu_optimization_online_scores_and_154_hybrid():
    """Verify the 4 recorded real online scores and exact chuanyuP + stage52R hybrid (154.1104)."""
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    ledger = json.loads((root / "results/submissions/online_submissions.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in ledger["submissions"]}

    expected = [
        ("chuanyuP_stage52R_hybrid", 154.1104),
        ("chuanyu_opt_cand1_grand", 131.1286),
        ("chuanyu_opt_cand2_swap_s52P_cyR", 130.4081),
        ("chuanyu_opt_cand3_clean_standalone", 120.4943),
    ]
    for sub_id, score in expected:
        assert sub_id in by_id, f"Missing {sub_id} in online_submissions.json"
        entry = by_id[sub_id]
        assert entry["online"]["score"] == score
        fp = root / entry["csv_path"]
        assert fp.exists()
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == entry["csv_sha256"]

    # Verify chuanyuP_stage52R_hybrid.csv is exact chuanyu P + stage52 R
    hyb = pd.read_csv(root / "results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv", header=None)
    cy = pd.read_csv(root / "results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv", header=None)
    s52 = pd.read_csv(root / "results/submissions/stage52/masked_p_v1_r_hybrid.csv", header=None)
    assert hyb.shape == (30, 3)
    assert (hyb[0] == cy[0]).all()
    np.testing.assert_allclose(hyb[1].to_numpy(), cy[1].to_numpy(), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(hyb[2].to_numpy(), s52[2].to_numpy(), rtol=0.0, atol=1e-6)


def test_reject_mismatched_scoring_actuals():
    from experiments.chuanyu_optimization import validate_actuals
    date = pd.Timestamp("2014-05-01")
    daily = pd.DataFrame({P_COL: [100], R_COL: [200]}, index=[date])
    ref = pd.DataFrame({"report_date": [date], "purchase_actual": [100], "redeem_actual": [199]})
    with pytest.raises(ValueError, match="cached backtest actuals"):
        validate_actuals(daily, ref)
