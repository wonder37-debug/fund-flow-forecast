"""Unit, anti-leakage & acceptance-gate verification tests for Stage 7.1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, fold_windows, summarize_fold


def test_stage71_artifacts_recomputation_and_sha256():
    """Verify Stage 7.1 metrics, corrected 3-family taxonomy, full drift/special gate, and SHA256."""
    out = ROOT / "results/metrics/stage71"
    sub_dir = ROOT / "results/submissions/stage71"

    for fn in [
        "summary.csv",
        "fold_metrics.csv",
        "daily_backtest.csv",
        "regime_complementarity.csv",
        "chrono_oos_selection.csv",
        "september_diagnostic.csv",
        "decision_summary.json",
    ]:
        assert (out / fn).exists(), f"Missing Stage 7.1 artifact: {fn}"

    dec = json.loads((out / "decision_summary.json").read_text())
    # Verify corrected 3-family taxonomy groups stage52+stage4 and ledger_m2e+b2
    tf = dec["true_family_taxonomy"]
    assert tf["stage52_hybrid"] == tf["stage4_lgbm"]
    assert tf["ledger_m2e"] == tf["b2_lgbm_hard_cliff"]
    assert len(set(tf.values())) == 3

    # Verify chronological OOS earliest fold uses 0 prior folds
    chrono = pd.read_csv(out / "chrono_oos_selection.csv").set_index("eval_fold")
    assert int(chrono.loc["month_2014-05", "n_prior_folds"]) == 0

    # Verify complete drift + special-date gate columns exist in september_diagnostic.csv
    diag = pd.read_csv(out / "september_diagnostic.csv")
    for col in ["passes_level_gate", "passes_special_gate", "passes_full_gate", "MidA_max_P_diff%", "MidA_max_R_diff%", "Makeup0928_R_diff%"]:
        assert col in diag.columns

    # Verify no misleading `best.csv` exists in results/submissions/stage71/
    assert not (sub_dir / "best.csv").exists()

    # Verify recommended submission SHA256 & exact daily->fold recomputation
    rec_path = ROOT / dec["recommended_submission_path"]
    assert rec_path.exists()
    assert hashlib.sha256(rec_path.read_bytes()).hexdigest() == dec["recommended_submission_sha256"]

    rec_model = dec["recommended_model"]
    fm = pd.read_csv(out / "fold_metrics.csv")
    db = pd.read_csv(out / "daily_backtest.csv")
    fm_sel = fm[fm["model"] == rec_model].set_index("fold")
    for fold, grp in db[db["model"] == rec_model].groupby("fold"):
        recomp = summarize_fold(
            grp[["purchase_actual", "redeem_actual"]].to_numpy(dtype=float),
            grp[["purchase", "redeem"]].to_numpy(dtype=float),
        )
        assert abs(float(fm_sel.loc[fold, "cliff"]) - float(recomp["cliff"])) < 1e-3

    # If p_only_* was promoted, verify Redemption is 100% identical to Stage 5.2 Hybrid!
    if rec_model.startswith("p_only_"):
        s52 = pd.read_csv(ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv", header=None, names=["d", "p", "r"])
        rec_df = pd.read_csv(rec_path, header=None, names=["d", "p", "r"])
        np.testing.assert_allclose(rec_df["r"].to_numpy(), s52["r"].to_numpy(), rtol=0.0, atol=1.0)
