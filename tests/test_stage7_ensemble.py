"""Unit, anti-leakage & artifact verification tests for Stage 7 target-specific ensemble."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, fold_windows, summarize_fold
from experiments.stage7_ensemble import (
    MEMBERS,
    W_EQUAL_FAMILY,
    optimize_target_weights,
)
from src.models.hard_cliff_bayes import bayes_optimal_cliff_multiplier, expected_hard_cliff


def test_exponential_bayes_decoder_matches_project_cliff_and_beats_unity():
    """Verify exponential cliff_type='exp' decoder strictly improves expected cliff_points over k=1.0."""
    for sigma in (0.12, 0.20, 0.30):
        k_exp = bayes_optimal_cliff_multiplier(bias=0.0, sigma=sigma, cliff_type="exp")
        k_lin = bayes_optimal_cliff_multiplier(bias=0.0, sigma=sigma, cliff_type="linear")
        assert 0.85 < k_exp < 1.0
        assert 0.85 < k_lin < 1.0
        assert expected_hard_cliff(k_exp, 0.0, sigma, cliff_type="exp") >= expected_hard_cliff(1.0, 0.0, sigma, cliff_type="exp")


def test_optimize_target_weights_respects_simplex_and_ledger_family_cap():
    """Verify convex simplex constraints and combined ledger_family cap <= 0.45."""
    rng = np.random.default_rng(7)
    actual = rng.uniform(2.0e8, 3.0e8, size=80)
    preds = np.column_stack([actual * rng.normal(1.0, 0.12, size=80) for _ in range(5)])
    # Make ledger_m2e (idx 2) and b2_lgbm_hard_cliff (idx 3) artificially very accurate
    preds[:, 2] = actual * 1.005
    preds[:, 3] = actual * 0.995

    w = optimize_target_weights(preds, actual, prior_w=W_EQUAL_FAMILY, l2_reg=5.0, family_cap=0.60, ledger_family_cap=0.45)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert (w >= -1e-9).all()
    assert (w <= 0.60 + 1e-4).all()
    assert (w[2] + w[3]) <= 0.45 + 1e-4, f"ledger_family cap violated: {w[2] + w[3]}"


def test_stage7_artifacts_alignment_recomputation_and_sha256():
    """Verify Stage 7 outputs, family caps in saved weights, chronological OOS log, recomputation & SHA256."""
    out = ROOT / "results/metrics/stage7"
    sub_dir = ROOT / "results/submissions/stage7"

    for fn in [
        "summary.csv",
        "fold_metrics.csv",
        "daily_backtest.csv",
        "ablation.csv",
        "weights.csv",
        "chrono_oos_weights.csv",
        "corr_purchase.csv",
        "corr_redeem.csv",
        "september_comparison.csv",
        "september_diagnostic.csv",
        "best_config.json",
    ]:
        assert (out / fn).exists(), f"Missing Stage 7 artifact: {fn}"

    for sfn in ["best.csv", "stage52_anchored.csv", "special_route.csv", "bayes_exp.csv"]:
        df_s = pd.read_csv(sub_dir / sfn, header=None, names=["report_date", "purchase", "redeem"])
        assert len(df_s) == 30
        assert int(df_s["report_date"].iloc[0]) == 20140901
        assert int(df_s["report_date"].iloc[-1]) == 20140930
        assert (df_s["purchase"] > 0).all() and (df_s["redeem"] > 0).all()

    # Verify saved weights satisfy simplex & ledger_family cap <= 0.45
    w_df = pd.read_csv(out / "weights.csv")
    for pname, grp in w_df.groupby("policy"):
        assert np.isclose(grp["w_purchase"].sum(), 1.0, atol=1e-4)
        assert np.isclose(grp["w_redeem"].sum(), 1.0, atol=1e-4)
        if pname == "ens_reg_opt_frozen":
            lf_p = grp.loc[grp["family"] == "ledger_family", "w_purchase"].sum()
            lf_r = grp.loc[grp["family"] == "ledger_family", "w_redeem"].sum()
            assert lf_p <= 0.45 + 1e-3 and lf_r <= 0.45 + 1e-3

    # Verify chronological OOS weights use 0 history days on earliest fold (month_2014-05)
    cw = pd.read_csv(out / "chrono_oos_weights.csv").set_index("fold")
    assert int(cw.loc["month_2014-05", "n_hist_days"]) == 0

    # Verify daily -> fold metric recomputation & mature selection_cliff for selected model
    best_cfg = json.loads((out / "best_config.json").read_text())
    sel = best_cfg["selected_model"]
    fm = pd.read_csv(out / "fold_metrics.csv")
    db = pd.read_csv(out / "daily_backtest.csv")
    fm_sel = fm[fm["model"] == sel].set_index("fold")
    for fold, grp in db[db["model"] == sel].groupby("fold"):
        recomp = summarize_fold(
            grp[["purchase_actual", "redeem_actual"]].to_numpy(dtype=float),
            grp[["purchase", "redeem"]].to_numpy(dtype=float),
        )
        assert abs(float(fm_sel.loc[fold, "cliff"]) - float(recomp["cliff"])) < 1e-3

    windows = fold_windows()
    mature = [k for k, (_, d) in windows.items() if d[-1] <= pd.Timestamp("2014-07-31")]
    sel_score = float(fm_sel.loc[mature].groupby("family")["cliff"].mean().mean())
    assert abs(sel_score - float(best_cfg["selection_cliff"])) < 1e-4

    # Verify SHA256 of best.csv
    actual_sha = hashlib.sha256((sub_dir / "best.csv").read_bytes()).hexdigest()
    assert actual_sha == best_cfg["submission_sha256"]
