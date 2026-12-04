"""Unit, anti-leakage, exact-reproduction & artifact tests for chuanyu_reconstructed."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from experiments.chuanyu_reconstructed import OFFICIAL_SHA256, OUT_DIR, SUB_DIR
from experiments.stage4 import ROOT, summarize_fold
from src.models.chuanyu_reconstructed import (
    ChuanyuConfig,
    P_COL,
    R_COL,
    predict_chuanyu_window,
)


def test_chuanyu_strict_cutoff_anti_leakage():
    """Perturbing all target labels strictly after cutoff must not change predictions."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2014-03-01", "2014-08-31")
    base = pd.DataFrame(
        {
            P_COL: rng.uniform(1.8e8, 3.6e8, size=len(dates)),
            R_COL: rng.uniform(1.8e8, 3.6e8, size=len(dates)),
        },
        index=dates,
    )
    perturbed = base.copy()
    cutoff = pd.Timestamp("2014-07-31")
    perturbed.loc[perturbed.index > cutoff, [P_COL, R_COL]] *= 7.5

    cfg = ChuanyuConfig(name="chuanyu_reconstructed")
    pred_dates = pd.date_range("2014-08-01", "2014-08-31")
    out_clean = predict_chuanyu_window(base, cutoff=cutoff, pred_dates=pred_dates, config=cfg)
    out_pert = predict_chuanyu_window(perturbed, cutoff=cutoff, pred_dates=pred_dates, config=cfg)

    np.testing.assert_allclose(out_clean[P_COL].to_numpy(), out_pert[P_COL].to_numpy(), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(out_clean[R_COL].to_numpy(), out_pert[R_COL].to_numpy(), rtol=0.0, atol=1e-9)


def test_chuanyu_reconstructed_exact_sha256_and_artifacts():
    """Verify exact bit-for-bit SHA256 match with 143.5028 submission and daily->fold recomputation."""
    sub_path = SUB_DIR / "chuanyu_reconstructed.csv"
    assert sub_path.exists(), "Missing chuanyu_reconstructed.csv"
    got_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()
    assert got_sha == OFFICIAL_SHA256, f"SHA256 mismatch: {got_sha} != {OFFICIAL_SHA256}"

    df = pd.read_csv(sub_path, header=None, names=["date", "p", "r"])
    assert df.shape == (30, 3)
    assert df["date"].astype(str).tolist() == [f"201409{d:02d}" for d in range(1, 31)]
    assert np.isfinite(df[["p", "r"]].to_numpy()).all()
    assert (df[["p", "r"]].to_numpy() > 0).all()

    # Check exact daily -> fold metric recomputation
    fm = pd.read_csv(OUT_DIR / "fold_metrics.csv")
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    fm_sel = fm[fm["model"] == "chuanyu_reconstructed"].set_index("fold")
    assert len(fm_sel) == 11
    for fold, grp in db[db["model"] == "chuanyu_reconstructed"].groupby("fold"):
        recomp = summarize_fold(
            grp[["purchase_actual", "redeem_actual"]].to_numpy(dtype=float),
            grp[["purchase", "redeem"]].to_numpy(dtype=float),
        )
        assert abs(float(fm_sel.loc[fold, "cliff"]) - float(recomp["cliff"])) < 1e-3

    # Verify online_submissions.json records exact 143.5028 score and SHA256
    ledger = json.loads((ROOT / "results/submissions/online_submissions.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in ledger["submissions"]}
    assert "chuanyu_reconstructed" in by_id
    entry = by_id["chuanyu_reconstructed"]
    assert entry["online"]["score"] == 143.5028
    assert entry["csv_sha256"] == OFFICIAL_SHA256
