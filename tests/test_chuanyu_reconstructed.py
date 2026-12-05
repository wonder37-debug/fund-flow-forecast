"""Unit, anti-leakage, exact-reproduction, E2E & artifact tests for chuanyu_reconstructed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.chuanyu_reconstructed import (
    OFFICIAL_SHA256,
    OUT_DIR,
    SUB_DIR,
    generate_september_submission,
    load_daily_series,
    load_daily_series_from_eda,
)
from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.models.chuanyu_reconstructed import (
    HOLIDAY_SPANS_2014,
    MAKEUP_WORKDAYS_2014,
    ChuanyuConfig,
    P_COL,
    R_COL,
    build_chuanyu_features,
    predict_chuanyu_window,
)


@pytest.mark.parametrize(
    ("cutoff_str", "pred_start", "pred_end"),
    [
        ("2014-04-30", "2014-05-01", "2014-05-31"),
        ("2014-06-30", "2014-07-01", "2014-07-31"),
        ("2014-07-31", "2014-08-01", "2014-08-31"),
    ],
)
def test_chuanyu_strict_cutoff_anti_leakage(cutoff_str: str, pred_start: str, pred_end: str):
    """Perturbing all target labels strictly after cutoff must not change features or predictions."""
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
    cutoff = pd.Timestamp(cutoff_str)
    perturbed.loc[perturbed.index > cutoff, [P_COL, R_COL]] *= 7.5

    cfg = ChuanyuConfig(name="chuanyu_reconstructed")
    pred_dates = pd.date_range(pred_start, pred_end)
    out_clean = predict_chuanyu_window(base, cutoff=cutoff, pred_dates=pred_dates, config=cfg)
    out_pert = predict_chuanyu_window(perturbed, cutoff=cutoff, pred_dates=pred_dates, config=cfg)

    np.testing.assert_allclose(out_clean[P_COL].to_numpy(), out_pert[P_COL].to_numpy(), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(out_clean[R_COL].to_numpy(), out_pert[R_COL].to_numpy(), rtol=0.0, atol=1e-9)


def test_chuanyu_calendar_and_distance_cap_rules():
    """Verify holiday/makeup alignment with holiday_calendar.json and exact distance cap behavior."""
    cal = json.loads((ROOT / "configs/holiday_calendar.json").read_text(encoding="utf-8"))
    cal_holidays_2014 = [
        (h["start"], h["end"])
        for h in cal["holidays"]
        if h["start"] >= "2014-04-01" and h["end"] <= "2014-10-07"
    ]
    assert HOLIDAY_SPANS_2014 == cal_holidays_2014

    cal_makeups_2014 = [
        d for d in cal["makeup_workdays"] if "2014-04-01" <= d <= "2014-10-07"
    ]
    assert MAKEUP_WORKDAYS_2014 == cal_makeups_2014

    daily_df = load_daily_series_from_eda(ROOT / "results/eda/daily_activity.csv")
    d = build_chuanyu_features(daily_df, feature_start="2014-03-31", cutoff="2014-08-31")
    # work/nowork distances are NOT capped; 2014-05-09 has 6 consecutive workdays since 2014-05-03
    assert int(d.loc["2014-05-09", "dis_from_nowork"]) == 6
    # holi/month distances > 5 ARE capped to 10
    assert set(d.loc[d["dis_from_holiday"] > 5, "dis_from_holiday"].unique()) <= {10}
    assert set(d.loc[d["dis_from_startofmonth"] > 5, "dis_from_startofmonth"].unique()) <= {10}
    # No NaN or Inf in any periodic rate feature even with April denom=0 edge case
    rate_cols = ["purchase_weekdayrate", "redeem_weekdayrate", "purchase_dayrate", "redeem_dayrate"]
    assert np.isfinite(d.loc["2014-04-01":"2014-09-30", rate_cols].to_numpy(dtype=float)).all()


def test_chuanyu_end_to_end_raw_aggregation_and_atomic_sha256_protection(tmp_path: Path):
    """Test raw user_balance_table.csv aggregation -> train -> predict -> atomic temp-file SHA256 guard."""
    daily_df = load_daily_series_from_eda(ROOT / "results/eda/daily_activity.csv")
    sub = daily_df.loc["2014-03-31":"2014-08-31"]
    # Split each day across 2 synthetic users so groupby().sum() must reconstruct exact daily totals
    rows = []
    for dt, row in sub.iterrows():
        ymd = dt.strftime("%Y%m%d")
        p_half = int(row[P_COL]) // 2
        r_half = int(row[R_COL]) // 2
        rows.append({"user_id": 1, "report_date": ymd, P_COL: p_half, R_COL: r_half})
        rows.append(
            {
                "user_id": 2,
                "report_date": ymd,
                P_COL: int(row[P_COL]) - p_half,
                R_COL: int(row[R_COL]) - r_half,
            }
        )
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame(rows).to_csv(raw_dir / "user_balance_table.csv", index=False)

    agg_df = load_daily_series(raw_dir)
    out_csv = tmp_path / "chuanyu_reconstructed.csv"
    pd.testing.assert_frame_equal(agg_df, sub, check_freq=False)
    reference = SUB_DIR / "chuanyu_reconstructed.csv"
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == OFFICIAL_SHA256
    # LAPACK builds can differ at sub-microcent precision. Always exercise the
    # official fingerprint guard, including its refusal on such a build.
    out_df, local_sha = generate_september_submission(agg_df, tmp_path / "refit.csv")
    archived = pd.read_csv(reference, header=None, float_precision="round_trip")
    assert out_df["date"].tolist() == archived.iloc[:, 0].astype(str).tolist()
    np.testing.assert_allclose(out_df[[P_COL, R_COL]], archived.iloc[:, 1:], atol=0.00001, rtol=0)
    if local_sha != OFFICIAL_SHA256:
        with pytest.raises(RuntimeError, match="SHA256 mismatch"):
            generate_september_submission(agg_df, out_csv, expected_sha256=OFFICIAL_SHA256)
        assert not out_csv.exists()
    out_df, sha = generate_september_submission(agg_df, out_csv, expected_sha256=local_sha)
    assert len(out_df) == 30
    assert sha == local_sha
    assert hashlib.sha256(out_csv.read_bytes()).hexdigest() == local_sha

    # Mismatch guard must NOT overwrite existing canonical file or leave temp files behind
    sentinel = b"canonical-protected-content\n"
    out_csv.write_bytes(sentinel)
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        generate_september_submission(agg_df, out_csv, expected_sha256="0" * 64)
    assert out_csv.read_bytes() == sentinel
    assert not list(tmp_path.glob(".chuanyu_candidate_*.csv"))


def test_chuanyu_reconstructed_exact_sha256_and_artifacts():
    """Verify exact bit-for-bit SHA256 match with 143.5028 submission and complete 11-fold daily->fold consistency."""
    sub_path = SUB_DIR / "chuanyu_reconstructed.csv"
    assert sub_path.exists(), "Missing chuanyu_reconstructed.csv"
    got_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()
    assert got_sha == OFFICIAL_SHA256, f"SHA256 mismatch: {got_sha} != {OFFICIAL_SHA256}"

    df = pd.read_csv(sub_path, header=None, names=["date", "p", "r"])
    assert df.shape == (30, 3)
    assert df["date"].astype(str).tolist() == [f"201409{d:02d}" for d in range(1, 31)]
    assert np.isfinite(df[["p", "r"]].to_numpy()).all()
    assert (df[["p", "r"]].to_numpy() > 0).all()

    # Check complete 11-fold & exact date coverage across fold_metrics.csv and daily_backtest.csv
    expected_windows = fold_windows()
    expected_folds = set(expected_windows.keys())

    fm = pd.read_csv(OUT_DIR / "fold_metrics.csv")
    db = pd.read_csv(OUT_DIR / "daily_backtest.csv")
    fm_sel = fm[fm["model"] == "chuanyu_reconstructed"].set_index("fold")
    db_sel = db[db["model"] == "chuanyu_reconstructed"]

    assert len(fm_sel) == len(expected_folds) == 11
    assert set(fm_sel.index) == expected_folds
    assert set(db_sel["fold"].unique()) == expected_folds

    for fold, grp in db_sel.groupby("fold"):
        expected_dates = [str(d.date()) for d in expected_windows[fold][1]]
        actual_dates = sorted(grp["report_date"].astype(str).tolist())
        assert actual_dates == expected_dates, f"Date mismatch in fold {fold}"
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
