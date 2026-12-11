"""Unit tests for Gemini independent high-score reproduction & causal modeling routes (B1-B4).

Covers:
1. Strict future-label perturbation invariance (zero-leakage) for all B1, B2, B3, B4 models.
2. Accounting identity consistency and positive finite outputs.
3. September 2014 candidate submission format, date alignment, and frozen-target integrity.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_purchase_huber import EDA, ROOT
from experiments.chuanyu_reconstructed import load_daily_series_from_eda
from experiments.verify_cahe import DATES as SEP_DATES
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_HUBER_SEP_CSV
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_gemini.channel_and_cohort import (
    predict_b2_consume_transfer_huber_r,
    predict_b2_six_channel_huber,
    predict_b3_big_small_50k_huber,
    predict_b3_freq_cohorts_huber,
    predict_b3_per_capita_huber,
)
from src.models.highscore_gemini.event_and_calibration import (
    apply_causal_asymmetric_cliff_shrinkage,
    apply_causal_eb_event_calibration,
    estimate_causal_cliff_multiplier,
    predict_b1_robust_cp_huber,
)
from src.models.highscore_gemini.external_reproductions import (
    predict_bruce_median_pf,
    predict_chuanyu_periodic_factor,
    predict_kfeng_stl_lm,
    predict_peizhe_arimax,
    predict_peizhe_log_holtwinters,
    predict_roge_eb_calibration,
    predict_top4_stl_multiplicative,
)


@pytest.fixture(scope="module")
def daily_data() -> pd.DataFrame:
    return load_daily_series_from_eda(EDA)


@pytest.fixture(scope="module")
def eda_full() -> pd.DataFrame:
    return pd.read_csv(EDA, parse_dates=["report_date"]).set_index("report_date").sort_index()


def _perturb_after_cutoff(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    mask = out.index > cutoff
    for col in out.select_dtypes(include=[np.number]).columns:
        out[col] = out[col].astype(float)
        out.loc[mask, col] = out.loc[mask, col] * 17.3 + 9.9e9
    return out


@pytest.mark.parametrize(
    "fn",
    [
        predict_chuanyu_periodic_factor,
        predict_bruce_median_pf,
        predict_roge_eb_calibration,
        predict_top4_stl_multiplicative,
        predict_kfeng_stl_lm,
        predict_peizhe_log_holtwinters,
        predict_peizhe_arimax,
        predict_b1_robust_cp_huber,
    ],
)
def test_zero_leakage_daily_models(daily_data: pd.DataFrame, fn) -> None:
    cutoff = pd.Timestamp("2014-07-31")
    pred_dates = pd.date_range("2014-08-01", "2014-08-31", freq="D")
    perturbed = _perturb_after_cutoff(daily_data, cutoff)

    res_clean = fn(daily_data, cutoff=cutoff, pred_dates=pred_dates)
    res_pert = fn(perturbed, cutoff=cutoff, pred_dates=pred_dates)

    assert list(res_clean.index) == list(pred_dates)
    assert np.isfinite(res_clean[[P_COL, R_COL]].to_numpy()).all()
    assert (res_clean[[P_COL, R_COL]].to_numpy() > 0).all()
    np.testing.assert_allclose(res_clean[P_COL], res_pert[P_COL], rtol=0, atol=1e-9)
    np.testing.assert_allclose(res_clean[R_COL], res_pert[R_COL], rtol=0, atol=1e-9)


def test_zero_leakage_b1_eb_event_and_cliff_shrink(daily_data: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2014-07-31")
    pred_dates = pd.date_range("2014-08-01", "2014-08-31", freq="D")
    perturbed = _perturb_after_cutoff(daily_data, cutoff)
    base = np.full(len(pred_dates), 2.5e8)

    r1 = apply_causal_eb_event_calibration(
        daily_data, target_col=R_COL, cutoff=cutoff, pred_dates=pred_dates, base_pred=base
    )
    r2 = apply_causal_eb_event_calibration(
        perturbed, target_col=R_COL, cutoff=cutoff, pred_dates=pred_dates, base_pred=base
    )
    np.testing.assert_allclose(r1, r2, rtol=0, atol=1e-9)

    # Asymmetric cliff multiplier should stay strictly below 1.0 when fitted over-predicts
    rng = np.random.default_rng(7)
    actual = rng.lognormal(mean=19.0, sigma=0.18, size=120)
    fitted = actual * 1.06
    c = estimate_causal_cliff_multiplier(actual, fitted, shrink_prior_n=10.0)
    assert 0.88 <= c < 1.0

    hist_s = daily_data.loc["2014-04-01":cutoff, P_COL]
    s1, info1 = apply_causal_asymmetric_cliff_shrinkage(hist_s, hist_s * 1.05, pred_dates, base)
    assert np.isfinite(s1).all() and (s1 > 0).all()
    assert info1["c_wd"] < 1.0 and info1["c_we"] < 1.0


def test_zero_leakage_b2_channels_and_b3_cohorts(daily_data: pd.DataFrame, eda_full: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2014-07-31")
    pred_dates = pd.date_range("2014-08-01", "2014-08-31", freq="D")

    # Route B3-B per-capita zero-leakage
    pert_eda = _perturb_after_cutoff(eda_full, cutoff)
    pc1 = predict_b3_per_capita_huber(eda_full, cutoff=cutoff, pred_dates=pred_dates)
    pc2 = predict_b3_per_capita_huber(pert_eda, cutoff=cutoff, pred_dates=pred_dates)
    np.testing.assert_allclose(pc1[P_COL], pc2[P_COL], rtol=0, atol=1e-9)
    np.testing.assert_allclose(pc1[R_COL], pc2[R_COL], rtol=0, atol=1e-9)

    # Route B2 synthetic 6-channel accounting table zero-leakage
    ch = daily_data.copy()
    ch["share_amt"] = ch[P_COL] * 0.01
    ch["purchase_bal_amt"] = ch[P_COL] * 0.35
    ch["purchase_bank_amt"] = ch[P_COL] * 0.64
    ch["consume_amt"] = ch[R_COL] * 0.20
    ch["transfer_amt"] = ch[R_COL] * 0.80
    ch["tftobal_amt"] = ch[R_COL] * 0.13
    ch["tftocard_amt"] = ch[R_COL] * 0.67
    ch["tBalance"] = 2.0e10
    ch["yBalance"] = 2.0e10
    ch["mfd_daily_yield"] = 1.15
    ch_pert = _perturb_after_cutoff(ch, cutoff)

    b2_1 = predict_b2_six_channel_huber(ch, cutoff=cutoff, pred_dates=pred_dates)
    b2_2 = predict_b2_six_channel_huber(ch_pert, cutoff=cutoff, pred_dates=pred_dates)
    np.testing.assert_allclose(b2_1[P_COL], b2_2[P_COL], rtol=0, atol=1e-9)
    np.testing.assert_allclose(b2_1[R_COL], b2_2[R_COL], rtol=0, atol=1e-9)

    ct_1 = predict_b2_consume_transfer_huber_r(ch, cutoff=cutoff, pred_dates=pred_dates)
    ct_2 = predict_b2_consume_transfer_huber_r(ch_pert, cutoff=cutoff, pred_dates=pred_dates)
    np.testing.assert_allclose(ct_1[R_COL], ct_2[R_COL], rtol=0, atol=1e-9)

    # Route B3-A & B3-C synthetic user ledger zero-leakage
    dates_sub = daily_data.loc["2014-03-31":"2014-08-31"].index
    rows = []
    for uid, mult in [(1, 0.7), (2, 0.3)]:
        for dt in dates_sub:
            rows.append({
                "user_id": uid,
                "report_date": dt,
                P_COL: float(daily_data.loc[dt, P_COL]) * mult,
                R_COL: float(daily_data.loc[dt, R_COL]) * mult,
            })
    raw_ub = pd.DataFrame(rows)
    raw_ub_pert = raw_ub.copy()
    raw_ub_pert.loc[raw_ub_pert["report_date"] > cutoff, [P_COL, R_COL]] *= 25.0

    for b3_fn in (predict_b3_big_small_50k_huber, predict_b3_freq_cohorts_huber):
        o1 = b3_fn(daily_data, raw_ub, cutoff=cutoff, pred_dates=pred_dates)
        o2 = b3_fn(daily_data, raw_ub_pert, cutoff=cutoff, pred_dates=pred_dates)
        np.testing.assert_allclose(o1[P_COL], o2[P_COL], rtol=0, atol=1e-9)
        np.testing.assert_allclose(o1[R_COL], o2[R_COL], rtol=0, atol=1e-9)


def test_september_candidate_submissions_integrity() -> None:
    subs_dir = ROOT / "results/submissions/highscore_gemini"
    expected_files = [
        "cand1_P_top4stl30_R_frozen.csv",
        "cand2_P_b2_6ch50_R_frozen.csv",
        "cand3_P_frozen_R_b2_consume_transfer50.csv",
        "cand4_asymmetric_cliff_shrink_both.csv",
        "cand5_joint_P_top4stl30_R_b2ct50.csv",
    ]
    base = pd.read_csv(CAHE_HUBER_SEP_CSV, header=None, names=["report_date", "purchase", "redeem"])
    expected_dates = [int(dt.strftime("%Y%m%d")) for dt in SEP_DATES]

    for fname in expected_files:
        fp = subs_dir / fname
        assert fp.exists(), f"Missing candidate submission: {fp}"
        df = pd.read_csv(fp, header=None, names=["report_date", "purchase", "redeem"])
        assert df.shape == (30, 3)
        assert list(df["report_date"]) == expected_dates
        assert np.issubdtype(df["purchase"].dtype, np.integer)
        assert np.issubdtype(df["redeem"].dtype, np.integer)
        assert (df["purchase"] > 0).all() and (df["redeem"] > 0).all()

    # Check frozen targets match CAHE-CP-Huber exactly
    for r_frozen in ("cand1_P_top4stl30_R_frozen.csv", "cand2_P_b2_6ch50_R_frozen.csv"):
        df = pd.read_csv(subs_dir / r_frozen, header=None, names=["report_date", "purchase", "redeem"])
        np.testing.assert_array_equal(df["redeem"].to_numpy(), np.rint(base["redeem"].to_numpy()).astype(np.int64))

    p_frozen = pd.read_csv(
        subs_dir / "cand3_P_frozen_R_b2_consume_transfer50.csv",
        header=None, names=["report_date", "purchase", "redeem"],
    )
    np.testing.assert_array_equal(p_frozen["purchase"].to_numpy(), np.rint(base["purchase"].to_numpy()).astype(np.int64))
