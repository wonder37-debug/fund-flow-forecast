"""Unit tests for Round 2 independent high-score research (Directions D, E, F, G).

Verifies:
1. Strict future-label perturbation zero-leakage for all D2, E1, E2, E3, F, G1, G2 models.
2. MinT-Shrink hierarchical reconciliation coherence (top == sum(bottom)).
3. Full CAHE-CP-Huber 4-fold fixed 30-day protocol alignment with Codex PR #33.
4. September 2014 candidate CSV format, date alignment, and byte-exact frozen non-target preservation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_purchase_huber import EDA
from experiments.chuanyu_reconstructed import load_daily_series_from_eda
from experiments.stage4 import ROOT
from experiments.verify_cahe import DATES as SEP_DATES
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_HUBER_SEP_CSV
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_gemini_round2.channel_models import (
    mint_shrink_reconcile,
    predict_d2_heterogeneous_6ch,
    predict_d2_tree_hybrid_6ch,
)
from src.models.highscore_gemini_round2.protocol import load_full_cahe_anchors, score_pair
from src.models.highscore_gemini_round2.stock_flow_models import (
    predict_g1_stock_flow_turnover,
    predict_g2_state_space_ucm,
)
from src.models.highscore_gemini_round2.user_behavior_models import (
    predict_e1_dynamic_cohorts,
    predict_e2_channel_hurdle,
    predict_e3_whale_separation,
)


def _make_synthetic_ub(n_days: int = 160, n_users: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a compact synthetic user_balance_table + interest + daily table with exact accounting identities."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2014-03-25", periods=n_days, freq="D")
    rows = []
    bal_prev = rng.uniform(5e5, 8e6, size=n_users)
    for d in dates:
        wd_mult = 0.65 if d.dayofweek >= 5 else 1.15
        for u in range(n_users):
            yb = float(bal_prev[u])
            share = round(yb * 0.00012)
            p_bal = round(rng.exponential(2e5) * wd_mult) if rng.random() < 0.35 else 0.0
            p_bank = round(rng.exponential(3e5) * wd_mult) if rng.random() < 0.35 else 0.0
            if u < 3 and rng.random() < 0.25:
                p_bal += 6_000_000.0
            p_tot = share + p_bal + p_bank
            cons = round(rng.exponential(1.2e5) * wd_mult) if rng.random() < 0.45 else 0.0
            t_bal = round(rng.exponential(1.5e5) * wd_mult) if rng.random() < 0.20 else 0.0
            t_card = round(rng.exponential(3.5e5) * wd_mult) if rng.random() < 0.25 else 0.0
            if u < 3 and rng.random() < 0.25:
                t_card += 6_000_000.0
            r_tot = min(cons + t_bal + t_card, yb + p_tot - 1000.0)
            if r_tot < cons + t_bal + t_card:
                scale = max(r_tot, 0.0) / max(cons + t_bal + t_card, 1.0)
                cons, t_bal, t_card = cons * scale, t_bal * scale, t_card * scale
                r_tot = cons + t_bal + t_card
            tb = yb + p_tot - r_tot
            bal_prev[u] = tb
            rows.append(
                {
                    "user_id": u + 1,
                    "report_date": d,
                    "tBalance": tb,
                    "yBalance": yb,
                    "total_purchase_amt": p_tot,
                    "direct_purchase_amt": p_bal + p_bank,
                    "purchase_bal_amt": p_bal,
                    "purchase_bank_amt": p_bank,
                    "total_redeem_amt": r_tot,
                    "consume_amt": cons,
                    "transfer_amt": t_bal + t_card,
                    "tftobal_amt": t_bal,
                    "tftocard_amt": t_card,
                    "share_amt": share,
                }
            )
    ub = pd.DataFrame(rows)
    interest = pd.DataFrame(
        {"mfd_daily_yield": np.full(n_days, 1.2), "mfd_7daily_yield": np.full(n_days, 4.5)},
        index=dates,
    )
    daily = ub.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum()
    return ub, interest, daily


def _perturb_ub_after_cutoff(ub: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = ub.copy()
    mask = out["report_date"] > cutoff
    for col in out.select_dtypes(include=[np.number]).columns:
        if col == "user_id":
            continue
        out[col] = out[col].astype(float)
        out.loc[mask, col] = out.loc[mask, col] * 17.3 + 9.9e7
    return out


def test_zero_leakage_all_round2_models() -> None:
    ub, interest, daily = _make_synthetic_ub()
    cutoff = pd.Timestamp("2014-07-31")
    pred_dates = pd.date_range("2014-08-01", "2014-08-30", freq="D")

    ub_pert = _perturb_ub_after_cutoff(ub, cutoff)
    daily_pert = ub_pert.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum()

    # D2 heterogeneous 6-channel (with and without Direction F)
    for use_f in (False, True):
        r1 = predict_d2_heterogeneous_6ch(ub, interest, cutoff, pred_dates, apply_channel_holiday_shrink=use_f)
        r2 = predict_d2_heterogeneous_6ch(ub_pert, interest, cutoff, pred_dates, apply_channel_holiday_shrink=use_f)
        np.testing.assert_allclose(r1["total_purchase"], r2["total_purchase"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(r1["total_redeem"], r2["total_redeem"], rtol=0, atol=1e-7)

    # D2 tree hybrid
    t1 = predict_d2_tree_hybrid_6ch(ub, interest, cutoff, pred_dates)
    t2 = predict_d2_tree_hybrid_6ch(ub_pert, interest, cutoff, pred_dates)
    np.testing.assert_allclose(t1["total_purchase"], t2["total_purchase"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(t1["total_redeem"], t2["total_redeem"], rtol=0, atol=1e-7)

    # E1 dynamic cohorts
    e1a = predict_e1_dynamic_cohorts(ub, cutoff, pred_dates)
    e1b = predict_e1_dynamic_cohorts(ub_pert, cutoff, pred_dates)
    np.testing.assert_allclose(e1a[P_COL], e1b[P_COL], rtol=0, atol=1e-7)
    np.testing.assert_allclose(e1a[R_COL], e1b[R_COL], rtol=0, atol=1e-7)

    # E2 channel hurdle
    e2a = predict_e2_channel_hurdle(ub, interest, cutoff, pred_dates)
    e2b = predict_e2_channel_hurdle(ub_pert, interest, cutoff, pred_dates)
    np.testing.assert_allclose(e2a["total_purchase"], e2b["total_purchase"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(e2a["total_redeem"], e2b["total_redeem"], rtol=0, atol=1e-7)

    # E3 whale split (50k & 10k)
    for thr in (5_000_000, 1_000_000):
        e3a = predict_e3_whale_separation(ub, cutoff, pred_dates, threshold_fen=thr)
        e3b = predict_e3_whale_separation(ub_pert, cutoff, pred_dates, threshold_fen=thr)
        np.testing.assert_allclose(e3a[P_COL], e3b[P_COL], rtol=0, atol=1e-7)
        np.testing.assert_allclose(e3a[R_COL], e3b[R_COL], rtol=0, atol=1e-7)

    # G1 stock-flow balance-turnover
    g1a = predict_g1_stock_flow_turnover(ub, interest, cutoff, pred_dates)
    g1b = predict_g1_stock_flow_turnover(ub_pert, interest, cutoff, pred_dates)
    np.testing.assert_allclose(g1a["total_purchase"], g1b["total_purchase"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(g1a["total_redeem"], g1b["total_redeem"], rtol=0, atol=1e-7)

    # G2 state-space UCM
    g2a = predict_g2_state_space_ucm(daily, cutoff, pred_dates)
    g2b = predict_g2_state_space_ucm(daily_pert, cutoff, pred_dates)
    np.testing.assert_allclose(g2a[P_COL], g2b[P_COL], rtol=0, atol=1e-7)
    np.testing.assert_allclose(g2a[R_COL], g2b[R_COL], rtol=0, atol=1e-7)


def test_mint_shrink_coherence() -> None:
    rng = np.random.default_rng(7)
    top_p = np.full(30, 300.0)
    bot_p = np.column_stack([np.full(30, 10.0), np.full(30, 100.0), np.full(30, 170.0)])
    top_res = rng.normal(0, 15.0, size=100)
    bot_res = rng.normal(0, [1.0, 10.0, 12.0], size=(100, 3))
    rec_top, rec_bot = mint_shrink_reconcile(top_p, bot_p, top_res, bot_res, shrinkage=0.5)
    assert rec_top.shape == (30,)
    assert rec_bot.shape == (30, 3)
    np.testing.assert_allclose(rec_top, rec_bot.sum(axis=1), rtol=0, atol=1e-9)
    assert (rec_bot >= 0).all()


def test_full_cahe_protocol_matches_codex_anchor() -> None:
    anchors = load_full_cahe_anchors()
    assert len(anchors) == 4
    scores = []
    for fold, anc in anchors.items():
        sc = score_pair(
            anc.actual_p.to_numpy(),
            anc.cahe_huber_p.to_numpy(),
            anc.actual_r.to_numpy(),
            anc.cahe_r.to_numpy(),
        )
        scores.append((fold, sc["comp_exp"]))
    score_map = dict(scores)
    mean_4f = float(np.mean(list(score_map.values())))
    assert abs(mean_4f - 152.5984) < 1e-3
    assert abs(score_map["month_2014-08"] - 170.6159) < 1e-3


def test_round2_september_candidates_integrity() -> None:
    subs_dir = ROOT / "results/submissions/highscore_gemini_round2"
    base_lines = CAHE_HUBER_SEP_CSV.read_text(encoding="utf-8").strip().splitlines()
    expected_dates = [d.strftime("%Y%m%d") for d in SEP_DATES]

    specs = [
        ("r2_cand1_P_frozen_R_e3_catfood10k_50.csv", True, False),
        ("r2_cand2_P_g2_ucm25_R_frozen.csv", False, True),
        ("r2_cand3_joint_P_g2_ucm25_R_e3_catfood10k_50.csv", False, False),
        ("r2_cand4_P_frozen_R_g1_stock_flow50.csv", True, False),
        ("r2_cand5_P_frozen_R_e2_hurdle25.csv", True, False),
    ]
    for fname, p_frozen, r_frozen in specs:
        fpath = subs_dir / fname
        assert fpath.exists(), f"Missing candidate {fpath}"
        lines = fpath.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 30
        for i, (line, bline) in enumerate(zip(lines, base_lines)):
            d, p_s, r_s = line.split(",")
            bd, bp_s, br_s = bline.split(",")
            assert d == expected_dates[i] == bd
            assert np.isfinite(float(p_s)) and float(p_s) > 0
            assert np.isfinite(float(r_s)) and float(r_s) > 0
            if p_frozen:
                assert p_s == bp_s, f"Frozen purchase column modified in {fname} row {i}"
            if r_frozen:
                assert r_s == br_s, f"Frozen redeem column modified in {fname} row {i}"
