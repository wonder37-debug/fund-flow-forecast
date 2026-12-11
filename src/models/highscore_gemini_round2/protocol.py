"""Aligned evaluation protocol for Round 2: Full CAHE-CP-Huber on 4 fixed 30-day windows + 11-fold supplement."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from experiments.cahe_purchase_huber import (
    EDA,
    MECH_DAILY,
    NEURAL_DAILY,
    SHORTLIST,
    TNE_DAILY,
    _model_block,
    _neural_means,
    purchase_ab,
)
from experiments.chuanyu_reconstructed import load_daily_series_from_eda
from experiments.final_deep_evaluation import MECH, PROTECTION
from experiments.stage4 import ROOT, cliff_points
from experiments.verify_cahe import PANEL
from src.features.calendar import build_calendar
from src.models.cahe_purchase_huber import predict_purchase_pair
from src.models.chuanyu_reconstructed import P_COL, R_COL

FIXED_30D_FOLDS: List[Tuple[str, str, str, str]] = [
    ("month_2014-05", "2014-04-30", "2014-05-01", "2014-05-30"),
    ("month_2014-06", "2014-05-31", "2014-06-01", "2014-06-30"),
    ("month_2014-07", "2014-06-30", "2014-07-01", "2014-07-30"),
    ("month_2014-08", "2014-07-31", "2014-08-01", "2014-08-30"),
]

P_WEIGHT = 0.45
R_WEIGHT = 0.55


@dataclass(frozen=True)
class FoldAnchor:
    fold: str
    cutoff: pd.Timestamp
    dates: pd.DatetimeIndex
    actual_p: pd.Series
    actual_r: pd.Series
    cahe_ols_p: pd.Series
    cahe_huber_p: pd.Series
    cp_huber_linear_p: pd.Series
    neural_pair_p: pd.Series
    cahe_r: pd.Series
    protected: pd.Series


def score_series(actual: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Compute official exponential cliff proxy (aligned with Codex) + linear cliff + error stats."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    err = np.abs(p - a) / np.maximum(a, 1.0)
    exp_pts = cliff_points(err)
    lin_pts = np.where(err <= 0.30, 10.0 * (1.0 - err / 0.30), 0.0)
    return {
        "exp_proxy": float(30.0 * np.mean(exp_pts)),
        "lin_proxy": float(30.0 * np.mean(lin_pts)),
        "mape": float(np.mean(err)),
        "wape": float(np.sum(np.abs(p - a)) / np.sum(a)),
        "bias": float(np.sum(p) / np.sum(a) - 1.0),
        "bad_rate": float(np.mean(err > 0.30)),
    }


def score_pair(
    actual_p: np.ndarray,
    pred_p: np.ndarray,
    actual_r: np.ndarray,
    pred_r: np.ndarray,
    ref_p: np.ndarray | None = None,
    ref_r: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute composite exponential & linear cliff proxies and without-max-day delta vs reference."""
    sp = score_series(actual_p, pred_p)
    sr = score_series(actual_r, pred_r)
    comp_exp = P_WEIGHT * sp["exp_proxy"] + R_WEIGHT * sr["exp_proxy"]
    comp_lin = P_WEIGHT * sp["lin_proxy"] + R_WEIGHT * sr["lin_proxy"]
    out = {
        "comp_exp": float(comp_exp),
        "p_exp": sp["exp_proxy"],
        "r_exp": sr["exp_proxy"],
        "comp_lin": float(comp_lin),
        "p_mape": sp["mape"],
        "r_mape": sr["mape"],
        "p_wape": sp["wape"],
        "r_wape": sr["wape"],
        "p_bias": sp["bias"],
        "r_bias": sr["bias"],
        "p_bad": sp["bad_rate"],
        "r_bad": sr["bad_rate"],
    }
    if ref_p is not None and ref_r is not None:
        a_p = np.asarray(actual_p, dtype=float)
        a_r = np.asarray(actual_r, dtype=float)
        d_p = cliff_points(np.abs(pred_p - a_p) / a_p) - cliff_points(np.abs(ref_p - a_p) / a_p)
        d_r = cliff_points(np.abs(pred_r - a_r) / a_r) - cliff_points(np.abs(ref_r - a_r) / a_r)
        daily_delta = P_WEIGHT * d_p + R_WEIGHT * d_r
        delta_comp = float(30.0 * np.mean(daily_delta))
        max_pos = float(np.max(daily_delta)) if np.max(daily_delta) > 0 else 0.0
        delta_no_max = float(30.0 * (np.sum(daily_delta) - max_pos) / len(daily_delta))
        out["delta_comp_exp"] = delta_comp
        out["delta_no_max_day"] = delta_no_max
    return out


def load_full_cahe_anchors() -> Dict[str, FoldAnchor]:
    """Load exact frozen FULL CAHE-CP-Huber (with neural pair + TNE+WHC) on the 4 fixed 30-day windows."""
    daily = load_daily_series_from_eda(EDA)
    mech = pd.read_csv(MECH_DAILY, parse_dates=["report_date"]).rename(columns={"report_date": "date"})
    archive = pd.read_csv(PANEL, parse_dates=["date"])
    raw_neural = pd.read_csv(NEURAL_DAILY, parse_dates=["issue", "date"])
    choices = pd.read_csv(SHORTLIST).query("target == 'purchase'")
    calendar = build_calendar("2014-05-01", "2014-08-31").set_index("report_date")
    protected_all = calendar[PROTECTION].any(axis=1)

    anchors: Dict[str, FoldAnchor] = {}
    for fold, cutoff_s, start_s, end_s in FIXED_30D_FOLDS:
        cutoff = pd.Timestamp(cutoff_s)
        dates = pd.date_range(start_s, end_s, freq="D")
        history = daily.loc[:cutoff]
        pair, _ = predict_purchase_pair(history, cutoff=cutoff, pred_dates=dates)
        protected = protected_all.loc[dates]

        ref = _model_block(mech, MECH, fold, ["purchase", "purchase_actual", "redeem", "redeem_actual"]).reindex(dates)
        inv, mlp = _neural_means(raw_neural, archive, choices, fold, dates)
        full = purchase_ab(pair.cp_ols, pair.cp_huber, inv, mlp, ref.redeem, protected)
        truth = daily.loc[dates]
        anchors[fold] = FoldAnchor(
            fold=fold,
            cutoff=cutoff,
            dates=dates,
            actual_p=truth[P_COL].copy(),
            actual_r=truth[R_COL].copy(),
            cahe_ols_p=full["a_purchase"].copy(),
            cahe_huber_p=full["b_purchase"].copy(),
            cp_huber_linear_p=pair["cp_huber"].copy(),
            neural_pair_p=((inv + mlp) / 2.0).copy(),
            cahe_r=full["b_redeem"].copy(),
            protected=protected.copy(),
        )
    return anchors


def load_raw_tables(raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load user_balance_table.csv and mfd_day_share_interest.csv from raw_dir."""
    ub = pd.read_csv(raw_dir / "user_balance_table.csv")
    ub["report_date"] = pd.to_datetime(ub["report_date"].astype(str), format="%Y%m%d")
    interest = pd.read_csv(raw_dir / "mfd_day_share_interest.csv")
    interest["mfd_date"] = pd.to_datetime(interest["mfd_date"].astype(str), format="%Y%m%d")
    interest = interest.set_index("mfd_date").sort_index()
    shibor = pd.read_csv(raw_dir / "mfd_bank_shibor.csv")
    shibor["mfd_date"] = pd.to_datetime(shibor["mfd_date"].astype(str), format="%Y%m%d")
    shibor = shibor.set_index("mfd_date").sort_index()
    return ub, interest, shibor
