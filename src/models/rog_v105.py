"""Independent reproduction of the public Roge-hyj v105 (167.3019) solution.

This module provides two complementary tracks:
1. Exact reproduction (`apply_expert_rules` on the frozen `v40a_moderate` base):
   reproduces all 16 retained Expert System post-processing rules across the
   v40a -> v53 -> v56 -> v58 -> v60 -> v71 -> v73 -> v93 -> v94 -> v100 -> v103 -> v105
   lineage with 60/60 exact integer identity against `v105_restore_22_purchase.csv`.
2. End-to-end reconstruction (`RogV40AEndToEndModel`):
   reconstructs the unpublished v40a base ensemble from daily historical flows
   using the four model families documented in the reference repository
   (Statistical Calibration [same-weekday + DOM + holiday + makeup-workday],
   Ridge, LightGBM, and Random Forest) plus optional causal IPO-event alignment,
   followed by the same 16-step Expert System rule engine.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import BAD_DAY_THRESHOLD, TARGET_WEIGHTS, score_forecast
from src.features.calendar import build_calendar
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS

SUBMISSION_DATES_INT: tuple[int, ...] = tuple(20140901 + i for i in range(30))

# Canonical SHA-256 prefixes (UTF-8 LF-normalized CSV without header) of the
# reference repository's milestone CSVs for deterministic verification.
MILESTONE_SHA256_PREFIXES: dict[str, str] = {
    "v40a": "6d82fd6259ce6e45",
    "v53": "891699132446c44f",
    "v56": "dfd356669dd67501",
    "v58": "b033bcd11fad99a2",
    "v60": "848f221b8b88876a",
    "v71": "ba65727c01e59238",
    "v73": "063c800a3e4efaa4",
    "v93": "640a518c02a99e49",
    "v94": "f73381f7c5a650c5",
    "v100": "1abdea63b6c38d1e",
    "v103": "4e4c2f15d3c180f8",
    "v105": "7972217a938a2ed8",
}

# Verified frozen offline ensemble base matrix from Roge-hyj/results/v40a_moderate.csv
# (and embedded verbatim in phase3_advanced_tutorial_pseudo.ipynb).
V40A_MODERATE_ROWS: tuple[tuple[int, int, int], ...] = (
    (20140901, 378504704, 297928189),
    (20140902, 296877426, 249760184),
    (20140903, 330122701, 338698839),
    (20140904, 342126175, 277900832),
    (20140905, 280001697, 243735452),
    (20140906, 207865629, 163371130),
    (20140907, 185320685, 166454519),
    (20140908, 197668530, 184998034),
    (20140909, 325511529, 265525865),
    (20140910, 361806234, 281883604),
    (20140911, 295372597, 276048994),
    (20140912, 222916770, 231758167),
    (20140913, 173382613, 179176016),
    (20140914, 176648860, 202479482),
    (20140915, 327768836, 278233108),
    (20140916, 358272170, 340019488),
    (20140917, 269302052, 324612628),
    (20140918, 289062233, 253213788),
    (20140919, 230204868, 237180146),
    (20140920, 203533944, 154830388),
    (20140921, 183587171, 193361483),
    (20140922, 302161020, 308583374),
    (20140923, 300265414, 288786260),
    (20140924, 296840456, 423060164),
    (20140925, 255662668, 297911504),
    (20140926, 271864953, 280170456),
    (20140927, 222948030, 223294505),
    (20140928, 277298049, 294272646),
    (20140929, 297768567, 357807550),
    (20140930, 299963174, 351571127),
)


@dataclass(frozen=True)
class ExpertRuleMeta:
    step: int
    milestone: str
    name: str
    conserves_sum: bool
    milestone_tianchi_score: float | None
    description: str


EXPERT_RULE_STEPS: tuple[ExpertRuleMeta, ...] = (
    ExpertRuleMeta(
        1, "v53", "dampen_q3_end_redeem", True, 148.5329,
        "Sept 29-30 Redeem -5% (Q3/National Day pre-holiday dampening, conserved in step 3).",
    ),
    ExpertRuleMeta(
        2, "v53", "dampen_working_sunday_purchase_10pct", True, 148.5329,
        "Sept 28 (Working Sunday) Purchase -10% (conserved in step 3).",
    ),
    ExpertRuleMeta(
        3, "v53", "conserve_v53_to_midmonth", True, 148.5329,
        "Distribute steps 1-2 shaved sums evenly across Sept 15-19.",
    ),
    ExpertRuleMeta(
        4, "v56", "salary_15th_purchase_boost", True, 149.2324,
        "Sept 15 Purchase +10% (mid-month payroll spike; net sum conserved in step 5).",
    ),
    ExpertRuleMeta(
        5, "v56", "weekend_asymmetric_dampen_and_conserve", True, 149.2324,
        "Normal weekends (Sept 13,14,20,21,27) P&R -5%, conserving net diff vs v53 onto Sept 16-19,22-23.",
    ),
    ExpertRuleMeta(
        6, "v58", "post_mid_autumn_purchase_spike", True, 152.7669,
        "Sept 9 Purchase +10% (post-holiday rebound), offset across Sept 16-18.",
    ),
    ExpertRuleMeta(
        7, "v60", "ipo_peak_redeem_dampen", True, 153.2967,
        "Sept 24 Redeem -5% (asymmetric dampening of IPO spike), offset across Sept 16-18.",
    ),
    ExpertRuleMeta(
        8, "v60", "q3_end_purchase_dampen", True, 153.2967,
        "Sept 30 Purchase -5% (Q3 bank liquidity crunch), offset across Sept 16-18.",
    ),
    ExpertRuleMeta(
        9, "v71", "mid_autumn_cashout_shift", True, 153.9821,
        "Shift 20,000,000 fen Redeem from Sept 3 (Wed) to Sept 4 (Thu).",
    ),
    ExpertRuleMeta(
        10, "v71", "salary_19th_friday_boost", True, 153.9821,
        "Sept 19 Purchase +8% (20th payroll shifted to Friday), offset across Sept 16-18.",
    ),
    ExpertRuleMeta(
        11, "v71", "month_start_purchase_micro_dampen", True, 153.9821,
        "Sept 1 Purchase -1.5% (asymmetric hedge on month-start peak), offset across Sept 16-18.",
    ),
    ExpertRuleMeta(
        12, "v73", "working_sunday_8pct_shift_to_25_26", True, 157.4080,
        "Sept 28 P&R -8%, distributed evenly onto Sept 25-26.",
    ),
    ExpertRuleMeta(
        13, "v94", "purge_sat_20th_salary_artifact", False, 163.7188,
        "Sept 20 (Sat) Purchase -15% (v93: 160.8975) and Redeem +15% (v94: 163.7188), non-conserving.",
    ),
    ExpertRuleMeta(
        14, "v100", "purge_11th_salary_spillover", False, 165.2303,
        "Sept 11 Purchase -15% and Redeem -10% (purge Aug 10->11 spillover), non-conserving.",
    ),
    ExpertRuleMeta(
        15, "v103", "restore_12th_purchase_exhaustion", False, 166.0424,
        "Sept 12 Purchase +10% (undo Aug 12 post-spillover exhaustion), non-conserving.",
    ),
    ExpertRuleMeta(
        16, "v105", "restore_22nd_monday_purchase", False, 167.3019,
        "Sept 22 (Mon) Purchase +5% (fix Monday-blind DOM 22 suppression), non-conserving.",
    ),
)

MILESTONE_END_STEP: dict[str, int] = {
    "v40a": 0,
    "v53": 3,
    "v56": 5,
    "v58": 6,
    "v60": 8,
    "v71": 11,
    "v73": 12,
    "v94": 13,
    "v100": 14,
    "v103": 15,
    "v105": 16,
}


def canonical_csv_sha256(frame: pd.DataFrame) -> str:
    """Compute SHA-256 of the headerless YYYYMMDD,purchase,redeem LF CSV."""
    df = _normalize_submission_frame(frame)
    payload = df.to_csv(header=False, index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def get_frozen_v40a_base(csv_path: Path | None = None) -> pd.DataFrame:
    """Return the frozen 30-day v40a_moderate baseline DataFrame."""
    if csv_path is not None:
        df = pd.read_csv(csv_path, header=None, names=["date", "purchase", "redeem"])
        return _normalize_submission_frame(df)
    return pd.DataFrame(V40A_MODERATE_ROWS, columns=["date", "purchase", "redeem"])


def _normalize_submission_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a 30-row September forecast frame to columns ['date', 'purchase', 'redeem']."""
    out = df.copy()
    if "p" in out.columns and "r" in out.columns and "purchase" not in out.columns:
        out = out.rename(columns={"p": "purchase", "r": "redeem"})
    if DATE_COLUMN in out.columns and "date" not in out.columns:
        out["date"] = pd.to_datetime(out[DATE_COLUMN]).dt.strftime("%Y%m%d").astype(int)
    elif "date" not in out.columns and isinstance(out.index, pd.DatetimeIndex):
        out = out.reset_index()
        date_col = out.columns[0]
        out["date"] = pd.to_datetime(out[date_col]).dt.strftime("%Y%m%d").astype(int)
    else:
        out["date"] = pd.to_numeric(out["date"]).astype(int)

    out = out.loc[:, ["date", "purchase", "redeem"]].sort_values("date").reset_index(drop=True)
    if tuple(out["date"].tolist()) != SUBMISSION_DATES_INT:
        raise ValueError("Expert rules require exact September 2014 dates 20140901..20140930")
    out["purchase"] = np.rint(out["purchase"].to_numpy(dtype=float)).astype(np.int64)
    out["redeem"] = np.rint(out["redeem"].to_numpy(dtype=float)).astype(np.int64)
    if (out["purchase"] < 0).any() or (out["redeem"] < 0).any():
        raise ValueError("Forecast amounts must be nonnegative integers")
    return out


def apply_expert_rules(
    base_df: pd.DataFrame,
    *,
    up_to_step: int = 16,
    skip_steps: Iterable[int] = (),
    stop_after_v93: bool = False,
) -> pd.DataFrame:
    """Apply the 16-step deterministic Expert System post-processing rules.

    Parameters
    ----------
    base_df:
        30-row September 2014 base forecast (frozen v40a or end-to-end reconstructed).
    up_to_step:
        Execute rules 1..up_to_step (0 returns the normalized base unchanged).
    skip_steps:
        Optional step numbers (1..16) to omit for leave-one-out ablation studies.
    stop_after_v93:
        If True and up_to_step >= 13, apply only the Purchase half of Step 13 (v93)
        and return immediately to reproduce the intermediate v93 milestone.
    """
    if not 0 <= up_to_step <= 16:
        raise ValueError(f"up_to_step must be in [0, 16], got {up_to_step}")
    skipped = set(skip_steps)
    out = _normalize_submission_frame(base_df)

    # --- v53 block (Steps 1-3) ---
    dampen_r_v53 = 0
    dampen_p_v53 = 0
    if up_to_step >= 1 and 1 not in skipped:
        nd_mask = out["date"].isin([20140929, 20140930])
        dampen_r_v53 = int(out.loc[nd_mask, "redeem"].sum() * 0.05)
        out.loc[nd_mask, "redeem"] = np.rint(out.loc[nd_mask, "redeem"] * 0.95).astype(np.int64)

    if up_to_step >= 2 and 2 not in skipped:
        sun_mask = out["date"] == 20140928
        dampen_p_v53 = int(out.loc[sun_mask, "purchase"].sum() * 0.10)
        out.loc[sun_mask, "purchase"] = np.rint(out.loc[sun_mask, "purchase"] * 0.90).astype(np.int64)

    if up_to_step >= 3 and 3 not in skipped:
        safe_v53 = out["date"].isin([20140915, 20140916, 20140917, 20140918, 20140919])
        out.loc[safe_v53, "redeem"] += int(dampen_r_v53 / 5)
        out.loc[safe_v53, "purchase"] += int(dampen_p_v53 / 5)

    # Snapshot after v53 (crucial: v56 conserves total sum relative to df_v53,
    # NOT relative to post-step-4, which is why verify.py differed on 6 days).
    df_v53 = out.copy()

    # --- v56 block (Steps 4-5) ---
    if up_to_step >= 4 and 4 not in skipped:
        mask_15 = out["date"] == 20140915
        out.loc[mask_15, "purchase"] = np.rint(out.loc[mask_15, "purchase"] * 1.10).astype(np.int64)

    if up_to_step >= 5 and 5 not in skipped:
        weekends = [20140913, 20140914, 20140920, 20140921, 20140927]
        mask_we = out["date"].isin(weekends)
        out.loc[mask_we, "purchase"] = np.rint(out.loc[mask_we, "purchase"] * 0.95).astype(np.int64)
        out.loc[mask_we, "redeem"] = np.rint(out.loc[mask_we, "redeem"] * 0.95).astype(np.int64)

        diff_p = int(df_v53["purchase"].sum() - out["purchase"].sum())
        diff_r = int(df_v53["redeem"].sum() - out["redeem"].sum())
        safe_v56 = out["date"].isin([20140916, 20140917, 20140918, 20140919, 20140922, 20140923])
        out.loc[safe_v56, "purchase"] += int(diff_p / 6)
        out.loc[safe_v56, "redeem"] += int(diff_r / 6)

    safe_mid3 = out["date"].isin([20140916, 20140917, 20140918])

    # --- v58 block (Step 6) ---
    if up_to_step >= 6 and 6 not in skipped:
        mask_9 = out["date"] == 20140909
        p_9 = int(out.loc[mask_9, "purchase"].iloc[0])
        boost_p = int(p_9 * 0.10)
        out.loc[mask_9, "purchase"] = int(np.rint(p_9 * 1.10))
        out.loc[safe_mid3, "purchase"] -= int(boost_p / 3)

    # --- v60 block (Steps 7-8) ---
    if up_to_step >= 7 and 7 not in skipped:
        mask_24 = out["date"] == 20140924
        r_24 = int(out.loc[mask_24, "redeem"].iloc[0])
        out.loc[mask_24, "redeem"] = int(np.rint(r_24 * 0.95))
        out.loc[safe_mid3, "redeem"] += int((r_24 * 0.05) / 3)

    if up_to_step >= 8 and 8 not in skipped:
        mask_30 = out["date"] == 20140930
        p_30 = int(out.loc[mask_30, "purchase"].iloc[0])
        out.loc[mask_30, "purchase"] = int(np.rint(p_30 * 0.95))
        out.loc[safe_mid3, "purchase"] += int((p_30 * 0.05) / 3)

    # --- v71 block (Steps 9-11) ---
    if up_to_step >= 9 and 9 not in skipped:
        out.loc[out["date"] == 20140903, "redeem"] -= 20_000_000
        out.loc[out["date"] == 20140904, "redeem"] += 20_000_000

    if up_to_step >= 10 and 10 not in skipped:
        mask_19 = out["date"] == 20140919
        p_19 = int(out.loc[mask_19, "purchase"].iloc[0])
        boost_p19 = int(p_19 * 0.08)
        out.loc[mask_19, "purchase"] += boost_p19
        out.loc[safe_mid3, "purchase"] -= int(boost_p19 / 3)

    if up_to_step >= 11 and 11 not in skipped:
        mask_1 = out["date"] == 20140901
        p_1 = int(out.loc[mask_1, "purchase"].iloc[0])
        shave_1 = int(p_1 * 0.015)
        out.loc[mask_1, "purchase"] -= shave_1
        out.loc[safe_mid3, "purchase"] += int(shave_1 / 3)

    # --- v73 block (Step 12) ---
    if up_to_step >= 12 and 12 not in skipped:
        mask_28 = out["date"] == 20140928
        p_28 = int(out.loc[mask_28, "purchase"].iloc[0])
        r_28 = int(out.loc[mask_28, "redeem"].iloc[0])
        dampen_p28 = int(p_28 * 0.08)
        dampen_r28 = int(r_28 * 0.08)
        out.loc[mask_28, "purchase"] = int(np.rint(p_28 * 0.92))
        out.loc[mask_28, "redeem"] = int(np.rint(r_28 * 0.92))
        safe_25_26 = out["date"].isin([20140925, 20140926])
        out.loc[safe_25_26, "purchase"] += int(dampen_p28 / 2)
        out.loc[safe_25_26, "redeem"] += int(dampen_r28 / 2)

    # --- v93 & v94 block (Step 13, non-conserving) ---
    if up_to_step >= 13 and 13 not in skipped:
        mask_20 = out["date"] == 20140920
        out.loc[mask_20, "purchase"] = np.rint(out.loc[mask_20, "purchase"] * 0.85).astype(np.int64)
        if stop_after_v93:
            return out
        out.loc[mask_20, "redeem"] = np.rint(out.loc[mask_20, "redeem"] * 1.15).astype(np.int64)

    # --- v100 block (Step 14, non-conserving) ---
    if up_to_step >= 14 and 14 not in skipped:
        mask_11 = out["date"] == 20140911
        out.loc[mask_11, "purchase"] = np.rint(out.loc[mask_11, "purchase"] * 0.85).astype(np.int64)
        out.loc[mask_11, "redeem"] = np.rint(out.loc[mask_11, "redeem"] * 0.90).astype(np.int64)

    # --- v103 block (Step 15, non-conserving) ---
    if up_to_step >= 15 and 15 not in skipped:
        mask_12 = out["date"] == 20140912
        out.loc[mask_12, "purchase"] = np.rint(out.loc[mask_12, "purchase"] * 1.10).astype(np.int64)

    # --- v105 block (Step 16, non-conserving) ---
    if up_to_step >= 16 and 16 not in skipped:
        mask_22 = out["date"] == 20140922
        out.loc[mask_22, "purchase"] = np.rint(out.loc[mask_22, "purchase"] * 1.05).astype(np.int64)

    return out


# ==============================================================================
# End-to-End v40a Reconstruction (Statistical Calibration + Ridge + LGBM + RF)
# ==============================================================================

@dataclass(frozen=True)
class RogV40AEnsembleConfig:
    """Configuration for reconstructing the v40a multi-model base from raw daily flows."""

    train_start: str = "2014-03-01"
    min_ml_train_days: int = 90
    recency_half_life_days: float = 90.0
    # Statistical calibration parameters (aligned with v81/v82 architecture)
    stat_k: int = 4
    stat_decay: float = 0.65
    stat_median_blend: float = 0.50
    stat_dom_shrink: float = 0.50
    stat_holiday_shrink: float = 0.60
    stat_level_calib: float = 0.99
    # ML hyperparameters
    ridge_alpha: float = 50.0
    lgb_n_estimators: int = 80
    lgb_learning_rate: float = 0.05
    lgb_num_leaves: int = 15
    lgb_min_child_samples: int = 10
    rf_n_estimators: int = 120
    rf_max_depth: int = 8
    rf_min_samples_leaf: int = 4
    random_state: int = 42
    # Ensemble weights: (stat_cal, ridge, lgbm, rf)
    weight_stat: float = 0.50
    weight_ridge: float = 0.15
    weight_lgbm: float = 0.20
    weight_rf: float = 0.15
    # Optional causal IPO shock alignment (Sept 24-25 mapped from Aug 27-28 historical ratio)
    apply_ipo_alignment: bool = False


def _same_weekday_base(
    hist_series: pd.Series,
    calendar_df: pd.DataFrame,
    ts: pd.Timestamp,
    *,
    k: int,
    decay: float,
    median_blend: float,
) -> float:
    before = hist_series.loc[hist_series.index < ts]
    if before.empty:
        return float(hist_series.median())

    if bool(calendar_df.loc[ts, "is_makeup_workday"]):
        wd_mask = calendar_df.loc[before.index, "is_workday"] & (~calendar_df.loc[before.index, "is_holiday"])
        same = before[wd_mask]
        recent = same.tail(k * 5)
        if len(recent) == 0:
            return float(before.median())
        return float(0.5 * recent.mean() + 0.5 * same.median())

    same = before[before.index.weekday == ts.weekday()]
    same_clean = same[~calendar_df.loc[same.index, "is_holiday"]]
    if len(same_clean) >= k:
        same = same_clean
    if len(same) < k:
        return float(before.median())

    recent = same.tail(k)
    weights = np.array([decay ** i for i in range(len(recent) - 1, -1, -1)], dtype=float)
    weighted = float(np.dot(recent.to_numpy(dtype=float), weights) / weights.sum())
    return float(median_blend * weighted + (1.0 - median_blend) * float(same.median()))


def fit_predict_statistical_calibration(
    history: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    calendar_df: pd.DataFrame,
    config: RogV40AEnsembleConfig = RogV40AEnsembleConfig(),
) -> pd.DataFrame:
    """Reconstructed statistical calibration component (same-weekday + DOM + holiday)."""
    hist = history.sort_index()
    hist_recent = hist.loc[hist.index >= pd.Timestamp(config.train_start)]
    if len(hist_recent) < 60:
        hist_recent = hist.tail(120)

    out = pd.DataFrame(index=future_dates, columns=list(TARGET_COLUMNS), dtype=float)
    out.index.name = DATE_COLUMN

    for target in TARGET_COLUMNS:
        in_base = pd.Series(
            [
                _same_weekday_base(
                    hist_recent[target],
                    calendar_df,
                    ts,
                    k=config.stat_k,
                    decay=config.stat_decay,
                    median_blend=config.stat_median_blend,
                )
                for ts in hist_recent.index
            ],
            index=hist_recent.index,
        )
        ratios = (hist_recent[target] / np.maximum(in_base, 1.0)).replace([np.inf, -np.inf], np.nan).dropna()

        dom_factors: dict[int, float] = {}
        for dom, grp in ratios.groupby(ratios.index.day):
            dom_factors[int(dom)] = float(np.clip(1.0 + config.stat_dom_shrink * (grp.median() - 1.0), 0.75, 1.35))

        hol_dates = hist.index[calendar_df.loc[hist.index, "is_holiday"]]
        hol_ratios: list[float] = []
        for hts in hol_dates:
            b = _same_weekday_base(
                hist[target],
                calendar_df,
                hts,
                k=config.stat_k,
                decay=config.stat_decay,
                median_blend=config.stat_median_blend,
            )
            if b > 0:
                hol_ratios.append(float(hist.loc[hts, target] / b))
        hol_median = float(np.median(hol_ratios)) if hol_ratios else 0.75
        hol_factor = float(np.clip(1.0 + config.stat_holiday_shrink * (hol_median - 1.0), 0.65, 1.05))

        preds = []
        for ts in future_dates:
            val = _same_weekday_base(
                hist_recent[target],
                calendar_df,
                ts,
                k=config.stat_k,
                decay=config.stat_decay,
                median_blend=config.stat_median_blend,
            )
            val *= dom_factors.get(ts.day, 1.0)
            if bool(calendar_df.loc[ts, "is_holiday"]):
                val *= hol_factor
            preds.append(val)

        preds_arr = np.asarray(preds, dtype=float)
        recent_mean = float(hist[target].tail(31).mean())
        preds_arr = preds_arr * (recent_mean / max(float(preds_arr.mean()), 1.0)) * config.stat_level_calib
        out[target] = np.maximum(preds_arr, 0.0)

    return out


def build_direct_ml_features(
    history: pd.DataFrame,
    dates: pd.DatetimeIndex,
    calendar_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly leakage-safe features (lags >= 30, rolling ending at t-30) for 30-day direct forecast."""
    hist = history.sort_index()
    rows: list[dict[str, float]] = []
    for ts in dates:
        c = calendar_df.loc[ts]
        row: dict[str, float] = {
            "weekday": float(c["weekday"]),
            "dow_sin": float(np.sin(2.0 * np.pi * c["weekday"] / 7.0)),
            "dow_cos": float(np.cos(2.0 * np.pi * c["weekday"] / 7.0)),
            "day": float(ts.day),
            "dom_sin": float(np.sin(2.0 * np.pi * ts.day / 31.0)),
            "dom_cos": float(np.cos(2.0 * np.pi * ts.day / 31.0)),
            "is_weekend": float(c["is_weekend"]),
            "is_holiday": float(c["is_holiday"]),
            "is_makeup_workday": float(c["is_makeup_workday"]),
            "is_workday": float(c["is_workday"]),
            "is_month_start": float(ts.day <= 3),
            "is_month_end": float(ts.day >= 28),
            "is_pre_holiday": float(c["is_pre_holiday"]),
            "is_post_holiday": float(c["is_post_holiday"]),
        }
        for wd in range(7):
            row[f"wd_{wd}"] = float(c["weekday"] == wd)

        cutoff_t = ts - pd.Timedelta(days=30)
        for target in TARGET_COLUMNS:
            s = hist[target]
            avail = s.loc[s.index <= cutoff_t]
            if avail.empty:
                for lag in (30, 35, 42):
                    row[f"{target}_lag{lag}"] = np.nan
                for window in (7, 14, 28):
                    row[f"{target}_roll{window}_mean"] = np.nan
                    row[f"{target}_roll{window}_std"] = np.nan
                row[f"{target}_same_wd_4w"] = np.nan
            else:
                for lag in (30, 35, 42):
                    lag_date = ts - pd.Timedelta(days=lag)
                    row[f"{target}_lag{lag}"] = float(s.loc[lag_date]) if lag_date in s.index else np.nan
                for window in (7, 14, 28):
                    sub = avail.tail(window)
                    row[f"{target}_roll{window}_mean"] = float(sub.mean())
                    row[f"{target}_roll{window}_std"] = float(sub.std(ddof=0))
                same_wd = avail[avail.index.weekday == ts.weekday()].tail(4)
                row[f"{target}_same_wd_4w"] = float(same_wd.mean()) if len(same_wd) else float(avail.mean())
        rows.append(row)
    return pd.DataFrame(rows, index=dates)


def fit_predict_ml_components(
    history: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    calendar_df: pd.DataFrame,
    config: RogV40AEnsembleConfig = RogV40AEnsembleConfig(),
) -> dict[str, pd.DataFrame]:
    """Train separate Ridge, LightGBM, and Random Forest models on log1p targets with recency weights."""
    hist = history.sort_index()
    train_dates = hist.index[hist.index >= pd.Timestamp(config.train_start)]
    if len(train_dates) < config.min_ml_train_days:
        start_idx = max(45, len(hist) - 150)
        train_dates = hist.index[start_idx:]

    x_train = build_direct_ml_features(hist, train_dates, calendar_df).dropna()
    valid_idx = x_train.index
    x_test = build_direct_ml_features(hist, future_dates, calendar_df).fillna(x_train.median())

    age_days = (valid_idx.max() - valid_idx).days.to_numpy(dtype=float)
    sample_weight = np.exp(-np.log(2.0) * age_days / config.recency_half_life_days)

    outputs = {
        name: pd.DataFrame(index=future_dates, columns=list(TARGET_COLUMNS), dtype=float)
        for name in ("ridge", "lgbm", "rf")
    }
    for df in outputs.values():
        df.index.name = DATE_COLUMN

    for target in TARGET_COLUMNS:
        y_raw = hist.loc[valid_idx, target].to_numpy(dtype=float)
        y_log = np.log1p(y_raw)
        lo = float(np.log1p(max(y_raw.min() * 0.5, 1.0)))
        hi = float(np.log1p(y_raw.max() * 1.5))

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=config.ridge_alpha))
        ridge.fit(x_train, y_log, ridge__sample_weight=sample_weight)
        outputs["ridge"][target] = np.expm1(np.clip(ridge.predict(x_test), lo, hi))

        lgbm = lgb.LGBMRegressor(
            n_estimators=config.lgb_n_estimators,
            learning_rate=config.lgb_learning_rate,
            num_leaves=config.lgb_num_leaves,
            min_child_samples=config.lgb_min_child_samples,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.random_state,
            n_jobs=1,
            verbosity=-1,
        )
        lgbm.fit(x_train, y_log, sample_weight=sample_weight)
        outputs["lgbm"][target] = np.expm1(np.clip(lgbm.predict(x_test), lo, hi))

        rf = RandomForestRegressor(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=config.rf_min_samples_leaf,
            random_state=config.random_state,
            n_jobs=1,
        )
        rf.fit(x_train, y_log, sample_weight=sample_weight)
        outputs["rf"][target] = np.expm1(np.clip(rf.predict(x_test), lo, hi))

    return outputs


def apply_causal_ipo_alignment(
    preds: pd.DataFrame,
    history: pd.DataFrame,
    calendar_df: pd.DataFrame,
    *,
    ref_ipo_date: pd.Timestamp = pd.Timestamp("2014-08-27"),
    target_ipo_date: pd.Timestamp = pd.Timestamp("2014-09-24"),
    shrink_redeem: float = 0.70,
    shrink_t1_purchase: float = 0.65,
) -> pd.DataFrame:
    """Align announced Sept 24-25 IPO liquidity shock using historical Aug 27-28 shock ratios.

    Only activates when `target_ipo_date` is inside `preds.index` and `ref_ipo_date + 1 day`
    is strictly inside `history.index` (so it never leaks during historical rolling folds).
    """
    out = preds.copy()
    ref_t1 = ref_ipo_date + pd.Timedelta(days=1)
    target_t1 = target_ipo_date + pd.Timedelta(days=1)
    if target_ipo_date not in out.index or ref_ipo_date not in history.index or ref_t1 not in history.index:
        return out

    # Compute causal normal same-weekday baseline for Aug 27 (Wed) and Aug 28 (Thu)
    base_r_ref = _same_weekday_base(history["redeem"], calendar_df, ref_ipo_date, k=4, decay=0.65, median_blend=0.50)
    base_p_t1_ref = _same_weekday_base(history["purchase"], calendar_df, ref_t1, k=4, decay=0.65, median_blend=0.50)

    if base_r_ref > 0:
        shock_r = float(history.loc[ref_ipo_date, "redeem"] / base_r_ref)
        mult_r = float(np.clip(1.0 + shrink_redeem * (shock_r - 1.0), 1.0, 1.75))
        out.loc[target_ipo_date, "redeem"] *= mult_r

    if target_t1 in out.index and base_p_t1_ref > 0:
        shock_p = float(history.loc[ref_t1, "purchase"] / base_p_t1_ref)
        mult_p = float(np.clip(1.0 + shrink_t1_purchase * (shock_p - 1.0), 0.75, 1.05))
        out.loc[target_t1, "purchase"] *= mult_p

    return out


class RogV40AEndToEndModel:
    """Reconstructed end-to-end v40a base ensemble (StatCal + Ridge + LightGBM + RF)."""

    def __init__(self, config: RogV40AEnsembleConfig = RogV40AEnsembleConfig()) -> None:
        self.config = config
        self._history: pd.DataFrame | None = None
        self._calendar: pd.DataFrame | None = None

    def fit(self, history: pd.DataFrame) -> "RogV40AEndToEndModel":
        df = history.copy()
        if DATE_COLUMN in df.columns:
            df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])
            df = df.set_index(DATE_COLUMN)
        df = df.loc[:, list(TARGET_COLUMNS)].sort_index()
        self._history = df
        return self

    def predict_components(self, future_dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
        if self._history is None:
            raise RuntimeError("Call fit() before predict_components()")
        dates = pd.DatetimeIndex(future_dates)
        if dates.min() <= self._history.index.max():
            raise ValueError("Forecast dates must be strictly after training cutoff")

        cal = build_calendar(self._history.index.min(), dates.max()).set_index(DATE_COLUMN)
        stat = fit_predict_statistical_calibration(self._history, dates, cal, self.config)
        ml = fit_predict_ml_components(self._history, dates, cal, self.config)

        cfg = self.config
        w_sum = cfg.weight_stat + cfg.weight_ridge + cfg.weight_lgbm + cfg.weight_rf
        ens = (
            cfg.weight_stat * stat
            + cfg.weight_ridge * ml["ridge"]
            + cfg.weight_lgbm * ml["lgbm"]
            + cfg.weight_rf * ml["rf"]
        ) / w_sum

        out = {
            "stat_cal": stat,
            "ridge": ml["ridge"],
            "lgbm": ml["lgbm"],
            "rf": ml["rf"],
            "ensemble_raw": ens,
        }
        if cfg.apply_ipo_alignment:
            out["ensemble"] = apply_causal_ipo_alignment(ens, self._history, cal)
        else:
            out["ensemble"] = ens.copy()
        return out

    def predict(self, future_dates: pd.DatetimeIndex) -> pd.DataFrame:
        return self.predict_components(future_dates)["ensemble"]


def compute_proxy_metrics(actual: pd.DataFrame, predicted: pd.DataFrame) -> dict[str, float]:
    """Compute repository-standard error metrics plus exponential & linear 300-point proxies."""
    act = actual.copy()
    pred = predicted.copy()
    if DATE_COLUMN not in act.columns:
        act = act.reset_index().rename(columns={act.index.name or "index": DATE_COLUMN})
    if DATE_COLUMN not in pred.columns:
        pred = pred.reset_index().rename(columns={pred.index.name or "index": DATE_COLUMN})

    metrics, rel = score_forecast(act, pred)
    p_err = rel["purchase_relative_error"].to_numpy(dtype=float)
    r_err = rel["redeem_relative_error"].to_numpy(dtype=float)

    # Repository exponential cliff proxy (max 300 points, 0.30 hard cliff)
    p_exp = np.where(p_err <= BAD_DAY_THRESHOLD, 10.0 * np.exp(-p_err / 0.25), 0.0)
    r_exp = np.where(r_err <= BAD_DAY_THRESHOLD, 10.0 * np.exp(-r_err / 0.25), 0.0)
    exp_proxy_300 = float(30.0 * (TARGET_WEIGHTS["purchase"] * p_exp.mean() + TARGET_WEIGHTS["redeem"] * r_exp.mean()))

    # Reference repo linear proxy (0-10 scale and 300-point scale)
    p_lin = np.clip((1.0 - p_err / BAD_DAY_THRESHOLD) * 10.0, 0.0, 10.0)
    r_lin = np.clip((1.0 - r_err / BAD_DAY_THRESHOLD) * 10.0, 0.0, 10.0)
    lin_proxy_10 = float(TARGET_WEIGHTS["purchase"] * p_lin.mean() + TARGET_WEIGHTS["redeem"] * r_lin.mean())

    metrics["exp_proxy_300"] = exp_proxy_300
    metrics["lin_proxy_10"] = lin_proxy_10
    metrics["lin_proxy_300"] = float(30.0 * lin_proxy_10)
    return metrics
