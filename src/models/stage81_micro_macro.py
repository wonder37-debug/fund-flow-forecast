"""Stage 8.1: User-Level Tweedie Optimization & Micro-Macro Collaborative Forecasting.

Addresses the three root causes diagnosed from Stage 8 (online LB 139.0858 vs Stage 5.2 141.0157):
  1. Systematic level underprediction (especially high/whale users driving 82.2% of redemption)
  2. Weak rare-holiday / special-day generalization in standalone user models
  3. Micro user-level loss vs macro daily-aggregate evaluation mismatch

All features, macro multipliers, hierarchical baselines, capital weights, and OOS aggregate
calibrators are strictly Point-in-Time (`report_date <= cutoff`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.stage8_user_level import (
    ALL_FEATURE_GROUPS,
    FEATURE_GROUP_MAP,
    UserLedgerBundle,
    build_pit_snapshot,
)

MACRO_FEATURES: tuple[str, ...] = (
    "macro_total_bal_log",
    "macro_bal_growth_30d",
    "macro_active_users_log",
    "macro_active_growth_30d",
    "macro_dp_mean_7d_log",
    "macro_dp_mean_30d_log",
    "macro_dp_trend_7_30",
    "macro_r_mean_7d_log",
    "macro_r_mean_30d_log",
    "macro_r_trend_7_30",
    "macro_turnover_r_30d",
    "macro_freq_dp_7d",
    "macro_freq_r_7d",
    "macro_dow_mult_p",
    "macro_dow_mult_r",
    "macro_dom_mult_p",
    "macro_dom_mult_r",
    "macro_hol_mult_p",
    "macro_hol_mult_r",
)

INTERACTION_FEATURES: tuple[str, ...] = (
    "user_bal_share_of_macro",
    "user_dp30_share_of_macro",
    "user_r30_share_of_macro",
    "bal_x_horizon_decay",
    "dp_freq_x_macro_dow_p",
    "r_freq_x_macro_dow_r",
    "turnover_rel_macro",
    "bal_x_macro_hol_r",
)

STAGE81_FEATURE_GROUP_MAP: dict[str, tuple[str, ...]] = {
    **FEATURE_GROUP_MAP,
    "macro": MACRO_FEATURES,
    "interactions": INTERACTION_FEATURES,
}

ALL_STAGE81_GROUPS: tuple[str, ...] = (*ALL_FEATURE_GROUPS, "macro", "interactions")


@dataclass(frozen=True)
class Stage81Config:
    """Configuration for Stage 8.1 single-factor ablations and micro-macro models."""

    name: str
    feature_groups: tuple[str, ...] = ALL_FEATURE_GROUPS
    train_snapshot_offsets: tuple[int, ...] = (31, 61, 91)
    recency_half_life_days: float | None = None
    tweedie_variance_power: float = 1.5
    neg_sample_rate: float = 0.10
    capital_weight_alpha: float = 0.0  # 0.0 = uniform; 0.5/1.0 = weight by user capital+flow contribution
    segmented_high_low: bool = False  # True = separate Tweedie models for high/whale vs long-tail users
    hierarchical_mode: bool = False  # True = predict micro-share y / M_t^macro, multiply by PIT M_t^macro
    agg_calibration: bool = False  # True = strict past-only OOS aggregate-level multiplicative calibration
    interest_mode: str = "trail_7d"  # trail_7d | stage_a_yield_prop
    n_estimators: int = 100
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 100
    reg_lambda: float = 5.0
    seed: int = 42

    def active_features(self) -> list[str]:
        cols: list[str] = []
        for grp in self.feature_groups:
            cols.extend(STAGE81_FEATURE_GROUP_MAP[grp])
        return cols


@dataclass
class Stage81Context:
    """Wrapper around UserLedgerBundle with Stage 8.1 PIT macro & panel caches."""

    bundle: UserLedgerBundle
    daily_macro_table: pd.DataFrame = field(init=False)
    _macro_state_cache: dict[pd.Timestamp, dict[str, Any]] = field(default_factory=dict, repr=False)
    _panel_cache: dict[tuple, pd.DataFrame] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        bal = self.bundle.balance
        daily = bal.groupby("date").agg(
            total_bal=("tBalance", "sum"),
            active_users=("user_id", "count"),
            dp_sum=("direct_purchase_amt", "sum"),
            p_sum=("total_purchase_amt", "sum"),
            share_sum=("share_amt", "sum"),
            r_sum=("total_redeem_amt", "sum"),
            dp_cnt=("has_dp", "sum"),
            r_cnt=("has_r", "sum"),
        ).sort_index()
        cal = self.bundle.calendar
        daily = daily.join(
            cal[["weekday", "dom", "is_holiday", "is_makeup_workday", "days_to_holiday", "days_after_holiday"]],
            how="left",
        )
        self.daily_macro_table = daily


def _holiday_bucket(row: pd.Series) -> str:
    if int(row["is_holiday"]) == 1:
        return "holiday"
    if int(row["is_makeup_workday"]) == 1:
        return "makeup"
    if int(row["days_to_holiday"]) == 1:
        return "pre_holiday"
    if int(row["days_after_holiday"]) == 1:
        return "post_holiday"
    return "normal"


def compute_pit_macro_state(ctx: Stage81Context, cutoff: pd.Timestamp) -> dict[str, Any]:
    """Compute strictly PIT macro state & calendar/holiday multipliers using ONLY `date <= cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    if cutoff in ctx._macro_state_cache:
        return ctx._macro_state_cache[cutoff]

    d = ctx.daily_macro_table[ctx.daily_macro_table.index <= cutoff]
    if d.empty:
        raise ValueError(f"No macro history on or before {cutoff.date()}")

    d7 = d.tail(7)
    d30 = d.tail(30)
    d60 = d.tail(60)
    d120 = d.tail(120)

    total_bal_c = float(d["total_bal"].iloc[-1])
    bal_30 = float(d30["total_bal"].mean())
    active_7 = float(d7["active_users"].mean())
    active_30 = float(d30["active_users"].mean())

    dp_7 = float(d7["dp_sum"].mean())
    dp_30 = float(d30["dp_sum"].mean())
    r_7 = float(d7["r_sum"].mean())
    r_30 = float(d30["r_sum"].mean())
    dp_sum_30_tot = float(d30["dp_sum"].sum())
    r_sum_30_tot = float(d30["r_sum"].sum())

    # Trailing 60d weekday multipliers (excluding holidays for clean weekday profile)
    d60_norm = d60[(d60["is_holiday"] == 0) & (d60["is_makeup_workday"] == 0)]
    if len(d60_norm) < 14:
        d60_norm = d60
    base_dp60 = max(float(d60_norm["dp_sum"].mean()), 1.0)
    base_r60 = max(float(d60_norm["r_sum"].mean()), 1.0)
    dow_p = (d60_norm.groupby("weekday")["dp_sum"].mean() / base_dp60).to_dict()
    dow_r = (d60_norm.groupby("weekday")["r_sum"].mean() / base_r60).to_dict()

    # Trailing 120d DOM multipliers shrunk toward 1.0 (prior strength = 3)
    d120_norm = d120[d120["is_holiday"] == 0]
    base_dp120 = max(float(d120_norm["dp_sum"].mean()), 1.0)
    base_r120 = max(float(d120_norm["r_sum"].mean()), 1.0)
    dom_p: dict[int, float] = {}
    dom_r: dict[int, float] = {}
    for dom_val, g in d120_norm.groupby("dom"):
        n = len(g)
        dom_p[int(dom_val)] = float((g["dp_sum"].sum() / base_dp120 + 3.0) / (n + 3.0))
        dom_r[int(dom_val)] = float((g["r_sum"].sum() / base_r120 + 3.0) / (n + 3.0))

    # Expanding cross-holiday / makeup / pre- & post-holiday multipliers strictly <= cutoff
    # Normalized by local 30d rolling mean to remove level drift across 2013-2014
    d_roll = d.copy()
    d_roll["dp_roll30"] = d_roll["dp_sum"].rolling(30, min_periods=7).mean().shift(1).bfill().clip(lower=1.0)
    d_roll["r_roll30"] = d_roll["r_sum"].rolling(30, min_periods=7).mean().shift(1).bfill().clip(lower=1.0)
    d_roll["dp_rel"] = d_roll["dp_sum"] / d_roll["dp_roll30"]
    d_roll["r_rel"] = d_roll["r_sum"] / d_roll["r_roll30"]
    d_roll["hol_bucket"] = [_holiday_bucket(row) for _, row in d_roll.iterrows()]

    hol_p: dict[str, float] = {"normal": 1.0}
    hol_r: dict[str, float] = {"normal": 1.0}
    for bkt in ("holiday", "makeup", "pre_holiday", "post_holiday"):
        gb = d_roll[d_roll["hol_bucket"] == bkt]
        n = len(gb)
        # Bayesian shrinkage toward 1.0 (prior weight = 3)
        hol_p[bkt] = float(np.clip((gb["dp_rel"].sum() + 3.0) / (n + 3.0), 0.45, 1.65)) if n > 0 else 1.0
        hol_r[bkt] = float(np.clip((gb["r_rel"].sum() + 3.0) / (n + 3.0), 0.45, 1.65)) if n > 0 else 1.0

    # PIT last fund yield for Stage A interest propagation
    f_hist = ctx.bundle.fund[ctx.bundle.fund["date"] <= cutoff]
    last_yield = float(f_hist["mfd_daily_yield"].iloc[-1]) if not f_hist.empty else 1.15

    state = {
        "total_bal_c": total_bal_c,
        "dp_sum_30_tot": dp_sum_30_tot,
        "r_sum_30_tot": r_sum_30_tot,
        "dp_mean_30d": dp_30,
        "r_mean_30d": r_30,
        "last_yield": last_yield,
        "scalars": {
            "macro_total_bal_log": float(np.log1p(max(total_bal_c, 0.0))),
            "macro_bal_growth_30d": float(total_bal_c / max(bal_30, 1.0) - 1.0),
            "macro_active_users_log": float(np.log1p(max(active_7, 0.0))),
            "macro_active_growth_30d": float(active_7 / max(active_30, 1.0) - 1.0),
            "macro_dp_mean_7d_log": float(np.log1p(max(dp_7, 0.0))),
            "macro_dp_mean_30d_log": float(np.log1p(max(dp_30, 0.0))),
            "macro_dp_trend_7_30": float(dp_7 / max(dp_30, 1.0) - 1.0),
            "macro_r_mean_7d_log": float(np.log1p(max(r_7, 0.0))),
            "macro_r_mean_30d_log": float(np.log1p(max(r_30, 0.0))),
            "macro_r_trend_7_30": float(r_7 / max(r_30, 1.0) - 1.0),
            "macro_turnover_r_30d": float(r_sum_30_tot / max(bal_30, 1.0)),
            "macro_freq_dp_7d": float(d7["dp_cnt"].mean() / max(active_7, 1.0)),
            "macro_freq_r_7d": float(d7["r_cnt"].mean() / max(active_7, 1.0)),
        },
        "dow_p": dow_p,
        "dow_r": dow_r,
        "dom_p": dom_p,
        "dom_r": dom_r,
        "hol_p": hol_p,
        "hol_r": hol_r,
    }
    ctx._macro_state_cache[cutoff] = state
    return state


def macro_daily_baseline(
    ctx: Stage81Context,
    cutoff: pd.Timestamp,
    future_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Strict PIT macro daily baseline M_t^macro for direct purchase and redeem."""
    st = compute_pit_macro_state(ctx, cutoff)
    cal_sub = ctx.bundle.calendar.loc[future_dates]
    rows = []
    for dt, crow in cal_sub.iterrows():
        wd = int(crow["weekday"])
        dm = int(crow["dom"])
        bkt = _holiday_bucket(crow)
        mp_dow = float(st["dow_p"].get(wd, 1.0))
        mr_dow = float(st["dow_r"].get(wd, 1.0))
        mp_dom = float(st["dom_p"].get(dm, 1.0))
        mr_dom = float(st["dom_r"].get(dm, 1.0))
        mp_hol = float(st["hol_p"].get(bkt, 1.0))
        mr_hol = float(st["hol_r"].get(bkt, 1.0))
        # For holiday/makeup days, holiday multiplier replaces normal weekday multiplier
        p_cal_mult = mp_hol if bkt in ("holiday", "makeup") else mp_dow * (0.5 + 0.5 * mp_dom) * mp_hol
        r_cal_mult = mr_hol if bkt in ("holiday", "makeup") else mr_dow * (0.5 + 0.5 * mr_dom) * mr_hol
        rows.append({
            "date": dt,
            "macro_dow_mult_p": mp_dow,
            "macro_dow_mult_r": mr_dow,
            "macro_dom_mult_p": mp_dom,
            "macro_dom_mult_r": mr_dom,
            "macro_hol_mult_p": mp_hol,
            "macro_hol_mult_r": mr_hol,
            "macro_base_dp": max(st["dp_mean_30d"] * p_cal_mult, 1.0),
            "macro_base_r": max(st["r_mean_30d"] * r_cal_mult, 1.0),
        })
    return pd.DataFrame(rows)


def build_stage81_panel(
    ctx: Stage81Context,
    cutoff: pd.Timestamp,
    future_dates: pd.DatetimeIndex,
    *,
    include_labels: bool,
    target_col: str | None = None,
    neg_sample_rate: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Build enriched (user, future_date) panel with PIT user + macro + interaction features."""
    cutoff = pd.Timestamp(cutoff)
    future_dates = pd.DatetimeIndex(future_dates)
    cache_key = (cutoff, future_dates[0], future_dates[-1], include_labels, target_col, neg_sample_rate, seed)
    if cache_key in ctx._panel_cache:
        return ctx._panel_cache[cache_key]

    snap, u_dow, u_dom, _ = build_pit_snapshot(ctx.bundle, cutoff)
    st = compute_pit_macro_state(ctx, cutoff)
    m_df = macro_daily_baseline(ctx, cutoff, future_dates)

    n_u, n_d = len(snap), len(future_dates)
    panel = pd.DataFrame({
        "user_id": np.tile(snap["user_id"].to_numpy(), n_d),
        "date": np.repeat(future_dates.to_numpy(), n_u),
        "horizon": np.repeat(np.arange(1, n_d + 1, dtype=np.int16), n_u),
    })

    if include_labels and target_col is not None:
        fut = ctx.bundle.balance[
            (ctx.bundle.balance["date"] >= future_dates[0]) & (ctx.bundle.balance["date"] <= future_dates[-1])
        ][["user_id", "date", target_col]]
        panel = panel.merge(fut, on=["user_id", "date"], how="left")
        panel[target_col] = panel[target_col].fillna(0.0).astype(np.float64)
        if neg_sample_rate < 1.0:
            rng = np.random.default_rng(seed + int(cutoff.strftime("%Y%m%d")) % 10000)
            pos = panel[target_col] > 0
            panel = panel.loc[pos | (rng.random(len(panel)) < neg_sample_rate)].reset_index(drop=True)

    cal_cols = [c for c in FEATURE_GROUP_MAP["calendar"] if c != "horizon"]
    cal_sub = ctx.bundle.calendar.loc[future_dates, cal_cols].rename_axis("date").reset_index()
    panel = panel.merge(cal_sub, on="date", how="left")
    panel = panel.merge(m_df, on="date", how="left")
    panel = panel.merge(snap, on="user_id", how="left")
    panel = panel.merge(u_dow.rename(columns={"dow": "weekday"}), on=["user_id", "weekday"], how="left")
    panel = panel.merge(u_dom, on=["user_id", "dom"], how="left")
    for c in ("u_dow_dp", "u_dow_r", "u_dom_dp", "u_dom_r"):
        panel[c] = panel[c].fillna(0.0).astype(np.float32)

    # Attach PIT macro scalars
    for k, v in st["scalars"].items():
        panel[k] = np.float32(v)

    # User x Macro x Horizon interactions
    tot_bal = max(st["total_bal_c"], 1.0)
    dp30_tot = max(st["dp_sum_30_tot"], 1.0)
    r30_tot = max(st["r_sum_30_tot"], 1.0)
    m_turn = max(st["scalars"]["macro_turnover_r_30d"], 1e-4)

    panel["user_bal_share_of_macro"] = (panel["bal_at_cutoff"].clip(lower=0) / tot_bal).astype(np.float32)
    panel["user_dp30_share_of_macro"] = (np.expm1(panel["log_dp_sum_30"]) / dp30_tot).astype(np.float32)
    panel["user_r30_share_of_macro"] = (np.expm1(panel["log_r_sum_30"]) / r30_tot).astype(np.float32)
    panel["bal_x_horizon_decay"] = (panel["log_bal"] * np.exp(-panel["horizon"].to_numpy(dtype=np.float32) / 20.0)).astype(np.float32)
    panel["dp_freq_x_macro_dow_p"] = (panel["dp_freq_30"] * panel["macro_dow_mult_p"]).astype(np.float32)
    panel["r_freq_x_macro_dow_r"] = (panel["r_freq_30"] * panel["macro_dow_mult_r"]).astype(np.float32)
    panel["turnover_rel_macro"] = (panel["turnover_r_30"] / m_turn).astype(np.float32)
    panel["bal_x_macro_hol_r"] = (panel["log_bal"] * panel["macro_hol_mult_r"]).astype(np.float32)

    while len(ctx._panel_cache) > 10:
        ctx._panel_cache.pop(next(iter(ctx._panel_cache)))
    ctx._panel_cache[cache_key] = panel
    return panel


def _compute_sample_weights(
    tr: pd.DataFrame,
    y_amt: np.ndarray,
    neg_sample_rate: float,
    recency_half_life_days: float | None,
    capital_weight_alpha: float,
    cutoff: pd.Timestamp,
) -> np.ndarray:
    """Exact inverse-probability neg weights x optional recency decay x optional capital weighting."""
    w = np.where(y_amt > 0, 1.0, 1.0 / neg_sample_rate).astype(np.float64)
    if recency_half_life_days is not None and recency_half_life_days > 0:
        age = (cutoff - tr["snap_cutoff"]).dt.days.to_numpy(dtype=np.float64)
        rec = np.exp(-np.log(2.0) * np.maximum(age, 0.0) / float(recency_half_life_days))
        w = w * rec
    if capital_weight_alpha > 0.0:
        bal_cny = np.maximum(tr["bal_at_cutoff"].to_numpy(dtype=np.float64), 0.0) / 100.0
        flow_cny = (
            np.expm1(tr["log_dp_sum_30"].to_numpy(dtype=np.float64))
            + np.expm1(tr["log_r_sum_30"].to_numpy(dtype=np.float64))
        ) / 100.0
        cap = (1.0 + np.log1p(bal_cny) + 0.5 * np.log1p(flow_cny)) ** float(capital_weight_alpha)
        cap = cap / max(float(cap.mean()), 1e-6)
        w = w * cap
    return w


def _fit_predict_tweedie(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    cfg: Stage81Config,
) -> np.ndarray:
    reg = lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=cfg.tweedie_variance_power,
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        min_child_samples=cfg.min_child_samples,
        reg_lambda=cfg.reg_lambda,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=cfg.seed,
        n_jobs=2,
        verbose=-1,
    )
    reg.fit(X_tr, y_tr, sample_weight=w_tr)
    return np.clip(reg.predict(X_te), 0.0, None)


def _stage_a_interest_propagation(
    total_bal_at_cutoff: float,
    last_daily_yield: float,
    dp_pred: np.ndarray,
    r_pred: np.ndarray,
) -> np.ndarray:
    """Stage A balance-yield interest propagation: B_t = B_{t-1} + DP_t + share_t - R_t."""
    bal = max(float(total_bal_at_cutoff), 0.0)
    rate = max(float(last_daily_yield), 0.0) / 10000.0
    shares = np.zeros(len(dp_pred), dtype=np.float64)
    for i in range(len(dp_pred)):
        s_t = bal * rate
        shares[i] = s_t
        bal = max(bal + float(dp_pred[i]) + s_t - float(r_pred[i]), 0.0)
    return shares


def forecast_fold_stage81(
    ctx: Stage81Context,
    cutoff: pd.Timestamp,
    future_dates: pd.DatetimeIndex,
    cfg: Stage81Config,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train strictly PIT Stage 8.1 user-level model on `<= cutoff` and predict `future_dates`."""
    cutoff = pd.Timestamp(cutoff)
    future_dates = pd.DatetimeIndex(future_dates)
    if (future_dates <= cutoff).any():
        raise ValueError("All future_dates must be strictly after cutoff")

    _, _, _, test_aux = build_pit_snapshot(ctx.bundle, cutoff)
    macro_st = compute_pit_macro_state(ctx, cutoff)
    te_panel = build_stage81_panel(ctx, cutoff, future_dates, include_labels=False)
    feat_cols = cfg.active_features()
    X_te = te_panel[feat_cols].to_numpy(dtype=np.float32)

    min_date = ctx.bundle.balance["date"].min()
    valid_snaps: list[tuple[pd.Timestamp, pd.DatetimeIndex]] = []
    for off in cfg.train_snapshot_offsets:
        tc = cutoff - pd.Timedelta(days=int(off))
        if tc - pd.Timedelta(days=30) < min_date:
            continue
        tdates = pd.date_range(tc + pd.Timedelta(days=1), periods=min(30, (cutoff - tc).days), freq="D")
        if len(tdates) == 0 or tdates[-1] > cutoff:
            continue
        valid_snaps.append((tc, tdates))
    if not valid_snaps:
        raise ValueError(f"No valid PIT training snapshots before {cutoff.date()}")

    # High-capital / high-activity segment mask (strictly PIT)
    te_high = (te_panel["bal_at_cutoff"].to_numpy() >= 1_000_000) | (
        (np.expm1(te_panel["log_dp_sum_30"].to_numpy()) + np.expm1(te_panel["log_r_sum_30"].to_numpy())) >= 1_000_000
    )

    daily_preds: dict[str, np.ndarray] = {}
    cal_factors: dict[str, float] = {}

    for tname, tcol, mbase_col in [
        ("dp", "direct_purchase_amt", "macro_base_dp"),
        ("r", "total_redeem_amt", "macro_base_r"),
    ]:
        parts = []
        for tc, tdates in valid_snaps:
            part = build_stage81_panel(
                ctx,
                tc,
                tdates,
                include_labels=True,
                target_col=tcol,
                neg_sample_rate=cfg.neg_sample_rate,
                seed=cfg.seed,
            ).copy()
            part["snap_cutoff"] = tc
            part["snap_label_end"] = tdates[-1]
            parts.append(part)
        tr = pd.concat(parts, ignore_index=True)

        X_tr = tr[feat_cols].to_numpy(dtype=np.float32)
        y_raw = tr[tcol].to_numpy(dtype=np.float64)
        w_tr = _compute_sample_weights(
            tr, y_raw, cfg.neg_sample_rate, cfg.recency_half_life_days, cfg.capital_weight_alpha, cutoff
        )

        if cfg.hierarchical_mode:
            # Target = micro-share (y / M_t^macro) * 1e6
            y_target = (y_raw / tr[mbase_col].to_numpy(dtype=np.float64)) * 1e6
        else:
            y_target = y_raw / 100.0

        if cfg.segmented_high_low:
            tr_high = (tr["bal_at_cutoff"].to_numpy() >= 1_000_000) | (
                (np.expm1(tr["log_dp_sum_30"].to_numpy()) + np.expm1(tr["log_r_sum_30"].to_numpy())) >= 1_000_000
            )
            pred_raw = np.zeros(len(te_panel), dtype=np.float64)
            for seg_tr, seg_te in [(tr_high, te_high), (~tr_high, ~te_high)]:
                if seg_tr.sum() > 50 and seg_te.sum() > 0:
                    pred_raw[seg_te] = _fit_predict_tweedie(
                        X_tr[seg_tr], y_target[seg_tr], w_tr[seg_tr], X_te[seg_te], cfg
                    )
        else:
            pred_raw = _fit_predict_tweedie(X_tr, y_target, w_tr, X_te, cfg)

        if cfg.hierarchical_mode:
            user_pred = (pred_raw / 1e6) * te_panel[mbase_col].to_numpy(dtype=np.float64)
        else:
            user_pred = pred_raw * 100.0

        daily_sum = (
            pd.Series(user_pred, index=te_panel["date"])
            .groupby(level=0)
            .sum()
            .reindex(future_dates)
            .to_numpy(dtype=np.float64)
        )

        # Optional strict past-only OOS aggregate-level calibration using most recent completed snapshot
        kappa = 1.0
        if cfg.agg_calibration and len(valid_snaps) >= 2:
            val_tc, val_tdates = valid_snaps[0]  # most recent snapshot strictly <= cutoff
            # Strictly require the ENTIRE label window of inner training snapshots to end <= val_tc
            inner_mask = (tr["snap_label_end"] <= val_tc) & (tr["date"] <= val_tc)
            if inner_mask.sum() > 200:
                val_panel = build_stage81_panel(ctx, val_tc, val_tdates, include_labels=False)
                X_val = val_panel[feat_cols].to_numpy(dtype=np.float32)
                pred_val_raw = _fit_predict_tweedie(
                    X_tr[inner_mask], y_target[inner_mask], w_tr[inner_mask], X_val, cfg
                )
                if cfg.hierarchical_mode:
                    u_val = (pred_val_raw / 1e6) * val_panel[mbase_col].to_numpy(dtype=np.float64)
                else:
                    u_val = pred_val_raw * 100.0
                val_pred_tot = float(u_val.sum())
                val_act_tot = float(ctx.daily_macro_table.loc[val_tdates, "dp_sum" if tname == "dp" else "r_sum"].sum())
                if val_pred_tot > 0:
                    raw_ratio = float(np.clip(val_act_tot / val_pred_tot, 0.85, 1.25))
                    # 50% shrinkage toward 1.0 for low variance
                    kappa = 0.5 + 0.5 * raw_ratio
                    daily_sum = daily_sum * kappa

        cal_factors[tname] = kappa
        daily_preds[tname] = np.clip(daily_sum, 0.0, None)

    if cfg.interest_mode == "stage_a_yield_prop":
        share_vec = _stage_a_interest_propagation(
            macro_st["total_bal_c"], macro_st["last_yield"], daily_preds["dp"], daily_preds["r"]
        )
    else:
        share_vec = np.full(len(future_dates), test_aux["trail_share_7d"], dtype=np.float64)

    purchase_pred = daily_preds["dp"] + share_vec
    redeem_pred = daily_preds["r"]
    out = pd.DataFrame({
        "report_date": future_dates,
        "purchase": purchase_pred,
        "redeem": redeem_pred,
    })
    diag = {
        "n_train_snapshots": len(valid_snaps),
        "cal_kappa_dp": cal_factors["dp"],
        "cal_kappa_r": cal_factors["r"],
        "mean_share_amt": float(share_vec.mean()),
    }
    return out, diag
