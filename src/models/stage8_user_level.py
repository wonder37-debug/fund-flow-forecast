"""Stage 8: Point-in-Time User-Level Transaction Probability & Conditional Amount Modeling.

Implements direct multi-horizon (h=1..30) user-level forecasting strictly from
cutoff snapshots (`report_date <= cutoff`), with zero future balance, flow,
or interest-rate leakage:
  - SimpleUserBehaviorBaseline: user 30d mean x trailing 60d weekday seasonality
  - TwoPartUserForecaster: LGBMClassifier (exact negative-downsampling logit offset)
    x LGBMRegressor (Poisson log-link arithmetic mean or regularized Gamma)
  - TweedieUserForecaster: single-stage LGBMRegressor (Tweedie p=1.5)
  - Optional purchase accounting decomposition (`direct_purchase_amt + share_amt`)
  - Optional PIT new-user inflow module & feature/cohort ablation switches
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.calendar import build_calendar

ALL_FEATURE_GROUPS: tuple[str, ...] = (
    "calendar",
    "balance",
    "freq",
    "amount",
    "rfm",
    "turnover",
    "lifecycle",
    "periodicity",
    "profile",
    "rates",
)

FEATURE_GROUP_MAP: dict[str, tuple[str, ...]] = {
    "calendar": (
        "horizon",
        "weekday",
        "dom",
        "is_weekend",
        "is_holiday",
        "is_makeup_workday",
        "is_workday",
        "is_month_start",
        "is_month_end",
        "days_to_holiday",
        "days_after_holiday",
    ),
    "balance": (
        "log_bal",
        "is_zero_bal",
        "log_bal_mean_7",
        "log_bal_mean_30",
        "log_bal_mean_90",
        "bal_trend_7_30",
    ),
    "freq": (
        "dp_freq_7",
        "r_freq_7",
        "dp_freq_30",
        "r_freq_30",
        "dp_freq_90",
        "r_freq_90",
        "dp_freq_trend_7_30",
        "r_freq_trend_7_30",
    ),
    "amount": (
        "dp_mean_pos_7",
        "r_mean_pos_7",
        "log_dp_sum_7",
        "log_r_sum_7",
        "dp_mean_pos_30",
        "r_mean_pos_30",
        "log_dp_sum_30",
        "log_r_sum_30",
        "dp_mean_pos_90",
        "r_mean_pos_90",
        "log_dp_sum_90",
        "log_r_sum_90",
        "net_flow_ratio_30",
    ),
    "rfm": (
        "recency_dp",
        "recency_r",
        "recency_any",
    ),
    "turnover": (
        "turnover_r_7",
        "turnover_r_30",
        "turnover_r_90",
        "turnover_dp_30",
    ),
    "lifecycle": (
        "tenure_days",
        "obs_days",
        "active_ratio",
        "is_dormant_30",
    ),
    "periodicity": (
        "u_dow_dp",
        "u_dow_r",
        "u_dom_dp",
        "u_dom_r",
    ),
    "profile": (
        "sex",
        "city",
        "constellation_code",
    ),
    "rates": (
        "yield_at_cutoff",
        "yield_7d_at_cutoff",
        "yield_trend_30d",
        "shibor_on_at_cutoff",
        "shibor_1w_at_cutoff",
        "shibor_1m_at_cutoff",
    ),
}


@dataclass(frozen=True)
class Stage8ModelConfig:
    """Configuration for a Stage 8 user-level model variant."""

    name: str
    model_type: str = "two_part_poisson"  # simple_baseline | two_part_poisson | two_part_gamma | tweedie
    decompose_purchase: bool = True  # True: direct_purchase + share_amt; False: total_purchase_amt directly
    feature_groups: tuple[str, ...] = ALL_FEATURE_GROUPS
    cohort_filter: str = "all"  # all | active_30d
    include_new_user_module: bool = False
    train_snapshot_offsets: tuple[int, ...] = (31, 61, 91)
    neg_sample_rate: float = 0.15
    n_estimators: int = 180
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 100
    reg_lambda: float = 5.0
    tweedie_variance_power: float = 1.5
    seed: int = 42

    def active_features(self) -> list[str]:
        cols: list[str] = []
        for grp in self.feature_groups:
            cols.extend(FEATURE_GROUP_MAP[grp])
        return cols


@dataclass
class UserLedgerBundle:
    """Pre-loaded raw ledger, profile, external rates, and deterministic calendar."""

    balance: pd.DataFrame
    profile: pd.DataFrame
    fund: pd.DataFrame
    shibor: pd.DataFrame
    calendar: pd.DataFrame
    daily_actual: pd.DataFrame
    _snapshot_cache: dict[pd.Timestamp, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]] = field(
        default_factory=dict, repr=False
    )
    _train_panel_cache: dict[tuple, pd.DataFrame] = field(default_factory=dict, repr=False)
    _test_panel_cache: dict[tuple, pd.DataFrame] = field(default_factory=dict, repr=False)


def build_calendar_features(start: str = "2013-07-01", end: str = "2014-09-30") -> pd.DataFrame:
    """Deterministic calendar table with holiday proximity and month-edge indicators."""
    cal = build_calendar(start, end).set_index("report_date").sort_index()
    cal["dom"] = cal.index.day.astype(np.int8)
    cal["is_weekend"] = (cal["weekday"] >= 5).astype(np.int8)
    cal["is_month_start"] = (cal["dom"] <= 3).astype(np.int8)
    cal["is_month_end"] = (cal["dom"] >= 28).astype(np.int8)
    cal["is_workday"] = ((~cal["is_holiday"]) & ((cal["weekday"] < 5) | cal["is_makeup_workday"])).astype(np.int8)

    hol_dates = cal.index[cal["is_holiday"].astype(bool)].to_numpy()
    idx_arr = cal.index.to_numpy()
    days_to = np.full(len(cal), 30, dtype=np.int16)
    days_after = np.full(len(cal), 30, dtype=np.int16)
    if len(hol_dates) > 0:
        for i, dt in enumerate(idx_arr):
            future_h = hol_dates[hol_dates >= dt]
            past_h = hol_dates[hol_dates <= dt]
            if len(future_h) > 0:
                days_to[i] = min(int((future_h[0] - dt) / np.timedelta64(1, "D")), 30)
            if len(past_h) > 0:
                days_after[i] = min(int((dt - past_h[-1]) / np.timedelta64(1, "D")), 30)
    cal["days_to_holiday"] = days_to
    cal["days_after_holiday"] = days_after
    cal["is_holiday"] = cal["is_holiday"].astype(np.int8)
    cal["is_makeup_workday"] = cal["is_makeup_workday"].astype(np.int8)
    cal["weekday"] = cal["weekday"].astype(np.int8)
    return cal


def load_ledger_bundle(raw_dir: Path) -> UserLedgerBundle:
    """Load raw user ledger, profile, fund yield, and SHIBOR into compact dtypes."""
    raw = Path(raw_dir)
    bal = pd.read_csv(
        raw / "user_balance_table.csv",
        usecols=[
            "user_id",
            "report_date",
            "tBalance",
            "total_purchase_amt",
            "direct_purchase_amt",
            "share_amt",
            "total_redeem_amt",
        ],
        dtype={
            "user_id": "int32",
            "report_date": "int32",
            "tBalance": "int64",
            "total_purchase_amt": "int64",
            "direct_purchase_amt": "int64",
            "share_amt": "int64",
            "total_redeem_amt": "int64",
        },
    )
    bal["date"] = pd.to_datetime(bal["report_date"].astype(str), format="%Y%m%d")
    bal["has_dp"] = (bal["direct_purchase_amt"] > 0).astype(np.int8)
    bal["has_p"] = (bal["total_purchase_amt"] > 0).astype(np.int8)
    bal["has_r"] = (bal["total_redeem_amt"] > 0).astype(np.int8)
    bal["dow"] = bal["date"].dt.dayofweek.astype(np.int8)
    bal["dom"] = bal["date"].dt.day.astype(np.int8)
    bal = bal.sort_values(["user_id", "report_date"]).reset_index(drop=True)

    prof = pd.read_csv(raw / "user_profile_table.csv")
    prof["user_id"] = prof["user_id"].astype("int32")
    prof["sex"] = pd.to_numeric(prof["sex"], errors="coerce").fillna(-1).astype(np.int8)
    prof["city"] = pd.to_numeric(prof["city"], errors="coerce").fillna(-1).astype(np.int32)
    prof["constellation_code"] = pd.Categorical(prof["constellation"].fillna("NA")).codes.astype(np.int8)
    prof = prof[["user_id", "sex", "city", "constellation_code"]]

    fund = pd.read_csv(raw / "mfd_day_share_interest.csv")
    fund["date"] = pd.to_datetime(fund["mfd_date"].astype(str), format="%Y%m%d")
    fund = fund.sort_values("date").reset_index(drop=True)

    shibor = pd.read_csv(raw / "mfd_bank_shibor.csv")
    shibor["date"] = pd.to_datetime(shibor["mfd_date"].astype(str), format="%Y%m%d")
    shibor = shibor.sort_values("date").reset_index(drop=True)

    cal = build_calendar_features("2013-07-01", "2014-09-30")
    daily_actual = bal.groupby("date")[["total_purchase_amt", "direct_purchase_amt", "share_amt", "total_redeem_amt"]].sum()
    return UserLedgerBundle(
        balance=bal,
        profile=prof,
        fund=fund,
        shibor=shibor,
        calendar=cal,
        daily_actual=daily_actual,
    )


def _pit_rate_features(bundle: UserLedgerBundle, cutoff: pd.Timestamp) -> dict[str, float]:
    """Extract strictly PIT external interest-rate features using ONLY date <= cutoff."""
    f_hist = bundle.fund[bundle.fund["date"] <= cutoff]
    s_hist = bundle.shibor[bundle.shibor["date"] <= cutoff]
    if f_hist.empty:
        y_now, y_7d, y_trend = 0.0, 0.0, 0.0
    else:
        y_now = float(f_hist["mfd_daily_yield"].iloc[-1])
        y_7d = float(f_hist["mfd_7daily_yield"].iloc[-1])
        f_30 = f_hist[f_hist["date"] <= cutoff - pd.Timedelta(days=30)]
        y_30 = float(f_30["mfd_7daily_yield"].iloc[-1]) if not f_30.empty else y_7d
        y_trend = y_7d - y_30

    if s_hist.empty:
        s_on, s_1w, s_1m = 0.0, 0.0, 0.0
    else:
        s_on = float(s_hist["Interest_O_N"].iloc[-1])
        s_1w = float(s_hist["Interest_1_W"].iloc[-1])
        s_1m = float(s_hist["Interest_1_M"].iloc[-1])

    return {
        "yield_at_cutoff": y_now,
        "yield_7d_at_cutoff": y_7d,
        "yield_trend_30d": y_trend,
        "shibor_on_at_cutoff": s_on,
        "shibor_1w_at_cutoff": s_1w,
        "shibor_1m_at_cutoff": s_1m,
    }


def build_pit_snapshot(
    bundle: UserLedgerBundle,
    cutoff: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Build strictly Point-in-Time user snapshot features for `date <= cutoff`.

    Missing dates after a user's first observed date are verified in Phase 1 EDA
    to represent zero balance and zero transaction; therefore if a user's last
    observed date is < cutoff, their balance at cutoff is strictly 0.
    """
    cutoff = pd.Timestamp(cutoff)
    if cutoff in bundle._snapshot_cache:
        return bundle._snapshot_cache[cutoff]

    h = bundle.balance[bundle.balance["date"] <= cutoff]
    if h.empty:
        raise ValueError(f"No ledger rows on or before {cutoff.date()}")

    last = h.groupby("user_id", as_index=False).last()
    last["bal_at_cutoff"] = np.where(last["date"] == cutoff, last["tBalance"], 0)
    first = h.groupby("user_id")["date"].agg(first_date="min", obs_days="count").reset_index()

    snap = last[["user_id", "bal_at_cutoff"]].merge(first, on="user_id", how="left")
    snap["tenure_days"] = (cutoff - snap["first_date"]).dt.days.astype(np.float32)
    snap["obs_days"] = snap["obs_days"].astype(np.float32)
    snap["active_ratio"] = (snap["obs_days"] / (snap["tenure_days"] + 1.0)).astype(np.float32)
    snap["log_bal"] = np.log1p(snap["bal_at_cutoff"].clip(lower=0)).astype(np.float32)
    snap["is_zero_bal"] = (snap["bal_at_cutoff"] <= 0).astype(np.int8)

    for w in (7, 30, 90):
        hw = h[h["date"] > cutoff - pd.Timedelta(days=w)]
        g = hw.groupby("user_id", as_index=False).agg(
            dp_cnt=("has_dp", "sum"),
            r_cnt=("has_r", "sum"),
            dp_sum=("direct_purchase_amt", "sum"),
            r_sum=("total_redeem_amt", "sum"),
            bal_sum=("tBalance", "sum"),
        )
        # Divide by full calendar window `w` (missing days = 0 balance, 0 flow)
        bal_mean = g["bal_sum"] / float(w)
        g[f"log_bal_mean_{w}"] = np.log1p(np.maximum(bal_mean, 0.0)).astype(np.float32)
        g[f"dp_freq_{w}"] = (g["dp_cnt"] / float(w)).astype(np.float32)
        g[f"r_freq_{w}"] = (g["r_cnt"] / float(w)).astype(np.float32)
        g[f"dp_mean_pos_{w}"] = np.where(g["dp_cnt"] > 0, g["dp_sum"] / np.maximum(g["dp_cnt"], 1), 0.0).astype(np.float32)
        g[f"r_mean_pos_{w}"] = np.where(g["r_cnt"] > 0, g["r_sum"] / np.maximum(g["r_cnt"], 1), 0.0).astype(np.float32)
        g[f"log_dp_sum_{w}"] = np.log1p(g["dp_sum"]).astype(np.float32)
        g[f"log_r_sum_{w}"] = np.log1p(g["r_sum"]).astype(np.float32)
        g[f"turnover_r_{w}"] = (g["r_sum"] / (bal_mean + 100.0)).astype(np.float32)
        keep = [
            "user_id",
            f"log_bal_mean_{w}",
            f"dp_freq_{w}",
            f"r_freq_{w}",
            f"dp_mean_pos_{w}",
            f"r_mean_pos_{w}",
            f"log_dp_sum_{w}",
            f"log_r_sum_{w}",
            f"turnover_r_{w}",
        ]
        if w == 30:
            g["turnover_dp_30"] = (g["dp_sum"] / (bal_mean + 100.0)).astype(np.float32)
            g["net_flow_ratio_30"] = ((g["dp_sum"] - g["r_sum"]) / (bal_mean + 100.0)).astype(np.float32)
            keep.extend(["turnover_dp_30", "net_flow_ratio_30"])
        snap = snap.merge(g[keep], on="user_id", how="left")

    snap = snap.fillna(0.0)
    snap["bal_trend_7_30"] = (snap["log_bal_mean_7"] - snap["log_bal_mean_30"]).astype(np.float32)
    snap["dp_freq_trend_7_30"] = (snap["dp_freq_7"] - snap["dp_freq_30"]).astype(np.float32)
    snap["r_freq_trend_7_30"] = (snap["r_freq_7"] - snap["r_freq_30"]).astype(np.float32)
    snap["is_dormant_30"] = ((snap["dp_freq_30"] == 0) & (snap["r_freq_30"] == 0)).astype(np.int8)

    last_dp = h[h["has_dp"] == 1].groupby("user_id")["date"].max()
    last_r = h[h["has_r"] == 1].groupby("user_id")["date"].max()
    snap["recency_dp"] = (cutoff - snap["user_id"].map(last_dp)).dt.days.fillna(999).astype(np.float32)
    snap["recency_r"] = (cutoff - snap["user_id"].map(last_r)).dt.days.fillna(999).astype(np.float32)
    snap["recency_any"] = np.minimum(snap["recency_dp"], snap["recency_r"]).astype(np.float32)

    snap = snap.merge(bundle.profile, on="user_id", how="left")
    snap["sex"] = snap["sex"].fillna(-1).astype(np.int8)
    snap["city"] = snap["city"].fillna(-1).astype(np.int32)
    snap["constellation_code"] = snap["constellation_code"].fillna(-1).astype(np.int8)

    rates = _pit_rate_features(bundle, cutoff)
    for k, v in rates.items():
        snap[k] = np.float32(v)

    # User-specific DOW and DOM periodicity strictly on (cutoff - 90d, cutoff]
    h90 = h[h["date"] > cutoff - pd.Timedelta(days=90)]
    u_dow = h90.groupby(["user_id", "dow"], as_index=False).agg(
        u_dow_dp=("has_dp", "mean"),
        u_dow_r=("has_r", "mean"),
    )
    u_dom = h90.groupby(["user_id", "dom"], as_index=False).agg(
        u_dom_dp=("has_dp", "mean"),
        u_dom_r=("has_r", "mean"),
    )
    for col in ("u_dow_dp", "u_dow_r"):
        u_dow[col] = u_dow[col].astype(np.float32)
    for col in ("u_dom_dp", "u_dom_r"):
        u_dom[col] = u_dom[col].astype(np.float32)

    # PIT auxiliary scalars: trailing 7d share_amt & trailing 30d brand-new-user daily flow
    h7 = h[h["date"] > cutoff - pd.Timedelta(days=7)]
    trail_share = float(h7.groupby("date")["share_amt"].sum().mean())

    # Brand-new users whose first appearance was in (cutoff - 30d, cutoff]
    new_u_ids = set(first.loc[first["first_date"] > cutoff - pd.Timedelta(days=30), "user_id"])
    h30_new = h[(h["date"] > cutoff - pd.Timedelta(days=30)) & (h["user_id"].isin(new_u_ids))]
    new_dp_daily = float(h30_new["direct_purchase_amt"].sum() / 30.0)
    new_p_daily = float(h30_new["total_purchase_amt"].sum() / 30.0)
    new_r_daily = float(h30_new["total_redeem_amt"].sum() / 30.0)

    aux = {
        "trail_share_7d": trail_share,
        "new_dp_daily_30d": new_dp_daily,
        "new_p_daily_30d": new_p_daily,
        "new_r_daily_30d": new_r_daily,
    }
    snap = snap.drop(columns=["first_date"])
    bundle._snapshot_cache[cutoff] = (snap, u_dow, u_dom, aux)
    return snap, u_dow, u_dom, aux


def _make_panel(
    snap: pd.DataFrame,
    u_dow: pd.DataFrame,
    u_dom: pd.DataFrame,
    calendar: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    balance: pd.DataFrame | None = None,
    target_col: str | None = None,
    neg_sample_rate: float | None = None,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Build (user, future_date) direct multi-horizon panel."""
    n_u = len(snap)
    n_d = len(future_dates)
    panel = pd.DataFrame({
        "user_id": np.tile(snap["user_id"].to_numpy(), n_d),
        "date": np.repeat(future_dates.to_numpy(), n_u),
        "horizon": np.repeat(np.arange(1, n_d + 1, dtype=np.int16), n_u),
    })

    if balance is not None and target_col is not None:
        fut = balance[(balance["date"] >= future_dates[0]) & (balance["date"] <= future_dates[-1])]
        fut = fut[["user_id", "date", target_col]]
        panel = panel.merge(fut, on=["user_id", "date"], how="left")
        panel[target_col] = panel[target_col].fillna(0).astype(np.float64)
        if neg_sample_rate is not None and neg_sample_rate < 1.0:
            if rng is None:
                rng = np.random.default_rng(42)
            pos_mask = panel[target_col] > 0
            keep_mask = pos_mask | (rng.random(len(panel)) < neg_sample_rate)
            panel = panel.loc[keep_mask].reset_index(drop=True)

    cal_cols = list(FEATURE_GROUP_MAP["calendar"])
    cal_cols_no_h = [c for c in cal_cols if c != "horizon"]
    cal_sub = calendar.loc[future_dates, cal_cols_no_h].rename_axis("date").reset_index()
    panel = panel.merge(cal_sub, on="date", how="left")
    panel = panel.merge(snap, on="user_id", how="left")
    panel = panel.merge(u_dow.rename(columns={"dow": "weekday"}), on=["user_id", "weekday"], how="left")
    panel = panel.merge(u_dom, on=["user_id", "dom"], how="left")
    for c in ("u_dow_dp", "u_dow_r", "u_dom_dp", "u_dom_r"):
        panel[c] = panel[c].fillna(0.0).astype(np.float32)
    return panel


def _dow_multipliers(bundle: UserLedgerBundle, cutoff: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """Trailing 60-day weekday multipliers strictly <= cutoff."""
    h60 = bundle.balance[(bundle.balance["date"] > cutoff - pd.Timedelta(days=60)) & (bundle.balance["date"] <= cutoff)]
    d60 = h60.groupby("date")[["direct_purchase_amt", "total_redeem_amt"]].sum()
    d60["dow"] = d60.index.dayofweek
    p_ratio = d60.groupby("dow")["direct_purchase_amt"].mean() / max(float(d60["direct_purchase_amt"].mean()), 1.0)
    r_ratio = d60.groupby("dow")["total_redeem_amt"].mean() / max(float(d60["total_redeem_amt"].mean()), 1.0)
    return p_ratio, r_ratio


def forecast_fold(
    bundle: UserLedgerBundle,
    cutoff: pd.Timestamp,
    future_dates: pd.DatetimeIndex,
    config: Stage8ModelConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train strictly PIT user-level models on `<= cutoff` and predict `future_dates`.

    Returns:
        (daily_forecast_df with columns ['report_date', 'purchase', 'redeem'],
         diagnostics dict with cohort shares / model stats)
    """
    cutoff = pd.Timestamp(cutoff)
    future_dates = pd.DatetimeIndex(future_dates)
    if (future_dates <= cutoff).any():
        raise ValueError("All future_dates must be strictly after cutoff")

    test_snap, test_dow, test_dom, test_aux = build_pit_snapshot(bundle, cutoff)
    if config.cohort_filter == "active_30d":
        infer_snap = test_snap[test_snap["is_dormant_30"] == 0].reset_index(drop=True)
    else:
        infer_snap = test_snap

    p_dow_ratio, r_dow_ratio = _dow_multipliers(bundle, cutoff)
    new_p_vec = np.array(
        [
            (test_aux["new_dp_daily_30d"] if config.decompose_purchase else test_aux["new_p_daily_30d"])
            * float(p_dow_ratio.get(d.dayofweek, 1.0))
            for d in future_dates
        ],
        dtype=np.float64,
    )
    new_r_vec = np.array(
        [test_aux["new_r_daily_30d"] * float(r_dow_ratio.get(d.dayofweek, 1.0)) for d in future_dates],
        dtype=np.float64,
    )

    if config.model_type == "simple_baseline":
        u_dp = float((infer_snap["dp_freq_30"] * infer_snap["dp_mean_pos_30"]).sum())
        u_r = float((infer_snap["r_freq_30"] * infer_snap["r_mean_pos_30"]).sum())
        p_pred = np.array(
            [u_dp * float(p_dow_ratio.get(d.dayofweek, 1.0)) + test_aux["trail_share_7d"] for d in future_dates],
            dtype=np.float64,
        )
        r_pred = np.array(
            [u_r * float(r_dow_ratio.get(d.dayofweek, 1.0)) for d in future_dates],
            dtype=np.float64,
        )
        if config.include_new_user_module:
            p_pred = p_pred + new_p_vec
            r_pred = r_pred + new_r_vec
        out = pd.DataFrame({"report_date": future_dates, "purchase": p_pred, "redeem": r_pred})
        return out, {"n_infer_users": int(len(infer_snap)), "trail_share_7d": test_aux["trail_share_7d"]}

    # Build strictly non-leaking training snapshots: every training label date <= cutoff
    min_date = bundle.balance["date"].min()
    train_snaps = []
    for off in config.train_snapshot_offsets:
        tc = cutoff - pd.Timedelta(days=int(off))
        if tc - pd.Timedelta(days=30) < min_date:
            continue
        tdates = pd.date_range(tc + pd.Timedelta(days=1), periods=min(30, (cutoff - tc).days), freq="D")
        if len(tdates) == 0 or tdates[-1] > cutoff:
            continue
        ts, tdow, tdom, _ = build_pit_snapshot(bundle, tc)
        if config.cohort_filter == "active_30d":
            ts = ts[ts["is_dormant_30"] == 0].reset_index(drop=True)
        train_snaps.append((tc, ts, tdow, tdom, tdates))

    if not train_snaps:
        raise ValueError(f"No valid PIT training snapshots before {cutoff.date()}")

    feat_cols = config.active_features()
    te_key = (cutoff, future_dates[0], future_dates[-1], config.cohort_filter)
    if te_key in bundle._test_panel_cache:
        te_panel = bundle._test_panel_cache[te_key]
    else:
        te_panel = _make_panel(infer_snap, test_dow, test_dom, bundle.calendar, future_dates)
        if len(bundle._test_panel_cache) > 4:
            bundle._test_panel_cache.clear()
        bundle._test_panel_cache[te_key] = te_panel
    X_te = te_panel[feat_cols].to_numpy(dtype=np.float32)

    p_target_col = "direct_purchase_amt" if config.decompose_purchase else "total_purchase_amt"
    target_specs = [("purchase", p_target_col), ("redeem", "total_redeem_amt")]

    rng = np.random.default_rng(config.seed)
    daily_preds: dict[str, np.ndarray] = {}
    diag: dict[str, Any] = {
        "n_infer_users": int(len(infer_snap)),
        "n_train_snapshots": len(train_snaps),
        "trail_share_7d": test_aux["trail_share_7d"],
    }

    for target_name, target_col in target_specs:
        tr_parts = []
        for tc, ts, tdow, tdom, tdates in train_snaps:
            tr_key = (tc, tdates[-1], target_col, config.cohort_filter, config.neg_sample_rate, config.seed)
            if tr_key in bundle._train_panel_cache:
                tr_parts.append(bundle._train_panel_cache[tr_key])
            else:
                part = _make_panel(
                    ts,
                    tdow,
                    tdom,
                    bundle.calendar,
                    tdates,
                    balance=bundle.balance,
                    target_col=target_col,
                    neg_sample_rate=config.neg_sample_rate,
                    rng=np.random.default_rng(config.seed + int(tc.strftime("%Y%m%d")) % 10000),
                )
                if len(bundle._train_panel_cache) > 16:
                    bundle._train_panel_cache.clear()
                bundle._train_panel_cache[tr_key] = part
                tr_parts.append(part)
        tr = pd.concat(tr_parts, ignore_index=True)
        X_tr = tr[feat_cols].to_numpy(dtype=np.float32)
        y_amt = tr[target_col].to_numpy(dtype=np.float64)
        y_bin = (y_amt > 0).astype(np.int8)
        neg_rate = config.neg_sample_rate

        if config.model_type in ("two_part_poisson", "two_part_gamma"):
            clf = lgb.LGBMClassifier(
                n_estimators=config.n_estimators,
                learning_rate=config.learning_rate,
                num_leaves=config.num_leaves,
                min_child_samples=config.min_child_samples,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=config.seed,
                n_jobs=2,
                verbose=-1,
            )
            clf.fit(X_tr, y_bin)

            pos_idx = y_amt > 0
            X_pos = X_tr[pos_idx]
            y_pos_cny = y_amt[pos_idx] / 100.0

            if config.model_type == "two_part_poisson":
                reg = lgb.LGBMRegressor(
                    objective="poisson",
                    n_estimators=config.n_estimators,
                    learning_rate=config.learning_rate,
                    num_leaves=config.num_leaves,
                    min_child_samples=config.min_child_samples,
                    reg_lambda=config.reg_lambda,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    random_state=config.seed,
                    n_jobs=2,
                    verbose=-1,
                )
                reg.fit(X_pos, y_pos_cny)
            else:
                y_pos_clip = np.minimum(y_pos_cny, np.percentile(y_pos_cny, 99.9))
                reg = lgb.LGBMRegressor(
                    objective="gamma",
                    n_estimators=config.n_estimators,
                    learning_rate=config.learning_rate,
                    num_leaves=config.num_leaves,
                    max_depth=6,
                    min_child_samples=config.min_child_samples,
                    reg_lambda=max(config.reg_lambda, 10.0),
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    random_state=config.seed,
                    n_jobs=2,
                    verbose=-1,
                )
                reg.fit(X_pos, y_pos_clip)

            raw_p = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
            p_cal = 1.0 / (1.0 + np.exp(-(np.log(raw_p / (1.0 - raw_p)) + np.log(neg_rate))))
            cond_amt = np.clip(reg.predict(X_te), 0.0, None) * 100.0
            user_pred = p_cal * cond_amt
            diag[f"{target_name}_mean_prob"] = float(p_cal.mean())
            diag[f"{target_name}_mean_cond_amt"] = float(cond_amt.mean())
        elif config.model_type == "tweedie":
            w_tr = np.where(y_amt > 0, 1.0, 1.0 / neg_rate)
            reg_tw = lgb.LGBMRegressor(
                objective="tweedie",
                tweedie_variance_power=config.tweedie_variance_power,
                n_estimators=config.n_estimators,
                learning_rate=config.learning_rate,
                num_leaves=config.num_leaves,
                min_child_samples=config.min_child_samples,
                reg_lambda=config.reg_lambda,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=config.seed,
                n_jobs=2,
                verbose=-1,
            )
            reg_tw.fit(X_tr, y_amt / 100.0, sample_weight=w_tr)
            user_pred = np.clip(reg_tw.predict(X_te), 0.0, None) * 100.0
        else:
            raise ValueError(f"Unknown model_type: {config.model_type}")

        daily_sum = (
            pd.Series(user_pred, index=te_panel["date"])
            .groupby(level=0)
            .sum()
            .reindex(future_dates)
            .to_numpy(dtype=np.float64)
        )
        if target_name == "purchase" and config.decompose_purchase:
            daily_sum = daily_sum + test_aux["trail_share_7d"]
        if config.include_new_user_module:
            daily_sum = daily_sum + (new_p_vec if target_name == "purchase" else new_r_vec)
        daily_preds[target_name] = np.clip(daily_sum, 0.0, None)

    out = pd.DataFrame({
        "report_date": future_dates,
        "purchase": daily_preds["purchase"],
        "redeem": daily_preds["redeem"],
    })
    return out, diag
