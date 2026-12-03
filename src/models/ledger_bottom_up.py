"""Stage A: Ledger Bottom-Up Forecasting (Accounting Identities, User Periodic Cohorts & Cross-Holiday Multipliers).

Operates directly on the authentic 2.84M-row `user_balance_table.csv` ledger,
`user_profile_table.csv`, and `mfd_day_share_interest.csv` with strict point-in-time
`<= cutoff` discipline (zero future leakage):

1. Module 1 — Exact Accounting Identity Decomposition:
   - `total_purchase_amt = share_amt + purchase_bal_amt + purchase_bank_amt`
     where `share_amt` is propagated from `yBalance * mfd_daily_yield / 10000 * ratio`.
   - `total_redeem_amt = consume_amt + tftobal_amt + tftocard_amt`.
2. Module 2 — User Periodic Behavior Cohorts & Balance Turnover:
   - Dynamically segments users strictly using `<= cutoff` history by
     `balance_tier (large / mid / small) x periodic_dom_activity (periodic / random)`.
   - Optionally forecasts redemption via `yBalance * predicted_turnover_rate` with
     day-by-day balance stock propagation to suppress late-month pulse drift.
3. Module 3 — Cross-Holiday Normalized Multiplier Table:
   - Uses all historical holidays & makeup workdays from `2013-07-01..cutoff`,
     normalized by their local `<= cutoff` 14-day normal-workday median, to learn
     dimensionless component-specific multipliers for 3-day holidays (incl. Monday
     holiday) and makeup Sundays.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.calendar import build_calendar

STABLE_START = pd.Timestamp("2014-03-01")
PURCHASE_SUBCOLS = ("purchase_bal_amt", "purchase_bank_amt")
REDEEM_SUBCOLS = ("consume_amt", "tftobal_amt", "tftocard_amt")
ALL_FLOW_COLS = (
    "total_purchase_amt",
    "share_amt",
    "purchase_bal_amt",
    "purchase_bank_amt",
    "total_redeem_amt",
    "consume_amt",
    "tftobal_amt",
    "tftocard_amt",
    "tBalance",
    "yBalance",
)


@dataclass(frozen=True)
class LedgerConfig:
    """Configuration for controlled single-factor ablations of Stage A modules."""
    decomp_mode: str = "aggregate"  # "aggregate" or "accounting"
    use_cohorts: bool = False  # Module 2A: balance_tier x periodic_dom cohorts
    use_turnover: bool = False  # Module 2B: forecast redeem as yBalance * turnover_rate
    use_cross_holiday: bool = False  # Module 3: cross-holiday normalized multiplier table
    recent_level_days: int = 42  # Recent non-special days for level anchor
    dom_shrink: float = 12.0  # Empirical Bayes shrinkage for day-of-month factor (random/agg)
    periodic_dom_shrink: float = 4.0  # Lighter shrinkage for periodic DOM cohorts
    holiday_prior_k: float = 1.5  # Empirical Bayes shrinkage for cross-holiday multipliers
    stable_start: str = "2014-03-01"


def load_full_ledger(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw user_balance_table, mfd_day_share_interest, and daily actual totals."""
    cols = [
        "user_id",
        "report_date",
        "tBalance",
        "yBalance",
        "total_purchase_amt",
        "direct_purchase_amt",
        "purchase_bal_amt",
        "purchase_bank_amt",
        "total_redeem_amt",
        "consume_amt",
        "transfer_amt",
        "tftobal_amt",
        "tftocard_amt",
        "share_amt",
    ]
    ub = pd.read_csv(raw_dir / "user_balance_table.csv", usecols=cols)
    ub["date"] = pd.to_datetime(ub["report_date"], format="%Y%m%d")

    yi = pd.read_csv(raw_dir / "mfd_day_share_interest.csv")
    yi["date"] = pd.to_datetime(yi["mfd_date"], format="%Y%m%d")
    yi = yi.sort_values("date").set_index("date")[["mfd_daily_yield"]]

    daily_actual = (
        ub.groupby("date")[["total_purchase_amt", "total_redeem_amt"]]
        .sum()
        .rename(columns={"total_purchase_amt": "purchase", "total_redeem_amt": "redeem"})
        .sort_index()
    )
    daily_actual.index.name = "report_date"
    return ub, yi, daily_actual


def _calendar_for_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    cal = build_calendar(start, end)
    if "report_date" in cal.columns:
        cal["report_date"] = pd.to_datetime(cal["report_date"])
        cal = cal.set_index("report_date")
    return cal.sort_index()


def _classify_special_day(cal: pd.DataFrame) -> pd.Series:
    """Assign each date a calendar regime tag using only deterministic calendar structure."""
    idx = cal.index
    is_hol = cal["is_holiday"].astype(bool).to_numpy()
    is_mk = cal["is_makeup_workday"].astype(bool).to_numpy()
    wd = cal["weekday"].astype(int).to_numpy()
    n = len(idx)
    tags = ["normal"] * n

    # Identify contiguous holiday blocks
    i = 0
    while i < n:
        if is_hol[i]:
            j = i
            while j < n and is_hol[j]:
                j += 1
            block_len = j - i
            for k in range(i, j):
                if block_len == 3:
                    if k == i:
                        tags[k] = "hol3_day1"
                    elif k == j - 1 and wd[k] < 5:
                        tags[k] = "hol3_last_wkday"
                    elif k == j - 1:
                        tags[k] = "hol3_last_wkend"
                    else:
                        tags[k] = "hol3_mid"
                else:
                    tags[k] = "hol_wkday" if wd[k] < 5 else "hol_wkend"
            i = j
        else:
            if is_mk[i]:
                tags[i] = "makeup_sun" if wd[i] == 6 else "makeup_sat"
            i += 1
    return pd.Series(tags, index=idx, name="special_tag")


def assign_point_in_time_cohorts(ub_hist: pd.DataFrame, cutoff: pd.Timestamp, stable_start: pd.Timestamp) -> pd.Series:
    """Assign each user_id a cohort label strictly from `ub_hist` (<= cutoff)."""
    if (ub_hist["date"] > cutoff).any():
        raise ValueError("Future rows detected in ub_hist beyond cutoff.")

    # 1. Balance tier based on last 30 days <= cutoff
    rec_start = cutoff - pd.Timedelta(days=29)
    rec_bal = ub_hist.loc[ub_hist["date"] >= rec_start].groupby("user_id")["tBalance"].mean()
    all_users = pd.Index(ub_hist["user_id"].unique(), name="user_id")
    rec_bal = rec_bal.reindex(all_users, fill_value=0.0)
    q80 = float(rec_bal.quantile(0.80))
    q95 = float(rec_bal.quantile(0.95))

    tier = pd.Series("small", index=all_users, dtype=object)
    tier.loc[rec_bal >= q80] = "mid"
    tier.loc[rec_bal >= q95] = "large"

    # 2. Periodic day-of-month activity strictly from [stable_start, cutoff]
    st = ub_hist.loc[ub_hist["date"] >= stable_start]
    if len(st) < 30:
        st = ub_hist
    act = st.loc[(st["direct_purchase_amt"] > 0) | (st["total_redeem_amt"] > 0), ["user_id", "date"]].copy()
    if len(act) == 0:
        per_flag = pd.Series("random", index=all_users, dtype=object)
    else:
        act["dom"] = act["date"].dt.day
        act["ym"] = act["date"].dt.year * 12 + act["date"].dt.month
        u_months = act.groupby("user_id")["ym"].nunique()
        u_dom_max = act.groupby(["user_id", "dom"]).size().groupby(level=0).max()
        per_users = u_dom_max[(u_dom_max >= 3) & (u_months.reindex(u_dom_max.index, fill_value=0) >= 3)].index
        per_flag = pd.Series("random", index=all_users, dtype=object)
        per_flag.loc[per_users] = "periodic"

    return (tier + "_" + per_flag).rename("cohort")


def aggregate_daily_ledger(
    ub_hist: pd.DataFrame,
    cutoff: pd.Timestamp,
    use_cohorts: bool = False,
    stable_start: pd.Timestamp = STABLE_START,
) -> dict[str, pd.DataFrame]:
    """Aggregate `<= cutoff` ledger into daily DataFrames (single 'all' or 6 user cohorts)."""
    sub = ub_hist.loc[ub_hist["date"] <= cutoff]
    flow_cols = list(ALL_FLOW_COLS)

    if not use_cohorts:
        df = sub.groupby("date")[flow_cols].sum().sort_index()
        df.index.name = "report_date"
        return {"all": df}

    cohorts = assign_point_in_time_cohorts(sub, cutoff, stable_start)
    sub_c = sub[["date", "user_id"] + flow_cols].copy()
    sub_c["cohort"] = sub_c["user_id"].map(cohorts).fillna("small_random")
    grouped = sub_c.groupby(["cohort", "date"])[flow_cols].sum()

    full_dates = pd.Index(sorted(sub["date"].unique()), name="report_date")
    out: dict[str, pd.DataFrame] = {}
    for cname in sorted(grouped.index.get_level_values(0).unique()):
        cdf = grouped.xs(cname, level=0).reindex(full_dates, fill_value=0.0)
        cdf.index.name = "report_date"
        out[cname] = cdf
    return out


def compute_cross_holiday_multipliers(
    hist_df: pd.DataFrame,
    hist_cal: pd.DataFrame,
    cols: list[str],
    prior_k: float = 1.5,
) -> dict[str, dict[str, float]]:
    """Estimate dimensionless special-day multipliers relative to local 14d normal-workday median.

    Strictly uses only dates present in `hist_df` (<= cutoff). Returns
    `mult[col][special_tag]` = multiplier relative to normal workday baseline.
    """
    tags = _classify_special_day(hist_cal)
    non_spec_wkday = (~hist_cal["is_holiday"].astype(bool)) & (~hist_cal["is_makeup_workday"].astype(bool)) & (hist_cal["weekday"] < 5)

    # Neutral fallback for holiday vs makeup (normal weekend median / normal workday median)
    st = hist_df.loc[hist_df.index >= STABLE_START]
    if len(st) < 30:
        st = hist_df
    st_cal = hist_cal.loc[st.index]
    st_wkday = (~st_cal["is_holiday"].astype(bool)) & (~st_cal["is_makeup_workday"].astype(bool)) & (st_cal["weekday"] < 5)
    st_wkend = (~st_cal["is_holiday"].astype(bool)) & (~st_cal["is_makeup_workday"].astype(bool)) & (st_cal["weekday"] >= 5)

    ratios_by_tag: dict[str, dict[str, list[float]]] = {c: {} for c in cols}
    for dt in hist_df.index:
        tag = tags.loc[dt]
        if tag == "normal":
            continue
        win_mask = (hist_df.index >= dt - pd.Timedelta(days=14)) & (hist_df.index <= dt + pd.Timedelta(days=14)) & non_spec_wkday
        if int(win_mask.sum()) < 3:
            continue
        base_med = hist_df.loc[win_mask, cols].median()
        for c in cols:
            bv = float(base_med[c])
            if bv > 1.0:
                val = float(hist_df.loc[dt, c])
                r = float(np.clip(val / bv, 0.15, 2.2))
                ratios_by_tag[c].setdefault(tag, []).append(r)

    mults: dict[str, dict[str, float]] = {c: {} for c in cols}
    for c in cols:
        wkday_med = float(st.loc[st_wkday, c].median()) if st_wkday.any() else 1.0
        wkend_med = float(st.loc[st_wkend, c].median()) if st_wkend.any() else wkday_med
        default_hol = float(np.clip(wkend_med / max(wkday_med, 1.0), 0.35, 1.0))

        # Keep 3-day minor holiday prior separate from 7-day major holidays (Spring/National Day)
        hol3_vals = []
        hol_major_vals = []
        for t_k, vals in ratios_by_tag[c].items():
            if t_k.startswith("hol3"):
                hol3_vals.extend(vals)
            elif t_k.startswith("hol"):
                hol_major_vals.extend(vals)
        hol3_prior = float(np.median(hol3_vals)) if hol3_vals else default_hol
        hol_major_prior = float(np.median(hol_major_vals)) if hol_major_vals else default_hol

        for tag in ("hol3_day1", "hol3_mid", "hol3_last_wkday", "hol3_last_wkend", "hol_wkday", "hol_wkend", "makeup_sun", "makeup_sat"):
            vals = ratios_by_tag[c].get(tag, [])
            if tag.startswith("makeup"):
                prior = 1.0
            elif tag.startswith("hol3"):
                prior = hol3_prior
            else:
                prior = hol_major_prior
            if vals:
                obs = float(np.median(vals))
                n = len(vals)
                m = (n * obs + prior_k * prior) / (n + prior_k)
            else:
                m = prior
            mults[c][tag] = float(np.clip(m, 0.25, 1.85))
    return mults


def _forecast_single_series(
    s_full: pd.Series,
    hist_cal: pd.DataFrame,
    fut_cal: pd.DataFrame,
    cfg: LedgerConfig,
    cross_mults: dict[str, float] | None,
    dom_shrink: float,
) -> np.ndarray:
    """Forecast one non-negative flow or turnover series using periodic + DOM + optional cross-holiday multipliers."""
    stable_start = pd.Timestamp(cfg.stable_start)
    s = s_full.loc[s_full.index >= stable_start]
    if len(s) < 45:
        s = s_full
    cal = hist_cal.loc[s.index]

    non_spec = (~cal["is_holiday"].astype(bool)) & (~cal["is_makeup_workday"].astype(bool))
    s_clean = s.loc[non_spec]
    c_clean = cal.loc[non_spec]
    if len(s_clean) < 14:
        s_clean = s
        c_clean = cal

    # 1. Robust weekday factors (normalized so normal workday mean == 1.0)
    overall_med = float(np.maximum(s_clean.median(), 1e-12))
    wd_meds = s_clean.groupby(c_clean["weekday"]).median()
    wd_factors = {wd: float(wd_meds.get(wd, overall_med) / overall_med) for wd in range(7)}
    wkday_scale = float(np.mean([wd_factors[wd] for wd in range(5)]))
    wkday_scale = max(wkday_scale, 1e-6)
    wd_rel_wkday = {wd: wd_factors[wd] / wkday_scale for wd in range(7)}

    # 2. Deseasonalized series & shrunk day-of-month factors
    wd_vec = c_clean["weekday"].map(wd_rel_wkday).to_numpy(dtype=float)
    deseas = s_clean.to_numpy(dtype=float) / np.maximum(wd_vec, 1e-6)
    deseas_s = pd.Series(deseas, index=s_clean.index)

    # Recent workday-equivalent level anchor (winsorized mean over last `recent_level_days` non-special days
    # to remain additive across bottom-up cohorts without outlier blow-up)
    rec = deseas_s.tail(cfg.recent_level_days)
    lo, hi = float(rec.quantile(0.10)), float(rec.quantile(0.90))
    level_wkday = float(np.maximum(rec.clip(lo, hi).mean(), 0.0))
    if level_wkday <= 0.0:
        return np.zeros(len(fut_cal), dtype=float)

    # Empirical Bayes shrunk DOM factors
    dom_ratios = deseas_s / max(float(deseas_s.median()), 1e-12)
    dom_vals = dom_ratios.groupby(s_clean.index.day).agg(["median", "count"])
    dom_factors = {}
    for d in range(1, 32):
        if d in dom_vals.index:
            med_d = float(np.clip(dom_vals.loc[d, "median"], 0.65, 1.45))
            cnt_d = float(dom_vals.loc[d, "count"])
            dom_factors[d] = (cnt_d * med_d + dom_shrink * 1.0) / (cnt_d + dom_shrink)
        else:
            dom_factors[d] = 1.0

    # 3. Predict future dates
    fut_tags = _classify_special_day(fut_cal)
    preds = np.zeros(len(fut_cal), dtype=float)
    for i, (dt, row) in enumerate(fut_cal.iterrows()):
        wd = int(row["weekday"])
        dom_f = dom_factors.get(dt.day, 1.0)
        tag = fut_tags.loc[dt]

        if cfg.use_cross_holiday and cross_mults is not None and tag != "normal" and tag in cross_mults:
            # Cross-holiday normalized multiplier directly anchors to normal-workday level
            preds[i] = level_wkday * cross_mults[tag] * dom_f
        else:
            # Simple calendar fallback (no cross-holiday table): map holiday to weekend, makeup to weekday
            if bool(row["is_holiday"]):
                base_f = min(wd_rel_wkday[wd], float(np.mean([wd_rel_wkday[5], wd_rel_wkday[6]])))
            elif bool(row["is_makeup_workday"]):
                base_f = 1.0  # neutral normal workday
            else:
                base_f = wd_rel_wkday[wd]
            preds[i] = level_wkday * base_f * dom_f

    return np.maximum(preds, 0.0)


class LedgerBottomUpForecaster:
    """Point-in-time Stage A bottom-up ledger forecaster."""

    def __init__(self, config: LedgerConfig):
        self.config = config
        self.last_diagnostics: dict[str, Any] = {}

    def predict(
        self,
        ub_full: pd.DataFrame,
        yield_df: pd.DataFrame,
        cutoff: pd.Timestamp,
        dates: pd.DatetimeIndex,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if dates.min() <= cutoff:
            raise ValueError(f"Forecast dates start {dates.min()} <= cutoff {cutoff}.")

        ub_hist = ub_full.loc[ub_full["date"] <= cutoff]
        yield_hist = yield_df.loc[yield_df.index <= cutoff]
        if len(ub_hist) == 0 or len(yield_hist) == 0:
            raise ValueError("Empty historical ledger or yield series <= cutoff.")

        cohorts_map = aggregate_daily_ledger(
            ub_hist,
            cutoff=cutoff,
            use_cohorts=self.config.use_cohorts,
            stable_start=pd.Timestamp(self.config.stable_start),
        )

        min_date = min(df.index.min() for df in cohorts_map.values())
        cal_all = _calendar_for_range(min_date, dates.max())
        fut_cal = cal_all.loc[dates]
        horizon = len(dates)

        # Latest yield & empirical share_amt / (yBalance * yield / 10000) ratio strictly <= cutoff
        latest_yield = float(yield_hist["mfd_daily_yield"].iloc[-1])
        agg_df = cohorts_map["all"] if "all" in cohorts_map else sum(cohorts_map.values())
        st_agg = agg_df.loc[agg_df.index >= pd.Timestamp(self.config.stable_start)].join(yield_hist, how="inner")
        if len(st_agg) >= 7:
            raw_share = st_agg["yBalance"] * st_agg["mfd_daily_yield"] / 10000.0
            valid = (raw_share > 1.0) & (st_agg["share_amt"] > 1.0)
            share_ratio = float((st_agg.loc[valid, "share_amt"] / raw_share.loc[valid]).median()) if valid.any() else 0.983
        else:
            share_ratio = 0.983
        share_ratio = float(np.clip(share_ratio, 0.85, 1.05))

        # Precompute cross-holiday multipliers on aggregate ledger (less noisy than per-cohort holidays).
        # When `use_turnover=True`, compute redeem holiday multipliers on turnover rates (col / yBalance)
        # so the multiplier scale matches the turnover-rate series being forecasted.
        if self.config.use_cross_holiday:
            agg_cal = cal_all.loc[agg_df.index]
            hol_cols = (
                list(PURCHASE_SUBCOLS) + list(REDEEM_SUBCOLS)
                if self.config.decomp_mode == "accounting"
                else ["total_purchase_amt", "total_redeem_amt"]
            )
            hol_df = agg_df[hol_cols].copy()
            if self.config.use_turnover:
                r_hol_cols = list(REDEEM_SUBCOLS) if self.config.decomp_mode == "accounting" else ["total_redeem_amt"]
                ybal_agg = agg_df["yBalance"].clip(lower=1.0)
                for rc in r_hol_cols:
                    hol_df[rc] = agg_df[rc] / ybal_agg
            cross_mults = compute_cross_holiday_multipliers(
                hol_df, agg_cal, hol_cols, prior_k=self.config.holiday_prior_k
            )
        else:
            cross_mults = None

        total_purchase = np.zeros(horizon, dtype=float)
        total_redeem = np.zeros(horizon, dtype=float)
        detail: dict[str, np.ndarray] = {}

        for cname, cdf in cohorts_map.items():
            hcal = cal_all.loc[cdf.index]
            d_shrink = self.config.periodic_dom_shrink if cname.endswith("_periodic") else self.config.dom_shrink

            # --- Purchase components ---
            if self.config.decomp_mode == "accounting":
                p_direct = np.zeros(horizon, dtype=float)
                for col in PURCHASE_SUBCOLS:
                    pred_c = _forecast_single_series(
                        cdf[col], hcal, fut_cal, self.config,
                        cross_mults[col] if cross_mults else None, d_shrink
                    )
                    detail[f"{cname}_{col}"] = pred_c
                    p_direct += pred_c
            else:
                p_direct = _forecast_single_series(
                    cdf["total_purchase_amt"], hcal, fut_cal, self.config,
                    cross_mults["total_purchase_amt"] if cross_mults else None, d_shrink
                )
                detail[f"{cname}_total_purchase_amt"] = p_direct

            # --- Redeem components (direct amount OR yBalance * turnover_rate) ---
            r_cols = list(REDEEM_SUBCOLS) if self.config.decomp_mode == "accounting" else ["total_redeem_amt"]
            if self.config.use_turnover:
                # Predict daily turnover rate per component, then propagate balance forward day-by-day
                ybal_safe = cdf["yBalance"].clip(lower=1.0)
                rate_preds = {}
                for col in r_cols:
                    rate_s = cdf[col] / ybal_safe
                    rate_preds[col] = _forecast_single_series(
                        rate_s, hcal, fut_cal, self.config,
                        cross_mults[col] if cross_mults else None, d_shrink
                    )
                cur_bal = float(cdf["tBalance"].iloc[-1])
                r_total_c = np.zeros(horizon, dtype=float)
                share_c = np.zeros(horizon, dtype=float)
                comp_r_arrays = {col: np.zeros(horizon, dtype=float) for col in r_cols}
                for t in range(horizon):
                    sh_t = cur_bal * latest_yield / 10000.0 * share_ratio if self.config.decomp_mode == "accounting" else 0.0
                    share_c[t] = sh_t
                    rt = 0.0
                    for col in r_cols:
                        val = max(cur_bal * rate_preds[col][t], 0.0)
                        comp_r_arrays[col][t] = val
                        rt += val
                    # Stock conservation: daily redemption cannot exceed available balance + inflow
                    avail = max(cur_bal + p_direct[t] + sh_t, 1.0)
                    if rt > avail:
                        scale_r = avail / rt
                        for col in r_cols:
                            comp_r_arrays[col][t] *= scale_r
                        rt = avail
                    r_total_c[t] = rt
                    cur_bal = max(cur_bal + p_direct[t] + sh_t - rt, 1.0)
                for col in r_cols:
                    detail[f"{cname}_{col}"] = comp_r_arrays[col]
                if self.config.decomp_mode == "accounting":
                    detail[f"{cname}_share_amt"] = share_c
                    total_purchase += p_direct + share_c
                else:
                    total_purchase += p_direct
                total_redeem += r_total_c
            else:
                r_total_c = np.zeros(horizon, dtype=float)
                for col in r_cols:
                    pred_r = _forecast_single_series(
                        cdf[col], hcal, fut_cal, self.config,
                        cross_mults[col] if cross_mults else None, d_shrink
                    )
                    detail[f"{cname}_{col}"] = pred_r
                    r_total_c += pred_r
                if self.config.decomp_mode == "accounting":
                    # Propagate balance forward to compute deterministic share_amt
                    cur_bal = float(cdf["tBalance"].iloc[-1])
                    share_c = np.zeros(horizon, dtype=float)
                    for t in range(horizon):
                        sh_t = cur_bal * latest_yield / 10000.0 * share_ratio
                        share_c[t] = sh_t
                        cur_bal = max(cur_bal + p_direct[t] + sh_t - r_total_c[t], 1.0)
                    detail[f"{cname}_share_amt"] = share_c
                    total_purchase += p_direct + share_c
                else:
                    total_purchase += p_direct
                total_redeem += r_total_c

        self.last_diagnostics = {
            "n_cohorts": len(cohorts_map),
            "latest_yield": latest_yield,
            "share_ratio": round(share_ratio, 6),
            "cross_mults": cross_mults,
        }
        pred_df = pd.DataFrame({"purchase": total_purchase, "redeem": total_redeem}, index=dates)
        pred_df.index.name = "report_date"
        detail_df = pd.DataFrame(detail, index=dates)
        detail_df.index.name = "report_date"
        return pred_df, detail_df
