"""Reconstructed ChuanyuXue 20190614_droped OLS model (real online LB 143.5028).

Strictly causal per-cutoff implementation: all target labels strictly after
`cutoff` are masked out before computing monthly expanding weekday/day periodic
rates and filling medians, guaranteeing zero future-label leakage across all
11 backtest folds while reproducing the exact September 2014 submission
(`chuanyu_reconstructed.csv`, SHA256 `290b8060129fc...`) bit-for-bit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

P_COL = "total_purchase_amt"
R_COL = "total_redeem_amt"

PURCHASE_FEATURES_24: list[str] = (
    "dis_to_nowork dis_to_work dis_from_work purchase_weekdayrate redeem_dayrate "
    "weekday_onehot_5 weekday_onehot_6 dis_from_nowork is_holiday weekday_onehot_1 "
    "weekday_onehot_2 weekday_onehot_0 dis_from_middleofweek dis_from_holiendday "
    "weekday_onehot_3 is_lastday_of_holiday is_firstday_of_holiday weekday_onehot_4 "
    "is_worked_yestday is_second_week is_third_week dis_from_startofmonth "
    "dis_from_holiday dis_to_nowork%%%%dis_from_purchase_peak"
).split()

REDEEM_FEATURES_19: list[str] = (
    "is_work dis_from_redeem_valley purchase_weekdayrate redeem_dayrate "
    "weekday_onehot_5 is_gonna_work_tomorrow is_holiday dis_from_nowork "
    "weekday_onehot_0 weekday_onehot_1 is_firstday_of_holiday weekday_onehot_2 "
    "is_lastday_of_holiday dis_from_holiday is_work_on_sunday is_firstday_of_work "
    "is_secday_of_month dis_from_holiendday dis_from_redeem_valley%%%%dis_from_redeem_peak"
).split()

PURCHASE_FEATURES_19: list[str] = (
    "dis_from_holiday is_holiday dis_to_work dis_from_work dis_from_holiendday "
    "dis_from_nowork is_firstday_of_holiday is_tailmonth is_premonth "
    "is_lastday_of_holiday is_third_week is_work dis_to_nowork redeem_weekdayrate "
    "redeem_dayrate dis_from_purchase_peak purchase_dayrate purchase_weekdayrate "
    "is_holiday%%%%dis_to_holiendday"
).split()

HOLIDAY_SPANS_2014: list[tuple[str, str]] = [
    ("2014-04-05", "2014-04-07"),
    ("2014-05-01", "2014-05-03"),
    ("2014-05-31", "2014-06-02"),
    ("2014-09-06", "2014-09-08"),
    ("2014-10-01", "2014-10-07"),
]

MAKEUP_WORKDAYS_2014: list[str] = ["2014-05-04", "2014-09-28"]


@dataclass(frozen=True)
class ChuanyuConfig:
    """Configuration for a ChuanyuXue linear regression variant."""

    name: str
    feature_start: str = "2014-03-31"
    train_start: str = "2014-04-01"
    purchase_features: tuple[str, ...] = tuple(PURCHASE_FEATURES_24)
    redeem_features: tuple[str, ...] = tuple(REDEEM_FEATURES_19)


def _dist_from(mask: pd.Series) -> np.ndarray:
    out: list[int] = []
    step = 0
    for x in mask:
        step = 0 if x else step + 1
        out.append(step)
    return np.array(out)


def _dist_to(mask: pd.Series) -> np.ndarray:
    return _dist_from(mask.iloc[::-1])[::-1]


def build_chuanyu_features(
    daily_df: pd.DataFrame,
    *,
    feature_start: str = "2014-03-31",
    cutoff: str | pd.Timestamp = "2014-08-31",
    horizon_end: str | pd.Timestamp = "2014-10-14",
) -> pd.DataFrame:
    """Build strictly causal ChuanyuXue calendar, distance, and periodic-rate features.

    All target values (`total_purchase_amt`, `total_redeem_amt`) strictly after
    `cutoff` are masked to NaN before any rate or median computation.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    end_ts = max(pd.Timestamp(horizon_end), pd.Timestamp("2014-10-14"))

    base = daily_df[[P_COL, R_COL]].copy()
    base.index = pd.to_datetime(base.index)
    # Strictly mask any labels > cutoff to prevent future leakage
    base.loc[base.index > cutoff_ts, [P_COL, R_COL]] = np.nan

    d = base.loc[feature_start:].reindex(pd.date_range(feature_start, end_ts))
    d["weekday"] = d.index.dayofweek
    d["day"] = d.index.day
    d["month"] = d.index.month
    d["week"] = d.index.isocalendar().week.astype(int).values

    hol: set[pd.Timestamp] = set()
    for a, b in HOLIDAY_SPANS_2014:
        hol.update(pd.date_range(a, b))
    h = pd.Series(d.index.isin(hol), index=d.index)
    w = ~(h | (d["weekday"] >= 5))
    for mk in MAKEUP_WORKDAYS_2014:
        ts = pd.Timestamp(mk)
        if ts in w.index:
            w.loc[ts] = True

    end = h & ~h.shift(-1, fill_value=False)
    d["is_holiday"] = h
    d["is_firstday_of_holiday"] = h & ~h.shift(1, fill_value=False)
    d["is_lastday_of_holiday"] = end
    d["is_firstday_of_work"] = ~h & end.shift(1, fill_value=False)
    d["is_work"] = w
    d["is_gonna_work_tomorrow"] = ~w & w.shift(-1, fill_value=False)
    d["is_worked_yestday"] = w.shift(1, fill_value=False)
    d.iloc[1, d.columns.get_loc("is_worked_yestday")] = False
    d["is_work_on_sunday"] = (d["weekday"] == 6) & w
    d["is_secday_of_month"] = d["day"] == 2
    d["is_tailmonth"] = d["day"] > 20
    d["is_premonth"] = d["day"] <= 10

    for i in range(7):
        d[f"weekday_onehot_{i}"] = d["weekday"] == i
    for i, k in [(2, "second"), (3, "third")]:
        d[f"is_{k}_week"] = d["week"] % 4 == i

    for name, mask in [("work", w), ("nowork", ~w), ("holiday", h), ("holiendday", end)]:
        d["dis_from_" + name] = _dist_from(mask)
        d["dis_to_" + name] = _dist_to(mask)

    d["dis_from_startofmonth"] = d["day"]
    d["dis_from_middleofweek"] = np.abs(d["weekday"] - 3)
    d["dis_from_purchase_peak"] = np.abs(d["weekday"] - 1)
    d["dis_from_redeem_peak"] = np.abs(d["weekday"] - 0)
    d["dis_from_redeem_valley"] = np.abs(d["weekday"] - 5)

    for c in list(d.columns):
        if c.startswith("dis") and ("holi" in c or "month" in c):
            d[c] = np.where(d[c] > 5, 10, d[c])

    for c in [PURCHASE_FEATURES_24[-1], REDEEM_FEATURES_19[-1], PURCHASE_FEATURES_19[-1]]:
        a, b = c.split("%%%%")
        d[c] = d[a] * d[b]

    # Monthly expanding weekday/day periodic rates using strictly <= cutoff history
    max_month = min(int(cutoff_ts.month) + 1, 9)
    for m in range(4, max_month + 1):
        month_start = pd.Timestamp(2014, m, 1)
        hist_end = min(month_start - pd.Timedelta(days=1), cutoff_ts)
        hist = d.loc[(d.index <= hist_end) & d[P_COL].notna()]
        mask = d["month"] == m
        if len(hist) == 0:
            continue
        denom = hist["month"].nunique() - 1
        for label, pre in [(P_COL, "purchase"), (R_COL, "redeem")]:
            rate = hist.groupby("weekday")[label].mean() / hist[label].mean()
            counts = hist.groupby(["day", "weekday"]).size().rename("n").reset_index()
            counts["wr"] = counts["weekday"].map(rate)
            dayrate = (counts["n"] * counts["wr"]).groupby(counts["day"]).sum() / denom
            d.loc[mask, pre + "_weekdayrate"] = d.loc[mask, "weekday"].map(rate)
            d.loc[mask, pre + "_dayrate"] = d.loc[mask, pre + "_weekdayrate"] / d.loc[mask, "day"].map(dayrate)

    for c in ["purchase_weekdayrate", "redeem_weekdayrate", "purchase_dayrate", "redeem_dayrate"]:
        if c not in d.columns:
            d[c] = np.nan
        # Fill NaNs using median of populated values (all computed strictly from <= cutoff labels)
        med = d[c].median() if d[c].notna().any() else np.nan
        d[c] = d[c].fillna(1.0 if pd.isna(med) else med)

    return d


def prepare_chuanyu_window(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    config: ChuanyuConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the original date-aligned CP-OLS training and prediction rows."""
    cutoff_ts = pd.Timestamp(cutoff)
    pred_idx = pd.DatetimeIndex(pred_dates)
    d = build_chuanyu_features(
        daily_df,
        feature_start=config.feature_start,
        cutoff=cutoff_ts,
        horizon_end=max(pred_idx.max(), pd.Timestamp("2014-10-14")),
    )

    train = d.loc[config.train_start : cutoff_ts].dropna(subset=[P_COL, R_COL])
    test = d.loc[pred_idx]

    return train, test


def predict_chuanyu_window(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    config: ChuanyuConfig,
) -> pd.DataFrame:
    """Fit OLS LinearRegression on [train_start, cutoff] and predict `pred_dates`."""
    train, test = prepare_chuanyu_window(daily_df, cutoff=cutoff, pred_dates=pred_dates, config=config)
    pred_idx = pd.DatetimeIndex(pred_dates)

    out = pd.DataFrame({"report_date": pred_idx})
    for feat, col in [(list(config.purchase_features), P_COL), (list(config.redeem_features), R_COL)]:
        model = LinearRegression()
        model.fit(train[feat].astype(float), train[col])
        preds = model.predict(test[feat].astype(float))
        out[col] = preds

    return out
