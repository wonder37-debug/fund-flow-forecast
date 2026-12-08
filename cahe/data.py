"""Load and aggregate daily fund flow series from Tianchi raw CSV files."""

import numpy as np
import pandas as pd

from cahe.cp import P_COL, R_COL

TARGETS = [P_COL, R_COL]
AMOUNTS = TARGETS + [
    "purchase_bank_amt",
    "purchase_bal_amt",
    "consume_amt",
    "tftocard_amt",
    "tftobal_amt",
    "tBalance",
]
BUSINESS = AMOUNTS[2:7] + [
    "purchase_users",
    "redeem_users",
    "first_observed_users",
    "tBalance",
    "yBalance_median",
]
MACRO = ["mfd_daily_yield", "mfd_7daily_yield", "Interest_O_N", "Interest_1_W"]


def load_daily(raw_dir, cutoff):
    """Aggregate transaction flows, active counts, balances, and macro rates up to cutoff."""
    columns = ["user_id", "report_date", *AMOUNTS, "yBalance"]
    transactions = pd.read_csv(raw_dir / "user_balance_table.csv", usecols=columns)
    transactions["report_date"] = pd.to_datetime(
        transactions["report_date"].astype(str), format="%Y%m%d"
    )
    transactions = transactions.loc[transactions.report_date.le(cutoff)].copy()
    if (
        transactions[["user_id", "report_date"]].isna().any().any()
        or transactions.duplicated(["user_id", "report_date"]).any()
    ):
        raise ValueError("交易表的 user_id 或 report_date 存在缺失或重复")
    if transactions.empty or not np.isfinite(transactions[AMOUNTS + ["yBalance"]]).all().all():
        raise ValueError("截止日前交易金额存在缺失或非有限值")
    if transactions[TARGETS].lt(0).any().any():
        raise ValueError("交易申购或赎回金额为负")

    transactions["purchase_users"] = transactions[P_COL].gt(0)
    transactions["redeem_users"] = transactions[R_COL].gt(0)
    first_seen = transactions.groupby("user_id", sort=False).report_date.transform("min")
    transactions["first_observed_users"] = transactions.report_date.eq(first_seen)
    grouped = transactions.groupby("report_date", sort=True)
    counts = ["purchase_users", "redeem_users", "first_observed_users"]
    daily = grouped[AMOUNTS + counts].sum(min_count=1)
    daily["yBalance_median"] = grouped.yBalance.median()
    if not daily.index.equals(pd.date_range("2013-07-01", cutoff)):
        raise ValueError("历史交易日期存在断档或超出预期范围")

    for filename, fields in (
        ("mfd_day_share_interest.csv", MACRO[:2]),
        ("mfd_bank_shibor.csv", MACRO[2:]),
    ):
        rates = pd.read_csv(raw_dir / filename, usecols=["mfd_date", *fields])
        rates["mfd_date"] = pd.to_datetime(rates.mfd_date.astype(str), format="%Y%m%d")
        rates = rates.loc[rates.mfd_date.le(cutoff)].set_index("mfd_date", verify_integrity=True)
        daily = daily.join(rates)
    if np.isinf(daily[MACRO]).any().any():
        raise ValueError("利率字段包含非有限值")
    # Forward-fill missing weekend/holiday rates using prior observations, then zero-fill leading gaps.
    daily[MACRO] = daily[MACRO].ffill().fillna(0.0)
    return daily


def weekday_mean_recent28(daily, dates):
    """B3 baseline: same-weekday mean over the trailing 28 calendar days before dates[0]."""
    cutoff = dates[0] - pd.Timedelta(days=1)
    start = cutoff - pd.Timedelta(days=27)
    history = daily.loc[start:cutoff, TARGETS]
    if len(history) < 7:
        raise ValueError("B3 星期均值基线至少需要 7 天历史数据")
    return history.groupby(history.index.weekday).mean().loc[dates.weekday].to_numpy()


def weekday_mean_mature(daily, dates):
    """Mature-window weekday mean using 2014-04-01 through the forecast cutoff."""
    cutoff = dates[0] - pd.Timedelta(days=1)
    history = daily.loc["2014-04-01":cutoff, TARGETS]
    return history.groupby(history.index.weekday).mean().loc[dates.weekday].to_numpy()


# Backward-compatible alias
weekday_mean = weekday_mean_mature
