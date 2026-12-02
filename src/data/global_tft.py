"""Monthly as-of cohort snapshots and additive raw-ledger features."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from src.features.calendar import build_calendar

RAW = Path("Purchase Redemption Data")
CACHE = Path("data/cache/global_tft")
DATES = pd.date_range("2013-07-01", "2014-09-30")
OBS = 427
FLOW = ["total_purchase_amt", "total_redeem_amt", "purchase_bal_amt", "purchase_bank_amt",
        "share_amt", "consume_amt", "tftobal_amt", "tftocard_amt"]


def membership(history):
    """Zero is reserved for users unseen at the snapshot."""
    users = history.groupby("user_id").agg(balance=("tBalance", "mean"),
        active=("report_date", "size"), purchase=("total_purchase_amt", "sum"),
        redeem=("total_redeem_amt", "sum"))
    if users.empty:
        return pd.Series(dtype=int)
    volume = users.purchase + users.redeem
    high = (users.balance.rank(pct=True) + volume.rank(pct=True)) > 1
    frequent = users.active > users.active.median()
    return 1 + 4 * high.astype(int) + 2 * frequent.astype(int) + (users.redeem > users.purchase)


def fingerprint():
    h = hashlib.sha256()
    for path in sorted(RAW.glob("*.csv")) + [Path(__file__), Path("configs/holiday_calendar.json"),
                                               Path("src/features/calendar.py")]:
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)
    return h.hexdigest()


def prepare():
    key = fingerprint()
    path = CACHE / f"panel-{key}.npz"
    if path.exists():
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    ledger = pd.read_csv(RAW / "user_balance_table.csv")
    profile = pd.read_csv(RAW / "user_profile_table.csv", encoding="utf-8-sig")
    ledger = ledger.merge(profile[["user_id", "sex"]], validate="many_to_one", on="user_id", how="left")
    ledger["day"] = (pd.to_datetime(ledger.report_date.astype(str)) - DATES[0]).dt.days
    ledger["users"] = 1
    ledger["large_balance"] = ledger.tBalance >= 1000000
    fields = FLOW + ["users", "tBalance", "large_balance", "sex", "category1", "category2",
                     "category3", "category4"]
    truth = ledger.groupby("day")[FLOW[:2]].sum().to_numpy()
    starts = DATES[DATES.day == 1]
    snapshots = []
    for start in starts:
        day = (start - DATES[0]).days
        hist = ledger.loc[(ledger.day < day) & (ledger.day >= day - 90)]
        groups = membership(hist)
        rows = ledger.loc[ledger.day.between(day - 56, day + 61)]
        group = rows.user_id.map(groups).fillna(0).astype(int)
        cube = np.zeros((len(DATES), 9, len(fields)), dtype=np.float64)
        agg = rows.groupby([rows.day, group])[fields].sum()
        d, g = agg.index.codes
        cube[agg.index.levels[0].to_numpy()[d], agg.index.levels[1].to_numpy()[g]] = agg
        days = rows.day.unique()
        np.testing.assert_array_equal(cube[days, :, :2].sum(1), truth[days])
        snapshots.append(cube)
    calendar = build_calendar(str(DATES[0].date()), str(DATES[-1].date()))
    known = np.column_stack([np.eye(7)[DATES.weekday], DATES.day / 31, DATES.is_month_end,
        calendar[["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]].astype(float)])
    macro = []
    for name in ["mfd_bank_shibor", "mfd_day_share_interest"]:
        df = pd.read_csv(RAW / f"{name}.csv")
        df.index = pd.to_datetime(df.pop("mfd_date").astype(str))
        macro.append(df.reindex(DATES).ffill().fillna(0).to_numpy())
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, cube=snapshots, macro=np.column_stack(macro), known=known,
                        truth=truth, months=DATES.to_period("M").factorize()[0])
    temp.replace(path)
    return path


if __name__ == "__main__":
    print(prepare())
