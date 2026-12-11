"""Point-in-time reference panels from the original user-day ledger (amounts in cents)."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.inputs import AMOUNT_COLUMNS, BALANCE_FILE, CATEGORY_COLUMNS, DATE, USER
from src.features.calendar import build_calendar

AMOUNTS = {"total_purchase_amt": "purchase", "total_redeem_amt": "redeem",
           "consume_amt": "consume", "transfer_amt": "transfer", "tBalance": "balance"}


def load_ledger(directory: Path):
    raw = pd.read_csv(directory / BALANCE_FILE)
    if raw[[USER, DATE]].isna().any().any() or raw.duplicated([USER, DATE]).any():
        raise ValueError("Invalid user-day keys")
    raw[DATE] = pd.to_datetime(raw[DATE], format="%Y%m%d")
    for col in AMOUNT_COLUMNS:
        values = raw[col]
        if col not in CATEGORY_COLUMNS and values.isna().any():
            raise ValueError(f"Missing amount in {col}")
        observed = values.dropna()
        if not np.isfinite(observed).all() or (observed < 0).any() or (observed % 1 != 0).any():
            raise ValueError(f"Invalid cents in {col}")
    if not raw.total_redeem_amt.eq(raw.consume_amt + raw.transfer_amt).all():
        raise ValueError("Redemption components do not reconcile")
    zero = pd.Series(True, index=raw.index)
    for col in AMOUNT_COLUMNS:
        zero &= raw[col].fillna(0).eq(0)
    ledger = raw[[DATE, USER, *AMOUNTS]].rename(columns=AMOUNTS)
    ledger["nonzero"] = ~zero
    daily = ledger.groupby(DATE)[list(AMOUNTS.values())].sum()
    if not daily.index.equals(pd.date_range(daily.index.min(), daily.index.max())):
        raise ValueError("Missing raw ledger day")
    return ledger, daily


def daily_panel(ledger, cutoff, *, grouped=True, clean=True):
    cutoff = pd.Timestamp(cutoff)
    if cutoff not in pd.Index(ledger[DATE].unique()):
        raise ValueError("Cutoff must be an observed ledger date")
    hist = ledger.loc[ledger[DATE].le(cutoff)]
    dates = pd.date_range(hist[DATE].min(), cutoff, name=DATE)
    if clean:
        hist = hist.loc[hist.nonzero]
    groups = (hist.groupby(USER).redeem.transform("max").ge(5_000_000)
              .map({False: "small", True: "large"}) if grouped else "all")
    rows = hist.assign(segment=groups).groupby(["segment", DATE])
    panel = rows[list(AMOUNTS.values())].sum().join(rows.size().rename("users"))
    levels = ["small", "large"] if grouped else ["all"]
    return panel.reindex(pd.MultiIndex.from_product([levels, dates], names=panel.index.names), fill_value=0)


def business_features(panel):
    """Origin-known covariates, reset at each fold and segment."""
    hist = panel.groupby(level="segment")
    fields = ["users", "balance", "purchase", "consume", "transfer"]
    return pd.concat([hist[fields].tail(n).groupby(level="segment").mean().add_suffix(f"_mean{n}")
                      for n in (7, 28)], axis=1)


def calendar_inputs(panel: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historical and future-known calendar frames aligned to a cutoff-scoped panel."""
    history = panel.index.get_level_values(DATE).unique().sort_values()
    if history.empty or dates.empty or not dates.equals(pd.date_range(history[-1] + pd.Timedelta(days=1), periods=len(dates))):
        raise ValueError("Forecast dates must immediately follow cutoff")
    calendar = build_calendar(history[0], dates[-1]).set_index(DATE)
    return calendar.loc[history].rename_axis(DATE), calendar.loc[dates].rename_axis(DATE)
