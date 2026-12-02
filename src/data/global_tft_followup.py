"""Point-in-time activity cohorts, hierarchical nodes and forward statistical anchors."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.global_tft import RAW, FLOW, DATES, CACHE, membership
from src.features.calendar import build_calendar
from src.models.chronos2 import periodic_median_base


def stable_membership(history):
    groups = membership(history)
    counts = history.groupby("user_id").size()
    # Preserve the scale and direction bits, give activity a stable meaning.
    return groups - 2 * (counts > counts.median()).astype(int) + 2 * (counts >= 45).astype(int)


def stable_cube(truth):
    ledger = pd.read_csv(RAW / "user_balance_table.csv")
    profile = pd.read_csv(RAW / "user_profile_table.csv", usecols=["user_id","sex"])
    ledger = ledger.merge(profile, on="user_id", how="left", validate="many_to_one")
    ledger["day"] = (pd.to_datetime(ledger.report_date.astype(str)) - DATES[0]).dt.days
    ledger["users"] = 1
    ledger["large_balance"] = ledger.tBalance >= 1000000
    fields = FLOW + ["users","tBalance","large_balance","sex","category1","category2","category3","category4"]
    cubes = []
    for date in DATES[DATES.day == 1]:
        t = DATES.get_loc(date)
        groups = stable_membership(ledger.loc[ledger.day.between(t-90,t-1)])
        rows = ledger.loc[ledger.day.between(t-56,t+61)]
        agg = rows.groupby([rows.day, rows.user_id.map(groups).fillna(0).astype(int)])[fields].sum()
        cube = np.zeros((len(DATES),9,len(fields)))
        cube[agg.index.get_level_values(0),agg.index.get_level_values(1)] = agg
        days = rows.day.unique()
        np.testing.assert_array_equal(cube[days,:,:2].sum(1),truth[days])
        cubes.append(cube)
    return np.stack(cubes)


def nodes(cube, grain):
    total = cube.sum(2,keepdims=True)
    coarse = np.concatenate([cube[:,:,:1],cube[:,:,1:5].sum(2,keepdims=True),
                             cube[:,:,5:].sum(2,keepdims=True)],axis=2)
    if grain == "total":
        return total, 1
    if grain == "coarse":
        return np.concatenate([coarse,total],axis=2), 3
    return np.concatenate([cube,coarse,total],axis=2), 9


def anchors(truth):
    calendar = build_calendar(DATES[0],DATES[-1]).set_index("report_date")
    result = np.zeros((len(truth)+1,31,2))
    for t in range(14,len(truth)+1):
        future = DATES[t:t+31]
        for j in range(2):
            s = pd.Series(truth[:t,j], index=DATES[:t])
            _, b = periodic_median_base(s, calendar.loc[s.index], calendar.loc[future])
            result[t,:len(b),j] = b
            result[t,len(b):,j] = b.iloc[-1]
    return result
