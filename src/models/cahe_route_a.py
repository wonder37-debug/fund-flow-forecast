"""Cutoff-only event calibration for two daily amounts in integer cents."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from src.features.calendar import build_calendar

TARGETS = ["purchase", "redeem"]
PRIMARY = "weekend_8"
ELIGIBLE = (PRIMARY, "makeup", "workday_25", "pay_early", "pay_late",
            "holiday_end", "recovery", "quarter_end", "disagreement")


def event_calendar():
    cal = build_calendar("2013-07-01", "2014-10-07").set_index("report_date")
    cal["ordinary"] = cal.is_workday & ~cal.is_makeup_workday
    cal["holiday_end"] = cal.is_holiday & ~cal.is_holiday.shift(-1, fill_value=True)
    cal["recovery"] = cal.ordinary & cal.days_since_holiday.eq(1).fillna(False)
    cal["quarter_end"] = (cal.index.month % 3 == 0) & (cal.index.days_in_month - cal.index.day <= 1)
    work = cal.index[cal.is_workday]
    for rule, side, offset in [("pay_early", "right", -1), ("pay_late", "left", 0)]:
        for day in (15, 20, 25):
            nominal = cal.index[cal.index.day == day]
            shifted = work[work.searchsorted(nominal, side=side) + offset]
            cal[f"{rule}_{day}"] = cal.index.isin(shifted)
    return cal


def _bounded(base, reference, share=.5, cap=.05, down_only=False):
    diff = (reference - base) * share
    return base + diff.clip(lower=-cap * base, upper=0 if down_only else cap * base)


def _consensus(history, dates, cal, weekday):
    # Normalize each training row by its own trailing level, never by its target month.
    index = history.index.append(dates)
    flags = ["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday",
             "holiday_end", "recovery", "quarter_end"]
    x = np.column_stack([np.eye(7)[index.weekday], np.eye(31)[index.day - 1],
                         cal.loc[index, flags].to_numpy(float)])
    level = history.shift().rolling(28).median()
    y = (history / level).iloc[28:]
    members = [weekday.to_numpy()]
    for model in (Ridge(alpha=5), ExtraTreesRegressor(n_estimators=96, min_samples_leaf=6,
                                                       random_state=37, n_jobs=1)):
        model.fit(x[28:len(history)], y.to_numpy())
        members.append(model.predict(x[len(history):]) * history.tail(28).median().to_numpy())
    return np.stack(members)


def payday_forecasts(history, purchase, cal):
    """Learn payday multipliers from completed events relative to same-weekday history."""
    if history.index.max() >= purchase.index.min():
        raise ValueError("Payday calibration requires strictly prior observations")
    past, future = cal.loc[history.index], cal.loc[purchase.index]
    ordinary = past.ordinary | past.is_regular_weekend
    forecasts = {}
    # Estimate each payday effect against its own preceding same-weekday comparison.
    matched = history.purchase.where(ordinary).groupby(history.index.weekday).transform(
        lambda series: series.shift().rolling(6, min_periods=3).median())
    relative = history.purchase / matched - 1
    for rule in ("pay_early", "pay_late"):
        joint = purchase.copy()
        for day in (15, 20, 25):
            name = f"{rule}_{day}"
            samples = relative.loc[past[name]].dropna()
            shift = np.clip(.5 * samples.median(), -.05, .05) if len(samples) >= 3 else 0.
            single = purchase.where(~future[name], purchase * (1 + shift))
            forecasts[name] = single
            joint = joint.where(~future[name], single)
        forecasts[rule] = joint
    return forecasts


def variants(history, base):
    """Return individual interventions. Reject overlapping history, even if unobserved."""
    dates = base.index
    if (not isinstance(dates, pd.DatetimeIndex) or not isinstance(history.index, pd.DatetimeIndex)
            or len(history) < 120 or len(base) != 30
            or not dates.equals(pd.date_range(dates[0], periods=30))
            or not history.index.equals(pd.date_range(end=dates[0] - pd.Timedelta(days=1),
                                                       periods=len(history)))):
        raise ValueError("Expected a continuous history ending before the 30-day horizon")
    for frame in (history, base):
        if (list(frame) != TARGETS or not np.isfinite(frame).all().all()
                or frame.le(0).any().any()):
            raise ValueError("Expected positive finite purchase and redeem amounts")
    if not np.equal(base, np.rint(base)).all().all():
        raise ValueError("Baseline must be in whole cents")

    base = base.astype(float)
    cal = event_calendar()
    past, future = cal.loc[history.index], cal.loc[dates]
    ordinary = past.ordinary | past.is_regular_weekend
    clean = history.loc[ordinary]
    grouped = clean.groupby(clean.index.weekday)
    forecasts = {"baseline": base}
    for n in (4, 8, 12):
        donors = grouped.tail(n)
        weekday = donors.groupby(donors.index.weekday).median().loc[dates.weekday].set_axis(dates)
        weekend = _bounded(base, weekday, down_only=True)
        forecasts[f"weekend_{n}"] = weekend.where(future.is_regular_weekend, base, axis=0)
        if n == 8:
            reference = weekday
    forecasts["weekend_flat"] = (.95 * base).where(future.is_regular_weekend, base, axis=0)
    for target in TARGETS:
        single = base.copy()
        single[target] = forecasts[PRIMARY][target]
        forecasts["weekend_" + target] = single

    for day in (24, 25, 26):
        pred = base.copy()
        mask = future.ordinary & (dates.day == day)
        pred["purchase"] = base.purchase.where(~mask, _bounded(
            base.purchase, reference.purchase, down_only=True))
        forecasts[f"workday_{day}"] = pred
    forecasts["flat_25"] = base.assign(purchase=base.purchase.where(dates.day != 25, .95 * base.purchase))

    # Estimate the position of a makeup day between weekend and workday levels.
    # Use paired historical anchors from before each event to absorb changes in scale.
    weights = []
    for date in past.index[past.is_makeup_workday]:
        prior = history.index < date
        rest = history.loc[prior & past.is_regular_weekend].tail(8)
        work = history.loc[prior & past.ordinary].tail(20)
        gap = work.median() - rest.median()
        if len(rest) == 8 and len(work) == 20:
            weights.append(((history.loc[date] - rest.median()) / gap.where(
                gap.abs() > .1 * rest.median())).clip(0, 1))
    weight = pd.DataFrame(weights, columns=TARGETS).median().fillna(.5)
    rest = history.loc[past.is_regular_weekend].tail(8).median()
    work = history.loc[past.ordinary].tail(20).median()
    makeup = _bounded(base, rest + weight * (work - rest), cap=.10)
    forecasts["makeup"] = makeup.where(future.is_makeup_workday, base, axis=0)

    # Event ratios use pre-event levels. Shrink sparse events toward the existing forecast.
    ratios = history / history.shift().rolling(28).median()
    level = history.tail(28).median()
    for name in ("holiday_end", "recovery", "quarter_end"):
        samples = ratios.loc[past[name]].dropna()
        adjusted = _bounded(base, level * samples.median(), share=len(samples) / (len(samples) + 6))
        forecasts[name] = adjusted.where(future[name], base, axis=0) if len(samples) else base.copy()

    for name, prediction in payday_forecasts(history, base.purchase, cal).items():
        forecasts[name] = base.assign(purchase=prediction)

    bank = _consensus(history, dates, cal, reference)
    gap = bank / base.to_numpy() - 1
    agree = (gap > .05).all(axis=0) | (gap < -.05).all(axis=0)
    safe = ~(future.is_holiday | future.is_makeup_workday | future.is_pre_holiday | future.is_post_holiday)
    center = pd.DataFrame(np.median(bank, axis=0), index=dates, columns=TARGETS)
    move = _bounded(base, center, share=.2, cap=.03)
    forecasts["disagreement"] = move.where(agree & safe.to_numpy()[:, None], base)
    return {name: pred.round().astype("int64") for name, pred in forecasts.items()}


def combine(forecasts, selected):
    base = forecasts["baseline"]
    result = base.copy()
    for name in ELIGIBLE:
        if name in selected:
            result = result.where(result.ne(base), forecasts[name])
    return result
