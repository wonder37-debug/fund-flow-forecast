"""Independent interventions on frozen CAHE forecasts. No public predictions enter this module."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.models.cahe_route_a import TARGETS, event_calendar, variants


def mature_errors(history, issued):
    """Each date contributes once, from its month-start forecast and after realization."""
    records = []
    for start, frame in issued.items():
        if start > history.index[-1]:
            continue
        if (start.day != 1 or not frame.index.equals(pd.date_range(start, periods=30))
                or list(frame) != TARGETS):
            raise ValueError("Expected 30-day monthly origins")
        available = frame.loc[:history.index[-1]]
        if not np.isfinite(available).all().all() or available.le(0).any().any():
            raise ValueError("Invalid issued forecast")
        records.append(history.loc[available.index] / available - 1)
    if not records:
        return history.iloc[:0]
    return pd.concat(records, verify_integrity=True).sort_index().clip(-.30, .30)


def _residual_features(cal):
    dates = cal.index
    flags = ["is_makeup_workday", "is_holiday", "is_pre_holiday", "is_post_holiday",
             "pay_late_15", "pay_late_20", "pay_late_25", "quarter_end"]
    return np.column_stack([np.eye(7)[dates.weekday], np.eye(31)[dates.day - 1],
                            cal[flags].to_numpy(dtype=float)])


def _residual_models(errors, base, cal):
    dates = base.index
    if len(errors) < 20:
        return {k: base.copy() for k in ("residual_ridge", "residual_dom", "residual_weekday")}
    train = cal.loc[errors.index]
    future = cal.loc[dates]
    ridge = Ridge(alpha=15).fit(_residual_features(train), errors)
    raw = ridge.predict(_residual_features(future))
    outputs = {"residual_ridge": base * (1 + np.clip(.35 * raw, -.04, .04))}
    for name, key, lookup in [("dom", errors.index.day, dates.day),
                              ("weekday", errors.index.weekday, dates.weekday)]:
        groups = errors.groupby(key)
        # Four neutral observations damp isolated spikes and unseen days.
        bias = groups.median() * (groups.count() / (groups.count() + 4))
        bias = bias.reindex(lookup).fillna(0.).set_axis(dates)
        outputs["residual_" + name] = base * (1 + bias.clip(-.04, .04))
    return outputs


def overlay(bank, *names):
    """Resolve overlapping dates independently by target, in declared priority order."""
    base = bank["baseline"]
    result = base.copy()
    for name in names:
        result = result.where(result.ne(base), bank[name])
    return result


def generate(history, base, issued):
    bank = variants(history, base)
    cal = event_calendar()
    dates = base.index
    future = cal.loc[dates]
    past = cal.loc[history.index]
    errors = mature_errors(history, issued)
    extra = _residual_models(errors, base, cal)
    # Robust local level, with no future observations or cross-day redistribution.
    normal = history.loc[past.ordinary | past.is_regular_weekend]
    recent = normal.groupby(normal.index.weekday).tail(8)
    weekday = recent.groupby(recent.index.weekday).median().loc[dates.weekday].set_axis(dates)
    anchor = base + (.25 * (weekday - base)).clip(-.05 * base, .05 * base)
    extra["weekday_anchor"] = anchor.where(future.ordinary, base, axis=0)
    extra["month_end"] = anchor.where(pd.Series(dates.days_in_month - dates.day < 2, index=dates),
                                     base, axis=0)
    # A learned alternative to the fixed 25th discount.
    extra["learned_25"] = base.assign(purchase=extra["residual_dom"].purchase.where(
        dates.day == 25, base.purchase))
    # Isolate pre-holiday working Sundays from ordinary weekends.
    rest = history.loc[past.is_regular_weekend].tail(8).median()
    end = future.holiday_end & ~future.is_weekend
    return_level = .75 * rest + .25 * history.loc[past.ordinary].tail(20).median()
    r = base.redeem
    half = r + (.5 * (return_level.redeem - r)).clip(-.08 * r, .08 * r)
    extra["holiday_return"] = base.assign(redeem=half.where(end, r))
    sunday = future.is_makeup_workday & (dates.weekday == 6)
    lower = base - (.5 * (base - rest)).clip(lower=0, upper=base * .10)
    extra["sunday_redeem"] = base.assign(redeem=lower.redeem.where(sunday, base.redeem))
    # Calendar hypotheses motivated by the comparison, applied in every historical fold.
    for day, target in [(11, "purchase"), (16, "purchase"), (24, "redeem"), (25, "redeem")]:
        key = "anchor_" + target + "_" + str(day)
        mask = future.ordinary & (dates.day == day)
        extra[key] = base.assign(**{target: anchor[target].where(mask, base[target])})
    for name, frame in list(extra.items()):
        bank[name] = frame.round().astype("int64")
    for name in ("holiday_end", "makeup", "quarter_end", "month_end", "residual_dom",
                 "residual_ridge", "residual_weekday", "weekday_anchor"):
        for target in TARGETS:
            bank[f"{name}_{target}"] = base.assign(**{target: bank[name][target]})

    # Paydays already falling on workdays are distinct from shifted ones.
    bank["pay_regular_15"] = bank["pay_late_15"].where(dates.to_series().dt.day.eq(15), base, axis=0)
    bank["pay_15_20"] = overlay(bank, "pay_late_15", "pay_late_20")
    bank["weekend_25"] = overlay(bank, "weekend_purchase", "flat_25")
    bank["salary_25"] = overlay(bank, "flat_25", "pay_15_20")
    bank["calendar_mix"] = overlay(bank, "flat_25", "pay_15_20", "weekend_purchase")
    bank["pay15_25"] = overlay(bank, "flat_25", "pay_late_15")
    bank["rest_and_salary"] = overlay(bank, "pay15_25", "weekend_purchase")
    bank["holiday_pair"] = overlay(bank, "holiday_end", "recovery")
    bank["special_redeem"] = overlay(bank, "sunday_redeem", "holiday_end_redeem")
    bank["calendar_redeem"] = overlay(bank, "sunday_redeem", "holiday_return")
    bank["joint_events"] = overlay(bank, "flat_25", "calendar_redeem")
    bank["joint_learned"] = overlay(bank, "learned_25", "calendar_redeem")
    return bank, len(errors)
