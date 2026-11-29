"""Bounded level, calendar and channel variants for the Stage 3.5 experiments."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from experiments.stage35_diagnostics import _level_prediction, _month_shape
from src.features.calendar import build_calendar
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS


SHIFT_FRACTION = 0.05
EVENT_SHRINK = 0.45
LEVEL_SHORT_SHARE = 0.25


def shift_transfer(amounts: np.ndarray, dates: pd.DatetimeIndex, anchors, *, fraction: float) -> np.ndarray:
    """Shift a fraction of the next two represented dates into the anchor."""
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Transfer share must be between zero and one")
    result = np.array(amounts, dtype=float, copy=True)
    if result.shape != (len(dates),) or not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("Transfer forecasts must provide one nonnegative finite amount per day")
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Transfer forecast dates must be ordered and unique")
    for anchor in anchors:
        if anchor not in dates:
            continue
        index = dates.get_loc(anchor)
        following = (dates > anchor) & (dates <= anchor + pd.Timedelta(days=2))
        moved = result[following] * fraction
        result[following] -= moved
        result[index] += moved.sum()
    return result


def makeup_anchors(dates: pd.DatetimeIndex, *, post_control: bool = False) -> pd.DatetimeIndex:
    calendar = build_calendar(dates[0], dates[-1])
    sunday = calendar["is_makeup_workday"] & calendar["weekday"].eq(6)
    use = calendar["is_post_holiday"] if post_control else calendar["is_pre_holiday"]
    return pd.DatetimeIndex(calendar.loc[sunday & use, DATE_COLUMN])


def _recent_ew_level(history, future, target, base):
    values = history.tail(84).set_index(DATE_COLUMN)[target].astype(float)
    calendar = build_calendar(values.index[0], values.index[-1]).set_index(DATE_COLUMN)
    # Work with full-week phase and drop unusual days when estimating the current scale.
    week = pd.Series(np.arange(len(values)) // 7, index=values.index)
    relative = values / values.groupby(week).transform("median").clip(lower=1.0)
    normal = ~(calendar["is_holiday"] | calendar["is_makeup_workday"])
    phase = relative[normal].groupby(relative[normal].index.dayofweek).median()
    clean = normal & values.gt(0)
    past_shape = phase.reindex(values.index.dayofweek, fill_value=1.0).to_numpy()
    future_shape = phase.reindex(future[DATE_COLUMN].dt.dayofweek, fill_value=1.0).to_numpy()
    if not clean.any() or (past_shape[clean] <= 0).any() or (future_shape <= 0).any():
        return base
    deseasonalized = values[clean].to_numpy() / past_shape[clean]
    age = (values.index[-1] - values.index[clean]).days.to_numpy()
    weights = np.exp2(-age / 28)
    center = np.median(deseasonalized)
    return np.average(np.clip(deseasonalized, center * 0.65, center * 1.5), weights=weights) * future_shape


def _calendar_basis(dates: pd.DatetimeIndex, mode: str) -> np.ndarray:
    if mode == "buckets":
        return np.column_stack((dates.day <= 3, dates.day <= 9, dates.days_in_month - dates.day <= 2, dates.day >= 20))
    phase = 2 * np.pi * (dates.day - 1) / dates.days_in_month
    return np.column_stack((np.sin(phase), np.cos(phase)))


def _smooth_month(history, dates, target, mode):
    amounts = history.set_index(DATE_COLUMN)[target].astype(float)
    calendar = build_calendar(amounts.index[0], amounts.index[-1]).set_index(DATE_COLUMN)
    clean = ~(calendar["is_holiday"] | calendar["is_makeup_workday"] | calendar["shopping_event"].notna())
    regular = amounts[clean & amounts.gt(0)]
    weekly = regular.groupby(regular.index.dayofweek)
    recent = weekly.transform(lambda s: s.shift().rolling(6, min_periods=3).median())
    relative = np.log((regular / recent).dropna()).tail(168).clip(-0.55, 0.55)
    if len(relative) < 20:
        return np.ones(len(dates))
    learner = Ridge(alpha=12.0).fit(_calendar_basis(relative.index, mode), relative)
    return np.exp(learner.predict(_calendar_basis(dates, mode))).clip(0.85, 1.18)


def _same_total(amounts, factors):
    adjusted = amounts * factors
    return adjusted * (amounts.sum() / adjusted.sum()) if adjusted.sum() > 0 else adjusted


def _holiday_groups():
    calendar = build_calendar("2013-07-01", "2014-10-07")
    starts = calendar.loc[
        calendar["weekday"].eq(5) & calendar["is_holiday"] & calendar["days_since_holiday"].eq(0)
        & ~calendar["is_holiday"].shift(1, fill_value=False)
        & calendar["is_holiday"].shift(-1, fill_value=False)
        & calendar["is_holiday"].shift(-2, fill_value=False)
        & ~calendar["is_holiday"].shift(-3, fill_value=False), DATE_COLUMN
    ]
    return [pd.date_range(start, periods=4) for start in starts]


def _isomorphic_prediction(history, dates, direct, adjusted, target):
    values = history.set_index(DATE_COLUMN)[target]
    groups = _holiday_groups()
    result = adjusted.copy()
    for group in groups:
        affected = dates.isin(group)
        if not affected.any():
            continue
        references = []
        for previous in groups:
            if previous[-1] >= group[0] or previous[-1] > values.index[-1]:
                continue
            before = history.loc[history[DATE_COLUMN].lt(previous[0])]
            ordinary = _level_prediction(before, pd.DataFrame({DATE_COLUMN: previous}), target, 84)
            references.append(values.loc[previous].to_numpy() / np.maximum(ordinary, 1.0))
        if references:
            analog = np.clip(np.median(references, axis=0), 0.55, 1.45)
            offsets = group.get_indexer(dates[affected])
            result[affected] = (1 - EVENT_SHRINK) * adjusted[affected] + EVENT_SHRINK * direct[affected] * analog[offsets]
    return result


def statistical_variants(history, dates, route, cal_workday, b5):
    """Fix the Stage 3 purchase forecast while comparing redemption mechanisms."""
    future = pd.DataFrame({DATE_COLUMN: dates})
    target = "redeem"
    ratios = cal_workday[target].to_numpy() / np.maximum(b5, 1.0)
    direct = _level_prediction(history, future, target, 84)
    short = _level_prediction(history, future, target, 28)
    robust = direct * ratios
    blend = (direct * (1 - LEVEL_SHORT_SHARE) + short * LEVEL_SHORT_SHARE) * ratios
    ewma = _recent_ew_level(history, future, target, direct) * ratios
    consume = _level_prediction(history, future, "consume_amt", 28)
    transfer = _level_prediction(history, future, "transfer_amt", 84)
    channels = (consume + transfer) * ratios
    # Use channel share to redistribute only modeled transfer within the direct forecast.
    modeled_transfer = robust * transfer / np.maximum(consume + transfer, 1.0)
    shifted = shift_transfer(modeled_transfer, dates, makeup_anchors(dates), fraction=SHIFT_FRACTION)
    isomorphic = _isomorphic_prediction(history, dates, direct, robust, target)
    raw_month = _month_shape(history, dates, history[DATE_COLUMN].iat[-1])
    variants = {
        "robust84": robust,
        "robust84_28": blend,
        "ewma28": ewma,
        "split84": channels,
        "robust84_month_days": _same_total(robust, raw_month),
        "robust84_month_buckets": _same_total(robust, _smooth_month(history, dates, target, "buckets")),
        "robust84_month_fourier": _same_total(robust, _smooth_month(history, dates, target, "fourier")),
        "robust84_isomorphic": isomorphic,
        "robust84_shift": robust + shifted - modeled_transfer,
        "split84_shift": consume * ratios + shift_transfer(transfer * ratios, dates, makeup_anchors(dates),
                                                             fraction=SHIFT_FRACTION),
    }
    return {name: route.assign(redeem=amounts) for name, amounts in variants.items()}


def with_redeem(purchase, redeem):
    result = purchase.copy()
    if not result[DATE_COLUMN].equals(redeem[DATE_COLUMN]):
        raise ValueError("Forecast dates must be aligned before combining targets")
    result["redeem"] = redeem["redeem"]
    return result


def blended(first, second, share: float):
    result = with_redeem(first, second)
    for target in TARGET_COLUMNS:
        result[target] = (1 - share) * first[target] + share * second[target]
    return result


def ordinary_redeem_blend(base, alternative, ordinary, *, normalize: bool, share: float = 0.5):
    """Blend redemption on ordinary days, optionally conserving their predicted total."""
    alternative = with_redeem(base, alternative)["redeem"].to_numpy()
    reference = base["redeem"].to_numpy()
    mask = np.asarray(ordinary, dtype=bool)
    if mask.shape != reference.shape or not 0 <= share <= 1:
        raise ValueError("Provide an aligned ordinary-day mask and a valid share")
    member = alternative[mask]
    if normalize:
        member = member * (reference[mask].sum() / member.sum()) if member.sum() > 0 else reference[mask]
    result = reference.copy()
    result[mask] = (1 - share) * reference[mask] + share * member
    return base.assign(redeem=result)
