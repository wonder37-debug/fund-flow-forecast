"""Causal reconstruction of the champion's multiplicative STL method."""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL


def active_cohorts(raw, cutoff, threshold, columns):
    """Use user maximum redemption observed by cutoff, with no future membership."""
    limit = int(cutoff.strftime("%Y%m%d"))
    history = raw.loc[raw.report_date.le(limit)].copy()
    users = history.groupby("user_id", sort=False)
    max_redeem = users[columns[1]].max()
    history["large_user"] = history.user_id.map(max_redeem.ge(threshold))
    totals = history.groupby(["large_user", "report_date"], sort=True)[list(columns)].sum()
    first = history.loc[history.active].groupby(["large_user", "user_id"], sort=False).report_date.min()
    counts = first.groupby(level=0).value_counts().sort_index()
    dates = pd.date_range(pd.to_datetime(str(history.report_date.min())), cutoff)
    codes = dates.strftime("%Y%m%d").astype(int)
    groups = {}
    for large in (False, True):
        amounts = totals.loc[large].reindex(codes, fill_value=0)
        amounts.index = dates
        exposure = counts.loc[large].reindex(codes, fill_value=0).cumsum()
        amounts["exposure"] = exposure.to_numpy()
        groups[large] = amounts
    return groups


def _phase(values, keys, future_keys, recent):
    seasonal = pd.Series(np.asarray(values)[-recent:]).groupby(np.asarray(keys)[-recent:]).median()
    return np.asarray(pd.Series(future_keys).map(seasonal).fillna(0), float)


def _holiday_groups(calendar):
    weekend = calendar.is_weekend
    return pd.Series(np.select(
        [calendar.is_holiday & weekend, calendar.is_holiday, calendar.is_makeup_workday,
         calendar.is_pre_holiday & ~weekend, calendar.is_post_holiday & ~weekend],
        ["holiday_weekend", "holiday_weekday", "makeup", "preholiday", "postholiday"],
        default="ordinary"), index=calendar.index)


def stl_forecast(series, dates, calendar, *, matched_start, weekly_days, level_days, level_mode,
                 use_month=True, holiday_adjust=True):
    """Estimate a stable level, seasonal shape and holiday factors from observed dates."""
    if not series.index.is_monotonic_increasing or series.index[-1] >= dates[0]:
        raise ValueError("STL may only fit dates before the forecast")
    observed = series.loc[series.gt(0)]
    if len(observed) < 28 or not observed.index.equals(pd.date_range(observed.index[0], observed.index[-1])):
        raise ValueError("STL requires a consecutive positive history of at least 28 days")
    dates_all = observed.index.append(dates)
    logs = np.log(observed.to_numpy(dtype=float))
    groups = _holiday_groups(calendar.loc[dates_all])
    month_train = observed.index >= pd.Timestamp(matched_start)
    month_count = int(month_train.sum())
    day_of_month = np.minimum(dates_all.day.to_numpy(), 30)
    dow = dates_all.dayofweek.to_numpy()

    def decompose(data):
        weekly = STL(data, period=7, seasonal=13, robust=True).fit()
        weekly_fit = np.asarray(weekly.seasonal)
        month_fit = np.zeros_like(data)
        if use_month and month_count >= 60:
            monthly = STL((data - weekly_fit)[month_train], period=30, seasonal=13, robust=True).fit()
            month_fit[month_train] = monthly.seasonal
        return weekly_fit, month_fit

    weekly_fit, month_fit = decompose(logs)
    residual = logs - weekly_fit - month_fit
    # Remove the local trend before learning historical holiday/bridge adjustments.
    smooth = pd.Series(residual, index=observed.index).rolling(21, center=True, min_periods=7).median()
    deviation = pd.Series(residual, index=observed.index) - smooth
    ordinary = groups.loc[observed.index].eq("ordinary")
    deviations = deviation.loc[month_train & ~ordinary.to_numpy()].dropna()
    factors = {}
    if holiday_adjust:
        for key, donors in deviations.groupby(groups.loc[deviations.index]):
            # Shrink rare categories. There is no tuning against competition feedback.
            factors[key] = float(donors.median() * len(donors) / (len(donors) + 2))
    adjustments = groups.map(factors).fillna(0)
    clean = logs - adjustments.loc[observed.index].to_numpy()
    weekly_fit, month_fit = decompose(clean)

    train_week = _phase(weekly_fit, dow[:len(logs)], dow[:len(logs)], weekly_days)
    future_week = _phase(weekly_fit, dow[:len(logs)], dow[len(logs):], weekly_days)
    train_month, future_month = np.zeros_like(logs), np.zeros(len(dates))
    if use_month and month_count >= 60:
        train_month = _phase(month_fit[month_train], day_of_month[:len(logs)][month_train],
                             day_of_month[:len(logs)], month_count)
        future_month = _phase(month_fit[month_train], day_of_month[:len(logs)][month_train],
                              day_of_month[len(logs):], month_count)
    shape = np.exp(future_week + future_month)
    level_history = np.exp(clean - train_week - train_month)
    level_window = observed.index.to_period("M") == observed.index[-1].to_period("M")
    if level_mode == "previous_month":
        # One-step ARIMA(0,1,0) of monthly deseasonalized means is the last mean.
        level = level_history[level_window].mean()
    elif level_mode == "recent":
        level = np.median(level_history[-level_days:])
    else:
        raise ValueError(f"Unknown STL level mode {level_mode}")
    forecast = level * (shape / shape[:30].mean()) * np.exp(adjustments.loc[dates].to_numpy())
    details = {"status": "ok", "n": len(observed),
               "train_start": str(observed.index[0].date()), "level": float(level), "level_mode": level_mode,
               "month_stl_days": month_count if use_month and month_count >= 60 else 0,
               "holiday_log_factors": factors, "holiday_donors": deviations.groupby(
                   groups.loc[deviations.index]).size().to_dict()}
    return forecast, details


def project_exposure(exposure, steps, lookback):
    """Extrapolate cumulative active users from past acquisition only."""
    last = exposure.iloc[-lookback:].to_numpy(dtype=float)
    t = np.arange(len(last), dtype=float)
    slope = max(0., float(np.polyfit(t, last, 1)[0]))
    return last[-1] + slope * np.arange(1, steps + 1)
