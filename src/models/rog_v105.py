"""Cutoff-safe reconstruction of the undocumented v40a ensemble base."""

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

from src.models.rog_v105_rules import TARGETS

LAGS = (1, 2, 3, 7, 14, 21, 28, 30, 35, 42)
WINDOWS = (3, 7, 14, 21, 30)
FIT_START = pd.Timestamp("2014-03-01")
MODEL_WEIGHTS = {"statistical": .80, "ridge": .05, "random_forest": .05,
                 "lightgbm": .05, "arima": .05}
UNIT = 100_000_000


def load_daily(raw: Path, end: pd.Timestamp) -> pd.DataFrame:
    """Aggregate raw transaction cents in bounded-memory chunks."""
    date_column = "report_date"
    raw_targets = {f"total_{target}_amt": target for target in TARGETS}
    columns = [date_column, *raw_targets]
    date_limit = int(end.strftime("%Y%m%d"))
    daily_groups = []
    for chunk in pd.read_csv(raw, usecols=columns, dtype="int64", chunksize=250_000):
        visible = chunk[chunk[date_column].le(date_limit)]
        if visible[list(raw_targets)].lt(0).any().any():
            raise ValueError("Historical transactions contain negative flow amounts")
        daily_groups.append(visible.groupby(date_column)[list(raw_targets)].sum())
    daily = pd.concat(daily_groups).groupby(level=0).sum().rename(columns=raw_targets)
    daily.index = pd.to_datetime(daily.index.astype(str), format="%Y%m%d")
    if daily.empty or not daily.index.equals(pd.date_range(daily.index[0], end, name=date_column)):
        raise ValueError("Raw transactions must cover every day through the requested cutoff")
    return daily


def _weekday_base(history, day, *, k=4):
    donors = history.loc[history.index.dayofweek == day.dayofweek]
    if len(donors) < k:
        return history.median()
    weights = .75 ** np.arange(k - 1, -1, -1)
    recent = np.average(donors.tail(k), axis=0, weights=weights)
    return .40 * recent + .60 * donors.median()


def _festival_factors(history, dates, calendar):
    factors = pd.DataFrame(1., index=dates, columns=TARGETS)
    events = calendar.loc[calendar.is_statutory_holiday & calendar.holiday.notna(), "holiday"]
    # v82 transfers a +/-4-day profile from the earlier occurrence of the same festival.
    for name in events.unique():
        anchors = events.index[events.eq(name)]
        first_days = anchors[(anchors.to_series().diff().dt.days != 1).to_numpy()]
        for anchor in first_days[(first_days >= dates[0] - pd.Timedelta(days=4))
                                 & (first_days <= dates[-1] + pd.Timedelta(days=4))]:
            past = first_days[first_days + pd.Timedelta(days=4) <= history.index[-1]]
            if not len(past):
                continue
            for offset in range(-4, 5):
                shift = pd.Timedelta(days=offset)
                day, donor = anchor + shift, past[-1] + shift
                if day not in dates or donor not in history.index:
                    continue
                prior = history.loc[history.index < donor]
                same = prior.loc[prior.index.dayofweek == donor.dayofweek].tail(4)
                level = (same if not same.empty else prior).median()
                if level.gt(0).all():
                    factors.loc[day] = (1 + .60 * (history.loc[donor] / level - 1)).clip(.75, 1.35)
    return factors


def _statistical(history, dates, calendar):
    weekday = pd.DataFrame([_weekday_base(history, day) for day in dates], index=dates)
    causal = pd.DataFrame([_weekday_base(history.iloc[:i], day)
                           for i, day in enumerate(history.index[1:], 1)], index=history.index[1:])
    ratios = (history.iloc[1:] / causal.where(causal.gt(0))).groupby(causal.index.day).median()
    dom = (1 + .40 * (ratios.reindex(dates.day).set_axis(dates) - 1)).fillna(1.)
    adjusted = weekday * dom * _festival_factors(history, dates, calendar)
    previous_month = history.index[-1].to_period("M")
    level = history.loc[history.index.to_period("M") == previous_month].mean()
    calibrated = adjusted * (.97 * level / adjusted.mean())
    return weekday, calibrated


def design_matrix(flows, calendar):
    """Features for date t use both targets only through t-1."""
    dates = flows.index
    known = calendar.loc[dates, ["weekday", "is_weekend", "is_holiday", "is_makeup_workday"]]
    known = known.astype(float).assign(
        dom=dates.day, month_start=dates.day <= 3, month_end=dates.day >= 25,
        weekday_sin=np.sin(2 * np.pi * dates.dayofweek / 7),
        weekday_cos=np.cos(2 * np.pi * dates.dayofweek / 7),
        day_index=(dates - pd.Timestamp("2013-07-01")).days,
    )
    features = {f"{target}_lag_{lag}": flows[target].shift(lag)
                for target in TARGETS for lag in LAGS}
    for target in TARGETS:
        prior = flows[target].shift(1)
        for window in WINDOWS:
            rolling = prior.rolling(window)
            features[f"{target}_mean_{window}"] = rolling.mean()
            features[f"{target}_median_{window}"] = rolling.median()
            features[f"{target}_std_{window}"] = rolling.std(ddof=0)
        features[f"{target}_trend"] = prior.rolling(7).mean() - prior.rolling(30).mean()
    return known.join(pd.DataFrame(features, index=dates)).astype(float)


def _regressor(member):
    if member == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10., solver="svd"))
    if member == "random_forest":
        return RandomForestRegressor(n_estimators=192, max_depth=5, min_samples_leaf=5,
                                     random_state=42, n_jobs=1)
    if member == "lightgbm":
        return LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=.05,
                             num_leaves=15, random_state=42, n_jobs=1, deterministic=True,
                             force_col_wise=True, verbosity=-1)
    raise ValueError(f"Unknown regressor: {member}")


def _recursive_predict(member, history, dates, design, calendar):
    models = {target: _regressor(member).fit(design, history.loc[design.index, target])
              for target in TARGETS}
    buffer = history.tail(max(LAGS)).reindex(history.tail(max(LAGS)).index.append(dates)).copy()
    for day in dates:
        features = design_matrix(buffer.loc[:day].tail(max(LAGS) + 1), calendar).loc[[day]]
        buffer.loc[day] = [max(0., models[target].predict(features)[0]) for target in TARGETS]
    return buffer.loc[dates] * UNIT


def fit_members(daily, dates, calendar):
    """Refit all members at the day before the horizon, ignoring any later observed rows."""
    cutoff = dates[0] - pd.Timedelta(days=1)
    history = daily.loc[:cutoff, list(TARGETS)].astype(float)
    if (len(history) < 90 or history.index[-1] != cutoff
            or not history.index.equals(pd.date_range(history.index[0], cutoff))
            or not np.isfinite(history).all().all() or history.le(0).any().any()):
        raise ValueError("Forecast needs at least 90 continuous days of positive history ending at cutoff")
    weekday, statistical = _statistical(history, dates, calendar)
    scaled = history / UNIT
    design = design_matrix(scaled, calendar).loc[FIT_START:].dropna()
    if len(design) < 30:
        raise ValueError("At least 30 full-feature training rows are required")
    members = {"weekday": weekday, "statistical": statistical}
    for name in ("ridge", "random_forest", "lightgbm"):
        members[name] = _recursive_predict(name, scaled, dates, design, calendar)

    arima = {}
    for target in TARGETS:
        series = scaled.loc[FIT_START:, target].asfreq("D")
        result = ARIMA(series, order=(1, 0, 0), seasonal_order=(1, 0, 0, 7)).fit(
            method_kwargs={"maxiter": 300},
        )
        if not result.mle_retvals["converged"]:
            raise RuntimeError(f"ARIMA failed to converge for {target} at {cutoff:%Y-%m-%d}")
        arima[target] = result.forecast(len(dates)).clip(lower=0) * UNIT
    members["arima"] = pd.DataFrame(arima, index=dates)
    return members


def blend(members, *, omit=None):
    if omit is not None and omit not in MODEL_WEIGHTS:
        raise ValueError(f"Unknown ensemble member: {omit}")
    weights = {name: weight for name, weight in MODEL_WEIGHTS.items() if name != omit}
    return sum(members[name] * weight for name, weight in weights.items()) / sum(weights.values())


def integer_cents(forecast):
    if not np.isfinite(forecast).all().all() or forecast.lt(0).any().any():
        raise ValueError("Forecast amounts must be finite and nonnegative")
    return np.rint(forecast).astype("int64")
