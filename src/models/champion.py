"""Independent statistical baseline inspired by the Tianchi champion slides."""
from dataclasses import dataclass
from functools import lru_cache
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL

from src.data.champion import business_features
from src.features.calendar import build_calendar


@dataclass(frozen=True)
class ChampionBaseline:
    split: bool = True
    grouped: bool = True
    clean: bool = True
    per_capita: bool = True
    stable: bool = True
    arima: bool = True
    week: bool = True
    month: bool = True
    align: bool = True
    holiday: bool = True
    national: bool = True
    long_holiday_target: str = "national_day"
    business_scale: bool = False

    def predict(self, panel, dates):
        cutoff = panel.index.get_level_values("report_date").max()
        if not dates.equals(pd.date_range(cutoff + pd.Timedelta(days=1), periods=len(dates))) or dates.empty:
            raise ValueError("Forecast dates must immediately follow cutoff")
        if set(panel.index.get_level_values("segment")) != ({"small", "large"} if self.grouped else {"all"}):
            raise ValueError("Panel segmentation must match model")
        cov = business_features(panel)
        hist_dates = panel.index.get_level_values("report_date").unique().sort_values()
        calendar = build_calendar(hist_dates[0], dates[-1]).set_index("report_date")
        cal, future = calendar.loc[hist_dates], calendar.loc[dates]
        parts = []
        for segment, hist in panel.groupby(level="segment"):
            hist = hist.droplevel("segment")
            counts = forecast_users(hist.users, dates)
            targets = ["purchase", "consume", "transfer"] if self.split else ["purchase", "redeem"]
            for target in targets:
                y = hist[target].astype(float)
                if self.per_capita:
                    y = y.div(hist.users.replace(0, np.nan)).fillna(0)
                frame = forecast_series(y, cal, future, self)
                frame["users"] = counts
                frame["amount"] = frame.level * frame.factor
                if self.per_capita:
                    frame["amount"] *= counts
                if self.business_scale:
                    row = cov.loc[segment]
                    # Per-user balance is a proxy for near-term funding capacity.
                    recent = row.balance_mean7 / max(row.users_mean7, 1)
                    base = row.balance_mean28 / max(row.users_mean28, 1)
                    frame["amount"] *= np.clip(recent / base, .8, 1.2) if base else 1.
                parts.append(frame.assign(segment=segment, target=target))
        detail = pd.concat(parts).rename_axis("report_date")
        totals = detail.groupby(["report_date", "target"]).amount.sum().unstack()
        if self.split:
            totals["redeem"] = totals.consume + totals.transfer
        return totals[["purchase", "redeem"]], detail


def forecast_users(users, dates):
    x = users.iloc[-28:].to_numpy()
    if len(x) < 2:
        raise ValueError("At least two user counts required")
    line = np.polyfit(np.arange(len(x)), x, 1)
    return np.maximum(0, np.polyval(line, np.arange(len(x), len(x) + len(dates))))


@lru_cache(maxsize=2048)
def auto_level(values, steps):
    # Scale before fitting to keep likelihood optimization well conditioned.
    if len(values) < 5 or np.ptp(values) == 0:
        return np.repeat(values[-1], steps), "last_month_fallback"
    scale = max(np.mean(values), 1.)
    x = np.asarray(values) / scale
    best = np.inf
    winner = None
    for p, d, q in [(0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1)]:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            try:
                fit = ARIMA(x, order=(p, d, q)).fit()
            except (ValueError, np.linalg.LinAlgError):
                continue
        if not fit.mle_retvals.get("converged", False):
            continue
        # Compare on the same observations despite integration initialization.
        ll = fit.filter_results.llf_obs[1:].sum()
        k, n = len(fit.params), len(x) - 1
        if n <= k + 1:
            continue
        score = -2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1)
        forecast = np.asarray(fit.forecast(steps)) * scale
        if score < best and np.isfinite(forecast).all() and (forecast >= 0).all():
            best, winner = score, (forecast, f"{p},{d},{q}")
    return winner if winner is not None else (np.repeat(values[-1], steps), "last_month_fallback")


def month_blocks(y):
    return [block for _, block in y.groupby(y.index.to_period("M"))
            if len(block) == block.index[0].days_in_month]


def aligned_month(block, align):
    values = block.iloc[:30].to_numpy(copy=True)
    if align and len(block) == 31:
        values[-1] = block.iloc[-2:].mean()
    return values


def cycles(log_y, model):
    sample = log_y.iloc[-153:] if model.stable else log_y
    week = np.zeros(7)
    if model.week and len(sample) >= 14:
        s = STL(sample, period=7, robust=True).fit().seasonal
        week = s.groupby(s.index.weekday).mean().reindex(range(7)).to_numpy()
    deseason = log_y - week[log_y.index.weekday]
    blocks = [b for b in month_blocks(deseason) if b.index[0].month != 2]
    if model.stable:
        blocks = blocks[-5:]
    month = np.zeros(30)
    if model.month and len(blocks) >= 2:
        # Average day 30 and 31 in amount space before returning to log-STL.
        values = np.concatenate([np.log(aligned_month(np.exp(b), model.align)) for b in blocks])
        season = STL(values, period=30, robust=True).fit().seasonal
        month = season.reshape(-1, 30).mean(axis=0)
    return week, month


def shape(cycles_, dates):
    week, month = cycles_
    return np.exp(week[dates.weekday] + month[np.minimum(dates.day, 30) - 1])


def short_holiday(cal, donors):
    names = ["qingming", "dragon_boat"]
    return cal.holiday.isin(names if donors else names + ["mid_autumn", "labor_day"])


def forecast_series(y, cal, future, model):
    dates = future.index
    blocks = month_blocks(y)
    if not blocks:
        raise ValueError("A complete month is required")
    last = blocks[-1].index[-1].to_period("M")
    offsets = np.array([m.ordinal - last.ordinal for m in dates.to_period("M")])
    if model.arima:
        levels, order = auto_level(tuple(float(b.mean()) for b in blocks), int(offsets.max()))
        level = levels[offsets - 1]
    else:
        level, order = y.tail(28).mean(), "recent28"
    logged = np.log(y.clip(lower=1))
    first = cycles(logged, model)
    fitted = shape(first, y.index)
    # Local baseline removes growth when transferring residuals from earlier regimes.
    neutral = (y / fitted).rolling(29, center=True, min_periods=1).median().clip(lower=1)
    residual = y / (neutral * fitted)
    event = pd.Series(1., index=y.index)
    future_event = pd.Series(1., index=dates)
    if model.holiday:
        donors = residual[short_holiday(cal, True)]
        if len(donors):
            ratio = np.clip((donors.sum() + 3) / (len(donors) + 3), .5, 1.5)
            event.loc[short_holiday(cal, False)] = ratio
            future_event.loc[short_holiday(future, False)] = ratio
    final = cycles(logged - np.log(event), model) if (event != 1).any() else first
    period = shape(final, dates)
    # Normalize over each whole target calendar month, including when forecasting only a slice.
    for m in dates.to_period("M").unique():
        period[dates.to_period("M") == m] /= shape(final, pd.date_range(m.start_time, m.end_time)).mean()
    factor = period * future_event
    if model.national:
        for lead in range(1, 7):
            past = cal.next_holiday.isin(["national_day", "spring_festival"]) & cal.days_to_holiday.eq(lead)
            mask = future.next_holiday.eq(model.long_holiday_target) & future.days_to_holiday.eq(lead)
            if past.any() and mask.any():
                # The slide's bigfeast is a stand-alone factor relative to level.
                observed = (y / neutral)[past]
                big = np.clip((observed.sum() + 1) / (len(observed) + 1), .5, 1.5)
                normal = factor.loc[mask]
                factor.loc[mask] = np.maximum(0, np.where(big < normal, normal + big - 1, big))
    return pd.DataFrame(dict(level=level, arima_order=order, cycle=period,
                             holiday_factor=future_event, factor=factor), index=dates)
