"""Small-sample corrections to an as-of weekday cash-flow forecast."""
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.calendar import build_calendar

DAY = pd.Timedelta(days=1)
EVENT = ['holiday', 'before', 'after', 'makeup', 'month_end']
BUSINESS = ['reopening', 'last_workday', 'transfer_reopening']
GROUPS = ['ordinary', 'holiday', 'before', 'after', 'makeup', 'month_end']


def calendar_at(start, dates):
    origin = dates[0] - DAY
    cal = build_calendar(start, '2014-10-07').set_index('report_date')
    # The 2014 official schedule was issued on December 11. Use it from the next day.
    if origin < pd.Timestamp('2013-12-12'):
        cal = cal.loc[:'2013-12-31']
    if dates[-1] > cal.index[-1]:
        raise ValueError('Forecast extends beyond the announced calendar')
    holiday = cal.is_holiday
    frame = pd.DataFrame(index=cal.index)
    frame['holiday'] = holiday
    frame['before'] = ~holiday & (holiday.shift(-1, fill_value=False) | holiday.shift(-2, fill_value=False))
    frame['after'] = ~holiday & (holiday.shift(1, fill_value=False) | holiday.shift(2, fill_value=False))
    frame['makeup'] = cal.is_makeup_workday
    frame['month_end'] = (cal.index.days_in_month - cal.index.day) < 3
    last = cal[cal.is_workday].groupby(cal[cal.is_workday].index.to_period('M')).tail(1).index
    frame['last_workday'] = frame.index.isin(last)
    prev_work = cal.index.to_series().where(cal.is_workday).ffill().shift()
    frame['reopening'] = ((cal.index.to_series()-prev_work).dt.days.sub(1).clip(0, 7)
                          .where(cal.is_workday, 0).fillna(0))
    frame = frame.loc[dates].copy()
    frame['group'] = np.select([frame[c] for c in ['holiday','makeup','before','after','month_end']],
                               ['holiday','makeup','before','after','month_end'], default='ordinary')
    return frame


def design_at(past, dates, target, cfg):
    if past.empty or past.index[-1] != dates[0] - DAY:
        raise ValueError('History must end immediately before the horizon')
    recent = past.tail(cfg['seasonal_days'])
    if len(recent) != cfg['seasonal_days'] or (recent[target] <= 0).any():
        raise ValueError('Incomplete or nonpositive weekday anchor history')
    x = calendar_at('2013-07-01', dates)
    x['anchor'] = recent.groupby(recent.index.weekday)[target].mean().loc[dates.weekday].to_numpy()
    x['transfer_reopening'] = x.reopening * (recent.transfer_amt.sum() / recent.redeem.sum())
    return x


def training_rows(past, target, cfg):
    parts = []
    n = cfg['training_block']
    for start in pd.date_range(past.index[0]+cfg['seasonal_days']*DAY, past.index[-1], freq=f'{n}D'):
        dates = pd.date_range(start, min(start+(n-1)*DAY, past.index[-1]))
        x = design_at(past.loc[:start-DAY], dates, target, cfg)
        parts.append(x.assign(log_ratio=np.log(past.loc[dates, target] / x.anchor)))
    return pd.concat(parts).tail(cfg['training_lookback'])


def correction(train, test, cols, cfg, robust=False):
    fit = HuberRegressor(epsilon=cfg['huber_epsilon'], alpha=1, max_iter=500) if robust else Ridge(alpha=cfg['ridge_alpha'])
    fit = make_pipeline(StandardScaler(), fit).fit(train[cols].astype(float), train.log_ratio)
    return test.anchor.to_numpy() * np.exp(fit.predict(test[cols].astype(float)))


def forecasts(past, dates, target, cfg):
    train = training_rows(past, target, cfg)
    test = design_at(past, dates, target, cfg)
    all_cols = EVENT + BUSINESS
    pooled = correction(train, test, all_cols, cfg)
    split = pooled.copy()
    for ordinary in (False, True):
        tr = train[train.group.eq('ordinary') == ordinary]
        mask = test.group.eq('ordinary') == ordinary
        if len(tr) >= 14 and mask.any():
            split[mask] = correction(tr, test[mask], all_cols, cfg)
    forecasts = dict(weekday=test.anchor.to_numpy(), ridge_events=pooled,
                     ridge_flags=correction(train, test, EVENT, cfg),
                     ridge_business=correction(train, test, BUSINESS, cfg),
                     huber_events=correction(train, test, all_cols, cfg, robust=True),
                     split_events=split)
    if not all(np.isfinite(y).all() and (y > 0).all() for y in forecasts.values()):
        raise ValueError('Invalid residual forecast')
    return test, forecasts
