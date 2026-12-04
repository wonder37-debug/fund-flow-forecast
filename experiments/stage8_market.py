"""Test only forward-dated IPO postponement notices known at each forecast origin."""

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import OUT as BASE_DIR, ROOT, TARGETS, WINDOWS
from experiments.stage8_holding import OUT


# The pilot represents long-notice postponements only, not an exhaustive IPO calendar.
NOTICES = [
    (
        '北特',
        '2014-06-18',
        '2014-07-10',
        'https://epaper.stcn.com/paper/zqsb/page/1/2014-06/18/A017/20140618A017_pdf.pdf',
    ),
    (
        '长白山',
        '2014-07-22',
        '2014-08-13',
        'https://static.cninfo.com.cn/finalpage/2014-07-22/1200070161.pdf',
    ),
    (
        '会稽山',
        '2014-07-23',
        '2014-08-14',
        'https://epaper.stcn.com/paper/zqsb/page/1/2014-07/23/A025/20140723A025_pdf.pdf',
    ),
    ('华懋', '2014-08-27', '2014-09-18', 'https://static.cninfo.com.cn/finalpage/2014-08-27/1200175619.PDF'),
]


def timetable():
    info = pd.DataFrame(NOTICES, columns=['issuer', 'announced', 'subscription', 'source'])
    for col in ['announced', 'subscription']:
        info[col] = pd.to_datetime(info[col])
    # T+3 trading days: these four Wednesday/Thursday issues span only ordinary weeks.
    info['refund'] = info.subscription + pd.offsets.BDay(3)
    return info


def normal(history, dates, channel):
    sample = history[channel].tail(42)
    return sample.groupby(sample.index.weekday).median().loc[dates.weekday].to_numpy()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    daily = (
        pd.read_parquet(
            ROOT / 'data/processed/daily.parquet', filters=[('report_date', '<', pd.Timestamp('2014-09-01'))]
        )
        .set_index('report_date')
        .sort_index()
    )
    base = pd.read_csv(BASE_DIR / 'baseline.csv', parse_dates=['date'])
    info = timetable()
    info.to_csv(OUT / 'ipo_notices.csv', index=False)
    events, outputs, logs = [], [], []
    for event in info.itertuples(index=False):
        for side, channel in [('subscription', 'transfer_amt'), ('refund', 'direct_purchase_amt')]:
            day = getattr(event, side)
            hist = daily[daily.index < event.announced]
            for lag in [0, 7]:
                d = day + pd.Timedelta(days=lag)
                if d <= daily.index.max():
                    for c in [channel, 'consume_amt']:
                        typical = normal(hist, pd.DatetimeIndex([d]), c)[0]
                        events.append(
                            dict(
                                issuer=event.issuer,
                                side=side,
                                date=d,
                                channel=c,
                                lag=lag,
                                excess=daily.at[d, c] / typical - 1,
                            )
                        )
    events = pd.DataFrame(events)
    events.to_csv(OUT / 'ipo_event_controls.csv', index=False)
    for fold, (family, dates) in WINDOWS.items():
        start = dates[0]
        parent = base[base.fold == fold].set_index('date').loc[dates, TARGETS].to_numpy()
        for lag in (0, 7):
            pred = parent.copy()
            for side, channel, j in [
                ('subscription', 'transfer_amt', 1),
                ('refund', 'direct_purchase_amt', 0),
            ]:
                past = events[
                    (events.date < start)
                    & (events.channel == channel)
                    & (events.side == side)
                    & (events.lag == lag)
                ]
                effect = max(0, past.excess.median()) if len(past) else 0.0
                valid = info.loc[info.announced < start, side] + pd.Timedelta(days=lag)
                mask = dates.isin(valid)
                pred[mask, j] += effect * normal(daily[daily.index < start], dates[mask], channel)
            name = 'notice' if lag == 0 else 'placebo_week'
            outputs.append(pd.DataFrame(pred, index=dates, columns=TARGETS).assign(fold=fold, model=name))
            if family != 'deploy':
                actual = daily.loc[dates, TARGETS].to_numpy()
                logs.append(
                    dict(
                        fold=fold,
                        model=name,
                        delta_cliff=summarize_fold(actual, pred)['cliff']
                        - summarize_fold(actual, parent)['cliff'],
                        **summarize_fold(actual, pred),
                    )
                )
    pd.concat(outputs).rename_axis('date').to_csv(OUT / 'ipo_daily.csv')
    pd.DataFrame(logs).to_csv(OUT / 'ipo_folds.csv', index=False)


if __name__ == '__main__':
    run()
