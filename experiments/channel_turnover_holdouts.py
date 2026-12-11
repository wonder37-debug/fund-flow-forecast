"""Evaluate bank-channel turnover on month-end events held out at the month's opening."""
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, cliff_points
from src.evaluation import TARGET_WEIGHTS
from src.features.calendar import build_calendar

CFG = json.loads((ROOT / 'configs/channel_turnover_holdouts.json').read_text(encoding='utf-8'))
OUT = ROOT / 'results/metrics/channel_turnover_holdouts'
DAY = pd.Timedelta(days=1)


def load_panel():
    data = ROOT / 'data/processed'
    for stem, digest in CFG['inputs'].items():
        with (data / f'{stem}.parquet').open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unexpected input: {stem}')
    channels = list(CFG['channels'].values())
    tx = pd.read_parquet(data / 'transactions.parquet', columns=['report_date','user_id',*channels])
    if tx.duplicated(['report_date','user_id']).any() or tx[channels].isna().any().any():
        raise ValueError('Channel user-day observations must be unique and complete')
    daily = pd.read_parquet(data / 'daily.parquet').set_index('report_date', verify_integrity=True).sort_index()
    if not daily.index.equals(pd.date_range(daily.index[0], daily.index[-1])) or daily.index[-1] != pd.Timestamp('2014-08-31'):
        raise ValueError('Unexpected outcome calendar')
    panel = daily[['yBalance','purchase','redeem',*channels]].copy()
    for c in channels:
        grouped = tx.assign(positive=tx[c].gt(0)).groupby('report_date')
        np.testing.assert_array_equal(grouped[c].sum().loc[panel.index], panel[c])
        panel[c+'_users'] = grouped.positive.sum()
    if panel.isna().any().any() or (panel.yBalance <= 0).any():
        raise ValueError('Invalid daily stock or flows')
    return panel


def event_dates(start, calendar):
    end = start + pd.offsets.MonthEnd()
    event = pd.date_range(end-(CFG['last_days']-1)*DAY, end)
    control = event - CFG['placebo_lag']*DAY
    excluded = calendar.is_holiday | calendar.is_makeup_workday
    keep = ~(excluded.loc[event].to_numpy() | excluded.loc[control].to_numpy())
    return event[keep], control[keep]


def predict_channel(past, start, dates, c, prior):
    if past.index[-1] != start-DAY or len(past) < CFG['lookback']:
        raise ValueError('Forecast requires a complete pre-month history')
    hist = past.tail(CFG['lookback'])
    tail = hist.tail(CFG['recent'])
    by_day = hist.groupby(hist.index.weekday)
    users = c+'_users'
    count = by_day[users].mean().loc[dates.weekday].to_numpy()
    ticket = tail[c].sum()/tail[users].sum() if tail[users].sum() else 0.
    rate = (by_day[c].sum()/by_day.yBalance.sum()).loc[dates.weekday].to_numpy()
    turnover = tail.yBalance.mean()*rate
    strength = len(prior)/(len(prior)+CFG['shrink_prior_events'])
    excess = strength * np.median(prior) if prior else 0.
    local = np.maximum(0., turnover*(1+excess))
    return pd.DataFrame(dict(weekday=by_day[c].mean().loc[dates.weekday].values,
                             predicted_users=count, recent_ticket=ticket, ticket=count*ticket,
                             frozen_balance=tail.yBalance.mean(), weekday_turnover=rate,
                             turnover=turnover, local=local, channel_increment=local-turnover,
                             prior_events=len(prior), shrunk_excess=excess), index=dates)


def walk_forward(panel):
    cal = build_calendar(panel.index[0],panel.index[-1]).set_index('report_date')
    history = {key: [] for key in CFG['channels']}
    all_rows, learning = [], []
    for start in pd.date_range(CFG['first_issue'],CFG['last_issue'],freq='MS'):
        event, placebo = event_dates(start,cal)
        if event.empty:
            raise ValueError(f'No eligible event-control pairs in {start:%Y-%m}')
        dates = event.append(placebo)
        for target,c in CFG['channels'].items():
            # Forecast the entire pair before reading any outcome from this month.
            frame = predict_channel(panel.loc[:start-DAY],start,dates,c,history[target])
            truth = panel.loc[dates]
            frame['actual'] = truth[c]
            frame['actual_users'] = truth[c+'_users']
            frame['actual_ticket'] = truth[c].div(truth[c+'_users'].replace(0,np.nan))
            frame['observed_opening_balance'] = truth.yBalance
            frame['actual_turnover'] = truth[c]/truth.yBalance
            frame['actual_target'] = truth[target]
            frame['kind'] = np.where(frame.index.isin(event),'event','placebo')
            frame['paired_date'] = placebo.append(event)
            all_rows.append(frame.rename_axis('date').reset_index().assign(issue=start,target=target,channel=c))
            denom = frame.loc[event,'turnover'].sum()
            excess = (truth.loc[event,c].sum()-truth.loc[placebo,c].sum())/denom if denom > 0 else np.nan
            learning.append(dict(issue=start,target=target,pairs=len(event),turnover_sum=denom,
                                 observed_excess=excess,eligible_for_future=np.isfinite(excess)))
            if np.isfinite(excess):
                history[target].append(float(excess))
    return pd.concat(all_rows,ignore_index=True), pd.DataFrame(learning)


def explain_pairs(daily):
    # Descriptive attribution uses realized quantities only after forecasting.
    keys = ['issue','date','target']
    event = daily[(daily.kind=='event') & (daily.issue>=pd.Timestamp(CFG['first_evaluation']))]
    control = daily[daily.kind=='placebo'].set_index(keys)
    pairs = event.set_index(['issue','paired_date','target']).join(
        control[['actual','actual_users','actual_ticket','observed_opening_balance','actual_turnover']]
        .rename_axis(['issue','paired_date','target']).add_suffix('_control'),validate='one_to_one').reset_index()
    if pairs.actual_control.isna().any():
        raise ValueError('Missing matched control')
    pairs['amount_difference'] = pairs.actual-pairs.actual_control
    for first,second,label1,label2 in [('actual_users','actual_ticket','users_effect','ticket_effect'),
                                      ('observed_opening_balance','actual_turnover','balance_effect','rate_effect')]:
        a,b = pairs[first],pairs[second]
        x,y = pairs[first+'_control'],pairs[second+'_control']
        pairs[label1] = (a-x)*(b+y)/2
        pairs[label2] = (b-y)*(a+x)/2
        valid = b.notna() & y.notna()
        np.testing.assert_allclose((pairs[label1]+pairs[label2])[valid],pairs.amount_difference[valid],atol=1e-5)
    return pairs[['issue','date','paired_date','target','amount_difference','users_effect','ticket_effect',
                  'balance_effect','rate_effect']]


def champion_adjustments(daily):
    bank = pd.read_csv(ROOT/'results/metrics/chuanyu_generalization/daily_backtest.csv',parse_dates=['report_date'])
    source = bank[bank.model.eq(CFG['base']) & bank.fold.str.startswith('month_')]
    result = []
    for fold, frame in source.groupby('fold'):
        frame = frame.set_index('report_date',verify_integrity=True).sort_index()
        issue = frame.index[0]
        if not frame.index.equals(pd.date_range(issue,issue+pd.offsets.MonthEnd())):
            raise ValueError(f'Incomplete champion month: {fold}')
        for target in CFG['channels']:
            block = daily.query('target == @target and issue == @issue').set_index('date',verify_integrity=True)
            if block.empty:
                raise ValueError(f'Missing prospective corrections for {fold}')
            y = frame[target+'_actual']
            np.testing.assert_array_equal(y.loc[block.index],block.actual_target)
            for kind in ['event','placebo']:
                step = block.loc[block.kind.eq(kind),'channel_increment'].reindex(frame.index,fill_value=0.)
                base = frame[target]
                pred = base+step
                if pred.le(0).any():
                    raise ValueError('Nonpositive adjusted forecast')
                weight = 30 * TARGET_WEIGHTS[target]
                delta = weight*(cliff_points(abs(pred/y-1))-cliff_points(abs(base/y-1)))
                result.append(pd.DataFrame(dict(issue=issue, date=frame.index,target=target,kind=kind,
                                                actual=y.values,champion=base.values,increment=step.values,
                                                prediction=pred.values,weighted_delta=delta)))
    return pd.concat(result,ignore_index=True)


def summarize(daily, champion):
    evaluated = daily[daily.issue >= pd.Timestamp(CFG['first_evaluation'])].copy()
    methods = ['weekday','ticket','turnover','local']
    keys = ['issue','target','kind']
    for method in methods:
        evaluated[method+'_mae'] = (evaluated[method]-evaluated.actual).abs()
    errors = [m+'_mae' for m in methods]
    channel = evaluated.groupby(keys)[errors].mean().reset_index()
    channel['mae_reduction'] = channel.turnover_mae-channel.local_mae
    totals = champion.groupby(keys,as_index=False).agg(monthly_delta=('weighted_delta','mean'),
                                                     changed_days=('increment',lambda x:int(x.ne(0).sum())))
    decisions = []
    for target in CFG['channels']:
        ev = channel[(channel.target==target) & (channel.kind=='event')].mae_reduction
        paths = totals[totals.target==target].pivot(index='issue',columns='kind',values='monthly_delta')
        expected = pd.date_range('2014-05-01', '2014-08-01', freq='MS')
        if not paths.index.equals(expected) or paths[['event','placebo']].isna().any().any():
            raise ValueError('Champion assessment requires four complete paired months')
        passed = (ev.mean()>0 and (ev>0).sum()>len(ev)/2 and paths.event.mean()>0
                  and (paths.event>0).sum()>=3 and paths.event.mean()>paths.placebo.mean())
        decisions.append(dict(target=target,channel_events=len(ev),channel_wins=int((ev>0).sum()),
                              mean_channel_mae_reduction_cents=float(ev.mean()),champion_months=len(paths),
                              champion_wins=int((paths.event>0).sum()),mean_champion_delta=float(paths.event.mean()),
                              mean_placebo_delta=float(paths.placebo.mean()),passed=bool(passed)))
    return channel,totals,decisions


def main():
    panel = load_panel()
    daily,learning = walk_forward(panel)
    champ = champion_adjustments(daily)
    channels,months,decision = summarize(daily,champ)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,frame in [('channel_panel',panel.rename_axis('date').reset_index()),
                       ('paired_days',daily),('pair_attribution',explain_pairs(daily)),('mature_events',learning),('channel_errors',channels),
                       ('reference_daily',champ),('reference_months',months)]:
        frame.to_csv(OUT/f'{name}.csv',index=False,lineterminator='\n')
    (OUT/'decision.json').write_text(json.dumps(decision,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(decision,indent=2))


if __name__ == '__main__':
    main()
