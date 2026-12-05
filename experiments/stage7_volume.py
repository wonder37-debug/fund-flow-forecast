"""Forecast thirty-day volumes independently of the donor's daily shape."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.stage7 import TARGETS


def weekly_state(history):
    # Complete weeks give identical weekday weights and limit the influence of a single pulse.
    last = history.tail(56)
    weeks = last.groupby(np.arange(56) // 7).mean(numeric_only=True)
    level = weeks[TARGETS].tail(6).median().to_numpy()
    cols = ['purchase', 'consume_amt', 'transfer_amt', 'tBalance', 'purchase_users', 'redeem_users']
    recent = weeks[cols].tail(2).mean()
    older = weeks[cols].head(6).mean()
    features = np.log(recent / older).to_numpy()
    return level, features


class VolumeModel:
    def __init__(self, history):
        examples = []
        # Each label is one mean over a fixed four-week period, with completed labels only at fit.
        for start in pd.date_range(history.index[56], history.index[-1] - pd.Timedelta(days=27), freq='7D'):
            level, x = weekly_state(history.loc[: start - pd.Timedelta(days=1)])
            dates = pd.date_range(start, periods=28)
            y = np.log(history.loc[dates, TARGETS].mean().to_numpy() / level)
            examples.append((dates[-1], x, y))
        self.examples = examples

    def predict(self, history, start):
        level, x = weekly_state(history)
        rows = [(day, a, b) for day, a, b in self.examples if day < start]
        days, design, labels = zip(*rows)
        weights = np.exp2(-np.asarray([(start - day).days for day in days]) / 84)
        reg = make_pipeline(StandardScaler(), Ridge(alpha=20))
        reg.fit(np.stack(design), np.clip(labels, -0.35, 0.35), ridge__sample_weight=weights)
        adjustment = np.clip(reg.predict(x[None])[0], -0.18, 0.18)
        return level, level * np.exp(adjustment)


def reconciled(base, local, levels, holiday):
    # Combine shapes at unit mean; each volume transfer is evaluated separately.
    donors = [local[k] for k in ('standard', 'lag7', 'frequency', 'tenure')]
    shape = np.mean([d / d.mean(axis=0) for d in donors], axis=0)
    donor_level = np.mean([d.mean(axis=0) for d in donors], axis=0)
    incumbent = base.mean(axis=0)
    robust, fitted = levels
    result = {}
    for name, level in [
        ('weekly', robust),
        ('state', fitted),
        ('consensus', np.median([robust, donor_level, incumbent], axis=0)),
    ]:
        standalone = shape * level
        result[name + '_standalone'] = standalone
        result[name + '_redeem50'] = base + 0.5 * (standalone - base) * [0, 1]
    typical = result['consensus_redeem50'].copy()
    typical[holiday] = base[holiday]
    result['consensus_calendar'] = typical
    return result
