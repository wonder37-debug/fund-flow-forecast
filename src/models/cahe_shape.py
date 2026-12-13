"""Model calendar shape separately from the level, with completed-window model selection."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from src.models.cahe_learning import SEEDS, check_inputs
from src.models.cahe_route_a import TARGETS, event_calendar

LEVELS = (14, 28, 42, 56, 84)
MODELS = [(family, size, regularization) for family, grid in
          [("ridge", (1, 10, 50)), ("extra", (4, 12)), ("cat", (2, 4))]
          for size in (84, 168, 364) for regularization in grid]


def calendar_matrix(dates, business):
    x = [np.eye(7)[dates.weekday], np.eye(31)[dates.day - 1]]
    for k in (1, 2, 3):
        phase = 2 * np.pi * k * (dates.day.to_numpy() - 1) / dates.days_in_month.to_numpy()
        x.extend([np.sin(phase)[:, None], np.cos(phase)[:, None]])
    if business:
        cal = event_calendar().loc[dates]
        flags = ["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday",
                 "holiday_end", "recovery", "quarter_end", "is_workday", "is_regular_weekend",
                 "pay_late_15", "pay_late_20", "pay_late_25", "pay_early_15", "pay_early_20",
                 "pay_early_25", "is_statutory_holiday"]
        x.append(cal[flags].to_numpy(dtype=float))
        x.append(np.column_stack([cal.is_holiday & ~cal.is_weekend, dates.day <= 3,
                                  dates.days_in_month - dates.day <= 1]))
    return np.column_stack(x)


def centered_blocks(series):
    """The entire block is in the past. Keep all weekdays equally represented."""
    n = (len(series) // 28) * 28
    if n < 28:
        raise ValueError("At least one completed training block required")
    log_y = np.log(series[-n:]).reshape(-1, 28, 2)
    return (log_y - np.median(log_y, axis=1, keepdims=True)).reshape(-1, 2)


def shape_bank(history, dates, business):
    x = calendar_matrix(history.index.append(dates), business)
    target = centered_blocks(history.to_numpy())
    predictions = []
    for family, size, param in MODELS:
        y = target[-size:]
        past, future = x[-len(y)-30:-30], x[-30:]
        if family == "ridge":
            pred = Ridge(alpha=param).fit(past, y).predict(future)
        elif family == "extra":
            pred = np.mean([ExtraTreesRegressor(
                n_estimators=64, min_samples_leaf=param, max_features=.8, random_state=seed, n_jobs=1
            ).fit(past, y).predict(future) for seed in SEEDS], axis=0)
        else:
            from catboost import CatBoostRegressor
            preds = []
            for seed in SEEDS:
                model = CatBoostRegressor(loss_function="MultiRMSE", depth=param, iterations=80,
                                          learning_rate=.07, random_seed=seed, verbose=False,
                                          thread_count=1, allow_writing_files=False)
                model.fit(past, y)
                preds.append(model.predict(future, thread_count=1))
            pred = np.mean(preds, axis=0)
        predictions.append(pred - np.median(pred, axis=0))
    return np.stack(predictions)


@dataclass
class ShapeSearch:
    validation: list = field(default_factory=list)

    def predict(self, history, dates, actual=None):
        check_inputs(history, dates)
        previous = [loss for end, loss in self.validation if end < dates[0]]
        levels = np.stack([np.median(np.log(history.tail(n).to_numpy()), axis=0) for n in LEVELS])
        forecasts, choices, losses = {}, [], {}
        for business, name in [(False, "no_events"), (True, "shape")]:
            shapes = shape_bank(history, dates, business)
            paths = shapes[:, None] + levels[None, :, None, :]
            # Each family gets one vote. Its scale window and shape model are jointly selected.
            if previous:
                scores = np.stack([record[name] for record in previous])
                cv = scores.mean(axis=0) + .25 * scores.std(axis=0)
            else:
                cv = np.zeros((len(MODELS), len(LEVELS), 2))
            members = []
            for family in ("ridge", "extra", "cat"):
                rows = [i for i, spec in enumerate(MODELS) if spec[0] == family]
                member = np.empty((30, 2))
                for t, target in enumerate(TARGETS):
                    risk = cv[rows, :, t]
                    i, j = np.unravel_index(np.argmin(risk), risk.shape)
                    m = rows[i]
                    member[:, t] = paths[m, j, :, t]
                    choices.append(dict(method=name, family=family, target=target, inner=len(previous),
                                        lookback=MODELS[m][1], parameter=MODELS[m][2], level=LEVELS[j],
                                        objective=risk[i, j] if previous else None))
                members.append(member)
                if business:
                    forecasts["shape_" + family] = member
            forecasts[name] = np.median(members, axis=0)
            if actual is not None:
                if (not actual.index.equals(dates) or list(actual) != TARGETS
                        or not np.isfinite(actual).all().all() or actual.le(0).any().any()
                        or (self.validation and self.validation[-1][0] >= dates[0])):
                    raise ValueError("Invalid shape validation panel")
                losses[name] = abs(paths - np.log(actual.to_numpy())).mean(axis=2)
        if actual is not None:
            self.validation.append((dates[-1], losses))
        frames = {key: pd.DataFrame(np.rint(np.exp(value)), index=dates, columns=TARGETS).astype("int64")
                  for key, value in forecasts.items()}
        return frames, choices
