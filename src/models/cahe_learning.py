"""Causal monthly panels, deterministic rule search and learned log-residual models."""
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.models.cahe_route_a import TARGETS, event_calendar

SEEDS = (37, 83, 149)
SHRINK = np.array([.125, .25, .5, .75, 1.])
VIEWS = ("residual", "calendar", "donors", "hybrid")
FAMILIES = ("ridge", "lgbm", "cat")
WINDOWS = (2, 3, 4, 6, 8, 10, 12, 16, 20)
SHARES = (.125, .25, .5, .75, 1.)
CAPS = (.025, .05, .08, .10, .15, .20)
RULES = [("off", 0, "none", "none", 0., 0.)] + list(product(
    ("weekend", "event", "all"), WINDOWS, ("mean", "median"),
    ("down", "both"), SHARES, CAPS))
CONFIGS = ([("ridge", alpha) for alpha in (1, 5, 20, 80, 320)] +
           [(family, depth, rounds, loss) for family in ("lgbm", "cat")
            for depth, rounds, loss in [(2, 40, "mae"), (3, 80, "mae"), (4, 60, "mae"),
                                        (2, 40, "rmse"), (3, 80, "rmse"), (4, 60, "rmse")]])


def check_inputs(history, dates):
    if (len(dates) != 30 or not dates.equals(pd.date_range(dates[0], periods=30))
            or len(history) < 100 or list(history) != TARGETS
            or not history.index.equals(pd.date_range(end=dates[0] - pd.Timedelta(days=1),
                                                      periods=len(history)))
            or not np.isfinite(history).all().all() or history.le(0).any().any()):
        raise ValueError("Expected complete positive two-target history up to the day before issue")


def seasonal(history, dates):
    check_inputs(history, dates)
    recent = history.tail(28)
    means = recent.groupby(recent.index.weekday).median()
    return means.loc[dates.weekday].set_axis(dates).round().astype("int64")


def references(history, dates, cal):
    past = cal.loc[history.index]
    regular = history.loc[past.ordinary | past.is_regular_weekend]
    groups = [regular.loc[regular.index.weekday == day].to_numpy() for day in range(7)]
    views = {}
    for size, stat in product(WINDOWS, ("mean", "median")):
        values = np.stack([getattr(np, stat)(group[-size:], axis=0) for group in groups])
        views[size, stat] = values[dates.weekday]
    return views


def design(history, base):
    dates = base.index
    check_inputs(history, dates)
    if list(base) != TARGETS or not np.isfinite(base).all().all() or base.le(0).any().any():
        raise ValueError("Invalid base forecast")
    cal = event_calendar()
    future = cal.loc[dates]
    refs = references(history, dates, cal)
    level = history.tail(28).median()
    x = pd.DataFrame(index=dates)
    x["lead"] = np.arange(1, 31) / 30
    for period, values in [(7, dates.weekday), (31, dates.day)]:
        for harmonic in (1, 2):
            angle = 2 * np.pi * harmonic * values / period
            x[f"sin_{period}_{harmonic}"] = np.sin(angle)
            x[f"cos_{period}_{harmonic}"] = np.cos(angle)
    for target in TARGETS:
        x[f"level_{target}"] = np.log(base[target] / level[target])
        for n in (7, 56):
            x[f"trend_{target}_{n}"] = np.log(history[target].tail(n).median() / level[target])
    event = future[["is_regular_weekend", "is_holiday", "is_makeup_workday", "is_pre_holiday",
                    "is_post_holiday", "holiday_end", "recovery", "quarter_end",
                    "pay_early_15", "pay_early_20", "pay_early_25",
                    "pay_late_15", "pay_late_20", "pay_late_25"]].astype(float)
    event["end_month"] = (dates.days_in_month - dates.day < 2).astype(float)
    event["start_month"] = (dates.day <= 3).astype(float)
    for name in ("days_since_holiday", "days_to_holiday"):
        event[name] = future[name].fillna(14).clip(upper=14).astype(float) / 14
    # Each gap is measured relative to the actual base prediction available at issue.
    past = cal.loc[history.index]
    donors = pd.DataFrame(index=dates)
    for i, target in enumerate(TARGETS):
        for size in (2, 4, 8, 12):
            donors[f"wd_{target}_{size}"] = np.log(refs[size, "median"][:, i] / base[target])
        for name, mask, n in [("work", past.ordinary, 20), ("rest", past.is_regular_weekend, 8)]:
            donors[f"{name}_{target}"] = np.log(history.loc[mask, target].tail(n).median() / base[target])
        month_day = history[target].groupby(history.index.day).tail(4)
        analog = month_day.groupby(month_day.index.day).median().reindex(dates.day).to_numpy()
        donors[f"dom_{target}"] = np.log(analog / base[target])
    interaction = pd.DataFrame(index=dates)
    for target in TARGETS:
        for flag in ("is_regular_weekend", "is_makeup_workday", "is_holiday", "end_month",
                     "pay_late_15", "pay_late_20", "pay_late_25"):
            interaction[f"{target}_{flag}"] = event[flag] * donors[f"wd_{target}_4"]
    features = {"residual": x, "calendar": x.join(event), "donors": x.join(donors),
                "hybrid": pd.concat([x, event, donors, interaction], axis=1)}
    if not np.isfinite(features["hybrid"]).all().all():
        raise ValueError("Nonfinite features at issue")
    return features, refs, future


def rule_bank(history, base, refs, cal):
    # Evaluate both signs, all windows and all bounds in parallel. Axis order follows RULES.
    past = event_calendar().loc[history.index]
    rest = history.loc[past.is_regular_weekend].tail(8).median().to_numpy()
    work = history.loc[past.ordinary].tail(20).median().to_numpy()
    weekend = cal.is_regular_weekend.to_numpy()
    events = (cal.is_regular_weekend | cal.is_makeup_workday | cal.is_holiday | cal.recovery |
              cal.pay_late_15 | cal.pay_late_20 | cal.pay_late_25 | cal.quarter_end).to_numpy()
    anchors = np.stack(list(refs.values()))
    # Holiday and makeup anchors represent two competing risks; the step and cap are tuned.
    anchors[:, cal.is_holiday, :] = rest
    anchors[:, cal.is_makeup_workday, :] = work
    gap = anchors / base.to_numpy() - 1
    gap = np.stack([np.minimum(gap, 0.), gap], axis=1)
    shares = np.array(SHARES)
    caps = np.array(CAPS)
    shift = gap[:, :, None, None, :, :] * shares[None, None, :, None, None, None]
    shift = np.clip(shift, -caps[:, None, None], caps[:, None, None]).reshape(-1, 30, 2)
    return np.concatenate([np.zeros((1, 30, 2)), shift * weekend[:, None],
                           shift * events[:, None], shift])


def event_alternative(history, dates, predicted):
    """Transfer relative levels of earlier events after controlling for growth of the fund."""
    cal = event_calendar()
    past, future = cal.loc[history.index], cal.loc[dates]
    level = history.tail(28).median()
    ratios = history / history.shift().rolling(28).median()
    alternative = predicted.copy()
    for flag in ("is_holiday", "is_makeup_workday"):
        for weekend in (True, False):
            mask = future[flag] & future.is_weekend.eq(weekend)
            seen = ratios.loc[past[flag] & past.is_weekend.eq(weekend)].dropna()
            if mask.any() and not seen.empty:
                alternative[mask] = (level * seen.median()).to_numpy()
    return alternative


def fit_predict(spec, x, y, future):
    family = spec[0]
    if family == "ridge":
        mean, std = x.mean(axis=0), x.std(axis=0)
        scale = np.where(std > 1e-8, std, 1.)
        fitted = Ridge(alpha=spec[1]).fit((x - mean) / scale, y)
        return fitted.predict((future - mean) / scale)
    _, depth, rounds, loss = spec
    guesses = []
    for seed in SEEDS:
        if family == "cat":
            from catboost import CatBoostRegressor
            model = CatBoostRegressor(depth=depth, iterations=rounds, learning_rate=.05,
                                      loss_function=loss.upper(), random_seed=seed, thread_count=1,
                                      verbose=False, allow_writing_files=False)
            model.fit(x, y)
            guesses.append(model.predict(future, thread_count=1))
        else:
            from lightgbm import LGBMRegressor
            model = LGBMRegressor(max_depth=depth, num_leaves=2**depth, n_estimators=rounds,
                                  objective="regression_l1" if loss == "mae" else "regression",
                                  learning_rate=.05, min_child_samples=8, colsample_bytree=.8,
                                  n_jobs=1, random_state=seed, force_col_wise=True, verbosity=-1)
            model.fit(x, y)
            guesses.append(model.booster_.predict(future, num_threads=1))
    return np.mean(guesses, axis=0)


@dataclass
class ForwardSearch:
    """Monthly out-of-fold predictions are cached; weekly probes can never update the cache."""
    samples: list = field(default_factory=list)
    validation: list = field(default_factory=list)

    def training(self, issue, view):
        blocks = [(features[view].loc[y.index[y.index < issue]], y.loc[y.index < issue])
                  for features, y in self.samples if y.index[0] < issue]
        if not blocks:
            return None, None
        x, y = (pd.concat(part, verify_integrity=True) for part in zip(*blocks))
        if not x.index.equals(y.index) or y.index.max() >= issue:
            raise ValueError("Misaligned or immature labels")
        return x.to_numpy(), y.to_numpy()

    def losses(self, issue, key):
        valid = [scores[key] for end, scores in self.validation if end < issue and key in scores]
        if not valid:
            return None, 0
        matrix = np.stack(valid)
        return matrix.mean(axis=0) + .25 * matrix.std(axis=0), len(valid)

    def predict(self, history, base, *, actual=None):
        """Supply actual only for non-overlapping monthly panels, after all predictions are formed."""
        dates = base.index
        issue = dates[0]
        features, refs, cal = design(history, base)
        raw = base.to_numpy()
        forecasts = {"base": raw}
        audit, losses = [], {}
        rules = np.log1p(rule_bank(history, base, refs, cal))
        loss, count = self.losses(issue, "rules")
        ids = loss.argmin(axis=0) if count else [0, 0]
        forecasts["rules"] = raw * np.exp(np.column_stack([rules[k, :, t] for t, k in enumerate(ids)]))
        for t, k in enumerate(ids):
            audit.append(dict(method="rules", target=TARGETS[t], spec=str(RULES[k]), inner=count,
                              objective=loss[k, t] if count else None))
        # Constrain one ablation to ordinary weekends and select its own parameters.
        length = 1 + (len(RULES) - 1) // 3
        ids = loss[:length].argmin(axis=0) if count else [0, 0]
        forecasts["weekend"] = raw * np.exp(np.column_stack([rules[k, :, t] for t, k in enumerate(ids)]))
        for t, k in enumerate(ids):
            audit.append(dict(method="weekend", target=TARGETS[t], spec=str(RULES[k]), inner=count,
                              objective=loss[k, t] if count else None))
        surfaces = {"rules": rules}
        fits = 0
        for view in VIEWS:
            x, y = self.training(issue, view)
            z = features[view].to_numpy()
            predictions = np.zeros((len(CONFIGS), 30, 2))
            if x is not None:
                for i, spec in enumerate(CONFIGS):
                    for t in range(2):
                        predictions[i, :, t] = fit_predict(spec, x, y[:, t], z)
                        fits += 1 if spec[0] == "ridge" else len(SEEDS)
            loss, count = self.losses(issue, view)
            if x is not None:
                surfaces[view] = (predictions[:, None] * SHRINK[None, :, None, None]).reshape(-1, 30, 2)
            members = []
            for family in FAMILIES:
                choices = [i for i, spec in enumerate(CONFIGS) if spec[0] == family]
                member = np.zeros_like(raw, dtype=float)
                for t, target in enumerate(TARGETS):
                    if count:
                        indices = [i * len(SHRINK) + j for i in choices for j in range(len(SHRINK))]
                        best = indices[np.argmin(loss[indices, t])]
                        model, weight = divmod(best, len(SHRINK))
                    else:
                        model, weight = choices[0], 0
                    member[:, t] = SHRINK[weight] * predictions[model, :, t]
                    audit.append(dict(method=view + "_" + family, target=target, spec=str(CONFIGS[model]),
                                      shrink=SHRINK[weight], inner=count,
                                      objective=loss[best, t] if count else None))
                members.append(member)
                if view == "hybrid":
                    forecasts[view + "_" + family] = raw * np.exp(member)
            forecasts[view] = raw * np.exp(np.mean(members, axis=0))
        same_sign = (np.stack(members) > 0).all(axis=0) | (np.stack(members) < 0).all(axis=0)
        forecasts["agreement"] = np.where(same_sign, forecasts["hybrid"], raw)
        # Fit one global strength per target against earlier, genuinely issued hybrid predictions.
        grid = np.r_[0., SHRINK]
        blend = np.log(forecasts["hybrid"] / raw)[None, :, :] * grid[:, None, None]
        loss, count = self.losses(issue, "stack")
        ids = loss.argmin(axis=0) if count else [0, 0]
        forecasts["stack"] = raw * np.exp(np.column_stack([blend[k, :, t] for t, k in enumerate(ids)]))
        if x is not None:
            surfaces["stack"] = blend
        # Additional sensitivity arm. Never revise the original hybrid or its validation scores.
        anchor = forecasts["hybrid"]
        analog = event_alternative(history, dates, anchor)
        event_grid = np.log(anchor / raw) + grid[:, None, None] * np.log(analog / anchor)
        event_loss, events = self.losses(issue, "pooled")
        chosen = event_loss.argmin(axis=0) if events else [0, 0]
        forecasts["pooled"] = raw * np.exp(np.column_stack(
            [event_grid[k, :, t] for t, k in enumerate(chosen)]))
        if not np.array_equal(analog, anchor):
            surfaces["pooled"] = event_grid
        for t, target in enumerate(TARGETS):
            audit.append(dict(method="pooled", target=target, spec="event level", inner=events,
                              shrink=grid[chosen[t]], objective=event_loss[chosen[t], t] if events else None))
            audit.append(dict(method="stack", target=target, spec="hybrid", inner=count,
                              shrink=grid[ids[t]], objective=loss[ids[t], t] if count else None))
            single = raw.copy().astype(float)
            single[:, t] = forecasts["hybrid"][:, t]
            forecasts["hybrid_" + target] = single
        if any(not np.isfinite(v).all() or (v <= 0).any() for v in forecasts.values()):
            raise ValueError("Invalid model prediction")
        if actual is not None:
            if (not actual.index.equals(dates) or list(actual) != TARGETS
                    or not np.isfinite(actual).all().all() or actual.le(0).any().any()
                    or (self.samples and self.samples[-1][1].index[-1] >= issue)):
                raise ValueError("Training panels must be positive, ordered and disjoint")
            errors = np.log(actual / base)
            for key, surface in surfaces.items():
                losses[key] = np.abs(surface - errors.to_numpy()).mean(axis=1)
            self.samples.append((features, errors))
            self.validation.append((dates[-1], losses))
        bank = {k: pd.DataFrame(np.rint(v).astype("int64"), index=dates, columns=TARGETS)
                for k, v in forecasts.items()}
        return bank, audit, fits, len(x) if x is not None else 0
