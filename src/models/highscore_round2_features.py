"""Cutoff-local seasonal statistics and observed activity diagnostics."""

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.highscore_round2 import huber_weight, mad


def location(values, kind):
    v = np.asarray(values, float)
    if kind == "mean":
        return float(v.mean())
    center = np.median(v)
    if kind == "median":
        return float(center)
    scale = max(mad(v), 1e-8)
    for _ in range(30):
        next_center = np.average(v, weights=huber_weight((v - center) / scale, 1.345))
        if abs(next_center - center) < 1e-8:
            break
        center = next_center
    return float(center)


def month_phase(index):
    return np.minimum((index.day - 1) // 5, 5)


def periodic_rates(history, dates, calendar, cutoff, variant, options):
    """Fit a month snapshot using only days observed before the month starts."""
    cut = pd.Timestamp(cutoff)
    frame = pd.DataFrame(index=dates, columns=["purchase_weekdayrate", "redeem_dayrate"], dtype=float)
    audit = []
    start = options["start"]
    method = {"mean": "mean", "median": "median"}.get(variant, "huber")
    for month in dates.to_period("M").unique():
        month_dates = dates[dates.to_period("M") == month]
        last = min(month.start_time - pd.Timedelta(days=1), cut)
        past = history.loc[start:last, [P_COL, R_COL]].copy()
        if variant in {"ordinary", "normalized", "joint", "recent_joint"}:
            past = past.loc[~calendar.loc[past.index, "protected"]]
        if len(past) < 7:
            frame.loc[month_dates] = 1.
            audit.append({"month": str(month), "history_end": str(last.date()), "donors": len(past)})
            continue
        if variant in {"normalized", "joint", "recent_joint"}:
            periods = past.index.to_period("M")
            # Use within-month scales so changes in volume do not feed calendar factors.
            denom = past.groupby(periods).transform(lambda x: location(x, method))
            past = past / denom
        if variant == "recent_joint":
            recent = past.loc[last - pd.Timedelta(days=options["recent_days"] - 1):]
        else:
            recent = past.iloc[:0]
        for target, field in [(P_COL, "purchase_weekdayrate"), (R_COL, "redeem_dayrate")]:
            y = past[target]
            level = max(location(y, method), 1e-12)
            pooled = {}
            for weekday in range(7):
                z = y.loc[y.index.dayofweek == weekday]
                fraction = len(z) / (len(z) + options["weekday_shrink"])
                pooled[weekday] = 1 + fraction * (location(z / level, method) - 1) if len(z) else 1.
                if len(recent) >= 14:
                    latest = recent[target].loc[recent.index.dayofweek == weekday]
                    fraction = len(latest) / (len(latest) + options["recent_shrink"])
                    if len(latest):
                        ratio = location(latest / location(recent[target], method), method)
                        pooled[weekday] += fraction * (ratio - pooled[weekday])
            weekday_factor = y.index.dayofweek.map(pooled).to_numpy(float)
            future_week = month_dates.dayofweek.map(pooled).to_numpy(float)
            if variant in {"joint", "recent_joint"}:
                residual = y.to_numpy() / (level * weekday_factor)
                phase_num = month_phase(y.index)
                phase_values = {}
                for phase in range(6):
                    subset = residual[phase_num == phase]
                    frac = len(subset) / (len(subset) + options["phase_shrink"])
                    phase_values[phase] = 1 + frac * (location(subset, method) - 1) if len(subset) else 1.
                future_phase = pd.Index(month_phase(month_dates)).map(phase_values).to_numpy(float)
                frame.loc[month_dates, field] = future_week if target == P_COL else future_phase
            elif target == R_COL:
                # Keep the CP interpretation: the future weekday factor divided by
                # a shrunken expected weekday mix for this historical calendar day.
                weekday_donors = pd.Series(weekday_factor, index=y.index)
                day_factor = {}
                for day, values in weekday_donors.groupby(weekday_donors.index.day):
                    frac = len(values) / (len(values) + options["day_mix_shrink"])
                    day_factor[day] = 1 + frac * (location(values, method) - 1)
                mix = np.array([day_factor.get(day, 1.) for day in month_dates.day])
                frame.loc[month_dates, field] = future_week / mix
            else:
                frame.loc[month_dates, field] = future_week
        audit.append({"month": str(month), "history_end": str(past.index[-1].date()), "donors": len(past),
                      "recent_donors": len(recent)})
    return frame, audit


def stability(train, target, groups, options):
    """Fixed seven-day moving blocks, recording named Elastic Net frequencies."""
    x, y = train.to_numpy(float), np.asarray(target, float)
    rng = np.random.default_rng(options["seed"])
    n = len(y)
    block = options["bootstrap_block"]
    count = np.zeros(x.shape[1])
    column_names = list(train.columns)
    group_count = dict.fromkeys(groups, 0)
    for _ in range(options["bootstrap_repeats"]):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        index = np.concatenate([np.arange(i, i + block) for i in starts])[:n]
        sample, amount = x[index], y[index]
        sigma = sample.std(axis=0)
        sigma[sigma == 0] = 1
        scaled = (sample - sample.mean(axis=0)) / sigma
        model = ElasticNet(alpha=options["bootstrap_alpha"], l1_ratio=options["elastic_l1_ratio"],
                           max_iter=20000, tol=1e-7).fit(scaled, amount / np.median(amount))
        chosen = np.abs(model.coef_) > options["bootstrap_min_effect"]
        count += chosen
        for key, names in groups.items():
            group_count[key] += any(chosen[column_names.index(name)] for name in names)
    repeats = options["bootstrap_repeats"]
    return ({name: float(value / repeats) for name, value in zip(column_names, count, strict=True)},
            {group: value / repeats for group, value in group_count.items()})


def recent_signals(activity, protected, target, fitted, settings):
    """Compare calendar-adjusted activity and ticket size plus CP residual levels."""
    dates = fitted.index
    active = activity.loc[dates, f"{target}_users"]
    amounts = activity.loc[dates, target]
    logs = pd.DataFrame({"active": np.log(active), "ticket": np.log(amounts / active),
                         "residual_ratio": np.log(amounts / fitted.clip(lower=1))}, index=dates)
    ordinary = logs.loc[~protected.loc[dates]]
    # Granular factors use robust weekday medians from the training sample.
    centered = ordinary - ordinary.groupby(ordinary.index.dayofweek).transform("median")
    last = dates[-1]
    recent = centered.loc[last - pd.Timedelta(days=settings["recent_days"] - 1):]
    older = centered.loc[centered.index < last - pd.Timedelta(days=settings["recent_days"] - 1)]
    delta = recent.median() - older.median() if len(recent) >= 7 and len(older) >= 7 else centered.median() * 0
    delta = delta.fillna(0)
    recent_drifts = {}
    for weekday in range(7):
        x = recent.loc[recent.index.dayofweek == weekday, "residual_ratio"]
        y = older.loc[older.index.dayofweek == weekday, "residual_ratio"]
        if len(x) and len(y):
            difference = float(x.median() - y.median())
            shrink = len(x) / (len(x) + settings["weekday_donors"])
            recent_drifts[weekday] = float(delta.residual_ratio + shrink * (difference - delta.residual_ratio))
    # Collapse innovations to weekly medians so one event cannot create a regime.
    weekly = centered.residual_ratio.resample("W-SUN").agg(["median", "size"])
    weekly = weekly.loc[weekly["size"] >= 4, "median"]
    arr = weekly.to_numpy()
    minimum = settings["break_min_weeks"]
    original = np.abs(arr - np.median(arr)).sum() if len(arr) else 0
    break_date, break_shift, improvement = None, 0., 0.
    for split in range(minimum, len(arr) - minimum + 1):
        early, late = arr[:split], arr[split:]
        loss = np.abs(early - np.median(early)).sum() + np.abs(late - np.median(late)).sum()
        gain = len(arr) * np.log((original + .02) / (loss + .02)) - 2 * np.log(len(arr))
        if gain > improvement:
            improvement = float(gain)
            break_date = str(weekly.index[split].date())
            break_shift = float(np.median(late) - np.median(early))
    if improvement < settings["break_min_gain"]:
        break_date, break_shift = None, 0.
    return {
        "recent_n": len(recent), "older_n": len(older), "weekly_n": len(weekly),
        "active_log_drift": float(delta.active), "ticket_log_drift": float(delta.ticket),
        "flow_log_drift": float(delta.active + delta.ticket),
        "residual_log_drift": float(delta.residual_ratio), "weekday_log_drift": recent_drifts,
        "break_week_ending": break_date, "break_log_shift": break_shift, "break_gain": improvement,
    }
