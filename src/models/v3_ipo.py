"""Forward-only IPO amplitude estimators and monthly timing extrapolation."""
from itertools import product

import numpy as np
import pandas as pd

from src.models.chuanyu_reconstructed import R_COL
from src.features.calendar import build_calendar

# Historical annotations from v3. There is no September label in this series.
HISTORY = pd.to_datetime(["2014-06-17", "2014-06-25", "2014-07-24", "2014-08-27"])
WINDOWS = (2, 3, 4, 5, 6, 8, 10, 12, 16)
STATS = ("median", "mean", "geometric")
GRID = pd.DataFrame(product(WINDOWS, STATS, np.arange(1, 21) / 20, np.arange(1, 17) / 20 + 1),
                    columns=["weeks", "stat", "shrink", "cap"])
ORIGINAL = (GRID.weeks == 4) & (GRID.stat == "median") & (GRID.shrink == .4) & (GRID.cap == 1.3)
FIXED = int(GRID.index[ORIGINAL].item())


def timing(dates, events):
    """Learn weekday and ordinal from the last observation in each finished month."""
    months = events[events < dates[0].to_period("M").start_time]
    if not len(months):
        return pd.DatetimeIndex([])
    last = pd.Series(months, index=months.to_period("M")).groupby(level=0).max()
    # Resolve equal frequencies in favor of the more recent observation.
    weekdays = last.dt.weekday
    day = next(w for w in reversed(weekdays.tolist()) if w in weekdays.mode().values)
    rank = int(np.rint(((last.dt.days_in_month - last.dt.day) // 7).median()))
    return dates[(dates.weekday == day) & ((dates.days_in_month - dates.day) // 7 == rank)]


def observed_peaks(daily, panels, issue):
    """A label-free alternative: the worst underprediction on ordinary workdays per completed panel."""
    peaks = []
    for origin, frame in sorted(panels.items()):
        if origin.day != 1 or frame.index[-1] >= issue:
            continue
        cal = build_calendar(origin, frame.index[-1]).set_index("report_date")
        ordinary = cal.index[cal.is_workday & ~cal.is_makeup_workday]
        relative = daily.loc[ordinary, R_COL] / frame.loc[ordinary, "redeem"]
        if relative.max() > 1:
            peaks.append(relative.idxmax())
    return pd.DatetimeIndex(peaks)


def surface(history, events):
    """Each past peak is normalized by prior non-peak samples of its own weekday."""
    if (not history.index.is_unique or not history.index.is_monotonic_increasing
            or history.empty or not np.isfinite(history).all() or history.le(0).any()
            or not events.is_unique or not events.is_monotonic_increasing):
        raise ValueError("Expected ordered unique dates and positive historical amounts")
    past = events[events <= history.index[-1]]
    if not len(past):
        return np.ones(len(GRID))
    clean = history[~history.index.isin(past)]
    ratios = []
    for event in past:
        peers = clean[(clean.index < event) & (clean.index.weekday == event.weekday())]
        if len(peers) < max(WINDOWS) or event not in history.index:
            raise ValueError("Insufficient history for annotated peak")
        refs = []
        for n in WINDOWS:
            x = peers.tail(n).to_numpy()
            refs.extend((np.median(x), x.mean(), np.exp(np.log(x).mean())))
        ratios.append(history.at[event] / np.array(refs))
    effect = np.repeat(np.median(ratios, axis=0) - 1, len(GRID) // len(ratios[0]))
    return np.clip(1 + GRID.shrink.to_numpy() * effect, 1., GRID.cap.to_numpy())


def losses(pred, actual):
    error = np.abs(pred / actual - 1)
    return {"log": np.abs(np.log(pred / actual)), "squared": np.log(pred / actual) ** 2, "relative": error,
            "cliff": 10 - np.where(error <= .30, 10 * np.exp(-error / .25), 0.)}


def evidence(daily, panels, issue, events, *, issued=False):
    """Only monthly forecasts actually issued before each annotated event can teach its error."""
    rows = []
    for origin, panel in sorted(panels.items()):
        if origin >= issue or origin.day != 1:
            continue
        available = events[events < origin]
        if issued:
            # Reconstruct the information set at the earlier origin, including missed peaks.
            available = observed_peaks(daily, panels, origin)
            predicted = timing(panel.index, available)
            observed = predicted[predicted < issue]
        else:
            observed = panel.index.intersection(events[events < issue])
        if not len(observed):
            continue
        past = daily.loc[daily.index < origin, R_COL]
        grid = surface(past, available)
        for d in observed:
            base = panel.at[d, "redeem"]
            truth = daily.at[d, R_COL]
            rows.append(dict(month=origin.month, date=d, base=base, actual=truth, signal=grid[FIXED],
                             informative=bool(np.ptp(grid) > 0), **losses(base * grid, truth)))
    return rows


def calibrate(current, rows):
    """Across-month loss, deterministic ties, and a median vote across parameter families."""
    result = {"off": 1., "v3": current[FIXED], "unshrunk": current[GRID.index[
        (GRID.weeks == 4) & (GRID.stat == "median") & (GRID.shrink == 1) & (GRID.cap == 1.8)].item()]}
    log = []
    usable = [r for r in rows if r["informative"]]
    months = sorted({r["month"] for r in usable})
    groups = {m: [r for r in usable if r["month"] == m] for m in months}
    # Include an explicit no-change model in joint selection. On ties prefer less shrink weight.
    order = GRID.sort_values(["shrink", "cap", "weeks", "stat"]).index.to_numpy()
    def select(metric, mask, allow_off):
        if not months:
            return 1., -1, 0, np.nan, 1., 1., 1.
        risk = np.mean([np.mean([r[metric] for r in group], axis=0)
                        for group in groups.values()], axis=0)
        ids = order[np.asarray(mask)[order]]
        best = risk[ids].min()
        tied = ids[np.isclose(risk[ids], best, atol=1e-12, rtol=0)]
        values = current[tied]
        i = int(tied[0])
        if allow_off:
            off = np.mean([np.mean([losses(r["base"], r["actual"])[metric] for r in group])
                           for group in groups.values()])
            if off < best - 1e-12:
                return 1., -1, 1, off, 1., 1., 1.
            if off <= best + 1e-12:
                i = -1
                values = np.append(values, 1.)
        return (current[i] if i >= 0 else 1.), i, len(values), best, values.min(), values.max(), np.median(values)

    same = GRID.stat.eq("median") & GRID.weeks.eq(4)
    masks = {"shrink_only": same & GRID.cap.eq(1.3), "cap_only": same & GRID.shrink.eq(.4),
             "window_only": GRID.stat.eq("median") & GRID.shrink.eq(.4) & GRID.cap.eq(1.3),
             "joint": GRID.weeks.gt(0), "relative": GRID.weeks.gt(0), "cliff": GRID.weeks.gt(0),
             "squared": GRID.weeks.gt(0)}
    for name, mask in masks.items():
        metric = name if name in ("relative", "cliff", "squared") else "log"
        value, idx, count, risk, lo, hi, median = select(metric, mask, name in ("relative", "cliff", "joint", "squared"))
        result[name] = value
        params = GRID.loc[idx].to_dict() if idx >= 0 else {}
        log.append(dict(method=name, months=len(months), risk=risk, ties=count, low=lo, high=hi,
                        multiplier=value, **params))
    votes, tied_votes = [], []
    for weeks, stat in product(WINDOWS, STATS):
        value, idx, count, risk, lo, hi, median = select("log", GRID.weeks.eq(weeks) & GRID.stat.eq(stat), True)
        votes.append(value)
        tied_votes.append(median)
        log.append(dict(method="vote", weeks=weeks, stat=stat, months=len(months), risk=risk,
                        ties=count, low=lo, high=hi, multiplier=value, tied_median=median,
                        shrink=GRID.at[idx, "shrink"] if idx >= 0 else 0.,
                        cap=GRID.at[idx, "cap"] if idx >= 0 else 1.))
    result["consensus"] = float(np.median(votes))
    result["balanced"] = float(np.median(tied_votes))
    # A distinct estimator learns the residual against the issued forecast, including cold-start June.
    by_month = [np.mean([np.log(r["actual"] / r["base"]) for r in rows if r["month"] == m])
                for m in sorted({r["month"] for r in rows})]
    result["direct"] = float(np.exp(np.median(by_month))) if by_month else 1.
    # Estimate reliability of the historical v3 uplift against the actual forecast errors.
    x = np.array([np.log(r["signal"]) for r in rows])
    y = np.array([np.log(r["actual"] / r["base"]) for r in rows])
    weight = float(np.clip((x @ y) / (x @ x), 0, 1)) if x @ x > 0 else 0.
    result["reliability"] = current[FIXED] ** weight
    log.append(dict(method="reliability", months=len(months), multiplier=result["reliability"],
                    reliability=weight))
    return result, log
