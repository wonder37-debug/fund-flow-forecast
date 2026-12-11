"""Cutoff-scoped redemption regression, archived residual calibration and holiday transfers."""
import numpy as np
import pandas as pd

from experiments.stage4 import cliff_points
from src.models.highscore_round2 import huber_weight, mad

CHANNELS = ["consume_amt", "tftobal_amt", "tftocard_amt"]
ROLES = ["holiday", "holiday_weekend", "first", "middle", "last", "pre", "post", "makeup", "month_end_holiday"]


def calendar_matrix(calendar):
    index = calendar.index
    angle = 2 * np.pi * (index.day - 1) / index.days_in_month
    weekday = np.eye(7)[index.dayofweek, :6]
    return np.column_stack([np.ones(len(index)), weekday, np.sin(angle), np.cos(angle),
                            index.day <= 3, index.days_in_month - index.day <= 2])


def weighted_solve(design, target, weights, penalty):
    roots = np.sqrt(weights)
    ridge = np.diag(np.sqrt(penalty))
    matrix = np.vstack([design * roots[:, None], ridge])
    return np.linalg.lstsq(matrix, np.r_[target * roots, np.zeros(len(penalty))], rcond=None)[0]


def robust_fit(x, y, penalty, weights, k, *, loss="huber", groups=None):
    """Fixed robust scale, with optional shrinkage toward pooled scale for each date type."""
    initial = weighted_solve(x, y, weights, penalty)
    error = y - x @ initial
    scale = max(mad(error), .02)
    scales = np.full(len(y), scale)
    if groups is not None:
        for group in np.unique(groups):
            select = groups == group
            n = select.sum()
            scales[select] = (n * max(mad(error[select]), .02) + 12 * scale) / (n + 12)
    b = initial.copy()
    effective = weights
    for _ in range(80):
        u = (y - x @ b) / scales
        multiplier = huber_weight(u, k) if loss == "huber" else 5 / (4 + u ** 2)
        effective = weights * multiplier * (scale / scales) ** 2
        new = weighted_solve(x, y, effective, penalty)
        if np.max(np.abs(new - b)) < 1e-8:
            b = new
            break
        b = new
    return b, initial, effective, scales


def ordinary(calendar):
    return ~(calendar.is_holiday | calendar.is_makeup_workday | calendar.is_pre_holiday
             | calendar.is_post_holiday | calendar.shopping_event.notna())


def project_components(history, future, calendar, columns, config, *, weighted=True, phase=True, robust=True):
    """Use low-rank calendar shapes and allow rate drift only using observed history."""
    rows = history.loc[history.index >= "2014-03-01"]
    rows = rows.loc[ordinary(calendar.loc[rows.index])]
    x = calendar_matrix(calendar.loc[rows.index])
    f = calendar_matrix(calendar.loc[future])
    if not phase:
        x, f = x[:, :7], f[:, :7]
    age = (future[0] - rows.index).days.to_numpy()
    weights = np.exp2(-age / config["half_life"]) if weighted else np.ones(len(x))
    penalty = np.array([0] + [1.5] * 6 + ([3, 3, 5, 5] if phase else []))
    groups = (rows.index.dayofweek >= 5).astype(int)
    estimates, anomalies = {}, []
    for col in columns:
        z = np.log(rows[col].clip(lower=1).to_numpy())
        if robust:
            b, initial, effective, scales = robust_fit(x, z, penalty, weights, config["huber_k"], groups=groups)
        else:
            b = initial = weighted_solve(x, z, weights, penalty)
            effective = weights
            scales = np.full(len(z), max(mad(z - x @ b), .02))
        estimates[col] = np.exp(f @ b)
        influence = np.abs((z - x @ initial) / scales)
        information = x.T @ (weights[:, None] * x) + np.diag(penalty)
        leverage = weights * np.einsum("ij,jk,ik->i", x, np.linalg.pinv(information), x)
        rank = np.linalg.matrix_rank(x)
        top = np.flatnonzero((influence > 2.5) | (leverage > (2 * rank / len(rows))))
        for i in top:
            anomalies.append({
                "date": rows.index[i], "channel": col, "actual": rows[col].iloc[i],
                "standardized_residual": (z - x @ initial)[i] / scales[i], "leverage": leverage[i],
                "weight_ratio": effective[i] / weights[i], "day_type": "weekend" if groups[i] else "weekday",
                "reason": "residual" if influence[i] > 2.5 else "leverage",
                "train_rows": len(rows), "rank": rank, "rank_without_row": np.linalg.matrix_rank(np.delete(x, i, 0)),
                "effective_rows": effective.sum() ** 2 / (effective @ effective),
                "coef_log_weekday_l2_shift": np.linalg.norm((b - initial)[1:7]),
                "coef_log_month_l2_shift": np.linalg.norm((b - initial)[7:]),
                "coef_log_level_shift": (b - initial)[0],
            })
    return pd.DataFrame(estimates, index=future), anomalies


def residual_design(dates, lead, members):
    mean = members.mean(axis=1)
    # Date-dependent scale, weekday/weekend and broad phase; no exact calendar-day special cases.
    return np.column_stack([np.ones(len(dates)), dates.dayofweek >= 5, dates.day <= 3,
                            dates.days_in_month - dates.day <= 2, (lead - 15) / 15,
                            np.clip(members.std(axis=1) / mean, 0, .5)])


def mature_residuals(bank, cutoff):
    matured = bank.loc[bank.date.le(cutoff)].copy()
    if matured.origin.ge(matured.date).any():
        raise ValueError("Each prediction must predate its label")
    # Retain one label per day. The oldest available prediction represents the longer lead.
    matured = matured.sort_values(["date", "origin", "fold"])
    return matured.drop_duplicates("date", keep="first")


def residual_prediction(train, x, method, cutoff, config):
    if len(train) < config["residual_min"] or method == "neutral":
        return np.zeros(len(x))
    fields = [f"x{i}" for i in range(x.shape[1])]
    z = train.log_error.to_numpy()
    weights = np.exp2(-(cutoff - train.date).dt.days.to_numpy() / config["half_life"])
    history = train[fields].to_numpy()
    if method == "huber_level":
        history, x = history[:, :1], x[:, :1]
    penalty = np.array([4] + [12] * (x.shape[1] - 1))
    if method == "relative_huber":
        z = np.expm1(z)
    beta, _, _, _ = robust_fit(history, z, penalty, weights, config["huber_k"],
                               loss="student" if method == "student" else "huber",
                               groups=history[:, 1] if method in ("date_huber", "relative_huber") else None)
    result = x @ beta
    if method == "relative_huber":
        return np.log1p(np.clip(result, -.18, .18))
    return np.clip(result, -.18, .18)


def select_residual(train, config):
    methods = ["neutral", "huber_level", "date_huber", "relative_huber", "student"]
    scores = {method: [] for method in methods}
    for origin, valid in train.groupby("origin", sort=True):
        cutoff = origin
        fitting = train.loc[train.date.le(cutoff)]
        if len(fitting) < config["residual_min"]:
            continue
        x = valid[[f"x{i}" for i in range(6)]].to_numpy()
        y = valid.log_error.to_numpy()
        for method in methods:
            errors = np.abs(np.exp(residual_prediction(fitting, x, method, cutoff, config) - y) - 1)
            scores[method].extend(errors)
    if len(scores["neutral"]) < config["validation_days"]:
        return "neutral", {}
    errors = {method: np.mean(values) for method, values in scores.items()}
    return min(errors, key=errors.get), errors


def event_calendar(calendar):
    """Assign each affected date once to a public holiday episode and its role."""
    hol = calendar.loc[calendar.is_holiday]
    result = pd.DataFrame(False, index=calendar.index, columns=ROLES, dtype=bool)
    result["event"] = ""
    result["event_end"] = pd.NaT
    result["event_origin"] = pd.NaT
    # Run boundaries, so two holidays with the same name in different years stay separate.
    boundaries = hol.index.to_series().diff().dt.days.ne(1).cumsum()
    events = [(days.index[0], days.index[-1], days.holiday.iloc[0]) for _, days in hol.groupby(boundaries)]
    for day, row in calendar.iterrows():
        if not (row.is_holiday or row.is_makeup_workday or row.is_workday):
            continue
        distances = [max((start - day).days, (day - end).days, 0) for start, end, _ in events]
        start, end, name = events[int(np.argmin(distances))]
        distance = min(distances)
        if distance > (7 if row.is_makeup_workday else 3):
            continue
        holiday = start <= day <= end
        result.loc[day, ROLES] = [
            holiday, holiday and row.is_weekend, holiday and day == start,
            holiday and start < day < end, holiday and day == end and day > start,
            day < start and not row.is_makeup_workday, day > end and not row.is_makeup_workday,
            row.is_makeup_workday, holiday and (day.days_in_month - day.day <= 2),
        ]
        result.at[day, "event"] = f"{start:%Y-%m-%d}_{name}"
    for _, group in result.loc[result.event.ne("")].groupby("event"):
        result.loc[group.index, "event_end"] = group.index.max()
        result.loc[group.index, "event_origin"] = group.index.min()
    return result


def ordinary_levels(history, dates, calendar, columns):
    """Adjacent-week ordinary-day medians, with a recent mean-ratio fallback for sparse weekdays."""
    rows = history.loc[ordinary(calendar.loc[history.index]), columns].tail(42)
    if len(rows) < 14:
        raise ValueError("Holiday forecast requires at least 14 ordinary donor days")
    center = rows.tail(28).median().clip(lower=1)
    by_weekday = rows.groupby(rows.index.dayofweek).median().reindex(range(7)).fillna(center)
    return by_weekday.loc[dates.dayofweek].set_axis(dates).clip(lower=1)


def event_bank(history, calendar, events):
    rows = []
    for _, episode in events.loc[events.event.ne("")].groupby("event", sort=False):
        origin = episode.event_origin.iat[0]
        if episode.event_end.iat[0] > history.index[-1]:
            continue
        past = history.loc[history.index < origin]
        if len(past) < 30:
            continue
        level = ordinary_levels(past, episode.index, calendar, CHANNELS + ["redeem"])
        values = episode.join(level.add_prefix("base_")).join(history[CHANNELS + ["redeem"]])
        rows.append(values)
    if not rows:
        raise ValueError("No completed holiday episodes")
    return pd.concat(rows).sort_index()


def holiday_estimate(donors, events, level, columns, shrink):
    if donors.empty:
        return level[columns].sum(axis=1)
    x = donors[ROLES].to_numpy(dtype=float)
    f = events[ROLES].to_numpy(dtype=float)
    # Approximately one unit of information per episode, rescaled to a typical 6-day episode.
    weights = 6 / donors.groupby("event").event.transform("size").to_numpy()
    penalty = shrink * np.array([.45, 1., 1., 1., 1., 1., 1., 1.2, 2.])
    predictions = []
    for col in columns:
        y = np.log(donors[col].clip(lower=1).to_numpy() / donors["base_" + col].to_numpy())
        beta, _, _, _ = robust_fit(x, y, penalty, weights, 1.345)
        predictions.append(level[col] * np.exp(np.clip(f @ beta, -.75, .45)))
    return sum(predictions)


def select_holiday(bank, cutoff, options):
    donors = bank.loc[bank.event_end.le(cutoff)]
    scores = {value: [] for value in options}
    for _, event in donors.groupby("event", sort=False):
        prior = donors.loc[donors.event_end.lt(event.event_origin.iat[0])]
        if prior.event.nunique() < 2:
            continue
        levels = event[["base_" + col for col in CHANNELS]].set_axis(CHANNELS, axis=1)
        for value in options:
            pred = holiday_estimate(prior, event, levels, CHANNELS, value)
            scores[value].append(float(cliff_points((pred / event.redeem - 1).abs()).mean()))
    penalties = {value: np.mean(points) for value, points in scores.items() if points}
    return min(penalties, key=lambda v: (-penalties[v], -v)) if penalties else max(options), penalties


def regime_anchor(history, future, calendar, projection):
    """Detect a persistent shift on weekday-adjusted channel residuals, then shrink its level."""
    train = history.loc[ordinary(calendar.loc[history.index])].tail(105)
    rows = []
    result = projection.copy()
    for col in CHANNELS:
        raw = np.log(train[col].clip(lower=1))
        weekdays = train.index.dayofweek
        adjust = raw.groupby(weekdays).transform("median")
        z = (raw - adjust).to_numpy()
        options = []
        for split in range(max(21, len(z) - 55), len(z) - 20, 7):
            a, b = z[:split], z[split:]
            shift = float(np.median(b) - np.median(a))
            dispersion = max(mad(a), mad(b), .05)
            statistic = abs(shift) / (1.2533 * dispersion * np.sqrt(1 / len(a) + 1 / len(b)))
            options.append((statistic, split, shift))
        if not options:
            continue
        statistic, split, shift = max(options)
        accepted = statistic >= 3.5 and abs(shift) >= .07
        # Keep the long-run weekday shape and estimate one recent intercept.
        donor_rows = train.iloc[split:] if accepted else train
        reference = donor_rows[col].groupby(donor_rows.index.dayofweek).median()
        weekly = projection[col].groupby(future.dayofweek).mean()
        ratios = reference.div(weekly).dropna().clip(lower=.6, upper=1.6)
        # The phase-drift detector also serves as an ablation against an unmodified phase model.
        multiplier = float(np.exp(.65 * np.median(np.log(ratios)))) if accepted else 1.
        result[col] *= multiplier
        rows.append({"channel": col, "change_from": train.index[split], "statistic": statistic,
                     "shift": shift, "accepted": accepted, "multiplier": multiplier, "effective_days": len(donor_rows)})
    return result, rows
