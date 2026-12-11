"""Cutoff-local calendar, diagnostic regression, and time-series forecasts."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.cahe_purchase_huber import MAD_FACTOR, fit_huber


CALENDAR_GROUPS = {
    "holiday": ["holiday"],
    "work": ["makeup", "preholiday", "postholiday", "holiday_weekend"],
    "month": ["first_two", "last_two", "month_sin", "month_cos"],
    "trend": ["trend"],
    "payday": ["day_5_to_10", "day_15_to_19", "day_25_to_28"],
}


def calendar_design(calendar):
    """Future inputs are determined by published calendars and the date alone."""
    dates = calendar.index
    x = pd.DataFrame(index=dates)
    for day in range(1, 7):
        x[f"weekday_{day}"] = dates.dayofweek == day
    x["holiday"] = calendar.is_holiday
    x["makeup"] = calendar.is_makeup_workday
    x["preholiday"] = calendar.is_pre_holiday
    x["postholiday"] = calendar.is_post_holiday
    x["holiday_weekend"] = calendar.is_holiday & calendar.is_weekend
    progress = (dates.day - 1) / dates.days_in_month
    x["first_two"] = dates.day <= 2
    x["last_two"] = dates.day >= dates.days_in_month - 1
    x["month_sin"] = np.sin(2 * np.pi * progress)
    x["month_cos"] = np.cos(2 * np.pi * progress)
    x["trend"] = (dates - pd.Timestamp("2014-01-01")).days / 30
    for low, high in ((5, 10), (15, 19), (25, 28)):
        x[f"day_{low}_to_{high}"] = (dates.day >= low) & (dates.day <= high)
    return x.astype(float)


def calendar_columns(groups):
    return [f"weekday_{i}" for i in range(1, 7)] + [
        column for group in groups for column in CALENDAR_GROUPS[group]
    ]


def compact_columns(x):
    """Keep the intercept and scan columns in declared priority, using train rank."""
    basis = np.ones((len(x), 1))
    columns = []
    for column in x:
        expanded = np.column_stack((basis, x[column]))
        if np.linalg.matrix_rank(expanded) > basis.shape[1]:
            columns.append(column)
            basis = expanded
    return columns


def mad_scale(residual):
    return MAD_FACTOR * np.median(np.abs(residual - np.median(residual)))


@dataclass
class Regression:
    fitted: np.ndarray
    future: np.ndarray
    weights: np.ndarray
    rank_before: int
    rank_after: int
    condition: float
    scale: float
    status: str
    iterations: int
    diagnostics: pd.DataFrame


def influence(x, y, ols):
    """OLS diagnostics use an intercept and the effective SVD rank."""
    design = np.column_stack((np.ones(len(x)), x - x.mean(axis=0)))
    vectors, singular, _ = np.linalg.svd(design, full_matrices=False)
    rank = ols.rank_ + 1
    leverage = (vectors[:, :rank] ** 2).sum(axis=1).clip(0, 1)
    residual = y - ols.predict(x)
    remaining = np.maximum(1 - leverage, np.finfo(float).eps)
    df = max(len(y) - rank, 1)
    sse = residual @ residual
    resolution = np.finfo(float).eps * np.max(np.abs(y))
    variance = max(sse / df, resolution**2, np.finfo(float).tiny)
    deleted_variance = np.maximum((sse - residual**2 / remaining) / max(df - 1, 1),
                                  variance * np.finfo(float).eps)
    student = residual / np.sqrt(deleted_variance * remaining)
    cook = ((residual**2 / variance) / rank) * leverage / remaining**2
    scale = max(mad_scale(residual), resolution, np.finfo(float).tiny)
    diagnostics = pd.DataFrame({
        "residual": residual, "mad_z": (residual - np.median(residual)) / scale,
        "studentized": student, "cook": cook, "leverage": leverage,
    })
    condition = singular[0] / singular[rank - 1]
    return diagnostics, condition


def regress(train, future, target, method="ols", *, protect=None, options=None, audit=True):
    """Fit one target. Exclusion rules always start from the same OLS residuals."""
    options = options or {}
    unit = float(np.median(np.abs(target)))
    if unit <= 0:
        raise ValueError("Regression target requires a positive median magnitude")
    x, f, y = np.asarray(train, float), np.asarray(future, float), np.asarray(target, float) / unit
    if len(x) != len(y) or not all(np.isfinite(a).all() for a in (x, f, y)):
        raise ValueError("Regression requires aligned finite train and future matrices")
    ols = LinearRegression().fit(x, y)
    raw = ols.predict(x)
    fitted, prediction = raw, ols.predict(f)
    weights = np.ones(len(y))
    rank = ols.rank_ + 1
    final_rank, status, iterations = rank, "ok", 0
    scale = mad_scale(y - raw)
    diagnostic_methods = {"mad", "mad_guard", "student", "cook", "leverage", "leverage_student"}
    if audit or method in diagnostic_methods:
        table, condition = influence(x, y, ols)
    else:
        table, condition = pd.DataFrame(index=range(len(y))), np.nan

    if method in diagnostic_methods and scale > np.finfo(float).eps:
        high_leverage = table.leverage.gt(options.get("leverage_multiplier", 2) * rank / len(y))
        rules = {
            "mad": table.mad_z.abs().gt(options.get("mad_k", 2.5)),
            "mad_guard": table.mad_z.abs().gt(options.get("mad_k", 2.5)),
            "student": table.studentized.abs().gt(options.get("student_k", 3)),
            "cook": table.cook.gt(options.get("cook_multiplier", 4) / len(y)),
            "leverage": high_leverage,
            "leverage_student": high_leverage & table.studentized.abs().gt(2),
        }
        flagged = rules[method]
        remove = flagged.to_numpy()
        if method == "mad_guard":
            if protect is None:
                raise ValueError("MAD with calendar protection requires a protection mask")
            remove = remove & ~np.asarray(protect, bool)
        table["flagged"] = flagged
        table["protected_from_exclusion"] = flagged & ~remove
        keep = ~remove
        if keep.sum() < rank + 3:
            status = "too_few_after_exclusion"
        else:
            model = LinearRegression().fit(x[keep], y[keep])
            fitted, prediction = model.predict(x), model.predict(f)
            weights = keep.astype(float)
            final_rank = model.rank_ + 1
            if final_rank < rank:
                status = "rank_dropped"

    elif method == "huber":
        # Reuse the same fixed cutoff-local scale, initialization and rank rule as CAHE.
        fit = fit_huber(x, y, ols)
        if fit.coef is None:
            status = f"huber_{fit.status}_ols_fallback"
        else:
            fitted, prediction, weights = fit.predict(x), fit.predict(f), fit.weights
            status, final_rank, iterations = fit.status, fit.rank + 1, fit.iterations

    elif method in {"tukey", "relative_decay"} and scale > np.finfo(float).eps:
        base = np.ones(len(y))
        threshold = options.get("tukey_k", 4.685)
        if method == "relative_decay":
            relative = np.maximum(np.abs(raw), .25)
            age = (train.index[-1] - train.index).days.to_numpy()
            base = np.exp2(-age / options.get("half_life", 60)) / relative**2
            threshold = options.get("huber_k", 1.345)
        for iterations in range(1, 501):
            residual = np.abs(y - fitted)
            if method == "tukey":
                weights = (1 - np.minimum(residual / (threshold * scale), 1)**2)**2
            else:
                weights = base / np.maximum(residual / (threshold * scale * relative), 1)
            if np.count_nonzero(weights) < rank + 3:
                fitted, prediction, weights = raw, ols.predict(f), np.ones(len(y))
                status = "too_few_robust_weights"
                break
            model = LinearRegression().fit(x, y, sample_weight=weights)
            current = model.predict(x)
            converged = np.max(np.abs(current - fitted)) <= 1e-8 * scale
            fitted, prediction, final_rank = current, model.predict(f), model.rank_ + 1
            if converged:
                status = "converged" if final_rank == rank else "rank_dropped"
                break
        else:
            status = "max_iterations"

    elif method == "ridge":
        deviation = x.std(axis=0)
        deviation[deviation == 0] = 1
        model = Ridge(alpha=options.get("ridge_alpha", 2)).fit(x / deviation, y)
        fitted, prediction = model.predict(x / deviation), model.predict(f / deviation)

    elif method not in diagnostic_methods | {"ols", "tukey", "relative_decay"}:
        raise ValueError(f"Unknown regression method {method}")

    if "flagged" not in table:
        table["flagged"] = np.abs(weights - 1) > 1e-12
        table["protected_from_exclusion"] = False
    elif audit:
        table.loc[:, "flagged"] = table.flagged.to_numpy() | (weights == 0)
    if audit:
        table["residual"] *= unit
        table["weight"] = weights
        table.index = train.index
    return Regression(fitted * unit, prediction * unit, weights, rank, final_rank, condition,
                      scale * unit, status, iterations, table)


def select_groups(x, y, protected, *, method, score, options):
    """Greedy forward selection on disjoint, historical 14-day validation blocks."""
    days = options["inner_days"]
    splits = [
        (len(y) - days * offset, len(y) - days * (offset - 1))
        for offset in range(options["inner_windows"], 0, -1)
        if len(y) - days * offset >= options["inner_min_train"]
    ]

    def evaluate(groups):
        selected = calendar_columns(groups)
        scores = []
        for left, right in splits:
            tr, va = x.iloc[:left], x.iloc[left:right]
            columns = compact_columns(tr[selected])
            fit = regress(tr[columns], va[columns], y.iloc[:left], method,
                          protect=protected.iloc[:left], options=options, audit=False)
            truth = y.iloc[left:right].to_numpy()
            scores.append(score(np.abs(fit.future - truth) / truth).mean() * 30)
        return float(np.mean(scores))

    groups = []
    if not splits:
        return groups, [], None
    value = evaluate(groups)
    while len(groups) < options["max_selected_groups"]:
        candidates = {group: evaluate([*groups, group]) for group in CALENDAR_GROUPS if group not in groups}
        group = max(candidates, key=candidates.get)
        if candidates[group] < value + options["min_group_gain"]:
            break
        groups.append(group)
        value = candidates[group]
    return groups, [(str(y.index[left - 1].date()), str(y.index[right - 1].date()))
                    for left, right in splits], value


def arima_forecast(y, horizon, orders, *, x=None, future_x=None, seasonal=(0, 0, 0, 0), maxiter=100):
    """Search a declared order grid by training AICc and retain failed fit evidence."""
    values = np.asarray(y, float)
    unit = np.median(np.abs(values))
    unit = unit if unit > np.finfo(float).eps else 1.0
    results, details = [], []
    # Retain NumPy inputs so statsmodels forecasts irrespective of date index frequency.
    x = None if x is None else np.asarray(x, float)
    future_x = None if future_x is None else np.asarray(future_x, float)
    for order in map(tuple, orders):
        try:
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                model = SARIMAX(values / unit, exog=x, order=order, seasonal_order=seasonal,
                                trend="c" if order[1] == 0 else "n").fit(disp=False, maxiter=maxiter)
                prediction = np.asarray(model.forecast(horizon, exog=future_x)) * unit
            k = len(model.params)
            aicc = float(model.aic + 2 * k * (k + 1) / max(len(values) - k - 1, 1))
            valid = model.mle_retvals["converged"] and np.isfinite(prediction).all() and np.isfinite(aicc)
            details.append({"order": order, "seasonal": seasonal, "aicc": aicc if np.isfinite(aicc) else None,
                            "valid": bool(valid), "warnings": sorted({str(w.message) for w in recorded})})
            if valid:
                results.append((aicc, order, prediction))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            details.append({"order": order, "seasonal": seasonal, "valid": False, "error": str(error)})
    if not results:
        return None, {"status": "no_converged_order", "fits": details}
    _, order, prediction = min(results, key=lambda result: result[0])
    return prediction, {"status": "ok", "order": order, "fits": details}


def holt_winters(y, horizon, *, use_season=True, damped=True):
    values = np.asarray(y, float)
    unit = np.median(np.abs(values))
    unit = unit if unit > np.finfo(float).eps else 1.0
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model = ExponentialSmoothing(
            values / unit, trend="add", damped_trend=damped,
            seasonal="add" if use_season else None,
            seasonal_periods=7 if use_season else None,
            initialization_method="estimated",
        ).fit(optimized=True)
    result = model.mle_retvals
    prediction = np.asarray(model.forecast(horizon)) * unit
    status = "ok" if result.success and np.isfinite(prediction).all() else "optimizer_failed"
    return prediction, {"status": status, "warnings": [str(w.message) for w in recorded]}


def local_level_with_calendar(x, future, y, protect, *, options):
    """Estimate levels from recent ordinary dates after removing the calendar shape."""
    ref = regress(x, future, y, "huber", protect=protect, options=options, audit=False)
    residual = np.asarray(y) - ref.fitted
    recent = (~protect) & (x.index >= x.index[-1] - pd.Timedelta(days=options["level_days"] - 1))
    offset = np.median(residual[recent]) if recent.any() else 0.0
    return ref.future + offset, {"status": ref.status, "offset": float(offset),
                                 "ordinary_donors": int(recent.sum())}
