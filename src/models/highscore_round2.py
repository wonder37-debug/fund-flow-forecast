"""Round-two robust regression, shrinkage and calendar design."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

from src.models.chuanyu_reconstructed import PURCHASE_FEATURES_24, REDEEM_FEATURES_19


def grouped_columns(target):
    """Partition the CP features by mechanism. Names are shared across targets."""
    groups = {name: [] for name in ("weekday", "work_transition", "holiday", "month", "rates", "interactions")}
    for col in PURCHASE_FEATURES_24 if target == "purchase" else REDEEM_FEATURES_19:
        if "%%%%" in col:
            group = "interactions"
        elif col.endswith("rate"):
            group = "rates"
        elif col.startswith("weekday_") or col in {
            "dis_from_middleofweek", "dis_from_redeem_valley", "dis_from_redeem_peak", "dis_from_purchase_peak"
        }:
            group = "weekday"
        elif "holi" in col or col == "is_firstday_of_work":
            group = "holiday"
        elif "month" in col or col in {"is_second_week", "is_third_week"}:
            group = "month"
        else:
            group = "work_transition"
        groups[group].append(col)
    return groups


def mad(values):
    values = np.asarray(values, dtype=float)
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def huber_weight(u, k):
    return 1 / np.maximum(np.abs(u) / k, 1.0)


def bisquare_weight(u, k):
    return (1 - np.minimum(np.abs(u) / k, 1)**2)**2


def bisquare_rho(u, k):
    return 1 - (1 - np.minimum(np.abs(u) / k, 1)**2)**3


def weighted_solve(design, y, weights, penalty):
    roots = np.sqrt(weights)
    xw, yw = design * roots[:, None], y * roots
    if penalty:
        ridge = np.eye(design.shape[1]) * np.sqrt(penalty)
        ridge[0, 0] = 0  # Preserve the intercept.
        xw = np.vstack((xw, ridge))
        yw = np.concatenate((yw, np.zeros(len(ridge))))
    return np.linalg.lstsq(xw, yw, rcond=None)[0]


def trimmed_start(design, y, opts):
    """Small deterministic LTS approximation with full-rank C-step starts."""
    n, p = design.shape
    rng = np.random.default_rng(opts["seed"])
    size = min(n, max(p + 3, int(np.ceil(opts["mm_trim_fraction"] * n))))
    base = np.linalg.lstsq(design, y, rcond=None)[0]
    best, objective = base, np.inf
    starts = [base]
    for _ in range(opts["mm_starts"]):
        sample = rng.choice(n, size=size, replace=False)
        if np.linalg.matrix_rank(design[sample]) == p:
            starts.append(np.linalg.lstsq(design[sample], y[sample], rcond=None)[0])
    for beta in starts:
        for _ in range(opts["mm_c_steps"]):
            subset = np.argsort(np.abs(y - design @ beta), kind="stable")[:size]
            if np.linalg.matrix_rank(design[subset]) < p:
                break
            beta = np.linalg.lstsq(design[subset], y[subset], rcond=None)[0]
        value = np.partition((y - design @ beta)**2, size - 1)[:size].sum()
        if value < objective:
            best, objective = beta, value
    return best, len(starts) - 1


@dataclass
class Fit:
    forecast: np.ndarray
    fitted: np.ndarray
    coefficients: np.ndarray
    influence: np.ndarray
    weight: np.ndarray
    prior: np.ndarray
    leverage: np.ndarray
    scale: np.ndarray
    info: dict


def fit_robust(train, future, target, kind, day_type, protected, opts, *,
               svd_cut=0., penalty=0., weights=None, elastic_alpha=None):
    """Fit on the training column space and diagnose effective sample influence."""
    x, f, y = np.asarray(train, float), np.asarray(future, float), np.asarray(target, float)
    n, p = x.shape
    if n < 5 or len(y) != n or not all(np.isfinite(a).all() for a in (x, f, y)):
        raise ValueError("Expected aligned finite data and at least five training days")
    unit = max(float(np.median(np.abs(y))), 1e-9)
    y = y / unit
    center, scale_x = x.mean(axis=0), x.std(axis=0)
    # Near-constant rate columns can contain roundoff-only variation. Dividing
    # it by its tiny sample SD invents a direction with unbounded extrapolation.
    resolution = 32 * np.finfo(float).eps * np.maximum(1, np.abs(x).max(axis=0))
    unsupported = scale_x <= resolution
    scale_x[unsupported] = 1
    z, g = (x - center) / scale_x, (f - center) / scale_x
    z[:, unsupported] = 0
    g[:, unsupported] = 0
    u, singular, vt = np.linalg.svd(z, full_matrices=False)
    numeric = singular > max(z.shape) * np.finfo(float).eps * max(singular[0], 1)
    retained = numeric & (singular >= svd_cut * singular[0])
    basis = vt[retained].T
    # Elastic Net works on named columns, but pure least squares and Huber use
    # only estimable directions fitted at the cutoff.
    if elastic_alpha is not None:
        basis = np.eye(p)
    d = np.column_stack((np.ones(n), z @ basis))
    fd = np.column_stack((np.ones(len(f)), g @ basis))
    rank = int(retained.sum()) + 1
    leverage = 1 / n + (u[:, retained]**2).sum(axis=1)
    prior = np.ones(n) if weights is None else np.asarray(weights, float).copy()
    protected = np.asarray(protected, bool)
    day_type = np.asarray(day_type)
    if kind == "gm":
        # Winsorize design influence after robust centering in PC coordinates.
        # The median at each direction is regularized against low donor variation.
        score = z @ basis
        pc_mad = np.array([mad(col) for col in score.T])
        pc_dev = np.maximum(pc_mad, .40 * score.std(axis=0) + 1e-9)
        distance = np.sqrt(np.sum(((score - np.median(score, axis=0)) / pc_dev)**2, axis=1))
        cap = max(np.median(distance) + opts["leverage_k"] * mad(distance), .5)
        prior *= np.maximum(np.minimum(cap / np.maximum(distance, 1e-9), 1)**2,
                            np.where(protected, opts["protected_prior_floor"], .10))
    if np.any(prior <= 0) or not np.isfinite(prior).all():
        raise ValueError("Observation priors must be finite and positive")

    beta = weighted_solve(d, y, prior, penalty)
    residual = y - d @ beta
    floor = opts["scale_floor"]
    q = opts["huber_k"]
    sigma = max(mad(residual), floor)
    row_scale = np.ones(n)
    restarts = 0
    if kind == "relative":
        row_scale = np.maximum(np.abs(d @ beta), .35)
        sigma = max(mad(residual / row_scale), floor)
    elif kind == "day_scale":
        pilot = weighted_solve(d, y, prior * huber_weight(residual / sigma, q), penalty)
        pilot_residual = y - d @ pilot
        sigma = max(mad(pilot_residual), floor)
        for group in np.unique(day_type):
            mask = day_type == group
            own = max(mad(pilot_residual[mask]), floor) if mask.sum() >= 3 else sigma
            shrink = mask.sum() / (mask.sum() + opts["scale_donors"])
            row_scale[mask] = np.clip((own / sigma)**shrink, .55, 1.85)
    elif kind == "mm_lts" and n - rank >= opts["mm_min_residual_df"]:
        beta, restarts = trimmed_start(d, y, opts)
        residual = y - d @ beta
        k0 = opts["mm_scale_k"]
        goal = .5 * (n - rank) / n

        def equation(s):
            return bisquare_rho(residual / s, k0).mean() - goal

        top = max(np.max(np.abs(residual)) * 20, 2 * floor)
        sigma = brentq(equation, floor, top) if equation(floor) > 0 else floor
    precision = row_scale**-2
    # E[min(Z^2,k^2)] for Z approximately standard normal.
    phi = np.exp(-q**2 / 2) / np.sqrt(2 * np.pi)
    beta_normal = 2 * (ndtr(q) - .5 - q * phi) + 2 * q**2 * (1 - ndtr(q))
    nu = opts["t_df"]
    clip_protected = kind in {"gm", "day_scale", "huber_taper"}
    status = "mm_short_window_huber" if kind == "mm_lts" and not restarts else "ok"
    converged = False
    for it in range(1, opts["iterations"] + 1):
        u_res = (y - d @ beta) / (sigma * row_scale)
        weight = huber_weight(u_res, q)
        new_sigma = sigma
        if kind == "joint":
            update = np.average(np.minimum(u_res**2, q**2), weights=prior)
            dof = max(1 - rank / n, .40)
            new_sigma = max(sigma * np.sqrt(update / (beta_normal * dof)), floor)
        elif kind == "student_t":
            weight = (nu + 1) / (nu + u_res**2)
            new_sigma = max(sigma * np.sqrt(np.average(weight * u_res**2, weights=prior)), floor)
        elif kind == "mm_lts" and restarts:
            weight = bisquare_weight(u_res, opts["mm_final_k"])
        elif kind == "huber_taper":
            weight *= .2 + .8 * bisquare_weight(u_res, opts["taper_k"])
        elif kind == "ols":
            weight = np.ones(n)
        if clip_protected:
            weight[protected] = np.maximum(weight[protected], opts["protected_residual_floor"])
        w = weight * prior * precision
        if elastic_alpha is None:
            if np.linalg.matrix_rank(d * np.sqrt(w[:, None])) < d.shape[1]:
                status = "weighted_rank_drop"
                break
            update_beta = weighted_solve(d, y, w, penalty)
        else:
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter("always", ConvergenceWarning)
                elastic = ElasticNet(alpha=elastic_alpha, l1_ratio=opts["elastic_l1_ratio"],
                                     max_iter=20000, tol=1e-8).fit(z, y, sample_weight=w)
            if records:
                status = "elastic_nonconvergence"
                break
            update_beta = np.r_[elastic.intercept_, elastic.coef_]
        diff = max(np.max(np.abs(d @ (update_beta - beta))), abs(new_sigma - sigma))
        beta, sigma = update_beta, new_sigma
        if diff <= opts["tolerance"]:
            converged = True
            break
    if not converged and it == opts["iterations"] and status == "ok":
        status = "iteration_limit"
    fitted, forecast = d @ beta, fd @ beta
    # Frozen-weight case deletion measures direct forecast sensitivity. This is
    # conditional on the final design/fit and does not reselect variables.
    gram = (d.T * w) @ d
    curvature = gram + penalty * np.diag([0, *np.ones(gram.shape[0] - 1)])
    linear = np.linalg.pinv(curvature, hermitian=True) @ (d.T * w)
    weighted_hat = np.einsum("ij,ji->i", d, linear).clip(0, 1)
    deletion = (fd @ linear) * ((y - fitted) / np.maximum(1 - weighted_hat, 1e-8))
    deletion[:, weighted_hat >= 1 - 1e-8] = np.nan
    if elastic_alpha is not None:
        deletion[:] = np.nan  # L1 active-set changes are not covered by the linear approximation.
    coefficient = basis @ beta[1:] * unit
    metadata = {
        "n": n, "p": p, "original_rank": int(numeric.sum()) + 1, "retained_rank": rank,
        "condition": float(singular[0] / singular[numeric][-1]) if numeric.any() else 1.,
        "iterations": it, "status": status, "effective_n": float(w.sum()**2 / (w @ w)),
        "scale": float(sigma * unit), "lts_valid_starts": restarts,
        "unsupported_columns": train.columns[unsupported].tolist(),
    }
    return Fit(forecast * unit, fitted * unit, coefficient, deletion * unit, weight,
               prior, leverage, sigma * row_scale * unit, metadata)


def lemondy_design(cal, *, disjoint=True):
    """Approximate the documented R lm design with known calendar fields."""
    dates = cal.index
    frame = pd.DataFrame({f"weekday_{i}": dates.dayofweek == i for i in range(7)}, index=dates)
    remaining = dates.days_in_month - dates.day
    frame["head_week_1"] = dates.day <= 7
    frame["head_week_2"] = (dates.day <= 14) & ((dates.day > 7) if disjoint else True)
    frame["tail_week_1"] = remaining < 7
    frame["tail_week_2"] = (remaining < 14) & ((remaining >= 7) if disjoint else True)
    frame["holiday"] = cal.is_holiday
    frame["workday"] = cal.is_workday
    frame["weekend"] = cal.is_weekend
    return frame.astype(float)


def lemondy_step(x, y, keep_rows):
    """Backward AIC with rank-aware OLS. Aliased terms add no degrees of freedom."""
    values = y.to_numpy()[keep_rows]
    columns = list(x.columns)
    steps = []

    def score(names):
        d = np.column_stack([np.ones(len(values)), x[names].to_numpy()[keep_rows]])
        beta, _, rank, _ = np.linalg.lstsq(d, values, rcond=None)
        rss = np.mean((values - d @ beta)**2)
        return float(len(values) * np.log(max(rss, np.finfo(float).tiny)) + 2 * rank)

    previous = score(columns)
    while len(columns) > 1:
        scores = {name: score([c for c in columns if c != name]) for name in columns}
        drop = min(scores, key=scores.get)
        if scores[drop] >= previous - 1e-8:
            break
        columns.remove(drop)
        previous = scores[drop]
        steps.append((drop, previous))
    return columns, steps


def lemondy_source_columns(target, purpose):
    """Terms used by the original lm.R, with the month indicators nested."""
    weekly = [f"weekday_{day}" for day in range(7)]
    monthly = ["head_week_1", "head_week_2", "tail_week_1", "tail_week_2"]
    if purpose == "wls" and target == "purchase":
        # The later WLS branch assigns an explicit smaller purchase formula.
        return ["weekday_1", "weekday_4", "weekday_5", "head_week_1", "head_week_2",
                "tail_week_2", "holiday", "workday"]
    return [*weekly, *monthly, "holiday", *([] if target == "purchase" else ["workday", "weekend"])]


def variance_weights(x, residual, target, floor):
    """Feasible GLS using a log residual-variance model and normalized weights."""
    low = floor * np.median(target)
    response = np.log(np.maximum(np.asarray(residual)**2, low**2))
    d = np.column_stack((np.ones(len(x)), np.asarray(x, float)))
    coefficient = np.linalg.lstsq(d, response, rcond=None)[0]
    fitted_log = d @ coefficient
    return np.exp(np.clip(np.median(fitted_log) - fitted_log, -np.log(4), np.log(4)))
