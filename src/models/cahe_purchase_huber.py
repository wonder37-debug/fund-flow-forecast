"""Fixed-scale Huber IRLS for the frozen CP-OLS purchase design."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models.chuanyu_reconstructed import P_COL, ChuanyuConfig, prepare_chuanyu_window

CONFIG = ChuanyuConfig("CAHE")
MAD_FACTOR = 1.4826
HUBER_K = 1.345
MAX_ITERATIONS = 500
FIT_TOLERANCE = 1e-8


@dataclass(frozen=True)
class HuberFit:
    n_samples: int
    n_features: int
    ols_rank: int | None = None
    rank: int | None = None
    scale: float = np.nan
    iterations: int = 0
    status: str = "nonfinite_input"
    coef: np.ndarray | None = None
    intercept: float = np.nan
    weights: np.ndarray | None = None

    @property
    def converged(self):
        return self.status in {"converged", "perfect_fit"}

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if self.coef is None:
            return np.full(len(x), np.nan)
        return x @ self.coef + self.intercept


def _weights(residual, threshold):
    magnitude = np.abs(residual)
    weight = np.ones_like(magnitude)
    np.divide(threshold, magnitude, out=weight, where=magnitude > threshold)
    return weight


def fit_huber(x, y, ols, *, max_iterations=MAX_ITERATIONS):
    """Use the dense LinearRegression intercept and relative SVD cutoff."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or not len(x) or y.shape != (len(x),) or max_iterations < 1:
        raise ValueError("Huber requires aligned, nonempty training arrays and a positive budget")
    fit = HuberFit(*x.shape)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return fit

    rcond = max(x.shape) * np.finfo(x.dtype).eps  # sklearn 1.7 dense LinearRegression.
    previous = ols.predict(x)
    residual = y - previous
    fit = replace(fit, ols_rank=ols.rank_, rank=ols.rank_, status="nonfinite_residual")
    if not np.isfinite(residual).all():
        return fit
    scale = MAD_FACTOR * np.median(np.abs(residual - np.median(residual)))
    fit = replace(fit, scale=float(scale))
    # Treat residuals at floating-point resolution as an exact fit.
    resolution = rcond * np.max(np.abs(y))
    if np.max(np.abs(residual)) <= resolution:
        return replace(fit, status="perfect_fit", coef=ols.coef_, intercept=ols.intercept_,
                       weights=np.ones(len(x)))
    threshold = HUBER_K * scale
    if not np.isfinite(threshold) or threshold <= resolution:
        return replace(fit, status="degenerate_scale")

    for iteration in range(1, max_iterations + 1):
        weight = _weights(residual, threshold)
        x_mean = np.average(x, axis=0, weights=weight)
        y_mean = np.average(y, weights=weight)
        roots = np.sqrt(weight)
        # Center by weighted means, then fit on the original feature columns.
        design = (x - x_mean) * roots[:, None]
        target = (y - y_mean) * roots
        if not np.isfinite(design).all() or not np.isfinite(target).all():
            return replace(fit, iterations=iteration, status="nonfinite_weighted_design")
        try:
            coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=rcond)
        except np.linalg.LinAlgError:
            return replace(fit, iterations=iteration, status="lstsq_failed")
        intercept = y_mean - x_mean @ coef
        fitted = x @ coef + intercept
        residual = y - fitted
        if not np.isfinite(residual).all():
            return replace(fit, iterations=iteration, rank=rank, status="nonfinite_residual")
        if np.max(np.abs(fitted - previous)) <= FIT_TOLERANCE * scale:
            status = "converged" if rank == ols.rank_ else "weighted_rank_changed"
            return replace(fit, iterations=iteration, rank=rank, status=status, coef=coef,
                           intercept=intercept, weights=_weights(residual, threshold))
        previous = fitted
    return replace(fit, iterations=iteration, rank=rank, status="max_iterations", coef=coef,
                   intercept=intercept, weights=_weights(residual, threshold))


def predict_purchase_pair(daily, *, cutoff, pred_dates):
    dates = pd.DatetimeIndex(pred_dates)
    cutoff = pd.Timestamp(cutoff)
    if (dates.empty or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
            or pd.isna(cutoff) or (dates <= cutoff).any()):
        raise ValueError("Forecast dates must be unique, ordered, and strictly after cutoff")
    train, test = prepare_chuanyu_window(daily, cutoff=cutoff, pred_dates=dates, config=CONFIG)
    x = train[list(CONFIG.purchase_features)].to_numpy(dtype=float)
    future = test[list(CONFIG.purchase_features)].to_numpy(dtype=float)
    y = train[P_COL].to_numpy(dtype=float)
    if not len(x):
        raise ValueError("No CP-OLS training rows")
    pair = pd.DataFrame(np.nan, index=test.index, columns=["cp_ols", "cp_huber"])
    if not all(np.isfinite(values).all() for values in (x, y, future)):
        return pair, HuberFit(*x.shape)
    ols = LinearRegression().fit(x, y)
    fit = fit_huber(x, y, ols)
    pair["cp_ols"] = ols.predict(future)
    prediction = fit.predict(future)
    if fit.coef is not None and not np.isfinite(prediction).all():
        return pair, replace(fit, status="nonfinite_prediction")
    pair["cp_huber"] = prediction
    return pair, fit
