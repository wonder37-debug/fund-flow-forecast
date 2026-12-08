"""Run the archived ensemble against the project's fold protocol."""

from pathlib import Path
from types import ModuleType
import warnings

import numpy as np
import pandas as pd

from src.evaluation import DAILY_COLUMNS
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS


DEFAULT_ARCHIVE = Path("tianchi_fund_flow_archive")
VERSIONS = {
    "v1": ("2014-03-01", "2014-01-01", "run_ensemble_for_window"),
    "v2": ("2014-04-01", "2014-03-01", "run_v2_window"),
}
ARCHIVE_COLUMNS = dict(zip(TARGET_COLUMNS, ("total_purchase_amt", "total_redeem_amt")))


class InsufficientEnsembleHistory(ValueError):
    """The original fixed training start leaves no valid training sample."""


def load_pipeline(archive: Path, version: str):
    if version not in VERSIONS:
        raise ValueError(f"Unknown Ensemble pipeline: {version}")
    source = archive / "02_v1_v2_algorithms_and_code" / f"tianchi_fund_flow_pipeline_{version}.py"
    if not source.is_file():
        raise FileNotFoundError(f"Archived ensemble pipeline required: {source}")
    module = ModuleType(f"tianchi_ensemble_{version}")
    module.__file__ = str(source)
    # The archived scripts suppress warnings at import. Keep that local to the import.
    with warnings.catch_warnings():
        exec(compile(source.read_bytes(), source, "exec"), module.__dict__)
    return module


def _date_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"dt": dates, DATE_COLUMN: dates.strftime("%Y%m%d").astype("int64")})


def archive_inputs(module, version: str, history: pd.DataFrame, dates: pd.DatetimeIndex):
    observed = history.loc[:, list(DAILY_COLUMNS)].reset_index(drop=True)
    past = pd.DatetimeIndex(observed[DATE_COLUMN])
    if not len(past) or not len(dates) or past.hasnans or dates.hasnans:
        raise ValueError("Ensemble requires known training and forecast dates")
    forecast_start = past[-1] + pd.Timedelta(days=1)
    if not past.equals(pd.date_range(past[0], past[-1])) or not dates.equals(pd.date_range(forecast_start, periods=len(dates))):
        raise ValueError("Ensemble requires contiguous history and dates immediately after its cutoff")
    table_start, neural_start, _ = VERSIONS[version]
    table_rows = int((past >= table_start).sum())
    neural_rows = int((past >= neural_start).sum())
    neural_windows = max(0, neural_rows - 28 - len(dates) + 1)
    if table_rows == 0 or neural_windows == 0:
        raise InsufficientEnsembleHistory(
            f"table_rows={table_rows}, neural_rows={neural_rows}, neural_windows={neural_windows}"
        )
    values = observed[list(TARGET_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values[past >= neural_start] == 0).any():
        raise ValueError("Ensemble requires finite nonnegative amounts and positive neural training amounts")
    source = _date_frame(past)
    for target, archive_column in ARCHIVE_COLUMNS.items():
        source[archive_column] = observed[target]
    return module.add_calendar_features(source), module.add_calendar_features(_date_frame(dates))


def predict_ensemble(module, version: str, history: pd.DataFrame, dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Fit once, then obtain the original forecasts with and without post-calibration."""
    source, future = archive_inputs(module, version, history, dates)
    table_start, _, function_name = VERSIONS[version]
    p, r, _, _ = getattr(module, function_name)(source, dates[0].strftime("%Y-%m-%d"), future, calibrate=False)
    forecasts = {"uncalibrated": pd.DataFrame({DATE_COLUMN: dates, "purchase": p, "redeem": r})}
    truncated = source.loc[source["dt"].ge(table_start)].reset_index(drop=True)
    calibrated = {DATE_COLUMN: dates}
    periodic = {DATE_COLUMN: dates}
    weekday_only = {DATE_COLUMN: dates}
    for target, column in ARCHIVE_COLUMNS.items():
        raw = forecasts["uncalibrated"][target].to_numpy()
        if version == "v1":
            base_train, base_future, weekday = module.fit_predict_periodic_base(truncated, future, column)
            values, _ = module.apply_isomorphic_holiday_calibration(
                truncated, future, base_train, base_future, raw, column
            )
        else:
            base_train, base_future, weekday, workday = module.fit_predict_periodic_base_v2(
                truncated, future, column
            )
            values, _ = module.apply_v2_calibration(truncated, future, base_train, base_future, raw, column)
        weekly_shape = future["weekday"].map(weekday)
        if version == "v2":
            weekly_shape = weekly_shape.mask(future["dt"].dt.date.isin(module.PRE_HOLIDAY_MAKEUP_SUNDAYS), workday)
        calibrated[target] = np.maximum(values, 0.0)
        periodic[target] = base_future
        weekday_only[target] = np.asarray(weekly_shape) * (base_future.mean() / weekly_shape.mean())
    forecasts["original"] = pd.DataFrame(calibrated)
    forecasts["periodic_base"] = pd.DataFrame(periodic)
    forecasts["weekday_only_same_level"] = pd.DataFrame(weekday_only)
    return forecasts
