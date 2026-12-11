from types import SimpleNamespace

import pandas as pd
import pytest

from experiments.stage35_ensemble import InsufficientEnsembleHistory, archive_inputs
from src.evaluation import training_history


def test_gemini_inputs_exclude_target_and_other_columns_from_forecast_dates():
    dates = pd.date_range("2014-01-01", "2014-06-30")
    daily = pd.DataFrame({"report_date": dates, "purchase": 1, "redeem": 2, "extra": -999})
    fold_start = pd.Timestamp("2014-05-01")
    history = training_history(daily, fold_start - pd.Timedelta(days=1))
    prediction_dates = pd.date_range(fold_start, periods=31)
    module = SimpleNamespace(add_calendar_features=lambda frame: frame)

    archive_history, archive_future = archive_inputs(module, "v2", history, prediction_dates)

    assert archive_history["dt"].max() == pd.Timestamp("2014-04-30")
    assert set(archive_history.columns) == {"dt", "report_date", "total_purchase_amt", "total_redeem_amt"}
    assert set(archive_future.columns) == {"dt", "report_date"}
    assert pd.DatetimeIndex(archive_future["dt"]).equals(prediction_dates)


def test_gemini_v2_reports_insufficient_original_april_history():
    dates = pd.date_range("2014-01-01", "2014-03-31")
    history = pd.DataFrame({"report_date": dates, "purchase": 1, "redeem": 2})
    module = SimpleNamespace(add_calendar_features=lambda frame: frame)
    future = pd.date_range("2014-04-01", periods=30)

    with pytest.raises(InsufficientEnsembleHistory, match="table_rows=0, neural_rows=31, neural_windows=0"):
        archive_inputs(module, "v2", history, future)
