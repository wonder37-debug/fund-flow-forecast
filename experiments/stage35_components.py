"""Measure archived ensemble members and causal versus fold-fitted residuals."""

from functools import partial
import sys

import numpy as np
import pandas as pd

from experiments.stage35_ensemble import ARCHIVE_COLUMNS, VERSIONS, archive_inputs
from src.evaluation import DAILY_COLUMNS
from src.models.baselines import DATE_COLUMN


MEMBERS = {
    "v1": {"catboost": "cb", "lgbm_amount": "lgb", "nlinear": "nl", "minisofts": "sf"},
    "v2": {"catboost": "cb", "lgbm_residual": "lgbr", "lgbm_amount": "lgb", "nlinear": "nl", "minisofts": "sf"},
}
MIN_RESIDUAL_ORIGIN = pd.Timestamp("2014-03-28")


def _trace_archived_call(module, version, source, future):
    """Capture named predictions on return, without editing the trusted local archive."""
    _, _, name = VERSIONS[version]
    predict = getattr(module, name)
    local = {}
    previous = sys.getprofile()

    def capture(frame, event, arg):
        if event == "return" and frame.f_code is predict.__code__ and arg is not None:
            local.update(frame.f_locals)

    sys.setprofile(capture)
    try:
        p, r, _, _ = predict(source, future["dt"].iat[0].strftime("%Y-%m-%d"), future, calibrate=False)
    finally:
        sys.setprofile(previous)
    members = {
        member: np.column_stack([local[f"p_{name}"], local[f"r_{name}"]])
        for member, name in MEMBERS[version].items()
    }
    reference = np.column_stack([p, r])
    np.testing.assert_allclose(np.mean(list(members.values()), axis=0), reference, rtol=1e-12, atol=1e-5)
    return reference, members, local


def ensemble_ablation(module, version: str, history: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    source, future = archive_inputs(module, version, history, dates)
    if version == "v1":
        calibrate = module.apply_isomorphic_holiday_calibration
    else:
        calibrate = module.apply_v2_calibration

    def adjusted(raw, local):
        out = []
        for index, (short, column) in enumerate(zip(("p", "r"), ARCHIVE_COLUMNS.values(), strict=True)):
            values, _ = calibrate(
                local["tr_trunc"], future, local[f"b{short}_tr"], local[f"b{short}_tg"], raw[:, index], column
            )
            out.append(np.maximum(values, 0.0))
        return np.column_stack(out)

    def frame(pred):
        return pd.DataFrame({DATE_COLUMN: dates, "purchase": pred[:, 0], "redeem": pred[:, 1]})

    raw, members, local = _trace_archived_call(module, version, source, future)
    results = {"original": adjusted(raw, local), "no_calibration": raw, **members}
    for removed in members:
        remaining = [prediction for name, prediction in members.items() if name != removed]
        results[f"without_{removed}"] = adjusted(np.mean(remaining, axis=0), local)
    if version == "v1":
        recent_start = "2014-03-01"
        shortened = source.loc[source["dt"].ge(recent_start)].reset_index(drop=True)
        if len(shortened) >= 28 + len(dates):
            forecast, _, state = _trace_archived_call(module, version, shortened, future)
            results["neural_start_march"] = adjusted(forecast, state)
    return {name: frame(pred) for name, pred in results.items()}


def labeled_residual_rows(rows: pd.DataFrame, daily: pd.DataFrame, target: str, cutoff: pd.Timestamp) -> pd.DataFrame:
    matured = rows.loc[rows[DATE_COLUMN].le(cutoff)].copy()
    if matured["origin"].ge(matured[DATE_COLUMN]).any():
        raise ValueError("Residual training rows require origins strictly before target dates")
    labels = daily.loc[daily[DATE_COLUMN].le(cutoff), [DATE_COLUMN, target]]
    fitted = matured.merge(labels, on=DATE_COLUMN, how="left", validate="many_to_one")
    if fitted[target].isna().any():
        raise ValueError("Residual training rows contain missing historical labels")
    return fitted


def _calendar_input(module, dates: pd.DatetimeIndex) -> pd.DataFrame:
    return module.add_calendar_features(pd.DataFrame({"dt": dates}))


def _residual_features(module, observed, future, target, origin):
    column = ARCHIVE_COLUMNS[target]
    _, forecast, weekly = module.fit_predict_periodic_base(observed, future, column)
    recent = float(observed[column].tail(28).mean()) / max(1., float(observed[column].mean()))
    columns = module.TAB_FEATURES[:17]
    return future[columns].assign(
        **{DATE_COLUMN: future["dt"], "origin": origin, "base": forecast,
           "base_pred_log": np.log(np.maximum(forecast, 1.0)),
           "fw_feat": future["weekday"].map(weekly), "wd_recent_ratio": recent}
    )


def prepare_forward_rows(module, daily, last_date):
    """Compute as-of features once for weekly historical origins."""
    history = daily.loc[daily[DATE_COLUMN].between("2014-03-01", last_date), list(DAILY_COLUMNS)]
    history = history.rename(columns=ARCHIVE_COLUMNS).rename(columns={DATE_COLUMN: "dt"})
    history = module.add_calendar_features(history)
    rows = {target: [] for target in ARCHIVE_COLUMNS}
    for origin in pd.date_range(MIN_RESIDUAL_ORIGIN, last_date, freq="7D"):
        training = history.loc[history["dt"].le(origin)]
        forecast_end = min(last_date, origin + pd.Timedelta(days=31))
        if forecast_end <= origin:
            continue
        future = _calendar_input(module, pd.date_range(origin + pd.Timedelta(days=1), forecast_end))
        for target in ARCHIVE_COLUMNS:
            rows[target].append(_residual_features(module, training, future, target, origin))
    return {target: pd.concat(parts, ignore_index=True) for target, parts in rows.items()}


def residual_ablation(module, rows, daily, dates):
    """Change only the baseline/weekday fit on otherwise identical dated training rows."""
    cutoff = dates[0] - pd.Timedelta(days=1)
    known = daily.loc[daily[DATE_COLUMN].between("2014-03-01", cutoff), list(DAILY_COLUMNS)]
    observed = module.add_calendar_features(known.rename(columns=ARCHIVE_COLUMNS | {DATE_COLUMN: "dt"}))
    future = _calendar_input(module, dates)
    forecasts = {name: pd.DataFrame({DATE_COLUMN: dates}) for name in ("forward", "fold_fitted")}
    features = module.TAB_FEATURES
    estimator = partial(
        module.CatBoostRegressor, loss_function="MAE", iterations=150, learning_rate=0.04,
        depth=3, l2_leaf_reg=5.0, random_seed=42, verbose=False, thread_count=2,
    )
    for target, column in ARCHIVE_COLUMNS.items():
        labeled = labeled_residual_rows(rows[target], daily, target, cutoff)
        if labeled[DATE_COLUMN].nunique() < 21:
            return {}
        target_calendar = _calendar_input(module, pd.DatetimeIndex(labeled[DATE_COLUMN]))
        _, folded_base, weekday = module.fit_predict_periodic_base(observed, target_calendar, column)
        folded = labeled.assign(base=folded_base, base_pred_log=np.log(np.maximum(folded_base, 1.0)),
                                fw_feat=target_calendar["weekday"].map(weekday).to_numpy())
        test = _residual_features(module, observed, future, target, cutoff)
        for name, training in (("forward", labeled), ("fold_fitted", folded)):
            labels = np.log(np.maximum(training[target], 1.0) / np.maximum(training["base"], 1.0))
            weights = 1 / training.groupby(DATE_COLUMN)["base"].transform("size")
            learner = estimator().fit(training[features], labels, sample_weight=weights)
            forecasts[name][target] = test["base"] * np.exp(np.clip(learner.predict(test[features]), -0.4, 0.4))
    return forecasts
