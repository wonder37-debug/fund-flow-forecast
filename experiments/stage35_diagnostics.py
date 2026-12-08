"""Stage 3.5 reproduction diagnostics and small, prespecified forward probes."""

import argparse
from functools import partial
import hashlib
import json
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage3 import (
    _calendar_segments, build_development_folds, evaluate, feature_table, read_daily,
)
from experiments.stage35_ensemble import (
    DEFAULT_ARCHIVE, InsufficientEnsembleHistory, VERSIONS, load_pipeline, predict_ensemble,
)
from src.evaluation import Fold, TARGET_WEIGHTS, build_folds, fold_actuals, score_forecast, training_history
from src.features.multistep import build_examples
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.models.statistical import LevelWeekday


LEVEL_WINDOWS = (14, 21, 28, 42, 56, 84)
END = pd.Timestamp("2014-08-31")
STAGE3_FREEZE = Path(__file__).resolve().parents[1] / "results/metrics/stage3-freeze/freeze.json"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_raw(archive: Path, raw: Path, output: Path, version: str) -> None:
    """Call the original main, changing only the file locations and CPU thread cap."""
    import os
    import torch

    module = load_pipeline(archive.resolve(), version)
    module.DATA_CANDIDATES = [str(raw.resolve(strict=True))]
    module.OUTPUT_CSV = str(output.resolve())
    if output.exists():
        raise FileExistsError(f"Choose a new reproduction output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    original_cwd = Path.cwd()
    try:
        os.chdir(output.parent)
        module.main()
    finally:
        os.chdir(original_cwd)


def _forecast_frame(dates, purchase, redeem):
    return pd.DataFrame({DATE_COLUMN: dates, "purchase": purchase, "redeem": redeem})


def _stage_predictions(daily: pd.DataFrame, fold: Fold) -> tuple[dict, np.ndarray]:
    examples = build_examples(daily, [fold.cutoff], max_horizon=len(fold.future_dates))
    dates = fold.future_dates
    forecasts = {
        model: _forecast_frame(dates, *(examples[f"stat_{model}_{target}"].to_numpy() for target in TARGET_COLUMNS))
        for model in ("B3", "cal_workday", "blend_equal", "route_special")
    }
    return forecasts, examples["stat_cal_workday_redeem"].to_numpy()


def _level_prediction(history, future, column, window, *, trend=False):
    data = history.loc[:, [DATE_COLUMN, column]].rename(columns={column: "redeem"})
    model = LevelWeekday("redeem", level_days=window, profile_days=84, trend=trend)
    return model.fit(data).predict(future).to_numpy()


def _month_shape(history, dates, cutoff):
    """Estimate exact day-of-month factors after removing a causal weekday baseline."""
    values = history.set_index(DATE_COLUMN)["redeem"].astype(float)
    grouping = values.groupby(values.index.dayofweek)
    prior = grouping.transform(lambda group: group.shift().rolling(8, min_periods=4).median())
    relative = np.log((values[values.gt(0)] / prior[prior.gt(0)]).dropna())
    relative = relative.loc[relative.index > cutoff - pd.Timedelta(days=168)]
    stats = relative.groupby(relative.index.day).agg(["median", "count"])
    centers = stats["median"] - relative.median()
    # Three pseudo-observations at the pooled level attenuate sparse day effects.
    factors = np.exp(centers * stats["count"] / (stats["count"] + 3)).clip(0.8, 1.25)
    return factors.reindex(dates.day, fill_value=1.0).to_numpy()


def _probes(daily, fold, stage, adjusted):
    cutoff, dates = fold.cutoff, fold.future_dates
    history = daily.loc[daily[DATE_COLUMN].le(cutoff)].reset_index(drop=True)
    future = pd.DataFrame({DATE_COLUMN: dates})
    recent = history.tail(84)
    shape84 = recent.groupby(recent[DATE_COLUMN].dt.dayofweek)["redeem"].mean()
    weekday_means = shape84.reindex(dates.dayofweek).to_numpy()
    holiday_ratio = np.divide(adjusted, weekday_means, out=np.ones_like(weekday_means), where=weekday_means > 0)
    route = stage["route_special"]
    for window in LEVEL_WINDOWS:
        values = _level_prediction(history, future, "redeem", window) * holiday_ratio
        yield f"redeem_level_{window}", route.assign(redeem=values)
    level = _level_prediction(history, future, "redeem", 28) * holiday_ratio
    yield "redeem_level_28_month_day", route.assign(redeem=level * _month_shape(history, dates, cutoff))
    trend = _level_prediction(history, future, "redeem", 28, trend=True) * holiday_ratio
    yield "redeem_level_28_damped", route.assign(redeem=trend)
    channels = sum(_level_prediction(history, future, column, 28) for column in ("consume_amt", "transfer_amt"))
    yield "redeem_level_28_channels", route.assign(redeem=channels * holiday_ratio)


def _metrics(actual: pd.DataFrame, forecast: pd.DataFrame) -> dict:
    scores, errors = score_forecast(actual, forecast)
    for target in TARGET_COLUMNS:
        e = errors[f"{target}_relative_error"].dropna()
        signed = (forecast[target] - actual[target]).loc[e.index]
        total = actual[target].sum()
        scores[f"{target}_total_bias"] = forecast[target].sum() / total - 1 if total > 0 else np.nan
        for threshold in (10, 20, 30, 40):
            scores[f"{target}_within_{threshold}"] = e.le(threshold / 100).mean()
        scores[f"{target}_excess_over_30"] = (e - 0.30).clip(lower=0).mean()
        scores[f"{target}_severe_over"] = (e.gt(0.30) & signed.gt(0)).mean()
        scores[f"{target}_severe_under"] = (e.gt(0.30) & signed.lt(0)).mean()
        scores[f"{target}_over_rate"] = signed.gt(0).mean()
        scores[f"{target}_under_rate"] = signed.lt(0).mean()
        scores[f"{target}_proxy_linear"] = 10 * (1 - e / 0.30).clip(lower=0).mean()
        scores[f"{target}_proxy_clipped_exp"] = (
            10 * np.where(e.le(0.30), np.exp(-e / 0.30), 0).mean() if len(e) else np.nan
        )
    for metric in ("bad_day_rate", "within_10", "within_20", "within_30", "within_40",
                   "excess_over_30", "proxy_linear", "proxy_clipped_exp"):
        scores[f"weighted_{metric}"] = sum(w * scores[f"{t}_{metric}"] for t, w in TARGET_WEIGHTS.items())
    return scores


def _folds() -> dict[str, Fold]:
    existing = (*build_development_folds(), build_folds()[-1])
    return {
        **{f"{fold.future_dates[0]:%Y-%m-%d}_{fold.role}": fold for fold in existing},
        **{f"{fold.future_dates[0]:%Y-%m-%d}_month_start_30": fold for fold in build_folds("fixed30")},
    }


def run_backtest(archive: Path, daily_path: Path, output: Path, *, statistical_only: bool) -> None:
    if not statistical_only:
        import torch

        torch.set_num_threads(2)
    daily = read_daily(daily_path, END)
    output.mkdir(parents=True, exist_ok=False)
    modules = {} if statistical_only else {v: load_pipeline(archive, v) for v in VERSIONS}
    for module in modules.values():
        module.CatBoostRegressor = partial(module.CatBoostRegressor, allow_writing_files=False)
    metrics, days, segments, failures = [], [], [], []
    for fold_id, fold in _folds().items():
        print(fold_id, flush=True)
        forecasts, adjusted = _stage_predictions(daily, fold)
        forecasts.update(_probes(daily, fold, forecasts, adjusted))
        history = training_history(daily, fold.cutoff)
        for v, module in modules.items():
            try:
                results = predict_ensemble(module, v, history, fold.future_dates)
            except InsufficientEnsembleHistory as exc:
                failures.append({"fold": fold_id, "model": f"gemini_{v}", "reason": str(exc)})
                continue
            for variant, prediction in results.items():
                suffix = "" if variant == "original" else f"_{variant}"
                forecasts[f"gemini_{v}{suffix}"] = prediction
        actual = fold_actuals(daily, fold)
        calendar, day_types, horizons = _calendar_segments(fold)
        for model, forecast in forecasts.items():
            row = {"fold": fold_id, "model": model, "cutoff": fold.cutoff, "role": fold.role}
            metrics.append({**row, **_metrics(actual, forecast)})
            observations = actual.rename(columns={t: f"{t}_actual" for t in TARGET_COLUMNS})
            observations = observations.assign(**{f"{t}_predicted": forecast[t] for t in TARGET_COLUMNS})
            days.append(observations.assign(**row, day_type=calendar["day_type"], horizon_day=calendar["horizon_day"]))
            for name, mask in (day_types | horizons).items():
                if mask.any():
                    a = actual.loc[mask].reset_index(drop=True)
                    p = forecast.loc[mask].reset_index(drop=True)
                    segments.append({**row, "segment": name, "days": len(a), **_metrics(a, p)})
    for name, rows in (("fold_metrics", metrics), ("daily_predictions", days),
                       ("segment_metrics", segments), ("unavailable", failures)):
        if name == "daily_predictions":
            table = pd.concat(rows, ignore_index=True)
        else:
            columns = ["fold", "model", "reason"] if name == "unavailable" else None
            table = pd.DataFrame(rows, columns=columns)
        table.to_csv(output / f"{name}.csv", index=False)
    provenance = {
        "daily_sha256": sha256(daily_path),
        "archive_source_sha256": {v: sha256(Path(m.__file__)) for v, m in modules.items()},
        "runner_source_sha256": {path.name: sha256(path) for path in (
            Path(__file__), Path(__file__).with_name("stage35_ensemble.py")
        )},
        "folds": {name: {"cutoff": f"{fold.cutoff:%Y-%m-%d}", "days": len(fold.future_dates)} for name, fold in _folds().items()},
        "environment": {package: package_version(package) for package in
                        ("pandas", "numpy", "scipy", *(() if statistical_only else ("catboost", "lightgbm", "torch")))},
    }
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def run_stage3_reference(daily_path: Path, output: Path) -> None:
    daily = read_daily(daily_path, END)
    freeze = json.loads(STAGE3_FREEZE.read_text(encoding="utf-8"))
    identifiers = {"cal_workday", *freeze["models"].values()}
    candidates = [candidate for candidate in freeze["candidates"] if candidate["id"] in identifiers]
    examples = feature_table(daily, END, Path("data/cache/stage3-features"))
    tables = {}
    for fold_id, fold in _folds().items():
        for filename, table in evaluate(daily, examples, (fold,), candidates).items():
            tables.setdefault(filename, []).append(table.assign(fold=fold_id))
    output.mkdir(parents=True, exist_ok=False)
    for filename, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(output / filename, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    sub = parser.add_subparsers(dest="command", required=True)
    raw = sub.add_parser("raw")
    raw.add_argument("version", choices=VERSIONS)
    raw.add_argument("--raw", type=Path, default=Path("Purchase Redemption Data/user_balance_table.csv"))
    raw.add_argument("--output", type=Path, required=True)
    backtest = sub.add_parser("backtest")
    backtest.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    backtest.add_argument("--output", type=Path, required=True)
    backtest.add_argument("--statistical-only", action="store_true")
    reference = sub.add_parser("stage3-reference")
    reference.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    reference.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "raw":
        run_raw(args.archive, args.raw, args.output, args.version)
    elif args.command == "stage3-reference":
        run_stage3_reference(args.daily, args.output)
    else:
        run_backtest(args.archive, args.daily, args.output, statistical_only=args.statistical_only)


if __name__ == "__main__":
    main()
