"""Run the bounded Stage 3.5 study on real cutoff-scoped daily data."""

import argparse
from functools import partial
from importlib.metadata import version as package_version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from experiments.stage3 import _calendar_segments, _fold_samples, feature_table, forecast_candidate, read_daily
from experiments.stage35_components import ensemble_ablation, prepare_forward_rows, residual_ablation
from experiments.stage35_diagnostics import END, STAGE3_FREEZE, _folds, _level_prediction, _metrics, sha256
from experiments.stage35_ensemble import DEFAULT_ARCHIVE, InsufficientEnsembleHistory, load_pipeline
from experiments.stage35_optimization import (
    EVENT_SHRINK, LEVEL_SHORT_SHARE, SHIFT_FRACTION, blended, ordinary_redeem_blend, shift_transfer,
    statistical_variants, with_redeem,
)
from src.evaluation import DAILY_COLUMNS, Fold, fold_actuals, training_history
from src.models.baselines import DATE_COLUMN
from src.submission import SUBMISSION_DATES, write_submission


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("data/cache/stage35/formal")
PROGRAM_CONFIG = ROOT / "configs/stage3.json"
SELECTION_POOL = (
    "route_special", "robust84", "robust84_28", "ewma28", "split84", "robust84_month_buckets",
    "robust84_month_fourier", "robust84_isomorphic", "phase3_backup_robust",
    "phase3_purchase_mix_robust", "v1_robust", "v1_level_blend", "phase3_v1_purchase_robust",
    "phase3_backup_v1_shape", "phase3_backup_tree50",
)


def _setup(archive, daily):
    import torch

    torch.set_num_threads(2)
    modules = {v: load_pipeline(archive, v) for v in ("v1", "v2")}
    for module in modules.values():
        module.CatBoostRegressor = partial(module.CatBoostRegressor, allow_writing_files=False)
    archived_rows = prepare_forward_rows(modules["v1"], daily, END)
    return modules, archived_rows


def _stage3_candidates():
    config = json.loads(PROGRAM_CONFIG.read_text(encoding="utf-8"))
    freeze = json.loads(STAGE3_FREEZE.read_text(encoding="utf-8"))
    by_name = {row["id"]: row for row in config["candidates"]}
    backup = next(row for row in freeze["candidates"] if row["id"] == freeze["models"]["backup"])
    models = {"stage3_backup": backup, "ridge_log": by_name["ridge_log_amount"], "ridge_residual": by_name["ridge_ratio"]}
    tree = by_name["lightgbm_relative_mae"]
    for name, objective, loss in (
        ("lgbm_amount_mae", "direct_amount", "l1"),
        ("lgbm_relative_mae", "direct_amount", "relative_l1"),
        ("lgbm_log_residual", "log_residual", "l1"),
    ):
        models[name] = tree | {"model": tree["model"] | {"objective": objective, "loss": loss}}
    return models


def forecast_fold(daily, examples, modules, residual_rows, fold):
    training, future = _fold_samples(examples, daily, fold)
    history = daily.loc[daily[DATE_COLUMN].le(fold.cutoff)].reset_index(drop=True)
    date_history = training_history(history, fold.cutoff)
    dates = fold.future_dates
    forecasts = {}
    for name in ("cal_workday", "route_special"):
        forecasts[name], _ = forecast_candidate(training, future, {"id": name, "stat": name})
    last = history.tail(84)
    day_of_week = last.groupby(last[DATE_COLUMN].dt.dayofweek)["redeem"].mean()
    b5 = day_of_week.reindex(dates.dayofweek).to_numpy()
    forecasts.update(statistical_variants(history, dates, forecasts["route_special"], forecasts["cal_workday"], b5))
    for name, candidate in _stage3_candidates().items():
        forecasts[name], _ = forecast_candidate(training, future, candidate)

    failures = []
    for version, module in modules.items():
        try:
            ablations = ensemble_ablation(module, version, date_history, dates)
        except InsufficientEnsembleHistory as exc:
            failures.append({"model": f"gemini_{version}", "reason": str(exc)})
            continue
        forecasts.update({f"gemini_{version}_{name}": values for name, values in ablations.items()})
    residual = residual_ablation(modules["v1"], residual_rows, date_history, dates)
    forecasts.update({f"catboost_residual_{name}": values for name, values in residual.items()})
    if not residual:
        failures.append({"model": "catboost_residual_pair", "reason": "fewer than 21 unique matured labels after warmup"})

    route, robust = forecasts["route_special"], forecasts["robust84"]
    backup = forecasts["stage3_backup"]
    forecasts["phase3_backup_robust"] = with_redeem(backup, robust)
    anchored = forecasts["phase3_backup_robust"]
    ordinary = future["is_ordinary"]
    tree = forecasts["lgbm_relative_mae"]
    for share, name in ((0.5, "tree50"), (0.75, "tree75"), (1.0, "ordinary_tree")):
        forecasts[f"phase3_backup_{name}"] = ordinary_redeem_blend(
            anchored, tree, ordinary, normalize=False, share=share
        )
    forecasts["phase3_purchase_mix_robust"] = with_redeem(blended(route, backup, 0.5), robust)
    if "gemini_v1_original" in forecasts:
        v1 = forecasts["gemini_v1_original"]
        forecasts["v1_robust"] = with_redeem(v1, robust)
        forecasts["v1_level_blend"] = with_redeem(v1, blended(v1, robust, 0.5))
        forecasts["phase3_v1_purchase_robust"] = with_redeem(blended(route, v1, 0.5), robust)
        forecasts["v1_robust_isomorphic"] = with_redeem(v1, forecasts["robust84_isomorphic"])
        forecasts["phase3_backup_v1_shape"] = ordinary_redeem_blend(
            anchored, forecasts["gemini_v1_no_calibration"], ordinary, normalize=True
        )
    if "gemini_v2_original" in forecasts:
        v2 = forecasts["gemini_v2_original"]
        forecasts["v2_robust"] = with_redeem(v2, robust)
        forecasts["v1_v2_equal"] = blended(forecasts["gemini_v1_original"], v2, 0.5)
    return forecasts, failures


def _collect(daily, fold, fold_id, predictions, metrics, segments, details):
    actual = fold_actuals(daily, fold)
    calendar, day_types, horizons = _calendar_segments(fold)
    for model_id, forecast in predictions.items():
        context = {"fold": fold_id, "model": model_id, "role": fold.role, "cutoff": fold.cutoff}
        metrics.append(context | _metrics(actual, forecast))
        joined = actual.rename(columns={t: f"{t}_actual" for t in ("purchase", "redeem")})
        joined = joined.assign(**{f"{t}_predicted": forecast[t] for t in ("purchase", "redeem")})
        details.append(joined.assign(**context, horizon_day=calendar["horizon_day"], day_type=calendar["day_type"]))
        for segment, mask in (day_types | horizons).items():
            if mask.any():
                a = actual.loc[mask].reset_index(drop=True)
                p = forecast.loc[mask].reset_index(drop=True)
                segments.append(context | {"segment": segment, "days": len(a)} | _metrics(a, p))


def _selection_runs(frame):
    main = frame.loc[frame["fold"].str.endswith(("_selection", "_holdout")) & frame["model"].isin(SELECTION_POOL)]
    rows = []
    for target, error in (("joint", "weighted_mape"), ("redeem", "redeem_mape")):
        pivot = main.pivot(index="fold", columns="model", values=error).sort_index()
        for index in range(2, len(pivot)):
            past = pivot.iloc[:index].dropna(axis=1)
            for rule, weights in (("equal", np.ones(index)), ("recent", np.arange(1, index + 1))):
                ranking = past.mul(weights, axis=0).sum(axis=0) / weights.sum()
                selected = ranking.idxmin()
                test = pivot.iloc[index]
                rows.append({"target": target, "rule": rule, "next_fold": test.name, "winner": selected,
                             "history": "|".join(past.index), "score": test[selected], "base": test["route_special"]})
    return pd.DataFrame(rows)


def _event_windows(daily):
    events = (
        ("pre_national_day", pd.date_range("2013-09-29", "2013-09-30")),
        ("post_labor_day_control", pd.date_range("2014-05-04", "2014-05-06")),
    )
    output = []
    for event, dates in events:
        history = daily.loc[daily[DATE_COLUMN].lt(dates[0])].reset_index(drop=True)
        future = pd.DataFrame({DATE_COLUMN: dates})
        # These are ordinary-shape counterfactuals. The shift scenario leaves their window sums unchanged.
        channels = {
            c: _level_prediction(history, future, c, 84 if c != "consume_amt" else 28)
            for c in ("tftocard_amt", "transfer_amt", "consume_amt")
        }
        for variant, fraction in (("ordinary_shape", 0.0), ("transfer_shift", SHIFT_FRACTION)):
            transfer = shift_transfer(channels["transfer_amt"], dates, [dates[0]], fraction=fraction)
            card = shift_transfer(channels["tftocard_amt"], dates, [dates[0]], fraction=fraction)
            prediction = future.assign(transfer_amt=transfer, tftocard_amt=card, redeem=transfer + channels["consume_amt"])
            for metric in ("tftocard_amt", "transfer_amt", "redeem"):
                actual = daily.set_index(DATE_COLUMN).loc[dates, metric].to_numpy()
                predicted = prediction[metric].to_numpy()
                for day, a, p in zip(dates, actual, predicted, strict=True):
                    output.append({"event": event, "variant": variant, "target": metric,
                                   DATE_COLUMN: day, "actual": a, "predicted": p,
                                   "relative_error": abs(p - a) / max(a, 1)})
    return pd.DataFrame(output)


def _write_tables(output, daily, metrics, daily_rows, segments, failures):
    fold_metrics = pd.DataFrame(metrics)
    predictions = pd.concat(daily_rows, ignore_index=True)
    tables = {
        "fold_metrics": fold_metrics, "daily_predictions": predictions, "segment_metrics": pd.DataFrame(segments),
        "unavailable": pd.DataFrame(failures), "selection_simulation": _selection_runs(fold_metrics),
        "event_windows": _event_windows(daily),
    }
    rows = predictions.loc[predictions["fold"].str.endswith(("_selection", "_holdout"))
                           & predictions["fold"].ge("2014-05")]
    for target in ("purchase", "redeem"):
        signed = (rows[f"{target}_predicted"] - rows[f"{target}_actual"]) / rows[f"{target}_actual"]
        errors = rows.assign(error=signed).pivot(index=["fold", DATE_COLUMN], columns="model", values="error")
        tables[f"{target}_error_correlation"] = errors.corr()
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=name.endswith("error_correlation"))


def run_experiments(daily_path, archive, output):
    daily = read_daily(daily_path, END)
    output.mkdir(parents=True, exist_ok=False)
    examples = feature_table(daily, END, Path("data/cache/stage3-features"))
    modules, residual_rows = _setup(archive, daily)
    metrics, segments, details, failures = [], [], [], []
    for fold_id, fold in _folds().items():
        print(fold_id, flush=True)
        forecasts, skipped = forecast_fold(daily, examples, modules, residual_rows, fold)
        failures.extend({"fold": fold_id, **item} for item in skipped)
        _collect(daily, fold, fold_id, forecasts, metrics, segments, details)
    _write_tables(output, daily, metrics, details, segments, failures)
    manifest = {
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
                          (Path(__file__), Path(__file__).with_name("stage35_components.py"),
                           Path(__file__).with_name("stage35_optimization.py"), PROGRAM_CONFIG, STAGE3_FREEZE)},
        "daily_sha256": sha256(daily_path),
        "archive_source_sha256": {v: sha256(Path(module.__file__)) for v, module in modules.items()},
        "python": platform.python_version(),
        "dependencies": {name: package_version(name) for name in
                         ("numpy", "pandas", "scikit-learn", "catboost", "lightgbm", "torch")},
        "settings": {"shift_share": SHIFT_FRACTION, "holiday_shrink": EVENT_SHRINK, "short_share": LEVEL_SHORT_SHARE,
                     "selection_pool": SELECTION_POOL, "neural_sample_seed": 42, "torch_threads": 2},
        "folds": {key: {"cutoff": str(fold.cutoff.date()), "horizon": len(fold.future_dates)} for key, fold in _folds().items()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(metrics)} model/fold scores, {len(failures)} unavailable rows", flush=True)


def generate_drafts(daily_path, archive, output, names, sample):
    if len(names) not in (1, 2) or len(set(names)) != len(names):
        raise ValueError("Choose one or two distinct submission candidates")
    output.mkdir(parents=True, exist_ok=False)
    daily = read_daily(daily_path, END)
    examples = feature_table(daily, END, Path("data/cache/stage3-features"))
    modules, residual_rows = _setup(archive, daily)
    forecasts, _ = forecast_fold(daily, examples, modules, residual_rows, Fold(END, SUBMISSION_DATES, "forecast"))
    records = []
    for model in names:
        path = write_submission(forecasts[model], output / f"{model}.csv", sample)
        fingerprint = sha256(path)
        records.append({"model": model, "file": path.name, "sha256": fingerprint, "online_score": None})
        print(model, fingerprint, flush=True)
    manifest = {
        "status": "discussion_draft",
        "cutoff": str(END.date()),
        "daily_sha256": sha256(daily_path),
        "archive_source_sha256": {v: sha256(Path(module.__file__)) for v, module in modules.items()},
        "runner_sha256": sha256(Path(__file__)),
        "drafts": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--drafts", nargs="+")
    parser.add_argument("--sample", type=Path, default=Path("Purchase Redemption Data/comp_predict_table.csv"))
    args = parser.parse_args()
    if args.drafts:
        generate_drafts(args.daily, args.archive, args.output, args.drafts, args.sample)
    else:
        run_experiments(args.daily, args.archive, args.output)


if __name__ == "__main__":
    main()
