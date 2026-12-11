"""Follow up on seasonal SARIMAX convergence using a small exogenous matrix."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.highscore_codex import (
    CONFIG, EDA, ROOT, TARGETS, digest, load_daily_series_from_eda, score_block,
)
from src.features.calendar import build_calendar
from src.models.highscore_codex import arima_forecast, calendar_design, compact_columns


DEFAULT_METRICS = ROOT / "results/metrics/highscore_codex"
PARAMETERS = ROOT / "configs/highscore_codex_sarimax.json"


def run(metrics, out):
    files = {name: out / f"sarimax_compact_{name}.{suffix}" for name, suffix in
             (("daily", "csv"), ("folds", "csv"), ("fits", "jsonl"))}
    if any(path.exists() for path in files.values()):
        raise FileExistsError(f"Use a fresh SARIMAX follow-up output directory: {out}")
    config = json.loads(CONFIG.read_text(encoding="utf8"))
    params = json.loads(PARAMETERS.read_text(encoding="utf8"))
    daily = load_daily_series_from_eda(EDA).rename(columns={col: target for target, col in TARGETS.items()})
    archived = pd.read_csv(metrics / "daily.csv", parse_dates=["date"]).query("model == 'cahe_cp_huber'")
    calendar = build_calendar(params["train_start"], "2014-09-30").set_index("report_date")
    design = calendar_design(calendar)
    fits, rows, scores = [], [], []
    for start in pd.to_datetime([*config["fold_starts"], config["submission_start"]]):
        cutoff = start - pd.Timedelta(days=1)
        fold = str(start.date())[:7]
        dates = pd.date_range(start, start + pd.offsets.MonthEnd())
        history = daily.loc[params["train_start"]:cutoff]
        input_x = design.loc[history.index, params["exogenous"]]
        # Periodic stochastic state represents the weekly cycle without seven fixed dummies.
        available = compact_columns(input_x)
        model = pd.DataFrame(index=dates)
        for target in TARGETS:
            args = {"x": input_x[available], "future_x": design.loc[dates, available]} if available else {}
            pred, fit = arima_forecast(history[target], len(dates), params["orders"],
                                       seasonal=tuple(params["seasonal_order"]),
                                       maxiter=params["max_iterations"], **args)
            fits.append({"fold": fold, "cutoff": str(cutoff.date()), "target": target,
                         "n": len(history), "features": available, **fit})
            model[target] = np.maximum(pred, 1) if pred is not None else np.nan
        variants = {"sparse_sarimax": model}
        if start != pd.Timestamp(config["submission_start"]):
            ref = archived.loc[archived.fold.eq(fold)].set_index("date").reindex(dates)
            truth = daily.loc[dates]
            baseline = ref[[f"{target}_base" for target in TARGETS]].set_axis(list(TARGETS), axis=1)
            w = params["blend_weight"]
            for target in TARGETS:
                variants[f"sparse_sarimax_{target}_blend{int(100 * w)}"] = baseline.assign(
                    **{target: (1 - w) * baseline[target] + w * model[target]})
            for name, forecast in variants.items():
                for mode, horizon in (("fixed30", dates[:30]), ("month", dates)):
                    scores.append({"model": name, "fold": fold, "horizon": mode,
                                   **score_block(forecast.loc[horizon], truth.loc[horizon],
                                                 baseline.loc[horizon])})
        rows.extend(frame.assign(model=name, fold=fold, cutoff=cutoff).rename_axis("date").reset_index()
                    for name, frame in variants.items())
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(files["daily"], index=False, lineterminator="\n")
    pd.DataFrame(scores).to_csv(files["folds"], index=False, lineterminator="\n")
    fits.insert(0, {"config_sha256": digest(PARAMETERS), "source_sha256": digest(Path(__file__)),
                    "eda_sha256": digest(EDA), "baseline_daily_sha256": digest(metrics / "daily.csv")})
    files["fits"].write_text("".join(json.dumps(item, allow_nan=False) + "\n" for item in fits),
                             encoding="utf8", newline="\n")
    print(f"Seasonal SARIMAX: {sum(fit['status'] == 'ok' for fit in fits[1:])}/{len(fits) - 1} fitted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--out", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()
    run(args.metrics, args.out)
