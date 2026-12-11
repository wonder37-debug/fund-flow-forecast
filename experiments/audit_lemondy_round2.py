"""Replay the published lemondy regression on its own sample, isolated from candidates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from experiments.highscore_codex import EDA, cliff_points
from experiments.highscore_codex_round2 import CONFIG, DEFAULT_METRICS, training_data
from src.features.calendar import build_calendar
from src.models.highscore_round2 import lemondy_design, lemondy_source_columns, lemondy_step, variance_weights


SOURCE_COMMIT = "b420a918a28340a879437d341abfff724a9ddcca"
SOURCE_FIELDS = {
    **dict(zip(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
               [f"weekday_{i}" for i in range(7)], strict=True)),
    "head_one_week_month": "head_week_1", "head_two_week_month": "head_week_2",
    "tail_one_week_month": "tail_week_1", "tail_two_week_month": "tail_week_2",
}
HASHES = {
    "purchase": "b9e8b5e2968ae45334aa08bd00b6a4e458e521cf77604727fa5e74ff08231a23",
    "redeem": "bc5e723e09d4f365eee5c6c88d21c893854aba5f7fe9e77425f57fa1409fd5d9",
}


def run(source, out):
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    stats_path = out / "lemondy_source_audit.json"
    models_path = out / "lemondy_source_folds.csv"
    if stats_path.exists() or models_path.exists():
        raise FileExistsError("Use a directory without a lemondy source audit")
    activity, _ = training_data(EDA)
    dates = pd.date_range("2014-04-01", "2014-08-31")
    calendar = build_calendar(dates[0], dates[-1]).set_index("report_date")
    known = lemondy_design(calendar, disjoint=False)
    audit = {"source_commit": SOURCE_COMMIT, "input_hash_format": "SHA256 with LF newlines", "inputs": {}, "targets": {}}
    rows = []
    for target in ("purchase", "redeem"):
        path = source / f"R_test_lm_{target}.csv"
        fingerprint = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if fingerprint != HASHES[target]:
            raise ValueError(f"Unknown author table: {path.name}")
        audit["inputs"][path.name] = fingerprint
        raw = pd.read_csv(path, parse_dates=["report_date"]).set_index("report_date").rename(columns=SOURCE_FIELDS)
        if not raw.index.equals(dates):
            raise ValueError("Published sample dates must be April through August 2014")
        y = raw.pop(f"{target}_amt").astype(float)
        mismatch = {col: raw.index[raw[col].ne(known[col])].strftime("%Y-%m-%d").tolist()
                    for col in raw.columns}
        if "weekend" not in raw:
            raw = raw.assign(weekend=known.weekend)
        formula = lemondy_source_columns(target, "full")
        comparison = activity.loc[dates, target].astype(float)
        final_keep, final_path = lemondy_step(raw[formula], y, np.ones(len(raw), bool))
        audit["targets"][target] = {
            "public_training_rows": len(raw), "training_start": str(dates[0].date()),
            "training_end": str(dates[-1].date()), "public_training_median_cents": float(y.median()),
            "project_training_median_cents": float(comparison.median()),
            "equal_daily_total_count": int(y.eq(comparison).sum()), "calendar_differences": mismatch,
            "full_rank_with_intercept": int(np.linalg.matrix_rank(np.column_stack((np.ones(len(raw)), raw[formula])))),
            "retained_terms_at_august_cutoff": final_keep, "backward_aic_path": final_path,
        }
        for start in pd.to_datetime(cfg["fold_starts"]):
            cutoff = start - pd.Timedelta(days=1)
            train, future = raw.loc[:cutoff], raw.loc[start:start + pd.offsets.MonthEnd()]
            fit_y, val_y = y.loc[train.index], y.loc[future.index]
            keep, _ = lemondy_step(train[formula], fit_y, np.ones(len(train), dtype=bool))
            baseline = LinearRegression().fit(train[formula], fit_y)
            final_wls = lemondy_source_columns(target, "wls") if target == "purchase" else keep
            weights = variance_weights(train, fit_y - baseline.predict(train[formula]),
                                       fit_y, cfg["fit"]["scale_floor"])
            predictions = {
                "source_full": baseline.predict(future[formula]),
                "source_step": LinearRegression().fit(train[keep], fit_y).predict(future[keep]),
                "source_wls": LinearRegression().fit(train[final_wls], fit_y, sample_weight=weights)
                .predict(future[final_wls]),
            }
            for model, value in predictions.items():
                for horizon, length in (("fixed30", 30), ("month", len(val_y))):
                    actual, pred = val_y.to_numpy()[:length], np.maximum(value[:length], 1)
                    relative = np.abs(pred - actual) / actual
                    rows.append({"model": model, "target": target, "cutoff": str(cutoff.date()), "horizon": horizon,
                                 "n": len(actual), "proxy": 30 * cliff_points(relative).mean(),
                                 "mape": relative.mean(), "wape": np.abs(pred - actual).sum() / actual.sum(),
                                 "bias": pred.sum() / actual.sum() - 1})
    audit["limits"] = [
        "Public training tables only, no September feature file, true values or scoring API.",
        "Use the published response columns directly; recreate the missing redemption weekend flag.",
        "High score cannot be reproduced: public file contains diagnostics but no final exclusion log.",
        "No author sample used for the project model fitting or selection.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(models_path, index=False, lineterminator="\n")
    stats_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")
    print(f"Author training sample separated: {len(rows)} fold diagnostics, 0 September labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory with the two published author CSVs")
    parser.add_argument("--out", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()
    run(args.source, args.out)
