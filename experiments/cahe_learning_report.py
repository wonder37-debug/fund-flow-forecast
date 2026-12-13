"""Collate all tracks and evaluate them against the same replay and daily actuals."""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from experiments.cahe_learning import CONTROL, read_forecast, windows
from experiments.coursework_hybrid import read_history
from experiments.stage4 import WEIGHTS, cliff_points, summarize_fold
from src.models.cahe_route_a import TARGETS, event_calendar
from src.submission import read_sample

KEYS = ["track", "method"]
ACTUAL = [c + "_actual" for c in TARGETS]


def extra_panel(source, track, history):
    data = pd.read_csv(source / "predictions.csv", parse_dates=["date", "issue"])
    blocks, files = [], {}
    for fold, family, dates in windows():
        panel = data[data.issue == dates[0]]
        if set(panel.method) != set(data.method):
            raise ValueError(f"Missing method in {fold}")
        for method, group in panel.groupby("method"):
            pred = group.set_index("date")[TARGETS]
            if not pred.index.equals(dates):
                raise ValueError(f"Misaligned panel {fold} {method}")
            if family == "deploy":
                prefix = "coursework_cp_" if track == "cp" else "coursework_"
                path = source / f"{prefix}{method}.csv"
                pd.testing.assert_frame_equal(pred, read_forecast(path))
                files[method] = path
            else:
                block = pred.join(history.loc[dates].add_suffix("_actual")).reset_index()
                blocks.append(block.assign(track=track, method=method, fold=fold, family=family))
    return pd.concat(blocks), files


def score(daily):
    cal = event_calendar()
    controls = daily[(daily.track == "replay") & (daily.method == "base")]
    controls = controls.set_index(["fold", "date"], verify_integrity=True).sort_index()
    folds, comparisons, regimes = [], [], []
    for (track, method), data in daily.groupby(KEYS):
        key = dict(track=track, method=method)
        data = data.set_index(["fold", "date"], verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(data[ACTUAL], controls[ACTUAL])
        actual = data[ACTUAL].to_numpy()
        error = np.abs(data[TARGETS].to_numpy() / actual - 1)
        ref_error = np.abs(controls[TARGETS].to_numpy() / actual - 1)
        data["delta"] = (cliff_points(error) - cliff_points(ref_error)) @ WEIGHTS
        for fold, g in data.groupby(level="fold"):
            metric = summarize_fold(g[ACTUAL].to_numpy(), g[TARGETS].to_numpy())
            folds.append(dict(**key, fold=fold, family=g.family.iloc[0], **metric,
                              delta_vs_replay=g.delta.sum()))
        for family in ("month", "weekly"):
            group = data[(data.family == family) & (data.index.get_level_values("fold") != "month_2014-05")]
            per_fold = [row for row in folds if row["track"] == track and row["method"] == method
                        and row["family"] == family and row["fold"] != "month_2014-05"]
            summary = pd.DataFrame(per_fold)
            if len(summary) != (3 if family == "month" else 7):
                raise ValueError("Incomplete rolling windows")
            points = group.groupby(level="date").delta.mean()
            trimmed = (points.sum() - max(0., points.max())) * 30 / len(points)
            comparisons.append(dict(**key, family=family, **summary.mean(numeric_only=True).to_dict(),
                                    wins=int((summary.delta_vs_replay > 1e-8).sum()),
                                    worst=summary.cliff.min(), unique_days=len(points),
                                    unique_delta=30 * points.mean(), trimmed_delta=trimmed))
        # Include May to expose sparse calendar coverage. Each day is counted only once.
        month = data[data.family == "month"].droplevel("fold")
        flags = cal.loc[month.index]
        for mask in ("ordinary", "is_regular_weekend", "is_holiday", "is_makeup_workday",
                     "pay_late_15", "quarter_end"):
            g = month.loc[flags[mask]]
            metric = summarize_fold(g[ACTUAL].to_numpy(), g[TARGETS].to_numpy()) if len(g) else {}
            regimes.append(dict(**key, regime=mask, days=len(g), delta_sum=g.delta.sum(), **metric))
    return dict(folds=pd.DataFrame(folds), comparison=pd.DataFrame(comparisons),
                regimes=pd.DataFrame(regimes), daily=daily)


def run(main, shape, cp, output):
    metrics = output / "metrics" / "cahe_learning"
    dest = output / "submissions" / "cahe_learning"
    if metrics.exists() or dest.exists():
        raise FileExistsError("Use an empty destination")
    history, control = read_history(None), read_forecast(CONTROL)
    primary = main / "metrics"
    main_daily = pd.read_csv(primary / "daily.csv", parse_dates=["date"])
    for fold, family, dates in windows():
        if family != "deploy":
            truth = main_daily[main_daily.fold == fold].drop_duplicates("date").set_index("date")
            np.testing.assert_array_equal(truth.loc[dates, ACTUAL], history.loc[dates])
    manifest = pd.read_csv(primary / "manifest.csv")
    files = [(r.track, r.method, main / "submissions" / r.file) for r in manifest.itertuples()]
    blocks = [main_daily]
    for track, source in [("shape", shape), ("cp", cp)]:
        daily, extra = extra_panel(source, track, history)
        blocks.append(daily)
        files.extend((track, name, path) for name, path in extra.items())
    tables = score(pd.concat(blocks, ignore_index=True))
    metrics.mkdir(parents=True)
    dest.mkdir(parents=True)
    for name in ("run.json", "choices.csv", "fits.csv"):
        copyfile(primary / name, metrics / name)
    for track, source in [("shape", shape), ("cp", cp)]:
        copyfile(source / "parameters.csv", metrics / f"{track}_parameters.csv")
    copyfile(cp / "fits.csv", metrics / "cp_fits.csv")
    # Only export unique predictions. Keep exact returns to a known baseline in the audit.
    emitted, rows = {}, []
    for track, method, path in files:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        pred = read_forecast(path)
        if read_sample(path) != 30:
            raise ValueError(f"Invalid submission {path}")
        changes = pred.ne(control).sum()
        unchanged = track in ("cahe", "replay") and not int(
            manifest.loc[(manifest.track == track) & (manifest.method == method),
                         "changes_vs_" + track].item())
        if not unchanged and digest not in emitted:
            emitted[digest] = path.name
            (dest / path.name).write_bytes(data)
        rows.append(dict(track=track, method=method, file=emitted.get(digest, ""), sha256=digest,
                         unchanged_anchor=unchanged, purchase_changes=changes.purchase,
                         redeem_changes=changes.redeem, max_shift_vs_replay=(pred / control - 1).abs().max().max(),
                         mean_shift_vs_replay=(pred / control - 1).abs().mean().mean()))
    tables["manifest"] = pd.DataFrame(rows)
    for name, frame in tables.items():
        frame.to_csv(metrics / f"{name}.csv", index=False, float_format="%.10f", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "shape", "cp", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
