"""Run the independent coursework model or all nested calibration experiments."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.coursework_hybrid import WARM, read_history
from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.models.cahe_learning import CONFIGS, RULES, SEEDS, SHRINK, ForwardSearch, seasonal
from src.models.cahe_route_a import TARGETS
from src.submission import SUBMISSION_DATES, read_sample

EDA = ROOT / "results/eda/daily_activity.csv"
CONTROL = ROOT / "results/submissions/cahe_online_followup/rest_salary_calendar_no25.csv"
CONTROL_SHA = "1cc77e857b919b3314fab78010d77f59a199cb43627139f4a3d6204c7768a2ca"


def windows():
    for fold, (family, dates) in fold_windows().items():
        yield fold, family, dates[:30]
    yield "september", "deploy", SUBMISSION_DATES


def cahe_anchors(history):
    # Only the comparison paths import and consume historical model archives.
    from experiments.cahe_purchase_huber import load_daily_series_from_eda
    from experiments.cahe_route_a import matched_windows
    from experiments.verify_cahe_purchase_huber import SCORED, verify_september
    from src.models.cahe_candidates import generate, overlay

    daily = load_daily_series_from_eda(EDA)
    np.testing.assert_array_equal(daily, history)
    cahe = {fold: base for fold, _, base, _ in matched_windows(daily)}
    verify_september()
    cahe["september"] = read_forecast(SCORED)
    replay = {}
    for fold, base in cahe.items():
        bank, _ = generate(history.loc[history.index < base.index[0]], base, {})
        replay[fold] = overlay(bank, "weekend_purchase", "pay_late_15", "calendar_redeem")
    if hashlib.sha256(CONTROL.read_bytes()).hexdigest() != CONTROL_SHA:
        raise ValueError("Frozen comparison file has changed")
    pd.testing.assert_frame_equal(replay["september"], read_forecast(CONTROL))
    return {"cahe": cahe, "replay": replay}


def read_forecast(path):
    frame = pd.read_csv(path, header=None, names=["date", *TARGETS], dtype={"date": str})
    frame.index = pd.to_datetime(frame.pop("date"), format="%Y%m%d")
    if not frame.index.equals(SUBMISSION_DATES):
        raise ValueError("Invalid submission dates")
    return frame.round().astype("int64")


def train(history, track, anchors):
    search = ForwardSearch()
    fits, params, panels = [], [], {}
    warm = [(f"warm_{d:%Y%m%d}", "warm", pd.date_range(d, periods=30))
            for d in WARM] if track == "raw" else []
    for fold, family, dates in [*warm, *windows()]:
        issue = dates[0]
        past = history.loc[history.index < issue]
        base = seasonal(past, dates) if track == "raw" else anchors[fold]
        if not base.index.equals(dates):
            raise ValueError(f"Wrong origin for {fold}")
        actual = history.loc[dates] if family in ("warm", "month") else None
        bank, audit, count, size = search.predict(past, base, actual=actual)
        meta = dict(track=track, fold=fold, issue=issue, cutoff=past.index[-1])
        fits.append(dict(**meta, train_rows=size, estimator_fits=count))
        params.extend(dict(**meta, **row) for row in audit)
        if family != "warm":
            panels[fold] = bank
        print(track, fold, "mature", size, "fits", count, flush=True)
    return panels, fits, params


def compare(history, forecasts):
    rows, blocks = [], []
    for fold, family, dates in windows():
        if family == "deploy":
            continue
        actual = history.loc[dates]
        for track, panels in forecasts.items():
            for method, pred in panels[fold].items():
                metrics = summarize_fold(actual.to_numpy(), pred.to_numpy())
                labels = dict(track=track, fold=fold, family=family, method=method)
                rows.append(dict(**labels, **metrics))
                blocks.append(pred.join(actual.add_suffix("_actual")).assign(**labels))
    folds = pd.DataFrame(rows)
    matched = folds[folds.method.eq("base")]
    for metric in ("cliff", "linear_cliff", "weighted_mape", "bad_day_rate"):
        for track in forecasts:
            reference = matched[matched.track.eq(track)].set_index("fold")[metric]
            folds[f"{metric}_vs_{track}"] = folds[metric] - folds.fold.map(reference)
    core = folds[folds.fold.ne("month_2014-05")]
    summary = core.groupby(["track", "method", "family"]).mean(numeric_only=True).reset_index()
    return dict(folds=folds, summary=summary, daily=pd.concat(blocks).rename_axis("date").reset_index())


def publish(forecasts, dest):
    dest.mkdir()
    rows = []
    emitted = {}
    for track, panels in forecasts.items():
        for method, prediction in panels["september"].items():
            key = track + "_" + method
            primary = key == "raw_hybrid"
            if method == "base" or (method in ("calendar", "donors") and track != "raw"):
                continue
            data = prediction.to_csv(header=False, date_format="%Y%m%d", lineterminator="\n").encode("ascii")
            digest = hashlib.sha256(data).hexdigest()
            if digest not in emitted:
                name = "coursework_hybrid.csv" if primary else key + ".csv"
                path = dest / name
                path.write_bytes(data)
                if read_sample(path) != 30:
                    raise ValueError("Invalid submission")
                pd.testing.assert_frame_equal(read_forecast(path), prediction, check_names=False, check_freq=False)
                emitted[digest] = name
            labels = dict(track=track, method=method, file=emitted[digest], sha256=digest)
            for ref, bank in forecasts.items():
                base = bank["september"]["base"]
                labels["changes_vs_" + ref] = int(prediction.ne(base).sum().sum())
                labels["max_shift_vs_" + ref] = (prediction / base - 1).abs().to_numpy().max()
            rows.append(labels)
    return pd.DataFrame(rows)


def run(out, raw=None, coursework=False):
    out.mkdir(parents=True, exist_ok=False)
    history = read_history(raw)
    tracks = {"raw": None}
    if not coursework:
        tracks.update(cahe_anchors(history))
    forecasts, fits, choices = {}, [], []
    for track, anchors in tracks.items():
        panels, log, params = train(history, track, anchors)
        forecasts[track] = panels
        fits.extend(log)
        choices.extend(params)
    tables = compare(history, forecasts)
    tables.update(fits=pd.DataFrame(fits), choices=pd.DataFrame(choices),
                  manifest=publish(forecasts, out / "submissions"))
    metrics = out / "metrics"
    metrics.mkdir()
    for name, frame in tables.items():
        frame.to_csv(metrics / f"{name}.csv", index=False, float_format="%.10f", lineterminator="\n")
    spec = dict(track_names=list(tracks), rule_grid=len(RULES), seeds=SEEDS, shrink=SHRINK.tolist(),
                configs=CONFIGS, fits=int(tables["fits"].estimator_fits.sum()),
                history_sha256=hashlib.sha256(history.to_csv(lineterminator="\n").encode()).hexdigest())
    (metrics / "run.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8", newline="\n")
    print("Done", spec["fits"], "fits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Path to user_balance_table.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coursework", action="store_true", help="Independent track only")
    args = parser.parse_args()
    run(args.out, args.raw, args.coursework)
