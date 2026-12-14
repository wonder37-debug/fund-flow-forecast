"""Compare raw refits and frozen v3 on the same 30-day horizons, preserving scored bytes."""
import argparse
import hashlib
from inspect import signature
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from experiments import cahe_expert_causal as legacy
from experiments.stage4 import summarize_fold
from experiments.v3_course import evaluate, origins, points, read_panels
from src.features.calendar import build_calendar
from src.models.cahe_expert_causal import (
    CSRC_2014_IPO_SINGLE_PEAK_DATES, CaheCausalUpgradeConfig, predict_causal_purchase_huber,
)
from src.models.v3_ipo import HISTORY
from src.submission import SUBMISSION_DATES, read_sample

SCORED = legacy.SUBMISSION_DIR / "cahe_causal_v3_payday1015_selective_ridge_ipo.csv"
DIGEST = "387cd290d5f87c6541d428fe87cfd6e04e927d0eab879383031b93aaf537bb72"
SCENARIO = pd.DatetimeIndex(CSRC_2014_IPO_SINGLE_PEAK_DATES)


def frozen_panels(daily):
    mech = pd.read_csv(legacy.MECH_DAILY, parse_dates=["report_date"]).rename(columns={"report_date": "date"})
    archive = pd.read_csv(legacy.PANEL, parse_dates=["date"])
    raw = pd.read_csv(legacy.NEURAL_DAILY, parse_dates=["issue", "date"])
    choices = pd.read_csv(legacy.SHORTLIST).query("target == 'purchase'")
    calendar = build_calendar("2014-05-01", "2014-09-30").set_index("report_date")
    protected = calendar[legacy.PROTECTION].any(axis=1)
    # The parent branch added full_cal for v4 while this v3 study was running.
    extra = {}
    if "full_cal" in signature(legacy.select_selective_ridge_alpha).parameters:
        extra["full_cal"] = build_calendar("2013-07-01", "2014-10-07")
    alpha, scores = legacy.select_selective_ridge_alpha(
        daily=daily, mech=mech, archive=archive, raw=raw, choices=choices, protected_days=protected, **extra)
    if alpha != .5:
        raise ValueError("Original v3 alpha changed")
    config = CaheCausalUpgradeConfig(selective_ridge_alpha=alpha)
    frames = {}
    for issue in origins():
        dates = pd.date_range(issue, periods=30)
        if issue == SUBMISSION_DATES[0]:
            fold = "september"
            redemption = pd.read_csv(legacy.CAHE_SEP_CSV, header=None)[2].set_axis(dates)
        else:
            fold = f"month_{issue:%Y-%m}" if issue.day == 1 else f"weekly_{issue:%Y-%m-%d}"
            redemption = legacy._model_block(mech, legacy.MECH, fold, ["redeem"]).loc[dates].redeem
        inv, mlp = legacy._neural_means(raw, archive, choices, fold, dates)
        pair, fit = predict_causal_purchase_huber(daily, cutoff=issue - pd.Timedelta(days=1),
                                                 pred_dates=dates, config=config)
        if not fit.converged:
            raise ArithmeticError(f"{issue}: {fit.status}")
        full = legacy.purchase_ab(pair.cp_ols, pair.cp_huber, inv, mlp, redemption, protected.loc[dates])
        frames[issue] = pd.DataFrame({"p_0.5": full.b_purchase, "redeem": full.b_redeem})
    return frames, pd.DataFrame(scores)


def compare(daily):
    records = []
    for (track, method, family, issue), group in daily.groupby(["track", "method", "family", "issue"]):
        if family == "deploy":
            continue
        if len(group) != 30 or group.date.nunique() != 30:
            raise ValueError("Incomplete fold")
        actual = group[["actual_p", "actual_r"]].to_numpy()
        forecast = group[["purchase", "redeem"]].to_numpy()
        score = summarize_fold(actual, forecast)
        events = group[group.date.isin(HISTORY)]
        records.append(dict(track=track, method=method, family=family, issue=issue, **score,
                            triggers=int(group.trigger.sum()), hits=int(events.trigger.sum()),
                            observed_events=len(events), event_points=events.r_points.sum()))
    folds = pd.DataFrame(records)
    ref = folds[folds.method.eq("given_v3")].set_index(["track", "issue"]).cliff
    folds["delta_given"] = folds.cliff - ref.reindex(pd.MultiIndex.from_frame(folds[["track", "issue"]])).values
    summary = folds.groupby(["track", "method", "family"]).agg(
        cliff=("cliff", "mean"), delta_given=("delta_given", "mean"), worst=("cliff", "min"),
        linear=("linear_cliff", "mean"), weighted_mape=("weighted_mape", "mean"),
        bad=("bad_day_rate", "mean"), triggers=("triggers", "sum"), hits=("hits", "sum"),
        events=("observed_events", "sum"), event_points=("event_points", "sum")).reset_index()
    return folds, summary


def run(training, out):
    if out.exists():
        raise FileExistsError(out)
    metrics, files = out / "metrics", out / "submissions"
    metrics.mkdir(parents=True)
    files.mkdir()
    daily = legacy.load_daily_series_from_eda(legacy.EDA)
    panels, alpha = frozen_panels(daily)
    alpha.to_csv(metrics / "original_alpha.csv", index=False, lineterminator="\n")
    for track, inputs in [("frozen", panels), ("course", read_panels(training))]:
        evaluate(inputs, daily, out / track, track, scenario=SCENARIO)
    blocks, manifests = [], []
    for track in ("frozen", "course"):
        root = out / track
        frame = pd.read_csv(root / "daily.csv", parse_dates=["date", "issue"]).assign(track=track)
        frame["r_points"] = points(abs(frame.redeem / frame.actual_r - 1))
        frame.loc[frame.family.eq("deploy"), "r_points"] = np.nan
        blocks.append(frame)
        for name in ("parameters", "events", "sensitivity"):
            copyfile(root / f"{name}.csv", metrics / f"{track}_{name}.csv")
        manifests.append(pd.read_csv(root / "manifest.csv").assign(track=track))
    predictions = pd.concat(blocks, ignore_index=True)
    folds, summary = compare(predictions)
    manifest = pd.concat(manifests, ignore_index=True)
    if hashlib.sha256(SCORED.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Original file mismatch")
    reference = pd.read_csv(SCORED, header=None, index_col=0)
    files_seen = {}
    diff = []
    for row in manifest.itertuples():
        source = out / row.track / "submissions" / row.file
        if read_sample(source) != 30 or hashlib.sha256(source.read_bytes()).hexdigest() != row.sha256:
            raise ValueError("Invalid export")
        if row.track == "frozen" and row.method == "given_v3" and source.read_bytes() != SCORED.read_bytes():
            raise ValueError("Did not reproduce v3")
        name = row.file if row.sha256 != DIGEST else SCORED.name
        if row.sha256 not in files_seen and row.sha256 != DIGEST:
            copyfile(source, files / name)
        files_seen.setdefault(row.sha256, name)
        table = pd.read_csv(source, header=None, index_col=0)
        delta = table - reference
        if row.track == "frozen" and (delta[1].any() or delta[2].drop(int(SCENARIO[-1].strftime("%Y%m%d"))).any()):
            raise ValueError("Frozen path changed a non-event amount")
        diff.append(dict(track=row.track, method=row.method, purchase_changes=delta[1].ne(0).sum(),
                         redeem_changes=delta[2].ne(0).sum(), max_purchase_pct=(delta[1]/reference[1]).abs().max()*100,
                         max_redeem_pct=(delta[2]/reference[2]).abs().max()*100,
                         event_redeem=table.loc[int(SCENARIO[-1].strftime("%Y%m%d")), 2]))
    manifest["file"] = manifest.sha256.map(files_seen)
    manifest["scored_control"] = manifest.sha256.eq(DIGEST)
    manifest = manifest.merge(pd.DataFrame(diff), on=["track", "method"], validate="one_to_one")
    for name, frame in [("daily", predictions), ("folds", folds), ("summary", summary), ("manifest", manifest)]:
        frame.to_csv(metrics / f"{name}.csv", index=False, lineterminator="\n", float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.training, args.out)
