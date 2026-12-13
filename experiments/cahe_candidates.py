"""Rebuild forecasts before comparing them with the archived public-reference gaps."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cahe_purchase_huber import EDA, load_daily_series_from_eda
from experiments.cahe_reference_audit import amounts
from experiments.cahe_route_a import matched_windows, score
from experiments.stage4 import ROOT, WEIGHTS, cliff_points
from experiments.verify_cahe_purchase_huber import SCORED, verify_september
from src.models.cahe_candidates import TARGETS, generate
from src.models.cahe_purchase_huber import predict_purchase_pair
from src.models.cahe_route_a import event_calendar
from src.submission import SUBMISSION_DATES, write_submission

REFERENCE = ROOT / "results/metrics/cahe_candidates/reference/gaps.csv"
GAP_SHA = "c1051dee4157f09cf480dbb9f4514b8b63775a8b1ea067e316a6c8b74edbd87c"


def build():
    daily = load_daily_series_from_eda(EDA)
    history = daily.set_axis(TARGETS, axis=1)
    issued, windows, origins = {}, {}, []
    for fold, family, base, fit in matched_windows(daily):
        start = base.index[0]
        bank, n = generate(history.loc[history.index < start], base, issued)
        windows[fold] = family, history.loc[base.index], bank
        if family == "month":
            issued[start] = base
        origins.append(dict(fold=fold, issue=start, mature=n, fit_rows=fit.n_samples))
    folds, daily_results, stats = score(windows)
    verify_september()
    bank, n = generate(history, amounts(SCORED), issued)
    origins.append(dict(fold="september", issue=SUBMISSION_DATES[0], mature=n, fit_rows=153))
    return bank, folds, daily_results, stats, pd.DataFrame(origins), daily


def rare_dates(history):
    """Context for sparse events, not simulated historical CAHE scores."""
    cal = event_calendar().loc[history.index]
    events = {"sunday": cal.is_makeup_workday & (cal.index.weekday == 6),
              "holiday_end": cal.holiday_end & ~cal.is_weekend}
    rows = []
    for name, mask in events.items():
        for date in cal.index[mask]:
            # Freeze reference levels before the month, including for month-crossing holidays.
            prior = cal.index < date.replace(day=1)
            work = history.loc[prior & cal.ordinary, "redeem"].tail(20)
            rest = history.loc[prior & cal.is_regular_weekend, "redeem"].tail(8)
            if len(work) != 20 or len(rest) != 8:
                raise ValueError("Insufficient pre-month event donors")
            rows.append(dict(event=name, date=date, actual=history.at[date, "redeem"],
                             work=work.median(), rest=rest.median(),
                             return_level=.75 * rest.median() + .25 * work.median()))
    return pd.DataFrame(rows)


def rolling_probe(daily):
    """After ranking only: paired purchase-only tests on each valid issue from PR #37."""
    origins = pd.read_csv(ROOT / "results/metrics/cahe_route_a/rolling_origins.csv",
                          parse_dates=["issue"]).set_index("issue", verify_integrity=True)
    if not origins.index.equals(pd.date_range("2014-05-01", "2014-08-02")):
        raise ValueError("Unexpected stress origins")
    rows = []
    for start, origin in origins.iterrows():
        cutoff = start - pd.Timedelta(days=1)
        dates = pd.date_range(start, periods=30)
        linear, fit = predict_purchase_pair(daily.loc[:cutoff], cutoff=cutoff, pred_dates=dates)
        p = linear.cp_huber.round()
        if (fit.status != "converged" or not np.isfinite(p).all()
                or p.gt(0).all() != origin.valid):
            raise ValueError(f"Changed CP-Huber validity at {start}")
        if not origin.valid:
            continue
        history = daily.loc[:cutoff].set_axis(TARGETS, axis=1)
        # The tested purchase rules never read redemption estimates. Supply an independent
        # last-28-day level for the two-column interface. Do not score this column.
        base = pd.DataFrame({"purchase": p, "redeem": round(history.redeem.tail(28).median())})
        bank, _ = generate(history, base, {})
        truth = daily.loc[dates].iloc[:, 0].to_numpy()
        points = cliff_points(abs(p.to_numpy() - truth) / truth)
        for name in ("flat_25", "weekend_purchase", "pay15_25", "weekend_25", "rest_and_salary",
                     "calendar_mix", "pay_late", "pay_early_20"):
            candidate = bank[name].purchase.to_numpy()
            delta = cliff_points(abs(candidate - truth) / truth) - points
            rows.append(dict(issue=start, method=name, weighted_delta=WEIGHTS[0] * delta.sum(),
                             changes=int((candidate != p.to_numpy()).sum())))
    return pd.DataFrame(rows)


def classify(row, support, conflict):
    consistent = support > 0 and conflict == 0
    if row.passed and consistent:
        return "S"
    if consistent or (row.mean_delta > 0 and row.weekly_mean > 0 and row.month_wins >= 2):
        return "A"
    return "B"


def comparison(base, candidate, gaps):
    if not candidate.index.equals(base.index) or list(candidate) != TARGETS:
        raise ValueError("Forecast date or target mismatch")
    delta = (candidate - base).stack().rename("move")
    if not delta.index.equals(gaps.index):
        raise ValueError("Misaligned public references")
    frame = gaps.join(delta.rename_axis(gaps.index.names))
    frame = frame.loc[frame.move.ne(0)].copy()
    distance = gaps.loc[frame.index].sub(frame.move, axis=0).abs() - gaps.loc[frame.index].abs()
    frame["support"] = distance.lt(0).all(axis=1)
    frame["conflict"] = distance.gt(0).all(axis=1)
    return frame


def rank(bank, stats, gaps):
    base = bank["baseline"]
    rows, details = [], []
    for name, frame in bank.items():
        if name == "baseline":
            continue
        diff = comparison(base, frame, gaps)
        if diff.empty:
            continue
        support, conflict = int(diff.support.sum()), int(diff.conflict.sum())
        tier = classify(stats.loc[name], support, conflict)
        rows.append(dict(method=name, tier=tier, support=support, conflict=conflict,
                         mixed=len(diff) - support - conflict, changes=len(diff),
                         max_relative_shift=((frame / base - 1).abs()).to_numpy().max(),
                         mean_delta=stats.at[name, "mean_delta"], weekly_mean=stats.at[name, "weekly_mean"]))
        details.append(diff.reset_index().assign(method=name))
    ordering = ["tier", "conflict", "support", "changes", "mean_delta", "method"]
    table = pd.DataFrame(rows).sort_values(ordering, ascending=[True, True, False, True, False, True],
                                          key=lambda s: s.map({"S": 0, "A": 1, "B": 2})
                                          if s.name == "tier" else s)
    return table.reset_index(drop=True), pd.concat(details, ignore_index=True)


def publish(bank, ranking, folder):
    """Retain all rankings but issue one CSV per distinct September prediction."""
    hashes, files, keys = {}, [], []
    sample = SCORED.parents[1] / "stage52/masked_p_v1_r_hybrid.csv"
    for row in ranking.itertuples():
        pred = bank[row.method].rename_axis("report_date").reset_index()
        path = folder / f"{row.tier}_{row.method}.csv"
        identity = tuple(pred[TARGETS].itertuples(index=False, name=None))
        if identity not in hashes:
            write_submission(pred, path, sample)
            hashes[identity] = path.name, hashlib.sha256(path.read_bytes()).hexdigest()
        filename, key = hashes[identity]
        files.append(filename)
        keys.append(key)
    return ranking.assign(file=files, sha256=keys, duplicate=pd.Series(keys).duplicated())


def run(output):
    if output.exists():
        raise FileExistsError(f"Expected a fresh output directory: {output}")
    bank, folds, detail, stats, origins, history = build()
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != GAP_SHA:
        raise ValueError("Rebuild and verify public audit before ranking")
    gaps = pd.read_csv(REFERENCE, parse_dates=["date"]).set_index(["date", "target"], verify_integrity=True)
    table, changes = rank(bank, stats, gaps)
    stress = rolling_probe(history)
    events = rare_dates(history.set_axis(TARGETS, axis=1))
    folder = output / "submissions"
    folder.mkdir(parents=True)
    ranking = publish(bank, table, folder)
    # Keep every comparator. The old eligibility policy does not apply to this run.
    stats = stats.drop(columns="eligible").rename(columns={"passed": "numeric_pass"})
    stats["september_changed"] = stats.index.isin(table.method)
    metrics = output / "metrics"
    metrics.mkdir()
    for name, data in [("folds", folds), ("origins", origins), ("summary", stats.reset_index()),
                       ("rolling_probe", stress), ("rare_dates", events),
                       ("ranking", ranking), ("changes", changes),
                       ("daily", detail[detail.changed | detail.method.eq("baseline")])]:
        data.to_csv(metrics / f"{name}.csv", index=False, lineterminator="\n", float_format="%.10f")
    print(ranking.loc[~ranking.duplicate, ["method", "tier", "support", "conflict", "mixed",
                                           "mean_delta", "weekly_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
