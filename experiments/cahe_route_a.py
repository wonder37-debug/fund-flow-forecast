"""Compare isolated CAHE interventions on matched monthly and weekly 30-day horizons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cahe_purchase_huber import (
    EDA, MATCH_TOLERANCE, MECH, MECH_DAILY, NEURAL_DAILY, PANEL, PROTECTION, SHORTLIST, TNE_DAILY,
    _model_block, _neural_means, load_daily_series_from_eda, purchase_ab,
)
from experiments.stage4 import WEIGHTS, cliff_points, fold_windows, summarize_fold
from experiments.verify_cahe_purchase_huber import SCORED, SCORED_SHA256, verify_september
from src.features.calendar import build_calendar
from src.models.cahe_purchase_huber import predict_purchase_pair
from src.models.cahe_route_a import (
    ELIGIBLE, PRIMARY, TARGETS, combine, event_calendar, payday_forecasts, variants,
)
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.submission import SUBMISSION_DATES, write_submission


def matched_windows(daily):
    mech = pd.read_csv(MECH_DAILY, parse_dates=["report_date"]).rename(columns={"report_date": "date"})
    tne = pd.read_csv(TNE_DAILY, parse_dates=["Unnamed: 0"]).rename(columns={"Unnamed: 0": "date"})
    panel = pd.read_csv(PANEL, parse_dates=["date"])
    raw = pd.read_csv(NEURAL_DAILY, parse_dates=["issue", "date"])
    choices = pd.read_csv(SHORTLIST).query("target == 'purchase'")
    for fold, (kind, window) in fold_windows().items():
        dates = window[:30]
        cutoff = dates[0] - pd.Timedelta(days=1)
        history = daily.loc[:cutoff]
        pair, fit = predict_purchase_pair(history, cutoff=cutoff, pred_dates=dates)
        if fit.status != "converged":
            raise ValueError(f"{fold} CP-Huber fit failed: {fit.status}")
        ref = _model_block(mech, MECH, fold, ["purchase", "redeem"]).loc[dates]
        np.testing.assert_allclose(pair.cp_ols, ref.purchase, **MATCH_TOLERANCE)
        frozen = _model_block(tne, "member_stage52_hybrid", fold, ["redeem"]).loc[dates]
        redeem = apply_causal_weekday_holiday_calibration_r(
            history, cutoff=cutoff, pred_dates=dates, base_redeem_pred=frozen.redeem.to_numpy())
        np.testing.assert_allclose(redeem, ref.redeem, **MATCH_TOLERANCE)
        inv, mlp = _neural_means(raw, panel, choices, fold, dates)
        protected = build_calendar(*dates[[0, -1]]).set_index("report_date")[PROTECTION].any(axis=1)
        ab = purchase_ab(pair.cp_ols, pair.cp_huber, inv, mlp, ref.redeem, protected)
        base = ab[["b_purchase", "b_redeem"]].set_axis(TARGETS, axis=1).round().astype("int64")
        yield fold, kind, base, fit


def evaluate(fold, kind, truth, forecasts):
    actual = truth.to_numpy()
    baseline = forecasts["baseline"]
    control = summarize_fold(actual, baseline.to_numpy())
    control_points = cliff_points(abs(baseline.to_numpy() - actual) / actual) @ WEIGHTS
    rows, blocks = [], []
    for name, pred in forecasts.items():
        if not truth.index.equals(pred.index) or list(pred) != TARGETS:
            raise ValueError("Scoring requires matching dates and ordered targets")
        metrics = summarize_fold(actual, pred.to_numpy())
        delta = cliff_points(abs(pred.to_numpy() - actual) / actual) @ WEIGHTS - control_points
        changes = pred.ne(baseline)
        labels = dict(fold=fold, family=kind, method=name)
        rows.append(dict(**labels, **metrics, changes=int(changes.sum().sum()),
                         **{"delta_" + k: v - control[k] for k, v in metrics.items()}))
        blocks.append(pred.join(truth.add_suffix("_actual")).assign(
            **labels, delta_points=delta, changed=changes.any(axis=1)))
    return rows, blocks


def summarize(folds, daily):
    """Count a target date only once in the overlapping-window stress check."""
    result = []
    for name, group in folds.groupby("method"):
        months = group[group.family == "month"].set_index("fold", verify_integrity=True)
        months = months.loc[[f"month_2014-{m:02d}" for m in (6, 7, 8)]]
        weekly = group[group.family == "weekly"]
        days = daily[daily.method == name]
        core = days[days.fold.isin(months.index)]
        stress = days[days.family == "weekly"]
        if (len(weekly) != 7 or len(core) != 90 or len(stress) != 210
                or days.duplicated(["fold", "date"]).any()):
            raise ValueError("Incomplete or duplicated 30-day evaluation windows")
        unique = stress.groupby("date").delta_points.mean()
        monthly_trim = core.delta_points.sum() - max(0., core.delta_points.max())
        weekly_trim = unique.sum() - max(0., unique.max())
        m, w = months.delta_cliff, weekly.delta_cliff
        linear = months.delta_linear_cliff.mean()
        mape = months.delta_weighted_mape.mean()
        bad = months.delta_bad_day_rate.mean()
        checks = {
            "mean": m.mean() >= .5, "wins": (m > 0).sum() >= 2, "august": m.iloc[-1] > 0,
            "floor": m.min() >= -2, "month_trim": monthly_trim > 0, "linear": linear > 0,
            "mape": mape <= 0, "bad": bad <= 0, "weekly_wins": (w > 0).sum() >= 4,
            "weekly_mean": w.mean() > 0, "unique_trim": weekly_trim > 0,
        }
        result.append(dict(method=name, mean_delta=m.mean(), worst=m.min(), august=m.iloc[-1],
                           month_wins=(m > 0).sum(), month_changed_days=core.changed.sum(),
                           month_trim=monthly_trim, linear_delta=linear, mape_delta=mape, bad_delta=bad,
                           weekly_mean=w.mean(), weekly_wins=(w > 0).sum(), unique_delta=unique.sum(),
                           unique_trim=weekly_trim, weekly_changed_dates=stress.loc[stress.changed, "date"].nunique(),
                           eligible=name in ELIGIBLE or name == "combined",
                           passed=all(checks.values()), failed=" ".join(k for k, v in checks.items() if not v)))
    return pd.DataFrame(result).set_index("method")


def score(windows):
    rows, blocks = [], []
    for fold, (kind, truth, bank) in windows.items():
        metrics, daily = evaluate(fold, kind, truth, bank)
        rows.extend(metrics)
        blocks.extend(daily)
    folds = pd.DataFrame(rows)
    detail = pd.concat(blocks).rename_axis("date").reset_index()
    return folds, detail, summarize(folds, detail)


def select(summary):
    singles = [k for k in ELIGIBLE if summary.at[k, "passed"]]
    if not singles:
        return PRIMARY, []
    best = PRIMARY if PRIMARY in singles else max(singles, key=lambda k: summary.at[k, "mean_delta"])
    if ("combined" in summary.index and summary.at["combined", "passed"]
            and summary.at["combined", "mean_delta"] > summary.loc[singles, "mean_delta"].max()):
        return "combined", singles
    return best, singles


def rolling_purchase(daily):
    """Post-selection sensitivity only. Shift issue date daily without borrowing neural predictions."""
    calendar = event_calendar()
    amounts = daily.set_axis(TARGETS, axis=1)
    rows, origins = [], []
    for start in pd.date_range("2014-05-01", "2014-08-02"):
        dates = pd.date_range(start, periods=30)
        cutoff = start - pd.Timedelta(days=1)
        linear, fit = predict_purchase_pair(daily.loc[:cutoff], cutoff=cutoff, pred_dates=dates)
        if fit.status != "converged":
            raise ValueError(f"{start} CP-Huber fit failed: {fit.status}")
        base = linear.cp_huber.round()
        if not np.isfinite(base).all():
            raise ValueError(f"{start} nonfinite purchase component")
        # Early low-rank fits can produce negative amounts. Reject the whole paired window.
        origins.append(dict(issue=start, rank=fit.rank, min_prediction=int(base.min()),
                            nonpositive=int(base.le(0).sum()), valid=base.gt(0).all()))
        if base.le(0).any():
            continue
        bank = payday_forecasts(amounts.loc[:cutoff], base, calendar)
        for day in (15, 20, 25):
            name = f"pay_late_{day}"
            for date in dates[calendar.loc[dates, name]]:
                actual = amounts.at[date, "purchase"]
                before = base.at[date]
                after = round(bank[name].at[date])
                points = cliff_points(np.abs(np.array([before, after]) - actual) / actual)
                rows.append(dict(issue=start, date=date, lead=(date - cutoff).days, nominal=day,
                                 baseline=int(before), adjusted=after, actual=actual,
                                 delta_points=WEIGHTS[0] * (points[1] - points[0])))
    return pd.DataFrame(rows), pd.DataFrame(origins)


def run(out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    daily = load_daily_series_from_eda(EDA)
    amounts = daily.set_axis(TARGETS, axis=1)
    windows, fits = {}, []
    for fold, kind, base, fit in matched_windows(daily):
        cutoff = base.index[0] - pd.Timedelta(days=1)
        bank = variants(amounts.loc[:cutoff], base)
        windows[fold] = (kind, amounts.loc[base.index], bank)
        fits.append(dict(fold=fold, cutoff=cutoff, rows=fit.n_samples, rank=fit.rank,
                         status=fit.status, iterations=fit.iterations))
    folds, detail, summary = score(windows)
    selected, singles = select(summary)
    if len(singles) > 1:
        for _, _, bank in windows.values():
            bank["combined"] = combine(bank, singles)
        folds, detail, summary = score(windows)
        selected, singles = select(summary)

    stress, origins = rolling_purchase(daily)
    # Only read the September predictions after choosing on history.
    verify_september()
    sep = pd.read_csv(SCORED, header=None, names=["date", *TARGETS], dtype={"date": str})
    sep.index = pd.to_datetime(sep.pop("date"), format="%Y%m%d")
    # The scored archive contains decimal cents. Use the historical rounding policy here too.
    sep = sep.round().astype("int64")
    forecasts = variants(amounts.loc[amounts.index < SUBMISSION_DATES[0]], sep)
    if len(singles) > 1:
        forecasts["combined"] = combine(forecasts, singles)
    status = "PASS" if singles else "NO-GO"
    candidate = forecasts[selected]
    out.mkdir(parents=True)
    filename = f"cahe_route_a_{selected}_{status}.csv"
    sample = SCORED.parents[1] / "stage52/masked_p_v1_r_hybrid.csv"
    write_submission(candidate.rename_axis("report_date").reset_index(), out / filename, sample)
    manifest = dict(status=status, selected=selected, passed_singles=singles,
                    baseline_sha256=SCORED_SHA256, output=filename,
                    output_sha256=hashlib.sha256((out / filename).read_bytes()).hexdigest(),
                    changed_amounts=int(candidate.ne(sep).sum().sum()), online_score=None)
    (out / "decision.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n")
    september = pd.concat(forecasts, names=["method", "date"]).reset_index()
    for name, frame in [("summary", summary.reset_index()), ("fits", pd.DataFrame(fits)), ("folds", folds),
                        ("rolling_purchase", stress), ("rolling_origins", origins),
                        ("daily", detail), ("september", september)]:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.10f", lineterminator="\n")
    print(summary.round(4).to_string())
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
