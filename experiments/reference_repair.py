"""Review the statistical baseline with frozen controls and cutoff-scoped forecasts."""
from dataclasses import replace

import numpy as np
import pandas as pd

from experiments.reference import BASE, ROOT, backtest, fold_windows, summarize_fold
from src.data.reference import calendar_inputs, daily_panel, load_ledger
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/reference_repair"
RAW = ROOT / "Purchase Redemption Data"
SUB = ROOT / "results/submissions"
METHODS = ("arima", "recent28", "ewma", "damped")
MODES = ("per_capita", "amount")
LEVELS = {f"{method}_{mode}": replace(BASE, level_method=method, per_capita=mode == "per_capita")
          for method in METHODS for mode in MODES}
SCALES = {f"scale_{target}": replace(BASE, business_scale=True, balance_target=target)
          for target in ("purchase", "consume", "transfer")}
SINGLES = {"original": BASE, "scored_balance": replace(BASE, business_scale=True),
           "residual_only": replace(BASE, residual_transfer=True),
           "makeup_only": replace(BASE, adjust_makeup=True), **LEVELS, **SCALES}


def development_scores(metrics, windows):
    mature = [key for key, (_, dates) in windows.items() if dates[-1] <= pd.Timestamp("2014-07-31")]
    return metrics.loc[metrics.fold.isin(mature)].groupby(["model", "family"]).cliff.mean().groupby("model").mean()


def compare_events(ledger, actual, selected):
    # The pre-holiday six-day window is measured separately from the holiday itself.
    events = [
        ("national_day", "2013-09-01", "2013-09-25", "2013-09-30"),
        ("spring_festival", "2014-01-01", "2014-01-25", "2014-01-30"),
        ("qingming", "2014-04-01", "2014-04-05", "2014-04-07"),
        ("labor_day", "2014-05-01", "2014-05-01", "2014-05-03"),
        ("dragon_boat", "2014-05-15", "2014-05-31", "2014-06-02"),
        ("makeup", "2013-09-01", "2013-09-22", "2013-09-22"),
        ("makeup", "2013-09-01", "2013-09-29", "2013-09-29"),
        ("makeup", "2013-10-01", "2013-10-12", "2013-10-12"),
        ("makeup", "2014-01-01", "2014-01-26", "2014-01-26"),
        ("makeup", "2014-02-01", "2014-02-08", "2014-02-08"),
        ("makeup", "2014-05-01", "2014-05-04", "2014-05-04"),
    ]
    rows = []
    for event, start, lo, hi in events:
        dates = pd.date_range(start, periods=30)
        panel = daily_panel(ledger, dates[0] - pd.Timedelta(days=1))
        variants = {"old": BASE, "residual_only": SINGLES["residual_only"],
                    "candidate": selected, "candidate_no_transfer": selected}
        if event == "makeup":
            variants = {"candidate": selected, "candidate_no_makeup": replace(selected, adjust_makeup=False)}
        for name, model in variants.items():
            if event in ("national_day", "spring_festival"):
                model = replace(model, long_holiday_target=event, national=name != "candidate_no_transfer")
            elif name == "candidate_no_transfer":
                model = replace(model, holiday=False)
            predicted, _ = model.predict(panel, dates)
            observed = actual.loc[lo:hi, ["purchase", "redeem"]]
            rows.append(dict(event=event, model=name, origin=start, start=lo, end=hi,
                             **summarize_fold(observed.to_numpy(), predicted.loc[lo:hi].to_numpy())))
    pd.DataFrame(rows).to_csv(OUT / "event_metrics.csv", index=False)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    windows = fold_windows()
    ledger, actual = load_ledger(RAW)
    singles, daily1 = backtest(ledger, actual, windows, SINGLES)
    scores = development_scores(singles, windows)
    level_name = scores.loc[list(LEVELS)].idxmax()
    best_level = LEVELS[level_name]
    combinations = {"repair_" + level_name: replace(best_level, residual_transfer=True, adjust_makeup=True)}
    for name, option in SCALES.items():
        if scores[name] > scores["original"]:
            combinations["repair_" + level_name + "_" + name] = replace(
                combinations["repair_" + level_name], business_scale=True, balance_target=option.balance_target)
    combined, daily2 = backtest(ledger, actual, windows, combinations)
    best = development_scores(combined, windows).idxmax()
    selected = combinations[best]

    frozen = pd.read_csv(ROOT / "results/metrics/reference/fold_metrics.csv")
    for old, new in [("champion", "original"), ("balance_scale", "scored_balance")]:
        stored = frozen.loc[frozen.model.eq(old)].set_index("fold").sort_index()
        replay = singles.loc[singles.model.eq(new)].set_index("fold").sort_index()
        pd.testing.assert_index_equal(stored.index, replay.index)
        np.testing.assert_allclose(replay[["cliff","weighted_mape"]], stored[["cliff","weighted_mape"]], atol=1e-8, rtol=0)
    reference = pd.read_csv(ROOT / "results/metrics/stage52/hybrid_fold_metrics.csv")[singles.columns]
    if len(reference) != len(windows) or set(zip(reference.fold, reference.family)) != {
        (fold, family) for fold, (family, _) in windows.items()
    }:
        raise ValueError("Stage 5.2 reference fold mismatch")
    metrics = pd.concat([singles, combined, reference], ignore_index=True)
    metrics.to_csv(OUT / "fold_metrics.csv", index=False)
    pd.concat([daily1, daily2]).to_csv(OUT / "daily_backtest.csv", float_format="%.4f")
    summary = metrics.groupby(["model","family"]).mean(numeric_only=True).unstack("family")
    summary.columns = ["_".join(key) for key in summary.columns]
    summary["selection_cliff"] = development_scores(metrics, windows)
    summary["selected"] = summary.index == best
    summary.to_csv(OUT / "summary.csv")
    compare_events(ledger, actual, selected)
    panel = daily_panel(ledger, actual.index[-1])
    export_forecast(panel, selected)
    print("Selected", best, flush=True)


def export_forecast(panel, selected):
    comparison = calendar_inputs(panel, SUBMISSION_DATES)[1][["weekday","is_workday","is_makeup_workday","days_to_holiday"]].copy()
    stage52 = pd.read_csv(SUB / "stage52/masked_p_v1_r_hybrid.csv", header=None,
                          names=["report_date", "stage52_purchase", "stage52_redeem"])
    stage52["report_date"] = pd.to_datetime(stage52.report_date, format="%Y%m%d")
    stage52 = stage52.set_index("report_date", verify_integrity=True)
    if not stage52.index.equals(SUBMISSION_DATES):
        raise ValueError("Stage 5.2 submission dates do not match the forecast")
    comparison = comparison.join(stage52)
    for name, model in {"original": BASE, "scored_balance": SINGLES["scored_balance"], "candidate": selected,
                        "no_long_effect": replace(selected, national=False),
                        "no_makeup": replace(selected, adjust_makeup=False)}.items():
        pred, detail = model.predict(panel, SUBMISSION_DATES)
        comparison = comparison.join(pred.add_prefix(name + "_"))
        if name == "candidate":
            write_submission(pred.reset_index(), SUB / "reference_repair/best.csv", RAW / "comp_predict_table.csv")
            detail.to_csv(OUT / "candidate_components.csv")
        if name in ("original", "scored_balance"):
            filename = "reference.csv" if name == "original" else "reference_balance_scale.csv"
            published = pd.read_csv(SUB / "reference" / filename, header=None)
            assert published[0].astype(str).tolist() == SUBMISSION_DATES.strftime("%Y%m%d").tolist()
            np.testing.assert_allclose(pred, published[[1,2]], atol=.5, rtol=0)
    comparison.to_csv(OUT / "september_comparison.csv", index_label="report_date", float_format="%.4f")


if __name__ == "__main__":
    run()
