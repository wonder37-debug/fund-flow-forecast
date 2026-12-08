"""Backtest frozen reference variants on precisely the Stage 5.2 evaluation dates."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, fold_windows, summarize_fold
from src.data.reference import business_features, daily_panel, load_ledger
from src.features.calendar import build_calendar
from src.models.reference import ReferenceBaseline, forecast_users
from src.submission import SUBMISSION_DATES, write_submission

# Preserve the c502c07 experiment even when the deployable model defaults change.
BASE = ReferenceBaseline(per_capita=True, arima=True, business_scale=False, residual_transfer=False,
                        adjust_makeup=False, balance_target="legacy_all")
VARIANTS = {
    "champion": BASE, "raw_rows": replace(BASE, clean=False),
    "direct_redeem": replace(BASE, split=False), "pooled_users": replace(BASE, grouped=False),
    "total_amount": replace(BASE, per_capita=False), "all_history_cycles": replace(BASE, stable=False),
    "recent_level": replace(BASE, arima=False), "no_week": replace(BASE, week=False),
    "no_month": replace(BASE, month=False), "drop_day31": replace(BASE, align=False),
    "no_holiday": replace(BASE, holiday=False), "no_national": replace(BASE, national=False),
    "balance_scale": replace(BASE, business_scale=True),
}


def backtest(ledger, actual, windows, variants):
    scores, predictions = [], []
    for fold, (family, dates) in windows.items():
        print(fold, flush=True)
        cutoff = dates[0] - pd.Timedelta(days=1)
        panels = {}
        truth = actual.loc[dates, ["purchase", "redeem"]]
        for name, model in variants.items():
            key = (model.grouped, model.clean)
            if key not in panels:
                panel = daily_panel(ledger, cutoff, grouped=model.grouped, clean=model.clean)
                np.testing.assert_array_equal(panel.groupby(level="report_date")[["purchase", "redeem"]].sum(),
                                              actual.loc[:cutoff, ["purchase", "redeem"]])
                panels[key] = panel
            pred, _ = model.predict(panels[key], dates)
            err = (pred / truth - 1).abs()
            scores.append(dict(fold=fold, family=family, model=name, purchase_mape=err.purchase.mean(),
                               redeem_mape=err.redeem.mean(), **summarize_fold(truth.to_numpy(), pred.to_numpy())))
            predictions.append(pred.join(truth, rsuffix="_actual").assign(fold=fold, model=name))
    return pd.DataFrame(scores), pd.concat(predictions)


def diagnostics(ledger, actual, output):
    counts = ledger.loc[ledger.nonzero].groupby("report_date").size()
    rows = []
    for fold, (family, dates) in fold_windows().items():
        panel = daily_panel(ledger, dates[0] - pd.Timedelta(days=1))
        projected = sum(forecast_users(group.users, dates) for _, group in panel.groupby(level="segment"))
        observed = counts.reindex(dates, fill_value=0).to_numpy()
        for method, estimate in [("linear28", projected), ("flat28", counts.loc[:panel.index.get_level_values(1).max()].tail(28).mean())]:
            rows.append(dict(fold=fold, family=family, method=method,
                             user_mae=np.abs(estimate - observed).mean(),
                             user_mape=np.abs(estimate / observed - 1).mean()))
    pd.DataFrame(rows).to_csv(output / "user_scale_metrics.csv", index=False)

    # Spring Festival provides a labeled six-day transfer test before September.
    dates = pd.date_range("2014-01-01", periods=30)
    panel = daily_panel(ledger, dates[0] - pd.Timedelta(days=1))
    rows = []
    for enabled in [False, True]:
        pred, _ = replace(BASE, national=enabled, long_holiday_target="spring_festival").predict(panel, dates)
        last_six = dates[-6:]
        result = summarize_fold(actual.loc[last_six, ["purchase", "redeem"]].to_numpy(), pred.loc[last_six].to_numpy())
        rows.append(dict(start=last_six[0], end=last_six[-1], adjustment=enabled, **result))
    pd.DataFrame(rows).to_csv(output / "spring_transfer.csv", index=False)
    build_calendar(SUBMISSION_DATES[0], SUBMISSION_DATES[-1]).to_csv(output / "september_calendar.csv", index=False)


def run(raw, output, submission):
    output.mkdir(parents=True, exist_ok=True)
    ledger, actual = load_ledger(raw)
    windows = fold_windows()
    metrics, predictions = backtest(ledger, actual, windows, VARIANTS)
    predictions.to_csv(output / "daily_backtest.csv", float_format="%.4f")
    reference = pd.read_csv(ROOT / "results/metrics/stage52/hybrid_fold_metrics.csv")
    if set(zip(reference.fold, reference.family)) != {(k, v[0]) for k, v in windows.items()} or len(reference) != len(windows):
        raise ValueError("Reference fold mismatch")
    metrics = pd.concat([metrics, reference[metrics.columns]], ignore_index=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False, float_format="%.9f")
    metrics.groupby(["model", "family"]).mean(numeric_only=True).to_csv(output / "summary.csv", float_format="%.9f")

    panel = daily_panel(ledger, actual.index[-1])
    pred, detail = BASE.predict(panel, SUBMISSION_DATES)
    detail.to_csv(output / "september_components.csv")
    business_features(panel).to_csv(output / "september_business.csv")
    grouped = panel.reset_index().groupby(["segment", pd.Grouper(key="report_date", freq="MS")])
    shift = grouped.mean()
    for target in ("purchase", "consume", "transfer"):
        shift[target + "_per_user"] = shift[target].div(shift.users)
    shift.to_csv(output / "monthly_drift.csv")
    pd.Series({"raw_rows": len(ledger), "all_zero_rows": (~ledger.nonzero).sum(),
               "days": len(actual), "purchase_cents": actual.purchase.sum(),
               "redeem_cents": actual.redeem.sum(),
               "large_users": ledger.groupby("user_id").redeem.max().ge(5_000_000).sum(),
               "users": ledger.user_id.nunique()}).to_csv(output / "audit.csv", header=["value"])
    write_submission(pred.reset_index(), submission, raw / "comp_predict_table.csv")
    adjusted, _ = VARIANTS["balance_scale"].predict(panel, SUBMISSION_DATES)
    write_submission(adjusted.reset_index(), submission.with_name(submission.stem + "_balance_scale.csv"),
                     raw / "comp_predict_table.csv")
    diagnostics(ledger, actual, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "Purchase Redemption Data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/metrics/reference")
    parser.add_argument("--submission", type=Path, default=ROOT / "results/submissions/reference/reference.csv")
    args = parser.parse_args()
    run(args.raw, args.output, args.submission)
