"""Refit after selected single-row deletions to check conditional influence estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.highscore_codex_round2 import (
    CONFIG, DEFAULT_METRICS, EDA, PROTECTION, TARGETS, Window, build_calendar, training_data,
)
from src.models.highscore_round2 import fit_robust, grouped_columns


def run(metrics, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text(encoding="utf8"))
    activity, labels = training_data(EDA)
    calendar = build_calendar(activity.index[0], "2014-09-30").set_index("report_date")
    calendar["protected"] = calendar[PROTECTION].any(axis=1)
    calendar["fit_day_type"] = np.select(
        [calendar.is_holiday, calendar.is_makeup_workday | calendar.is_pre_holiday | calendar.is_post_holiday,
         calendar.is_regular_weekend], ["holiday", "holiday_adjacent", "weekend"], default="workday")
    cases = pd.read_csv(metrics / "outliers.csv", parse_dates=["cutoff", "date"])
    rows = []
    for start in pd.to_datetime([*config["fold_starts"], config["submission_start"]]):
        dates = pd.date_range(start, start + pd.offsets.MonthEnd())
        window = Window(activity, labels, dates, calendar, config)
        ordinary = ~calendar.loc[dates, "protected"].to_numpy()
        for target, label in TARGETS.items():
            columns = [c for names in grouped_columns(target).values() for c in names]
            x, future = window.train[columns], window.future[columns]
            y = window.train[label]
            for name, method, cut in (
                ("fixed_huber", "fixed", 0), ("svd_huber", "fixed", config["fit"]["svd_cut"]),
                ("student_t", "student_t", 0),
            ):
                matches = cases.loc[cases.model.eq(name) & cases.target.eq(target) & cases.cutoff.eq(window.cutoff)]
                influence = matches.conditional_deletion_total_delta.abs().nlargest(2).index
                leverage = matches.leverage.nlargest(2).index
                residual = matches.residual_cents.abs().nlargest(2).index
                chosen = matches.loc[influence.union(leverage).union(residual)]
                fitted = fit_robust(x, future, y, method, window.training_types, window.protected.loc[x.index],
                                    config["fit"], svd_cut=cut)
                base = np.maximum(fitted.forecast[:30], 1)
                for item in chosen.itertuples():
                    exclude = item.date
                    index = x.index[x.index != exclude]
                    new = fit_robust(x.loc[index], future, y.loc[index], method, window.training_types.loc[index],
                                     window.protected.loc[index], config["fit"], svd_cut=cut)
                    pred = np.maximum(new.forecast[:30], 1)
                    actual_transfer_effect = np.where(ordinary[:30], .6 * (pred - base), 0)
                    rows.append({
                        "model": name, "target": target, "cutoff": str(window.cutoff.date()),
                        "removed_date": str(exclude.date()), "calendar_type": item.calendar_type,
                        "protected": item.protected, "original_leverage": item.leverage,
                        "frozen_weight_delta_total": item.conditional_deletion_total_delta
                        if item.deletion_estimable else np.nan,
                        "reestimated_delta_total": pred.sum() / base.sum() - 1,
                        "reestimated_mean_absolute_delta": float(np.abs(pred - base).sum() / base.sum()),
                        "reestimated_ordinary60_delta_total_vs_upstream": float(actual_transfer_effect.sum() / base.sum()),
                        "rank_before": fitted.info["retained_rank"], "rank_after": new.info["retained_rank"],
                        "refit_status": new.info["status"],
                    })
    with output.open("x", encoding="utf8", newline="") as handle:
        pd.DataFrame(rows).to_csv(handle, index=False, lineterminator="\n")
    print(f"{len(rows)} documented single-row refits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--out", type=Path, default=DEFAULT_METRICS / "deletion_refits.csv")
    args = parser.parse_args()
    run(args.metrics, args.out)
