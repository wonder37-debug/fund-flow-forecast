"""Verify an independent run, repeat the issued calibration without IPO labels and de-overlap weeks."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import v3_course
from experiments.v3_study import DIGEST, SCORED, legacy
from src.submission import read_sample


def verify(folder, output):
    if output.exists():
        raise FileExistsError(output)
    expected = legacy.ROOT / "results/submissions/v3_ipo"
    if hashlib.sha256(SCORED.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("v3 control mismatch")
    actual = folder / "submissions"
    names = {f.name for f in expected.glob("course_*.csv")}
    if not names or names != {f.name for f in actual.glob("*.csv")}:
        raise ValueError("Missing or extra course files")
    for name in names:
        if read_sample(actual / name) != 30 or (actual / name).read_bytes() != (expected / name).read_bytes():
            raise ValueError(f"Course export mismatch: {name}")
    daily = legacy.load_daily_series_from_eda(legacy.EDA)
    panels = v3_course.read_panels(folder / "training")
    archive = pd.read_csv(legacy.ROOT / "results/metrics/v3_ipo/daily.csv", parse_dates=["date", "issue"])
    course = archive[archive.track == "course"]
    checks = []
    with patch.object(v3_course, "HISTORY", pd.DatetimeIndex([])):
        for issue in v3_course.origins():
            result = v3_course.issue_forecasts(panels, daily, issue)[0]["issued_squared"]
            subset = course[(course.issue == issue) & (course.method == "issued_squared")].set_index("date")
            if not result.index.equals(subset.index):
                raise ValueError("Misaligned prediction dates")
            np.testing.assert_array_equal(result[["purchase", "redeem"]], subset[["purchase", "redeem"]])
            data = (folder / "training" / f"{issue:%Y%m%d}.csv").read_bytes()
            checks.append(dict(issue=issue, panel_sha256=hashlib.sha256(data).hexdigest(),
                               matches_without_ipo_labels=True))
    week = course[course.family == "weekly"].pivot(index=["issue", "date"], columns="method", values="r_points")
    delta = .55 * week.sub(week.history_off, axis=0).groupby("date").mean()
    # Restrict to methods sharing the same purchase forecasts.
    delta = delta.filter(regex="^(issued|history|detected)_")
    stress = pd.DataFrame({"dates": len(delta), "delta": 30 * delta.mean(),
                           "delta_without_best_day": 30 * (delta.sum() - delta.max().clip(lower=0)) / len(delta)})
    output.mkdir(parents=True)
    pd.DataFrame(checks).to_csv(output / "training_check.csv", index=False, lineterminator="\n")
    stress.to_csv(output / "weekly_check.csv", lineterminator="\n", float_format="%.9f")
    print(f"Verified {len(names)} unique exports and {len(panels)} origins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    verify(args.run, args.out)
