"""Refit September CP-Huber, verify the scored artifact, and optionally export its exact bytes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cahe_purchase_huber import (
    CHAMPION, EDA, LEDGER, MATCH_TOLERANCE, NEURAL_DAILY, PANEL, PROTECTION, ROOT, SHORTLIST,
    _frozen_champion, _neural_means, load_daily_series_from_eda, purchase_ab,
)
from experiments.verify_cahe import DATES
from src.features.calendar import build_calendar
from src.models.cahe_purchase_huber import predict_purchase_pair

SCORED = ROOT / "results/submissions/cahe_purchase_huber/cahe_cp_huber_201409_NO-GO.csv"
SCORED_ID = "cahe_purchase_huber_201409"
SCORED_SHA256 = "e26d3676b85acb185814edd0c8371b021bf7abbd99bf4d8bb28ac28967271a72"
CUTOFF = pd.Timestamp("2014-08-31")


def _submission_fields(payload):
    fields = [line.split(b",") for line in payload.splitlines()]
    dates = [day.encode("ascii") for day in DATES.strftime("%Y%m%d")]
    if any(len(row) != 3 for row in fields) or [row[0] for row in fields] != dates:
        raise ValueError("Invalid September submission columns or dates")
    values = np.asarray([row[1:] for row in fields], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("September submission requires positive finite amounts")
    return values[:, 0], [row[2] for row in fields]


def verify_september(output: Path | None = None):
    """Refit the linear branch and check it against the September file before exporting."""
    _frozen_champion()
    ledger = json.loads(LEDGER.read_bytes())
    entry, = (e for e in ledger["submissions"] if e["id"] == SCORED_ID)
    payload = SCORED.read_bytes()
    if (entry["csv_path"] != SCORED.relative_to(ROOT).as_posix()
            or entry["csv_sha256"] != SCORED_SHA256
            or hashlib.sha256(payload).hexdigest() != SCORED_SHA256):
        raise ValueError("CAHE-CP-Huber submission fingerprint differs")
    expected, redeem = _submission_fields(payload)
    base, frozen_redeem = _submission_fields(CHAMPION.read_bytes())
    if redeem != frozen_redeem:
        raise ValueError("September redeem fields differ from frozen CAHE")

    history = load_daily_series_from_eda(EDA).loc[:CUTOFF]
    linear, fit = predict_purchase_pair(history, cutoff=CUTOFF, pred_dates=DATES)
    if fit.status != "converged" or fit.n_samples != 153:
        raise ValueError(f"Unexpected September fit: {fit.status}, {fit.n_samples} rows")
    inverted, mlp = _neural_means(
        pd.read_csv(NEURAL_DAILY, parse_dates=["issue", "date"]),
        pd.read_csv(PANEL, parse_dates=["date"]),
        pd.read_csv(SHORTLIST).query("target == 'purchase'"),
        "september", DATES,
    )
    protected = build_calendar(DATES[0], DATES[-1]).set_index("report_date")[PROTECTION].any(axis=1)
    forecast = purchase_ab(linear.cp_ols, linear.cp_huber, inverted, mlp,
                           pd.Series([float(value) for value in redeem], index=DATES), protected)
    np.testing.assert_allclose(forecast.a_purchase, base, **MATCH_TOLERANCE)
    np.testing.assert_allclose(forecast.b_purchase, expected, **MATCH_TOLERANCE)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        path = output / SCORED.name
        try:
            with path.open("xb") as stream:
                stream.write(payload)
        except FileExistsError:
            if not path.is_file() or path.read_bytes() != payload:
                raise FileExistsError(f"Existing output differs: {path}") from None
    delta = np.max(np.abs(forecast.b_purchase.to_numpy() - expected))
    print(f"{SCORED.name} SHA256 {SCORED_SHA256}; {fit.iterations} IRLS iterations; "
          f"max purchase delta {delta:.9g} cents; 30 identical redeem fields")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional directory for the verified scored CSV")
    verify_september(parser.parse_args().output)
