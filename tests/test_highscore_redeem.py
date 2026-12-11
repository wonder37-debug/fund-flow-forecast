import numpy as np
import pandas as pd

from experiments.highscore_redeem_members import windows
from src.features.calendar import build_calendar
from src.models.highscore_redeem import (
    CHANNELS, ROLES, event_bank, event_calendar, holiday_estimate, mature_residuals, robust_fit, select_holiday,
)


def test_fixed_30_has_its_own_origin_and_horizon():
    folds = windows()
    for month in ("05", "07", "08"):
        family, dates = folds[f"month_2014-{month}_fixed"]
        assert family == "fixed30"
        assert len(dates) == 30
        assert dates[0] == folds[f"month_2014-{month}"][1][0]
        assert not dates.equals(folds[f"month_2014-{month}"][1])


def test_mature_bank_ignores_future_and_deduplicates_earliest_issue():
    date = pd.Timestamp("2014-06-01")
    bank = pd.DataFrame({
        "date": [date, date, date + pd.Timedelta(days=1)],
        "origin": [date - pd.Timedelta(days=1), date - pd.Timedelta(days=4), date],
        "fold": ["weekly", "month", "future"],
        "log_error": [2., 1., 999.],
    })
    assert mature_residuals(bank, date).log_error.tolist() == [1.]


def test_workday_in_september_uses_october_public_schedule():
    cal = build_calendar("2013-07-01", "2014-10-07").set_index("report_date")
    features = event_calendar(cal)
    assert features.loc["2014-09-28", "makeup"]
    assert features.loc["2014-09-28", "event"] == "2014-10-01_national_day"
    assert features.loc["2014-09-08", "last"]
    assert features.loc["2014-09-07", "holiday_weekend"]
    assert features.loc["2014-09-09", "post"]


def test_holiday_fit_and_selection_ignore_held_event_and_future_amounts():
    cal = build_calendar("2013-07-01", "2014-10-07").set_index("report_date")
    events = event_calendar(cal)
    dates = cal.loc[:"2014-08-31"].index
    history = pd.DataFrame(100., index=dates, columns=CHANNELS)
    history["redeem"] = history.sum(axis=1)
    cutoff = pd.Timestamp("2014-04-04")
    held = events.loc[events.event.eq("2014-04-05_qingming")]
    level = pd.DataFrame(100., index=held.index, columns=CHANNELS)
    original = event_bank(history, cal, events)
    altered = event_bank(history.where(history.index.to_series().le(cutoff), history * 80, axis=0), cal, events)
    assert select_holiday(original, cutoff, [6, 12, 24]) == select_holiday(altered, cutoff, [6, 12, 24])
    for bank in (original, altered):
        donors = bank.loc[bank.event_end.le(cutoff)]
        assert "2014-04-05_qingming" not in donors.event.to_numpy()
        assert donors.index.max() < held.index.min()
        np.testing.assert_allclose(holiday_estimate(donors, held, level, CHANNELS, 12), level.sum(axis=1))


def test_robust_fit_reduces_tail_influence_with_group_scale():
    design = np.ones((31, 1))
    y = np.r_[np.tile([-.04, 0, .04], 10), 3.]
    b, ols, weights, scales = robust_fit(design, y, np.zeros(1), np.ones(len(y)), 1.345,
                                        groups=np.arange(len(y)) % 2)
    assert abs(b[0]) < abs(ols[0]) / 5
    assert weights[-1] < .05
    assert (scales > 0).all()


def test_candidate_bytes_preserve_frozen_target_and_unchanged_holiday():
    import json

    from experiments.highscore_codex import DATES, SCORED, digest, frozen_columns
    from experiments.highscore_codex_redeem import METRICS, SUBMISSIONS, candidate_payload

    frozen, scored = frozen_columns(SCORED)
    changed = scored.copy()
    changed.loc[DATES[0], "redeem"] += 246
    payload = candidate_payload(frozen, changed, "redeem")
    rows = [line.split(b",") for line in payload.splitlines()]
    assert rows[1:] == frozen[1:]
    assert rows[0][:2] == frozen[0][:2]
    for filename, item in json.loads((METRICS / "manifest.json").read_text(encoding="utf-8"))["candidates"].items():
        path = SUBMISSIONS / filename
        emitted, _ = frozen_columns(path)
        column = 1 if item["target_changed"] == "redeem" else 2
        assert digest(path) == item["sha256"]
        assert [line[column] for line in emitted] == [line[column] for line in frozen]
