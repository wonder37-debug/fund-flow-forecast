import json

import numpy as np
import pandas as pd
import pytest

from experiments.tidalflow import FILENAME, submission
from experiments.verify_tidalflow import METRICS, SUB, compare, read_csv
from src.data.v3_history import AMOUNTS, MACRO, load_daily
from src.models import tidalflow as tf

OUT = METRICS / "tidalflow"
DELIVERY = SUB / "tidalflow" / FILENAME


def test_raw_cutoff_discards_future_transactions_users_and_rates(tmp_path):
    dates = pd.date_range("2013-07-01", periods=6).strftime("%Y%m%d")
    flows = pd.DataFrame(10, index=dates, columns=[*AMOUNTS, "yBalance"])
    flows["user_id"] = 1
    rates = pd.DataFrame(1., index=dates, columns=MACRO)

    def load():
        flows.to_csv(tmp_path / "user_balance_table.csv", index_label="report_date")
        rates[MACRO[:2]].to_csv(tmp_path / "mfd_day_share_interest.csv", index_label="mfd_date")
        rates[MACRO[2:]].to_csv(tmp_path / "mfd_bank_shibor.csv", index_label="mfd_date")
        return load_daily(tmp_path, pd.Timestamp("2013-07-04"))

    past = load()
    flows.iloc[-2:] = 999999
    rates.iloc[-2:] = -999
    pd.testing.assert_frame_equal(past, load())
    flows.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="负"):
        load()


def test_no_future_dates_or_immature_panels(monkeypatch):
    assert not tf.FROZEN.ipo_peak_dates and not tf.FROZEN.use_causal_ipo_redeem
    issue = tf.ORIGINS[-1]
    dates = pd.date_range(issue, periods=30)
    cal = tf.calendar()
    history = pd.DataFrame({"total_redeem_amt": 100.}, index=pd.date_range("2013-07-01", issue, inclusive="left"))
    base = pd.Series(100., index=dates)
    panels = {d: pd.DataFrame({"redeem": 100.}, index=pd.date_range(d, periods=30)) for d in tf.ORIGINS[:-1]}
    with pytest.raises(ValueError, match="prior"):
        tf.calibrate(history, {**panels, issue: base.to_frame("redeem")}, base, cal)
    with pytest.raises(ValueError, match="boundary"):
        tf.calibrate(history.reindex(history.index.union(dates)), panels, base, cal)
    # Artificial peaks on the first Tuesday move both votes away from the real forecast.
    events = []
    for panel in panels.values():
        event = panel.index[panel.index.weekday == 1][0]
        events.append(event)
        history.loc[event] = 180.
    monkeypatch.setattr(tf, "HISTORICAL_IPO_PEAK_DATES_NO_SEP", (*events, dates[0], dates[-1]))
    _, audit = tf.calibrate(history, panels, base, cal)
    assert len(audit["annotations"]) == 4
    assert audit["history"]["targets"] == audit["detected"]["targets"]
    assert audit["peak"]["applied_dates"] and all(
        pd.Timestamp(d).weekday() == 1 for d in audit["peak"]["applied_dates"])
    monkeypatch.setattr(tf, "HISTORICAL_IPO_PEAK_DATES_NO_SEP", ())
    _, empty = tf.calibrate(history, panels, base, cal)
    assert not empty["peak"]["applied_dates"]


def test_five_fits_and_mature_labels():
    logs = pd.read_json(OUT / "training/training.jsonl", lines=True)
    audit = json.loads((OUT / "audit.json").read_bytes())
    for issue in tf.ORIGINS:
        day = str(issue.date())
        data = audit[day]
        assert pd.Timestamp(data["last_observation"]) == issue - pd.Timedelta(days=1)
        assert all(d < day for key in ("panel_ends", "annotations") for d in data[key])
        assert all(d < day for d in data["peak"]["source_peaks"])
        for event in data["calendar_params"]["event_stats"].values():
            assert all(d < day for d in event["sample_dates"])
        assert set(data["peak"]["extrapolated_dates"]) == (
            set(data["history"]["targets"]) & set(data["detected"]["targets"]))
        assert not set(data["peak"]["applied_dates"]).intersection(
            row["date"] for row in data["calendar_actions"] if row["status"] == "applied")
        rows = logs[logs.issue == day]
        assert set(rows.cutoff) == {data["last_observation"]}
        assert set(rows.model) >= {"cp", "inverted_separate", "mlp_long", "CatBoost",
                                   "LightGBM", "NLinear", "MiniSOFTS"}
        assert rows[rows.model == "cp"].status.tolist() == ["converged"]
        for model in ("inverted_separate", "mlp_long"):
            nets = rows[(rows.model == model) & (rows.step == 80)]
            assert nets.seed.nunique() == 5
            assert (nets.rows == (issue - pd.Timestamp("2014-01-01")).days - 29).all()
        # NLinear's float32 is serialized with the shortest decimal for its native dtype.
        frame = pd.read_csv(OUT / f"training/{issue:%Y%m%d}.csv", float_precision="round_trip",
                            dtype={"nlinear": "float32"})
        rebuilt = (frame.catboost + frame.lightgbm + frame.nlinear + frame.minisofts) / 4
        np.testing.assert_array_equal(frame.equal_mean, rebuilt)


def test_submission_and_attribution():
    table, info = compare(OUT, DELIVERY)
    assert info == json.loads((OUT / "comparison/comparison.json").read_bytes())
    assert not info["identical"] and info["refit_score"] is None
    assert table.loc[table.protected, "purchase_delta"].eq(0).all()
    assert (table.purchase_delta - table.inverted_contribution_delta -
            table.mlp_contribution_delta).abs().max() <= 1
    assert (table.redeem_delta - table.redeem_level_effect - table.redeem_factor_effect).abs().max() <= 1
    for invalid in (read_csv(DELIVERY).iloc[:-1], read_csv(DELIVERY).assign(redeem=np.inf)):
        with pytest.raises(ValueError):
            submission(invalid)


def test_daily_score_and_negative_results():
    daily = pd.read_csv(OUT / "daily.csv", parse_dates=["date"])
    folds = pd.read_csv(OUT / "folds.csv")
    assert len(folds) == 4 * 20 and len(daily) == 30 * len(folds)
    assert daily.date.max() < tf.ORIGINS[-1]
    for row in folds.itertuples():
        d = daily[(daily.date.dt.month == pd.Timestamp(row.issue).month) & (daily.variant == row.variant)]
        assert d.date.nunique() == len(d) == 30
        points = 0.
        for side, w in [("purchase", .45), ("redeem", .55)]:
            error = (d[side] / d[side + "_actual"] - 1).abs()
            points += w * np.where(error > .30, 0., 10 * np.exp(-4 * error)).sum()
        assert points == pytest.approx(row.proxy)
    mean = folds.groupby("variant").mean(numeric_only=True)
    assert mean.loc["v6", "wape"] > mean.loc["no_peak", "wape"]
    assert mean.loc["v6", "proxy"] < mean.loc["detected_only", "proxy"]
