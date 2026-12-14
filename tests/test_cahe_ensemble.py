import json

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_ensemble import FILENAME, submission
from experiments.verify_cahe_ensemble import METRICS, SUB, compare, read_csv, sha
from src.data.cahe import AMOUNTS, MACRO, load_daily
from src.models import cahe_ensemble as ensemble

OUT = METRICS / "cahe_ensemble"
DELIVERY = SUB / "cahe_ensemble" / FILENAME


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
    assert not ensemble.ENSEMBLE_CONFIG.ipo_peak_dates and not ensemble.ENSEMBLE_CONFIG.use_causal_ipo_redeem
    issue = ensemble.ORIGINS[-1]
    dates = pd.date_range(issue, periods=30)
    cal = ensemble.calendar()
    history = pd.DataFrame({"total_redeem_amt": 100.}, index=pd.date_range("2013-07-01", issue, inclusive="left"))
    base = pd.Series(100., index=dates)
    panels = {d: pd.DataFrame({"redeem": 100.}, index=pd.date_range(d, periods=30)) for d in ensemble.ORIGINS[:-1]}
    with pytest.raises(ValueError, match="prior"):
        ensemble.calibrate_redemption(history, {**panels, issue: base.to_frame("redeem")}, base, cal)
    with pytest.raises(ValueError, match="boundary"):
        ensemble.calibrate_redemption(history.reindex(history.index.union(dates)), panels, base, cal)
    # Artificial peaks on the first Tuesday move both votes away from the real forecast.
    events = []
    for panel in panels.values():
        event = panel.index[panel.index.weekday == 1][0]
        events.append(event)
        history.loc[event] = 180.
    monkeypatch.setattr(ensemble, "HISTORICAL_IPO_PEAK_DATES_NO_SEP", (*events, dates[0], dates[-1]))
    _, audit = ensemble.calibrate_redemption(history, panels, base, cal)
    assert len(audit["annotations"]) == 4
    assert audit["history"]["targets"] == audit["detected"]["targets"]
    assert audit["peak"]["applied_dates"] and all(
        pd.Timestamp(d).weekday() == 1 for d in audit["peak"]["applied_dates"])
    monkeypatch.setattr(ensemble, "HISTORICAL_IPO_PEAK_DATES_NO_SEP", ())
    _, empty = ensemble.calibrate_redemption(history, panels, base, cal)
    assert not empty["peak"]["applied_dates"]


def test_five_fits_and_mature_labels():
    logs = pd.read_json(OUT / "training/training.jsonl", lines=True)
    audit = json.loads((OUT / "audit.json").read_bytes())
    for issue in ensemble.ORIGINS:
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
        assert set(rows.model) >= {"cp_huber", "cp_itransformer", "cp_mlp", "CatBoost",
                                   "LightGBM", "NLinear", "MiniSOFTS"}
        assert rows[rows.model == "cp_huber"].status.tolist() == ["converged"]
        for model in ("cp_itransformer", "cp_mlp"):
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
    assert not info["identical"] and info["refit_score"] == 167.1820
    assert info["original_user_reported_score"] == 167.1959
    assert table.loc[table.protected, "purchase_delta"].eq(0).all()
    assert (table.purchase_delta - table.cp_itransformer_contribution_delta -
            table.cp_mlp_contribution_delta).abs().max() <= 1
    assert (table.redeem_delta - table.redeem_level_effect - table.redeem_factor_effect).abs().max() <= 1
    for invalid in (read_csv(DELIVERY).iloc[:-1], read_csv(DELIVERY).assign(redeem=np.inf)):
        with pytest.raises(ValueError):
            submission(invalid)


def test_coursework_submission_matches_scored_file():
    ledger = json.loads((SUB / "online_submissions.json").read_bytes())
    records = {row["id"]: row for row in ledger["submissions"]}
    final = records[ledger["coursework_submission_id"]]
    assert final["formal_name"] == "CAHE Ensemble"
    assert final["csv_path"] == "results/submissions/cahe_ensemble/cahe_ensemble_201409.csv"
    assert final["csv_sha256"] == sha(DELIVERY) == "2879a95cc9e97e39367a2401b69fdcdb36fe9a7949ba1a3aad1accfcaa9fad94"
    assert final["online"]["status"] == "submitted"
    assert final["online"]["score_source"] == "user_reported"
    assert final["online"]["score"] == 167.1820
    assert final["reference_submission_id"] == ledger["best_online_submission_id"]
    config = json.loads((OUT / "training/run.json").read_bytes())
    assert config["model"] == final["formal_name"]
    assert [net["name"] for net in config["networks"]] == ["cp_itransformer", "cp_mlp"]


def test_daily_score_and_negative_results():
    daily = pd.read_csv(OUT / "daily.csv", parse_dates=["date"])
    folds = pd.read_csv(OUT / "folds.csv")
    assert len(folds) == 4 * 20 and len(daily) == 30 * len(folds)
    assert daily.date.max() < ensemble.ORIGINS[-1]
    for row in folds.itertuples():
        d = daily[(daily.date.dt.month == pd.Timestamp(row.issue).month) & (daily.variant == row.variant)]
        assert d.date.nunique() == len(d) == 30
        points = 0.
        for side, w in [("purchase", .45), ("redeem", .55)]:
            error = (d[side] / d[side + "_actual"] - 1).abs()
            points += w * np.where(error > .30, 0., 10 * np.exp(-4 * error)).sum()
        assert points == pytest.approx(row.proxy)
    mean = folds.groupby("variant").mean(numeric_only=True)
    assert mean.loc["cahe_ensemble", "wape"] > mean.loc["no_peak", "wape"]
    assert mean.loc["cahe_ensemble", "proxy"] < mean.loc["detected_only", "proxy"]
