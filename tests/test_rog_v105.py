import numpy as np
import pandas as pd
import pytest

from experiments.rog_v105 import ROOT, SUBMISSIONS, reproduce_exact, submission_bytes
from src.features.calendar import build_calendar
from src.models.rog_v105 import design_matrix, fit_members, load_daily
from src.models.rog_v105_rules import RULES, TARGETS, apply_expert_rules
from src.submission import SUBMISSION_DATES


def test_frozen_base_replays_every_checkpoint_and_committed_submission():
    base, exact = reproduce_exact()
    original_base = base.copy()
    trace = {}
    pd.testing.assert_frame_equal(apply_expert_rules(base, trace=trace), exact)
    pd.testing.assert_frame_equal(base, original_base)
    assert tuple(trace) == RULES
    assert submission_bytes(exact) == (SUBMISSIONS / "v105_exact.csv").read_bytes()
    assert exact.at[pd.Timestamp("2014-09-16"), "redeem"] == 362_107_124


def test_v56_redistributes_the_net_change_including_payday_increase():
    base = pd.DataFrame(100_000_011, index=SUBMISSION_DATES, columns=TARGETS)
    base.loc["2014-09-15", "purchase"] = 700_000_050
    trace = {}
    apply_expert_rules(base, trace=trace)
    v53 = trace[RULES[2]]
    v56 = trace[RULES[4]]
    weekends = [12, 13, 19, 20, 26]
    weekend_amounts = v53.purchase.iloc[weekends]
    saved = (weekend_amounts - np.rint(weekend_amounts * .95)).sum()
    added = np.rint(v53.purchase.iloc[14] * 1.10) - v53.purchase.iloc[14]
    assert saved < added
    assert v56.purchase.iloc[15] == v53.purchase.iloc[15] + int((saved - added) / 6)


def test_multipliers_round_ties_to_even_and_can_be_ablated():
    base = pd.DataFrame(100_000_000, index=SUBMISSION_DATES, columns=TARGETS)
    day = pd.Timestamp("2014-09-20")
    base.loc[day] = 30
    rule = "saturday_payroll_artifact"
    adjusted = apply_expert_rules(base, omit=set(RULES) - {rule})
    assert adjusted.loc[day].tolist() == [26, 34]
    pd.testing.assert_frame_equal(apply_expert_rules(base, omit=RULES), base)


def test_input_and_submission_validation():
    base = pd.DataFrame(100_000_000, index=SUBMISSION_DATES, columns=TARGETS)
    with pytest.raises(ValueError, match="complete calendar month"):
        apply_expert_rules(base.iloc[:-1])
    with pytest.raises(ValueError, match="integer cents"):
        apply_expert_rules(base.astype(float))
    with pytest.raises(ValueError, match="Unknown expert rules"):
        apply_expert_rules(base, omit=["v102"])
    with pytest.raises(ValueError, match="negative amounts"):
        apply_expert_rules(base // 100)
    with pytest.raises(ValueError, match="ordered September dates"):
        submission_bytes(base.iloc[::-1])


def test_raw_aggregation_and_date_cutoff(tmp_path):
    raw = tmp_path / "balance.csv"
    raw.write_text("report_date,total_purchase_amt,total_redeem_amt\n"
                   "20140831,11,20\n20140830,77,101\n20140831,7,16\n20140901,996,992\n",
                   encoding="ascii")
    daily = load_daily(raw, pd.Timestamp("2014-08-31"))
    assert daily.values.tolist() == [[77, 101], [18, 36]]
    with pytest.raises(ValueError, match="cover every day"):
        load_daily(raw, pd.Timestamp("2014-09-02"))


def test_features_use_only_prior_transactions_of_both_targets():
    dates = pd.date_range("2014-03-01", periods=55)
    flows = pd.DataFrame({"purchase": np.arange(55.), "redeem": np.arange(70., 125.)}, index=dates)
    calendar = build_calendar(dates[0], dates[-1]).set_index("report_date")
    day = dates[-3]
    original = design_matrix(flows, calendar)
    flows.loc[day:] *= 100
    new = design_matrix(flows, calendar)
    pd.testing.assert_frame_equal(original.loc[:day], new.loc[:day])
    assert original.at[day, "redeem_lag_1"] == flows.iloc[-4].redeem
    assert original.at[day, "purchase_mean_7"] == flows.purchase.iloc[-10:-3].mean()


def test_all_fitted_members_ignore_observed_holdout_labels():
    daily = pd.read_csv(ROOT / "results/eda/daily_activity.csv", parse_dates=["report_date"],
                        index_col="report_date")
    daily = daily.loc[:, ["purchase", "redeem"]]
    dates = pd.date_range("2014-08-01", "2014-08-31")
    calendar = build_calendar(daily.index[0], dates[-1]).set_index("report_date")
    original = fit_members(daily, dates, calendar)
    daily.loc[dates] *= 100
    perturbed = fit_members(daily, dates, calendar)
    for member, frame in original.items():
        assert frame.index.equals(dates)
        assert np.isfinite(frame).all().all() and frame.ge(0).all().all()
        pd.testing.assert_frame_equal(frame, perturbed[member])
