import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.cahe_candidates import (
    GAP_SHA, REFERENCE, classify, comparison, rank,
)
from experiments.cahe_reference_audit import V105, amounts
from experiments.cahe_route_a import evaluate
from experiments.stage4 import ROOT, fold_windows
from experiments.verify_cahe_purchase_huber import SCORED
from src.models.cahe_candidates import TARGETS, generate, mature_errors, overlay
from src.submission import SUBMISSION_DATES, read_sample

METRICS = REFERENCE.parent.parent
SUBMISSIONS = ROOT / "results/submissions/cahe_candidates"


def test_maturity_includes_only_revealed_monthly_errors():
    start = pd.Timestamp("2014-06-01")
    history = pd.DataFrame(115, index=pd.date_range(start, periods=20), columns=TARGETS)
    forecast = pd.DataFrame(100, index=pd.date_range(start, periods=30), columns=TARGETS)
    issued = {start: forecast}
    before = mature_errors(history, issued)
    forecast.iloc[20:] = 999
    issued[pd.Timestamp("2014-07-01")] = forecast
    pd.testing.assert_frame_equal(before, mature_errors(history, issued))
    np.testing.assert_allclose(before, .15)
    assert before.index.equals(history.index)
    with pytest.raises(ValueError, match="monthly"):
        mature_errors(history, {start + pd.Timedelta(days=1): forecast})


def test_overlay_never_stacks_two_corrections_on_one_amount():
    base = pd.DataFrame(100, index=SUBMISSION_DATES, columns=TARGETS)
    bank = {"baseline": base, "first": base.assign(purchase=95), "other": base + 2}
    combined = overlay(bank, "first", "other")
    pd.testing.assert_frame_equal(combined, base.assign(purchase=95, redeem=102))


def test_reference_support_checks_overshoot_and_both_targets():
    base = pd.DataFrame(100, index=SUBMISSION_DATES, columns=TARGETS)
    pred = base.copy()
    pred.iloc[0] = [105, 121]
    pred.iloc[1, 0] = 112
    gaps = pd.DataFrame({"rog_gap": 5, "lebmar_gap": 10}, index=base.stack().index)
    diff = comparison(base, pred, gaps)
    assert diff.support.tolist() == [True, False, False]
    assert diff.conflict.tolist() == [False, True, False]
    with pytest.raises(ValueError, match="Misaligned"):
        comparison(base, pred, gaps.iloc[::-1])


def test_screen_does_not_exclude_numerically_weaker_probes():
    passed = SimpleNamespace(passed=True, mean_delta=1., weekly_mean=1., month_wins=2)
    failed = SimpleNamespace(passed=False, mean_delta=-1., weekly_mean=-1., month_wins=0)
    assert classify(passed, 1, 0) == "S"
    assert classify(passed, 1, 1) == "A"
    assert classify(failed, 1, 0) == "A"
    assert classify(failed, 0, 0) == "B"


def test_archived_lineage_and_parent_deltas():
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == GAP_SHA
    lineage = pd.read_csv(REFERENCE.parent / "lineage.csv").set_index("child", verify_integrity=True)
    edits = pd.read_csv(REFERENCE.parent / "edits.csv")
    counts = edits.groupby("child").size().reindex(lineage.index, fill_value=0)
    np.testing.assert_array_equal(counts, lineage.changed)
    assert lineage.loc["v105_restore_22_purchase.csv", "child_sha256"] == V105
    assert lineage.loc["v78_post_ipo_boost.csv", "score_delta"] == pytest.approx(1.7063)
    assert lineage.loc["v79_perfect_balance.csv", "changed"] == 8


def test_rebuild_every_september_file_and_rank():
    history = pd.read_csv(ROOT / "results/eda/daily_activity.csv",
                          parse_dates=["report_date"]).set_index("report_date")[TARGETS]
    detail = pd.read_csv(METRICS / "daily.csv", parse_dates=["date"])
    base = detail[detail.method.eq("baseline") & detail.family.eq("month")]
    issued = {g.date.min(): g.set_index("date")[TARGETS] for _, g in base.groupby("fold")}
    bank, n = generate(history, amounts(SCORED), issued)
    assert n == 120
    stats = pd.read_csv(METRICS / "summary.csv", index_col="method").rename(
        columns={"numeric_pass": "passed"})
    gaps = pd.read_csv(REFERENCE, parse_dates=["date"]).set_index(["date", "target"])
    expected, _ = rank(bank, stats, gaps)
    ranking = pd.read_csv(METRICS / "ranking.csv")
    pd.testing.assert_frame_equal(ranking[expected.columns], expected, atol=1e-9)
    assert set(ranking.file) == {f.name for f in SUBMISSIONS.glob("*.csv")}
    assert ranking.sha256.nunique() == 59
    assert ranking.loc[~ranking.duplicate, "tier"].value_counts().to_dict() == {"S": 6, "A": 31, "B": 22}
    for row in ranking.itertuples():
        path = SUBMISSIONS / row.file
        assert read_sample(path) == 30
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
        np.testing.assert_array_equal(amounts(path), bank[row.method])


def test_published_daily_effects_reproduce_fold_scores():
    detail = pd.read_csv(METRICS / "daily.csv", parse_dates=["date"])
    folds = pd.read_csv(METRICS / "folds.csv").set_index(["fold", "method"], verify_integrity=True)
    for fold, (family, dates) in fold_windows().items():
        part = detail[detail.fold == fold].set_index("date")
        control = part[part.method == "baseline"]
        assert control.index.equals(dates[:30])
        truth = control[["purchase_actual", "redeem_actual"]].set_axis(TARGETS, axis=1)
        bank = {}
        for method in folds.loc[fold].index:
            pred = control[TARGETS].copy()
            pred.update(part.loc[part.method.eq(method), TARGETS])
            bank[method] = pred
        rows, _ = evaluate(fold, family, truth, bank)
        np.testing.assert_allclose([r["delta_cliff"] for r in rows], folds.loc[fold].delta_cliff, atol=1e-9)
