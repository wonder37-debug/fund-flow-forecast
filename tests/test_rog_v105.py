"""Unit and integration tests for the Roge-hyj v105 reproduction module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.rog_v105 import (
    DEFAULT_EDA_DAILY,
    SEPTEMBER_DATES,
    load_daily_history,
    run_all,
    validate_tianchi_csv,
)
from src.models.rog_v105 import (
    EXPERT_RULE_STEPS,
    MILESTONE_END_STEP,
    MILESTONE_SHA256_PREFIXES,
    RogV40AEndToEndModel,
    RogV40AEnsembleConfig,
    SUBMISSION_DATES_INT,
    apply_expert_rules,
    canonical_csv_sha256,
    compute_proxy_metrics,
    get_frozen_v40a_base,
)


def test_frozen_v40a_and_all_12_milestones_match_reference_sha256() -> None:
    base = get_frozen_v40a_base()
    assert len(base) == 30
    assert tuple(base["date"].tolist()) == SUBMISSION_DATES_INT
    assert canonical_csv_sha256(base)[:16] == MILESTONE_SHA256_PREFIXES["v40a"]

    for milestone, expected_prefix in MILESTONE_SHA256_PREFIXES.items():
        if milestone == "v93":
            out = apply_expert_rules(base, up_to_step=13, stop_after_v93=True)
        else:
            out = apply_expert_rules(base, up_to_step=MILESTONE_END_STEP[milestone])
        assert canonical_csv_sha256(out)[:16] == expected_prefix, f"Mismatch at milestone {milestone}"


def test_v105_exact_totals_and_key_dates() -> None:
    base = get_frozen_v40a_base()
    v105 = apply_expert_rules(base, up_to_step=16)

    assert len(EXPERT_RULE_STEPS) == 16
    assert int(v105["purchase"].sum()) == 8124842279
    assert int(v105["redeem"].sum()) == 7961086340
    assert (v105["purchase"] >= 0).all()
    assert (v105["redeem"] >= 0).all()

    by_date = v105.set_index("date")
    # Verify key signature dates from v105_restore_22_purchase.csv
    assert int(by_date.loc[20140901, "purchase"]) == 372827134
    assert int(by_date.loc[20140911, "purchase"]) == 251066707
    assert int(by_date.loc[20140912, "purchase"]) == 245208447
    assert int(by_date.loc[20140920, "purchase"]) == 164353660
    assert int(by_date.loc[20140920, "redeem"]) == 169152199
    assert int(by_date.loc[20140922, "purchase"]) == 319836943
    assert int(by_date.loc[20140924, "redeem"]) == 401907156


def test_v56_sum_conservation_differs_from_buggy_verify_py_behavior() -> None:
    """Confirm step 5 conserves sum relative to post-v53 (including step 4), matching v56 & v105."""
    base = get_frozen_v40a_base()
    v53 = apply_expert_rules(base, up_to_step=3)
    v56 = apply_expert_rules(base, up_to_step=5)
    # Sum is conserved within integer division remainder (<= 5 fen across 6 safe days)
    assert abs(int(v56["purchase"].sum()) - int(v53["purchase"].sum())) <= 5
    assert abs(int(v56["redeem"].sum()) - int(v53["redeem"].sum())) <= 5


def test_apply_expert_rules_rejects_invalid_dates_or_steps() -> None:
    base = get_frozen_v40a_base()
    with pytest.raises(ValueError, match="up_to_step"):
        apply_expert_rules(base, up_to_step=17)

    bad = base.iloc[:29].copy()
    with pytest.raises(ValueError, match="September 2014"):
        apply_expert_rules(bad)


def test_end_to_end_model_is_causal_and_deterministic() -> None:
    daily = load_daily_history(DEFAULT_EDA_DAILY)
    cutoff = pd.Timestamp("2014-07-31")
    aug_dates = pd.date_range("2014-08-01", "2014-08-31")

    cfg = RogV40AEnsembleConfig()
    hist_a = daily.loc[daily.index <= cutoff].copy()
    pred_a1 = RogV40AEndToEndModel(cfg).fit(hist_a).predict(aug_dates)
    pred_a2 = RogV40AEndToEndModel(cfg).fit(hist_a).predict(aug_dates)
    pd.testing.assert_frame_equal(pred_a1, pred_a2)

    # Mutating future data after cutoff must not affect training when sliced properly
    mutated = daily.copy()
    mutated.loc[mutated.index > cutoff, ["purchase", "redeem"]] *= 5.0
    hist_b = mutated.loc[mutated.index <= cutoff].copy()
    pred_b = RogV40AEndToEndModel(cfg).fit(hist_b).predict(aug_dates)
    pd.testing.assert_frame_equal(pred_a1, pred_b)

    # Passing forecast dates <= cutoff must raise
    with pytest.raises(ValueError, match="strictly after"):
        RogV40AEndToEndModel(cfg).fit(hist_a).predict(pd.date_range("2014-07-15", "2014-08-13"))

    # Proxy metrics sanity
    metrics = compute_proxy_metrics(daily.loc[aug_dates], pred_a1)
    assert 0.0 < metrics["weighted_mape"] < 0.30
    assert 0.0 <= metrics["exp_proxy_300"] <= 300.0
    assert 0.0 <= metrics["lin_proxy_300"] <= 300.0


def test_submission_csv_format_and_end_to_end_pipeline(tmp_path: Path) -> None:
    sub_dir = tmp_path / "submissions"
    met_dir = tmp_path / "metrics"
    summary = run_all(submission_dir=sub_dir, metrics_dir=met_dir)

    exact_csv = sub_dir / "v105_exact.csv"
    e2e_csv = sub_dir / "v105_end_to_end.csv"
    validate_tianchi_csv(exact_csv)
    validate_tianchi_csv(e2e_csv)

    assert summary["exact_reproduction"]["matches_builtin_v105_sha256"] is True
    assert (met_dir / "rolling_backtest.csv").exists()
    assert (met_dir / "ablation_milestones.csv").exists()
    assert (met_dir / "ablation_leave_one_rule_out.csv").exists()
    assert (met_dir / "september_comparison.csv").exists()
    assert (met_dir / "summary.json").exists()

    # Check both delivered repository files exist and are valid
    repo_exact = Path("results/submissions/rog_v105/v105_exact.csv")
    repo_e2e = Path("results/submissions/rog_v105/v105_end_to_end.csv")
    if repo_exact.exists():
        validate_tianchi_csv(repo_exact)
    if repo_e2e.exists():
        validate_tianchi_csv(repo_e2e)
