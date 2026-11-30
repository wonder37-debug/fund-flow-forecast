import json

import numpy as np
import pandas as pd
import pytest

from experiments.stage4 import cliff_points, fold_windows, passes_history, september_audit, summarize_fold
from experiments.stage4_models import asof_week_features, calendar_features, fit_lgbm, tree_parameters


def test_stage4_tree_config_preserves_frozen_stage35_inputs():
    from experiments.stage35_diagnostics import sha256
    from experiments.stage35_formal import PROGRAM_CONFIG, _stage3_candidates
    from experiments.stage4 import ROOT
    from experiments.stage4_tree_audit import _tree_candidates

    release = ROOT / "results/submissions/stage3.5/manifest.json"
    frozen = json.loads(release.read_text(encoding="utf-8"))["forecast_source_sha256"]
    assert sha256(PROGRAM_CONFIG) == frozen["configs/stage3.json"]
    legacy = _stage3_candidates()["lgbm_relative_mae"]["model"]["params"]
    candidates = _tree_candidates()
    assert candidates["historical"]["model"]["params"] == legacy
    assert legacy["min_child_samples"] == 120
    assert candidates["revised"]["model"]["params"] == legacy | tree_parameters(120)


def test_scored_stage4_candidate_matches_release_bytes_and_reported_score():
    from decimal import Decimal

    from experiments.stage35_diagnostics import sha256
    from experiments.stage4 import LEDGER, ROOT

    rows = {row["id"]: row for row in json.loads(LEDGER.read_text(encoding="utf-8"))["submissions"]}
    candidate = rows["mixed_base_lgbm_leaf12"]
    manifest = json.loads((ROOT / candidate["export_manifest_path"]).read_text(encoding="utf-8"))
    assert candidate["id"] in manifest["selected"]
    assert sha256(ROOT / candidate["csv_path"]) == candidate["csv_sha256"] == manifest["files"][candidate["id"]]["sha256"]
    assert (ROOT / candidate["config_path"]).is_file()
    assert candidate["online"]["status"] == "submitted"
    assert candidate["online"]["score_source"] == "user_reported"
    score = Decimal(str(candidate["online"]["score"]))
    best = Decimal(str(rows["gemini_v1"]["online"]["score"]))
    assert score == Decimal("136.9298")
    assert best - score == Decimal("3.7540")


def test_cliff_boundary_and_target_weights():
    values = cliff_points(np.array([0., .30, .300001]))
    np.testing.assert_allclose(values, [10, 10 * np.exp(-1.2), 0])
    result = summarize_fold(np.full((2, 2), 100.), np.array([[130., 131.], [100., 100.]]))
    assert result['bad_day_rate'] == pytest.approx(.55 / 2)
    assert result['cliff'] == pytest.approx(30 * (.45 * (10 + values[1]) / 2 + .55 * 5))


def test_protocol_and_strict_joint_gate():
    windows = fold_windows()
    assert len(windows) == 11
    assert [len(dates) for family, dates in windows.values() if family == 'month'] == [31, 30, 31, 31]
    sliding = [dates for family, dates in windows.values() if family == 'weekly']
    assert len(sliding) == 7 and all(len(dates) == 30 and dates[-1] < pd.Timestamp('2014-09-01') for dates in sliding)
    assert all((b[0] - a[0]).days == 7 for a, b in zip(sliding, sliding[1:]))
    base = dict(cliff_month=160, cliff_weekly=160, bad_day_rate_month=.2, bad_day_rate_weekly=.2)
    better = base | dict(cliff_month=161, cliff_weekly=161, bad_day_rate_month=.19, bad_day_rate_weekly=.19,
                         has_systematic_underprediction=False)
    assert passes_history(better, base)
    assert not passes_history(better | {'has_systematic_underprediction': True}, base)
    assert not passes_history(better | {'bad_day_rate_weekly': .2}, base)


def test_calendar_uses_national_day_and_asof_statistics_use_only_prefix():
    dates = pd.to_datetime(['2014-09-01', '2014-09-08', '2014-09-28'])
    features = calendar_features(dates)
    assert features['dis_to_holiday'].tolist() == [5, 0, 3]
    assert features['is_work_on_sunday'].tolist() == [0, 0, 1]
    assert features['dis_from_holiendday'].tolist()[1] == 0
    past = pd.date_range('2014-03-01', periods=90)
    data = pd.Series(np.arange(1., 91.), index=past)
    origins = pd.DatetimeIndex([past[50]] * 2)
    target = origins + pd.to_timedelta([1, 14], unit='D')
    changed = data.copy()
    changed.loc[past[51]:] *= 1000
    np.testing.assert_allclose(asof_week_features(data, origins, target), asof_week_features(changed, origins, target))
    assert not np.array_equal(*asof_week_features(data, origins, target).to_numpy())


def test_small_tree_parameters_and_special_day_audit():
    assert tree_parameters(120)['min_child_samples'] == 12
    assert tree_parameters(60)['num_leaves'] == 7
    assert tree_parameters(60)['max_depth'] == 3
    values = np.full((30, 2), 263e6)
    shifted = values.copy()
    shifted[27, 1] *= 1.16
    summary, daily = september_audit(shifted, values)
    assert summary['mean_in_band']
    assert not summary['special_days_under_limit']
    assert summary['redeem_max_relative_delta'] == pytest.approx(.16)
    assert daily.loc[27, 'special_day']


def test_cliff_early_stopping_only_uses_inner_validation_and_refits(monkeypatch):
    from types import SimpleNamespace

    import lightgbm

    features = [f'feature{i}' for i in range(17)]
    dates = pd.date_range('2014-03-01', periods=85)
    past = pd.DataFrame({'dt': dates[:55], 'amount': np.r_[np.arange(1, 28), np.arange(301, 329)]})
    future = pd.DataFrame({'dt': dates[55:]})
    for feature in features:
        past[feature] = future[feature] = 0
    seen = []

    class Spy:
        def __init__(self, **params):
            self.params = params
            self.best_iteration_ = 4
            self.booster_ = SimpleNamespace(feature_importance=lambda **kwargs: np.ones(1))

        def fit(self, matrix, labels, **kwargs):
            seen.append((self.params, labels.copy()))
            if kwargs:
                _, validation_labels = kwargs['eval_set'][0]
                np.testing.assert_array_equal(validation_labels, past['amount'].tail(28))
                score = kwargs['eval_metric'](np.array([100., 100.]), np.array([70., 131.]))
                assert score == ('cliff', pytest.approx(5 * np.exp(-1.2)), True)

        def predict(self, matrix):
            return np.arange(len(matrix))

    module = SimpleNamespace(TAB_FEATURES=features, lgb=lightgbm)
    monkeypatch.setattr(module.lgb, 'LGBMRegressor', Spy)
    _, record = fit_lgbm(module, past, future, 'amount', cliff_points, early_stop=True)
    assert seen[0][0]['metric'] == 'None'
    np.testing.assert_array_equal(seen[0][1], past['amount'].iloc[:-28])
    np.testing.assert_array_equal(seen[1][1], past['amount'])
    assert record['iterations'] == seen[1][0]['n_estimators'] == 4
    assert record['unique_values'] == 30
