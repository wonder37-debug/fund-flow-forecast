import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments.stage7 import BASE, ROOT
from experiments.stage7_chronos import dynamic_panels
from experiments.stage7_extension import EXT, FINALISTS


def test_cohort_history_does_not_depend_on_later_transactions():
    dates = pd.date_range('2014-04-01', periods=33)
    rows = pd.DataFrame(
        {
            'user_id': 1,
            'report_date': dates,
            'nonzero': True,
            'purchase': 2,
            'consume': 0,
            'transfer': 1,
            'redeem': 1,
            'balance': 5,
        }
    )
    original = dynamic_panels(rows)
    rows.loc[rows.report_date >= dates[30], 'user_id'] = 2
    later = dynamic_panels(rows)
    for method in original:
        dates_in_history = original[method].index.get_level_values('report_date') < dates[30]
        pd.testing.assert_frame_equal(
            original[method][dates_in_history],
            later[method].reindex(original[method].index)[dates_in_history],
        )
    assert original['frequency'].loc[('inactive', dates[0]), 'redeem'] == 1
    assert original['frequency'].loc[('repeat', dates[4]), 'redeem'] == 1


@pytest.mark.parametrize('model', FINALISTS)
def test_candidate_byte_identity_and_independent_target_calculation(model):
    ledger = json.loads((ROOT / 'results/submissions/online_submissions.json').read_text())
    (entry,) = [r for r in ledger['submissions'] if r['id'] == 'stage7_' + model]
    path = ROOT / entry['csv_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['csv_sha256']
    candidate = pd.read_csv(path, header=None)
    base = pd.read_csv(BASE, header=None)
    np.testing.assert_array_equal(candidate[[0, 1]], base[[0, 1]])
    d = (
        pd.read_csv(EXT / 'chronos_gpu.csv')
        .query("fold == 'september'")
        .pivot(index='date', columns='model', values='redeem')
    )
    assert list(pd.to_datetime(d.index).strftime('%Y%m%d')) == list(base[0].astype(str))
    if model == 'diverse_halflevel_50':
        combined = d.mean(axis=1)
        donor = combined / combined.mean() * (0.5 * combined.mean() + 0.5 * base[2].mean())
    else:
        timesfm = pd.read_csv(EXT / 'timesfm_daily.csv').query(
            "fold=='september' and model=='timesfm_direct_total'"
        )
        level = np.median([base[2].mean(), d.mean().mean(), timesfm.redeem.mean()])
        donor = d.div(d.mean()).mean(axis=1) * level
    np.testing.assert_array_equal(
        candidate[2], np.floor(0.5 * base[2].to_numpy() + 0.5 * donor.to_numpy() + 0.5)
    )


def test_confirmed_softs_artifacts():
    ledger = json.loads((ROOT / 'results/submissions/online_submissions.json').read_text())
    files = [r for r in ledger['submissions'] if r['csv_path'].startswith('results/submissions/softs/')]
    assert len(files) == 2 and len({r['csv_sha256'] for r in files}) == 2
    for r in files:
        assert hashlib.sha256((ROOT / r['csv_path']).read_bytes()).hexdigest() == r['csv_sha256']
        assert r['online']['score'] == 97.0927 and r['online']['score_source'] == 'user_reported'
