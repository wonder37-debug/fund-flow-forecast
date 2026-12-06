"""Cross-check archived controls against the pinned PRs and scored artifact bytes."""
import hashlib
import io
import json
import subprocess

import numpy as np
import pandas as pd

from experiments.chuanyu_calendar_research import CFG, OUT, ROOT
from experiments.chuanyu_model_transfer import CHAMP


def pr23_bytes(path):
    return subprocess.check_output(['git', 'show', f"{CFG['source_pr23']}:{path}"], cwd=ROOT)


def audit():
    sha256 = lambda data: hashlib.sha256(data).hexdigest()
    manifest = json.loads(pr23_bytes('results/metrics/chuanyu_generalization/candidates_manifest.json'))
    files = {}
    for candidate in manifest:
        path = candidate['path']
        files[path] = sha256(pr23_bytes(path))
        if files[path] != candidate['sha256']:
            raise ValueError(f'PR #23 candidate differs from manifest: {path}')

    transfer = ROOT / 'results/metrics/chuanyu_model_transfer'
    for path, expected in [(CHAMP, 'a43338189dacd3bba11b4a128c108863fb745e8718a3529d7127144adcac90b0'),
                           *[(ROOT / 'results/submissions/chuanyu_model_transfer' / r['path'], r['sha256'])
                             for r in json.loads((transfer / 'candidates.json').read_text())]]:
        actual = sha256(path.read_bytes())
        if actual != expected:
            raise ValueError(f'Working copy differs from released bytes: {path.name}')
        files[path.relative_to(ROOT).as_posix()] = actual

    previous = pd.read_csv(io.BytesIO(pr23_bytes('results/metrics/chuanyu_generalization/daily_backtest.csv')))
    ref = pd.read_csv(transfer / 'controls.csv')
    tree = pd.read_csv(transfer / 'daily_LightGBM.csv')
    daily = pd.read_csv(OUT / 'daily.csv').query("panel == 'diagnostic'")
    fold = 'weekly_' + CFG['diagnostic']
    differences = []
    for target, previous_id in [('purchase', 'ctrl1_p_only_ridge5P_s52R'), ('redeem', 'ctrl2_r_only_chP_gen1R')]:
        data = daily.query('target == @target').pivot(index='date', columns='model', values='prediction')
        prior = previous.query('fold == @fold and model == @previous_id').set_index('report_date')
        anchor = ref.query('fold == @fold and target == @target').set_index('date').anchor
        lgb = tree.query("fold == @fold and target == @target and features == 'clean'").set_index('date').prediction
        controls = {'champion': anchor, 'pr23': prior[target], 'lgb_full': lgb,
                    'pr24': .75 * anchor + .25 * lgb if target == 'purchase' else anchor}
        for model, source in controls.items():
            if len(data) != CFG['horizon'] or not data.index.equals(source.index):
                raise ValueError(f'Unmatched archive dates: {target}/{model}')
            np.testing.assert_allclose(source, data[model], atol=1e-4, rtol=0)
            differences.append(dict(target=target, model=model, days=len(data),
                                    maximum_absolute_difference_cents=float((source-data[model]).abs().max())))
    result = dict(source_pr23=CFG['source_pr23'], source_pr24=CFG['source_pr24'],
                  fold=fold, archived_sha256=files, forecast_checks=differences)
    (OUT / 'controls_audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    audit()
