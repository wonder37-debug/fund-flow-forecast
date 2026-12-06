from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.final_deep_evaluation import ARCH, decide, load_runs, reference

OUT = Path(__file__).resolve().parents[1] / "results/metrics/final_deep"


def test_archived_decision_and_protected_days():
    import json

    ref = reference()
    forecasts, seeds = load_runs(OUT, ref)
    assert len(seeds) == 3 * len(ARCH)
    assert all(np.isfinite(v).all().all() for v in forecasts.values())
    scores = pd.read_csv(OUT / "folds.csv")
    assert decide(scores) == json.loads((OUT / "decision.json").read_text())
    table = pd.read_csv(OUT / "ensemble_daily.csv", parse_dates=["date"])
    mix = table[table.model == "mix_inverted"].set_index(["fold", "date"]).sort_index()
    for date in ("2014-09-06", "2014-09-08", "2014-09-28"):
        key = ("september", pd.Timestamp(date))
        np.testing.assert_allclose(mix.loc[key, ["purchase", "redeem"]].astype(float),
                                   ref.loc[key, ["purchase", "redeem"]].astype(float), rtol=1e-13)


def test_future_observations_cannot_change_issued_inputs_or_mature_labels():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA training tensors required")
    from experiments.final_deep import BASE, CHANNEL, MACRO, TARGET, tensors

    dates = pd.date_range("2013-07-01", "2014-05-31")
    cols = TARGET + CHANNEL + MACRO
    panel = pd.DataFrame(1+np.arange(len(dates)*len(cols)).reshape(-1,len(cols)), index=dates, columns=cols)
    issue = pd.Timestamp("2014-05-01")
    before, original = tensors(panel, BASE)
    panel.loc[issue:] *= 7
    after, changed = tensors(panel, BASE)
    assert before.equals(after)
    idx = before.get_loc(issue)
    for first, second in zip(original[:3], changed[:3]):
        torch.testing.assert_close(first[:idx+1], second[:idx+1])
    torch.testing.assert_close(original[3][:idx-29], changed[3][:idx-29])
    assert not torch.equal(original[3][idx-29], changed[3][idx-29])
