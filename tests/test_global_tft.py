import numpy as np
import pandas as pd
import pytest

from src.data.global_tft import membership
from src.features.global_tft import sample


def panel():
    rng = np.random.default_rng(7)
    return dict(cube=rng.uniform(1, 100, (1, 100, 9, 16)),
                months=np.zeros(100, dtype=int), macro=rng.normal(size=(100, 10)),
                known=rng.normal(size=(100, 13)))


@pytest.mark.parametrize("groups", ["total","coarse","fine"])
def test_origin_freezes_inputs_and_reconciles_labels(groups):
    data = panel()
    cfg = dict(lookback=28, groups=groups, hierarchy=False, business=False, side="both",
               residual=True, full=True)
    original = sample(data, 50, cfg)
    actual = (original[3] * original[4]).sum(0)
    np.testing.assert_allclose(actual, data["cube"][0,50:81,:,:2].sum(1), rtol=2e-6)
    data["cube"][:,50:] *= 50
    data["macro"][50:] += 20
    inference = sample(data, 50, cfg, labels=False)
    for before, after in zip(original[:4], inference[:4]):
        np.testing.assert_array_equal(before, after)
    assert not inference[-1].any()


def test_unseen_user_never_changes_existing_snapshot():
    history = pd.DataFrame(dict(user_id=[1,2,1], report_date=[1,1,2], tBalance=[1,2,3],
                                total_purchase_amt=[4,5,6], total_redeem_amt=[6,5,4]))
    known = membership(history)
    assert set(known.index) == {1,2}
    assert known.between(1,8).all()
    assert pd.Series([3,1]).map(known).fillna(0).tolist() == [0, known[1]]


def test_decoder_attention_is_causal():
    torch = pytest.importorskip("torch")
    from src.models.global_tft import GlobalTFT
    torch.manual_seed(42)
    net = GlobalTFT(3, 2, 2, 8, 0, 2).eval()
    past = torch.randn(1,2,7,3)
    known = torch.randn(1,2,5,2)
    with torch.no_grad():
        original = net(past, known)
        known[:,:,3:] += 20
        changed = net(past, known)
    torch.testing.assert_close(original[:,:,:3], changed[:,:,:3])
    assert not torch.allclose(original[:,:,3:], changed[:,:,3:])
