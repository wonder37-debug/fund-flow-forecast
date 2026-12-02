import numpy as np
import pandas as pd
import pytest

from src.data.global_tft_followup import nodes, stable_membership


def test_median_saturated_activity_still_separates_cohorts():
    rows = pd.DataFrame({"user_id":np.repeat([11,12,13],[90,90,1])})
    rows = rows.assign(report_date=np.arange(len(rows)),tBalance=20,total_purchase_amt=15,total_redeem_amt=1)
    group = stable_membership(rows)
    activity = ((group-1)//2)%2
    assert activity.to_dict()=={11:1,12:1,13:0}


@pytest.mark.parametrize("grain,leaves", [("total",1),("coarse",3),("fine",9)])
def test_trained_nodes_reconcile_raw_amounts(grain,leaves):
    cube = np.random.default_rng(54).integers(0,100,(2,98,9,16))
    combined,count = nodes(cube,grain)
    assert count==leaves
    np.testing.assert_array_equal(combined[:,:,:leaves].sum(2),combined[:,:,-1])
    if grain=="fine":
        np.testing.assert_array_equal(combined[:,:,9:12].sum(2),combined[:,:,-1])


def test_perturbing_future_flows_and_macro_preserves_input_and_anchor():
    pytest.importorskip("torch")
    from experiments.global_tft_followup import anchored_sample, split
    rng = np.random.default_rng(111)
    cube,leaves = nodes(rng.uniform(1,40,(1,180,9,16)),"fine")
    data=dict(cube=cube,months=np.zeros(180,int),known=rng.normal(size=(180,13)),
              anchors=np.ones((180,31,2)),macro=rng.uniform(size=(180,10)))
    config=dict(full=True,lookback=56,anchor="periodic",history=300)
    a=anchored_sample(data,120,config,leaves,False)
    data["cube"][:,120:] *= 50
    data["macro"][120:] += 20
    b=anchored_sample(data,120,config,leaves,False)
    for x,y in zip(a,b):
        np.testing.assert_array_equal(x,y)
    np.testing.assert_allclose((a[2]*a[3])[:leaves].sum(0),data["anchors"][120],rtol=1e-6)
    tr,v=split(320,config)
    assert tr[-1]+30<v[0] and v[0]+30<v[1] and v[1]+30==319


def test_anchor_prefix_invariance():
    from src.data.global_tft_followup import anchors
    rng = np.random.default_rng(45)
    truth = rng.uniform(10,1000,(37,2))
    original = anchors(truth)
    truth[30:] *= 7
    changed = anchors(truth)
    np.testing.assert_array_equal(original[:31],changed[:31])
    assert not np.allclose(original[-1],changed[-1])

def test_five_seed_release_and_development_selection():
    import json
    from pathlib import Path
    from experiments.stage4 import fold_windows
    root = Path("results/metrics/global_tft_followup")
    scores = {}
    mature = [fold for fold,(_,dates) in fold_windows().items() if dates[-1]<=pd.Timestamp("2014-07-31")]
    for folder in [root,root/"refit"]:
        info = json.loads((folder/"selection.json").read_text())
        m = pd.read_csv(folder/"fold_metrics.csv",dtype={"seed":str})
        m = m[m.fold.isin(mature)&m.model.isin(info["finalists"])]
        dev = m.groupby(["model","seed","family"]).cliff.mean().groupby(["model","seed"]).mean().unstack()
        robust = dev["average"] - .25*dev[["42","1024","2024","71","313"]].std(axis=1)
        assert info["winner"]==robust.idxmax()
        for name,value in robust.items():
            assert info["robust"][name]==pytest.approx(value)
        scores[folder]=robust.max()
    selected = max(scores,key=scores.get)
    winner = json.loads((selected/"selection.json").read_text())["winner"]
    daily = pd.read_csv(selected/"daily.csv",dtype={"seed":str})
    d = daily[daily.model.eq(winner)&daily.fold.eq("september")]
    members = d[d.seed.ne("average")]
    assert (members.groupby("date").seed.nunique()==5).all()
    assert len(members)==150
    mean = members.groupby("date")[["purchase","redeem"]].mean()
    file = pd.read_csv("results/submissions/global_tft/followup_final.csv",header=None)
    assert file[0].astype(str).tolist()==pd.to_datetime(mean.index).strftime("%Y%m%d").tolist()
    np.testing.assert_allclose(file[[1,2]],mean,rtol=3e-7,atol=1)
