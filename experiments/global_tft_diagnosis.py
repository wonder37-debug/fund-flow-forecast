"""Replay the archived August fit and decompose the level error in cents."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experiments import global_tft as old
from src.data.global_tft_followup import stable_cube

OUT = Path("results/metrics/global_tft_followup")


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(old.prepare()) as panel:
        data = dict(panel)
    cfg = json.loads((old.OUT / "configurations.json").read_text())["configurations"]["extended"]
    start = old.DATES.get_loc("2014-08-01")
    _, _, base, scale, y = old.sample(data, start, cfg)
    torch.set_float32_matmul_precision("high")
    raw = []
    original = old.GlobalTFT.forward

    def capture(net, x, z):
        result = original(net, x, z)
        if not net.training and len(x) == 1:
            raw.append(result.detach().cpu().numpy()[0])
        return result

    with tempfile.TemporaryDirectory(dir=old.CACHE) as tmp, patch.object(old.GlobalTFT, "forward", capture):
        recreated = old.fit(data, cfg, start, 42, Path(tmp))
    archive = pd.read_csv(old.OUT / "daily.csv")
    reference = archive.query("model=='extended' and seed=='42' and fold=='month_2014-08'")
    delta = np.abs(recreated-reference[["purchase","redeem"]].to_numpy()) / reference[["purchase","redeem"]].to_numpy()
    np.testing.assert_allclose(recreated, reference[["purchase","redeem"]], rtol=2e-5)
    truth = y * scale
    np.testing.assert_allclose(truth.sum(0), data["truth"][start:start+31], rtol=2e-6)
    result = np.maximum(0, (base+raw[0])*scale)
    rows=[]
    for g in range(len(scale)):
        for j,side in enumerate(["purchase","redeem"]):
            rows.append(dict(group=g,target=side,history_level=(base*scale)[g,:,j].mean(),
                actual=truth[g,:,j].mean(),forecast=result[g,:,j].mean(),
                learned_change=(result-base*scale)[g,:,j].mean()))
    pd.DataFrame(rows).to_csv(OUT/"august_replay.csv",index=False)
    # Matched interventions keep the old architecture, sample dates, seed and budget.
    # Only the membership or the relative contribution of each local loss changes.
    fixed = stable_cube(data["truth"])
    def weighted(pred, y, scale, cfg):
        local = torch.nn.functional.smooth_l1_loss(pred,y,reduction="none")
        amount_weight = scale/scale.sum(1,keepdim=True)
        original_local = torch.nn.functional.smooth_l1_loss(pred,y)
        return original_objective(pred,y,scale,cfg) - original_local + (local*amount_weight).sum(1).mean()
    original_objective = old.objective
    interventions = []
    for date in ["2014-07-01","2014-08-01"]:
        t = old.DATES.get_loc(date)
        for stable in [False,True]:
            for use_weight in [False,True]:
                with tempfile.TemporaryDirectory(dir=old.CACHE) as tmp, patch.object(
                        old,"objective",weighted if use_weight else original_objective):
                    p = old.fit(data|{"cube":fixed if stable else data["cube"]},cfg,t,42,Path(tmp))
                    epochs = json.loads((Path(tmp)/"log.json").read_text())["logs"]
                interventions.append(dict(date=date, fixed_groups=stable, amount_weight=use_weight,
                    best_epoch=int(np.argmin([e["val"] for e in epochs]))+1,
                    **old.summarize_fold(data["truth"][t:t+31],p)))
    pd.DataFrame(interventions).to_csv(OUT/"matched_interventions.csv",index=False)
    print("max replay relative deviation",delta.max())
    print(pd.DataFrame(rows).groupby("target").sum(numeric_only=True))
    print(pd.DataFrame(rows).round().to_string(index=False))


if __name__ == "__main__":
    audit()
