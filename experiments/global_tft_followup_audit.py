"""Verify the released forecast and summarize both search rounds from their saved outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import fold_windows
from src.submission import SUBMISSION_DATES, write_submission
from src.data.global_tft import CACHE, RAW

OUT = Path("results/metrics/global_tft_followup")


def audit():
    mature = {k for k,(_,d) in fold_windows().items() if d[-1] <= pd.Timestamp("2014-07-31")}
    summaries,resources = [],[]
    for folder in [OUT,OUT/"refit"]:
        m = pd.read_csv(folder/"fold_metrics.csv",dtype={"seed":str})
        if m.duplicated(["model","seed","fold"]).any():
            raise ValueError("Duplicate forecast fold")
        for (model,seed), g in m.groupby(["model","seed"]):
            dev=g[g.fold.isin(mature)]
            if set(dev.fold)!=mature:
                raise ValueError("Missing mature fold")
            score=dev.groupby("family").mean(numeric_only=True).mean()
            aug=g[g.fold.eq("month_2014-08")]
            row=dict(round=folder.name,model=model,seed=seed,development=score.cliff,
                purchase=score.purchase_cliff,redeem=score.redeem_cliff,folds=len(g))
            if len(aug):
                row.update(aug=aug.iloc[0].cliff,aug_purchase_bias=aug.iloc[0].purchase_bias,
                           aug_redeem_bias=aug.iloc[0].redeem_bias)
            summaries.append(row)
        e=pd.read_csv(folder/"epochs.csv")
        jobs=e.drop_duplicates(["model","seed","fold"])
        resources.append(dict(round=folder.name,fits=len(jobs),updates=int(e.updates.sum()),
            seconds=jobs.seconds.sum(),max_parameters=int(jobs.params.max()),peak_mib=jobs.peak_mib.max(),
            min_origins=jobs.train_origins.min(),max_origins=jobs.train_origins.max()))
    s=pd.DataFrame(summaries)
    s.to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(resources).to_csv(OUT/"resources.csv",index=False)
    info=json.loads((OUT/"refit/selection.json").read_text())
    folder=OUT/"refit" if info["use_refit"] else OUT
    winner=json.loads((folder/"selection.json").read_text())["winner"]
    daily=pd.read_csv(folder/"daily.csv",dtype={"seed":str},parse_dates=["date"])
    daily=daily[daily.model.eq(winner)&daily.fold.eq("september")]
    seeds=["42","1024","2024","71","313"]
    if len(daily)!=180 or daily.duplicated(["seed","date"]).any():
        raise ValueError("Invalid September seed coverage")
    outputs=[daily[daily.seed.eq(seed)].sort_values("date") for seed in seeds]
    for d in outputs:
        if not pd.DatetimeIndex(d.date).equals(SUBMISSION_DATES):
            raise ValueError("Incorrect prediction dates")
    # Recover the binary float32 used by the GPU runner before averaging and rounding.
    pooled=np.mean([d[["purchase","redeem"]].to_numpy(dtype=np.float32) for d in outputs],axis=0)
    tmp=CACHE/"verified_followup.csv"
    write_submission(pd.DataFrame(pooled,columns=["purchase","redeem"]).assign(report_date=SUBMISSION_DATES),
                     tmp,RAW/"comp_predict_table.csv")
    out=Path("results/submissions/global_tft/followup_final.csv")
    if tmp.read_bytes()!=out.read_bytes():
        raise ValueError("September file does not reproduce the five-seed average")
    print("winner",winner,"sha256",hashlib.sha256(out.read_bytes()).hexdigest())
    print(s[(s.seed.isin(["average","fixed"]))|((s.model==winner)&s["round"].eq(folder.name))].round(3).to_string(index=False))
    print(resources)


if __name__=="__main__":
    audit()
