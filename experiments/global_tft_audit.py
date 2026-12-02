"""Rebuild same-window controls and deployment diagnostics from saved predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import fold_windows
from src.features.calendar import build_calendar

ROOT = Path("results/metrics")
OUT = ROOT / "global_tft"


def audit():
    folds = fold_windows()
    mature = {f for f, (_, d) in folds.items() if d[-1] <= pd.Timestamp("2014-07-31")}
    metrics = pd.read_csv(OUT / "fold_metrics.csv", dtype={"seed": str})
    configs = json.loads((OUT / "configurations.json").read_text())
    deploy = json.loads((OUT / "deployment.json").read_text())
    refs = pd.read_csv(ROOT / "itransformer/fold_metrics.csv")
    refs = refs[refs.model.str.startswith("ref_") | refs.model.eq("base_periodic_only")]
    refs = refs[~refs.model.eq("ref_softs")]
    it = pd.read_csv(ROOT / "itransformer/multiseed_fold_metrics.csv")
    it = it[it.model.eq("a4_resid_periodic_nonorm_no_cross_target") & it.seed.eq("seed_avg")]
    softs = pd.read_csv(ROOT / "softs/fold_metrics.csv")
    softs = softs[softs.model.eq("groups_no_calendar") & softs.seed.eq("ensemble")]
    refs = pd.concat([refs, it.assign(model="ref_itransformer"), softs.assign(model="ref_softs")])
    if refs.model.nunique() != 10:
        raise ValueError("Missing fixed control")
    frames = pd.concat([metrics,refs.assign(seed="fixed")],ignore_index=True)
    rows = []
    for (model, seed), m in frames.groupby(["model","seed"]):
        if len(m)!=11 or set(m.fold)!=set(folds):
            raise ValueError(f"Incomplete or duplicate folds for {model}/{seed}")
        dev = m[m.fold.isin(mature)].groupby("family").mean(numeric_only=True).mean()
        aug = m[m.fold.eq("month_2014-08")].iloc[0]
        rows.append(dict(model=model,seed=seed,selection=dev.cliff,purchase=dev.purchase_cliff,
            redeem=dev.redeem_cliff,month=m[m.family.eq("month")].cliff.mean(),
            weekly=m[m.family.eq("weekly")].cliff.mean(),aug=aug.cliff,
            aug_purchase_bias=aug.purchase_bias,aug_redeem_bias=aug.redeem_bias,
            aug_bad_day=aug.bad_day_rate))
    pd.DataFrame(rows).sort_values("selection",ascending=False).to_csv(OUT/"comparison.csv",index=False)
    name = deploy["winner"] + ("_avg" if deploy["average"] else "")
    seed = "avg" if deploy["average"] else "42"
    daily = pd.read_csv(OUT/"daily.csv",dtype={"seed":str},parse_dates=["date"])
    monthly = daily[daily.model.eq(name) & daily.seed.eq(seed) & daily.fold.str.startswith("month")].copy()
    cal = build_calendar("2014-05-01","2014-08-31").rename(columns={"report_date":"date"})
    monthly = monthly.merge(cal,validate="one_to_one",on="date")
    monthly["special"] = monthly[["is_holiday","is_makeup_workday","is_pre_holiday","is_post_holiday"]].any(axis=1)
    for target in ["purchase","redeem"]:
        monthly[target+"_ape"] = abs(monthly[target] / monthly["actual_"+target] - 1)
    monthly.groupby("special").agg(days=("date","size"),purchase_mape=("purchase_ape","mean"),
        redeem_mape=("redeem_ape","mean")).to_csv(OUT/"special_days.csv")
    if configs["winner"] != deploy["winner"]:
        raise ValueError("Selection and deployment disagree")


if __name__ == "__main__":
    audit()
