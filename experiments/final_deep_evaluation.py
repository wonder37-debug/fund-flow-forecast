"""Score the archived GPU runs and apply a fixed, target-wise nomination rule."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, cliff_points
from src.features.calendar import build_calendar

TARGETS = ("purchase", "redeem")
MECH = "mech1_chP_s52R_weekdayHolidayCal"
WEIGHT = .10
ARCH = ["inverted", "long", "targets", "no_macro", "calendar_only", "mae", "patch", "mlp"]
DEVELOPMENT = ["month_2014-05", "month_2014-06", "month_2014-07"]
AUGUST = "month_2014-08"
PROTECTION = ["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]
FROZEN_METRICS = ROOT / "results/metrics"


def check_report_destination(path):
    if path.resolve().is_relative_to(FROZEN_METRICS.resolve()):
        raise ValueError(f"Choose a scratch directory outside the frozen metrics archive: {path}")


def save_candidate(path, csv_text):
    """Update the ephemeral candidate while protecting any scored release."""
    ledger = json.loads((ROOT / "results/submissions/online_submissions.json").read_text(encoding="utf8"))
    for entry in ledger["submissions"]:
        if entry.get("csv_path") and path.resolve() == (ROOT / entry["csv_path"]).resolve():
            raise ValueError(f"Candidate destination is a historical submission: {path}")
    if csv_text is None:
        path.unlink(missing_ok=True)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(mode="w", encoding="ascii", newline="", dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            try:
                stream.write(csv_text)
                stream.close()
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)


def reference():
    bank = pd.read_csv("results/metrics/chuanyu_generalization/daily_backtest.csv", parse_dates=["report_date"])
    ref = bank[bank.model == MECH].sort_values(["fold", "report_date"]).groupby("fold").head(30)
    ref = ref.rename(columns={"report_date": "date"})
    path = Path(f"results/submissions/chuanyu_generalization/{MECH}.csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != "b904b981e9f361fd7fd18d9d131c3bf8342dfbacfc0ee99fa345957546f4929f":
        raise ValueError("Champion hash changed")
    sep = pd.read_csv(path, names=["date", *TARGETS], dtype={"date": str})
    sep["date"] = pd.to_datetime(sep.date, format="%Y%m%d")
    ref = pd.concat([ref, sep.assign(fold="september")]).set_index(["fold", "date"], verify_integrity=True)
    if len(ref) != 360 or not ref.groupby(level=0).size().eq(30).all():
        raise ValueError("Incomplete reference")
    return ref.sort_index()


def load_runs(out, ref):
    forecasts = {}
    seeds = {}
    for name in ARCH:
        frame = pd.read_csv(out/f"daily_{name}.csv", parse_dates=["date"])
        for seed, block in frame.groupby("seed"):
            data = block.set_index(["fold", "date"], verify_integrity=True).sort_index()
            if not data.index.equals(ref.index) or not np.isfinite(data[list(TARGETS)]).all().all():
                raise ValueError(f"Invalid forecast for {name}/{seed}")
            seeds[f"{name}_{seed}"] = data[list(TARGETS)]
        if sorted(frame.seed.unique()) != [42, 1024, 2024]:
            raise ValueError("Missing seeds")
        avg = frame.groupby(["fold", "date"]).mean()
        forecasts[name] = avg[list(TARGETS)]
        if name == "inverted":
            forecasts["anchor"] = avg[["anchor_p", "anchor_r"]].set_axis(TARGETS, axis=1)
    forecasts["nn_mean"] = (forecasts["inverted"] + forecasts["mlp"] + forecasts["patch"]) / 3
    return forecasts, seeds


def metrics(ref, forecasts, protected):
    rows = []
    for model, pred in forecasts.items():
        for fold, block in ref.drop(index="september", level="fold").groupby(level=0):
            for target in TARGETS:
                truth = block[target+"_actual"]
                estimate = pred.loc[block.index, target]
                relative = (estimate / truth - 1).abs()
                event = protected.loc[block.index]
                points = cliff_points(relative)
                rows.append(dict(model=model, target=target, fold=fold, score=30*points.mean(),
                                 bias=estimate.sum()/truth.sum()-1, bad=int((relative > .30).sum()),
                                 event_days=event.sum(), event_points=points[event].sum(),
                                 ordinary_points=points[~event].sum()))
    return pd.DataFrame(rows)


def decide(scores):
    choices = {}
    for target in TARGETS:
        table = scores[scores.target == target].pivot(index="model", columns="fold", values="score")
        delta = table.sub(table.loc["mech1"])
        # Only mature natural months rank candidates. Rolling dates overlap.
        pool = ["mix_"+x for x in ARCH+["nn_mean"]]
        rank = delta.loc[pool, DEVELOPMENT].mean(axis=1).sort_values(ascending=False)
        best = rank.index[0]
        dev = delta.loc[best, DEVELOPMENT]
        aug = delta.at[best, AUGUST]
        weekly = delta.loc[best, delta.columns.str.startswith("weekly")]
        anchor = delta.loc["mix_anchor"]
        checks = dict(dev_mean_above_one=bool(dev.mean() > 1), majority_months=bool((dev > 0).sum() >= 2),
                      august_gain=bool(aug > 0), worst_month=bool(min(dev.min(), aug) >= -2),
                      beats_anchor_dev=bool(dev.mean() > anchor[DEVELOPMENT].mean()),
                      beats_anchor_august=bool(aug > anchor[AUGUST]), weekly_positive=bool(weekly.mean() > 0))
        choices[target] = dict(best=best, dev=float(dev.mean()), august=float(aug),
                               weekly=float(weekly.mean()), checks=checks, nominate=all(checks.values()))
    return choices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, help="Directory with the archived per-model runs")
    parser.add_argument("--out", type=Path, default=Path("data/cache/final_deep_report"))
    parser.add_argument("--sub", type=Path, default=Path("results/submissions/final_deep"))
    args = parser.parse_args()
    check_report_destination(args.out)
    # Keep the original single-directory workflow for scratch archives.
    runs = args.runs or (args.out if (args.out / "daily_inverted.csv").is_file()
                         else FROZEN_METRICS / "final_deep")
    ref = reference()
    forecasts, seeds = load_runs(runs, ref)
    args.out.mkdir(parents=True, exist_ok=True)
    cal = build_calendar("2014-05-01", "2014-09-30").set_index("report_date")
    protected_dates = cal[PROTECTION].any(axis=1)
    protected = pd.Series(protected_dates.loc[ref.index.get_level_values("date")].values, index=ref.index)
    base = ref[list(TARGETS)]
    mixes = {"mix_"+key: (base*(1-WEIGHT)+pred*WEIGHT).where(~protected, base, axis=0)
             for key, pred in forecasts.items()}
    scores = metrics(ref, {"mech1": base, **forecasts, **mixes, **seeds}, protected)
    scores.to_csv(args.out/"folds.csv", index=False)
    choices = decide(scores)
    (args.out/"decision.json").write_text(json.dumps(choices, indent=2), encoding="utf8")
    chosen = base.copy()
    for target, choice in choices.items():
        if choice["nominate"]:
            chosen[target] = mixes[choice["best"]][target]
    candidate = None
    if any(c["nominate"] for c in choices.values()):
        candidate = chosen.loc["september"].to_csv(header=False, date_format="%Y%m%d")
    save_candidate(args.sub / "selected.csv", candidate)
    report = {"mech1": base, **forecasts, **mixes, "selected": chosen}
    pd.concat(report, names=["model"]).join(ref[["purchase_actual", "redeem_actual"]]).to_csv(args.out/"ensemble_daily.csv")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target in zip(axes, TARGETS):
        pivot = scores.query("target == @target").pivot(index="fold", columns="model", values="score")
        pivot.loc[DEVELOPMENT+[AUGUST], ["mech1", "inverted", "patch", "mlp", choices[target]["best"]]].rename(
            index=lambda s: s[-2:]).plot(ax=ax, marker="o", title=target.capitalize())
        ax.set(xlabel="2014 month (first 30 days)", ylabel="Target proxy points")
    fig.tight_layout()
    fig.savefig(args.out/"monthly.png", dpi=150)


if __name__ == "__main__":
    main()
