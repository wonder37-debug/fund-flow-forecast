"""Assemble screened runs and evaluate a fixed, protected-day 90:10 blend."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.final_deep_evaluation import (
    MECH, PROTECTION, TARGETS, check_report_destination, metrics, reference, save_candidate,
)
from experiments.final_deep_replay import forecast_groups
from src.features.calendar import build_calendar

MONTHS = ["month_2014-07", "month_2014-08"]
SEEDS = (42, 1024, 2024, 77, 314)


def protected_blend(base, alternative, protected):
    """Keep the linear base on protected dates and blend 90:10 elsewhere."""
    return (0.9 * base + 0.1 * alternative).where(~protected, base, axis=0)


def summarize(scores):
    results = {}
    for target in TARGETS:
        pivot = scores[scores.target.eq(target)].pivot(index="model", columns="fold", values="score")
        gain = pivot.sub(pivot.loc["mech1"])
        candidate = gain.loc["mix_pair"]
        confirm = candidate[MONTHS]
        seed_gain = gain.loc[[f"mix_seed_{s}" for s in SEEDS], MONTHS]
        late = candidate[
            candidate.index.str.startswith("weekly_2014-07") | (candidate.index == "weekly_2014-08-02")
        ]
        checks = {
            "both_months_positive": bool((confirm > 0).all()),
            "both_beat_anchor": bool((confirm > gain.loc["mix_anchor", MONTHS]).all()),
            "development_positive": bool(candidate[["month_2014-05", "month_2014-06"]].mean() > 0),
            "four_seeds_each_month": bool(((seed_gain > 0).sum() >= 4).all()),
            "weekly_positive": bool(late.mean() > 0),
        }
        results[target] = {
            "july": confirm.iloc[0],
            "august": confirm.iloc[1],
            "weekly_mean": late.mean(),
            "seed_wins": (seed_gain > 0).sum().to_dict(),
            "checks": checks,
            "nominate": all(checks.values()),
        }
    return results


def evaluate(daily, chosen, out):
    ref = reference()
    base = ref[list(TARGETS)]
    idx = base.index
    fold_map = ref.reset_index().groupby("fold").date.min().dt.strftime("%Y-%m-%d")
    data = daily[daily.stage == "confirm"].copy()
    data["fold"] = data.issue.map({v: k for k, v in fold_map.items()})
    by_seed = {}
    for row in chosen.itertuples():
        frame = data[(data.config == row.config) & (data.step == row.step)]
        for seed in SEEDS:
            series = (
                frame[frame.seed.eq(seed)]
                .set_index(["fold", "date"], verify_integrity=True)[row.target]
                .sort_index()
            )
            if not idx.equals(series.index) or not np.isfinite(series).all() or (series <= 0).any():
                raise ValueError("Incomplete finalist forecast")
            by_seed.setdefault((row.family, seed), pd.DataFrame(index=idx))[row.target] = series
    src = pd.read_csv("results/metrics/final_deep/ensemble_daily.csv", parse_dates=["date"])
    anchor = src[src.model == "anchor"].set_index(["fold", "date"])[list(TARGETS)].loc[idx]
    pred = {"mech1": base, "anchor": anchor}
    for family in ["mlp", "inverted"]:
        pred[family] = sum(by_seed[family, s] for s in SEEDS) / len(SEEDS)
    pred["pair"] = (pred["mlp"] + pred["inverted"]) / 2
    for seed in SEEDS:
        pred[f"seed_{seed}"] = (by_seed["mlp", seed] + by_seed["inverted", seed]) / 2
    cal = build_calendar("2014-05-01", "2014-09-30").set_index("report_date")
    protected = cal[PROTECTION].any(axis=1)
    protected = pd.Series(protected.loc[idx.get_level_values("date")].values, index=idx)
    mixes = {
        "mix_" + k: protected_blend(base, v, protected)
        for k, v in pred.items()
        if k != "mech1"
    }
    old = {
        k: src[src.model == k].set_index(["fold", "date"])[list(TARGETS)].loc[idx]
        for k in ["mix_long", "mix_patch"]
    }
    panel = {**pred, **mixes, **old}
    correlations = []
    for fold, block in ref.drop(index="september", level="fold").groupby(level=0):
        for target in TARGETS:
            truth = block[target + "_actual"]
            errors = pd.DataFrame(
                {
                    name: pred[name].loc[block.index, target] / truth - 1
                    for name in ["inverted", "mlp", "mech1"]
                }
            )
            corr = errors.corr()
            correlations.append(
                {
                    "fold": fold,
                    "target": target,
                    "neural_corr": corr.at["inverted", "mlp"],
                    "inv_mech_corr": corr.at["inverted", "mech1"],
                    "mlp_mech_corr": corr.at["mlp", "mech1"],
                    "opposite_sign": (errors.inverted * errors.mlp < 0).mean(),
                }
            )
    pd.DataFrame(correlations).to_csv(out / "error_correlations.csv", index=False)
    scores = metrics(ref, panel, protected)
    scores.to_csv(out / "folds.csv", index=False)
    pd.concat(panel, names=["model"]).join(ref[["purchase_actual", "redeem_actual"]]).to_csv(
        out / "ensemble_daily.csv"
    )
    decision = summarize(scores)
    (out / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf8")
    return decision, mixes["mix_pair"], protected


def plot(curves, scores, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for j, (col, target) in enumerate([("p", "purchase"), ("r", "redeem")]):
        for name, color in [("inverted", "tab:blue"), ("mlp", "tab:orange")]:
            b = (
                curves[(curves.stage == "screen") & (curves.config == name)]
                .groupby("step")
                .mean(numeric_only=True)
            )
            ax = axes[0, j]
            for metric, style in [("train", "--"), ("valid", "-")]:
                ax.plot(b.index, b[metric + "_" + col], style, color=color, label=name + " " + metric)
            ax.set(title=target, xlabel="Optimizer updates", ylabel="Mean absolute log error")
            ax.legend(fontsize=8)
        b = scores[scores.target == target].pivot(index="fold", columns="model", values="score")
        b = b.sub(b.mech1, axis=0).loc[
            ["month_2014-05", "month_2014-06", *MONTHS],
            ["mix_pair", "mix_anchor", "mix_inverted", "mix_mlp"],
        ]
        b.index = ["May", "Jun", "Jul", "Aug"]
        b.plot.bar(ax=axes[1, j], rot=0, ylabel="Target proxy gain over Mech1")
        axes[1, j].axhline(0, color="black", lw=0.6)
    fig.savefig(out / "curves_and_transfer.png", dpi=160)
    plt.close(fig)


def selection_sensitivity(curves, choices, design):
    """Rank the already frozen checkpoint with each development month omitted."""
    rows = []
    eligible = curves[curves.stage.eq("screen") & curves.step.isin(design["checks"])]
    for choice in choices.itertuples():
        configs = [c["name"] for c in design["configs"] if c["family"] == choice.family]
        loss = {"purchase": "valid_p", "redeem": "valid_r"}[choice.target]
        for omitted in design["dev"]:
            subset = eligible[eligible.config.isin(configs) & eligible.issue.ne(omitted)]
            means = subset.groupby(["config", "step"])[loss].mean()
            position = int(means.rank(method="min").at[(choice.config, choice.step)])
            rows.append(
                {
                    "target": choice.target,
                    "family": choice.family,
                    "omitted": omitted,
                    "config": choice.config,
                    "step": choice.step,
                    "rank": position,
                    "pool": len(means),
                }
            )
    return pd.DataFrame(rows)


def read_runs(runs):
    frames = {}
    for kind in ("weights", "curves", "daily"):
        pieces = sorted(
            path for stage in ("confirm", "screen") for path in runs.glob(f"{stage}_*_{kind}.csv")
        )
        frames[kind] = pd.concat([pd.read_csv(p) for p in pieces], ignore_index=True)
    return frames


def pack(args):
    check_report_destination(args.out)
    frames = read_runs(args.runs)
    keys = ["config", "stage", "seed", "issue", "step"]
    forecast_groups(frames["weights"], frames["daily"], keys, "file", "deep_closeout")
    for row in frames["weights"].itertuples():
        if hashlib.sha256((args.weights / row.file).read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Changed checkpoint: {row.file}")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.out.resolve() != args.runs.resolve():
        for name in ("design.json", "shortlist.csv"):
            (args.out / name).write_bytes((args.runs / name).read_bytes())
    for kind, frame in frames.items():
        frame.to_csv(args.out / f"{kind}.csv", index=False)
    screen = frames["curves"].query('stage == "screen"')
    summary = screen.groupby(["config", "step"])[["train_p", "valid_p", "train_r", "valid_r"]].mean()
    summary.to_csv(args.out / "screen_summary.csv")
    choices = pd.read_csv(args.runs / "shortlist.csv")
    design = json.loads((args.runs / "design.json").read_text())
    sensitivity = selection_sensitivity(frames["curves"], choices, design)
    sensitivity.to_csv(args.out / "selection_sensitivity.csv", index=False)
    frames["daily"]["date"] = pd.to_datetime(frames["daily"].date)
    decision, candidate, protected = evaluate(
        frames["daily"], pd.read_csv(args.out / "shortlist.csv"), args.out
    )
    csv_text = None
    if any(v["nominate"] for v in decision.values()):
        frozen = pd.read_csv(
            f"results/submissions/chuanyu_generalization/{MECH}.csv", dtype=str, header=None
        )
        for i, t in enumerate(TARGETS, 1):
            if decision[t]["nominate"]:
                change = ~protected.loc["september"].to_numpy()
                frozen.loc[change, i] = (
                    candidate.loc["september", t].to_numpy()[change].round().astype("int64").astype(str)
                )
        csv_text = frozen.to_csv(header=False, index=False, lineterminator="\n")
    save_candidate(args.sub / "protected_pair.csv", csv_text)
    plot(frames["curves"], pd.read_csv(args.out / "folds.csv"), args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("data/cache/deep_closeout"))
    p.add_argument("--out", type=Path, default=Path("data/cache/deep_closeout_report"))
    p.add_argument("--weights", type=Path, default=Path("checkpoints/deep_closeout"))
    p.add_argument("--sub", type=Path, default=Path("results/submissions/deep_closeout"))
    pack(p.parse_args())
