"""Compare offline files and simulate model selection using earlier validation only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage35_diagnostics import sha256
from experiments.stage35_ensemble import DEFAULT_ARCHIVE


ROOT = Path(__file__).resolve().parents[1]
SEPTEMBER = pd.date_range("2014-09-01", "2014-09-30")
TARGETS = ["purchase", "redeem"]
ORIGINALS = {"v1": "v1_score_140.6838.csv", "v2": "v2_score_133.7200.csv"}
DRAFT_LABELS = {"phase3_backup_v1_shape": "Candidate A", "phase3_backup_tree50": "Candidate B"}


def _submission(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, header=None, names=["date", *TARGETS], dtype="int64")
    dates = pd.to_datetime(frame.pop("date").astype(str), format="%Y%m%d")
    if not pd.DatetimeIndex(dates).equals(SEPTEMBER) or frame.isna().any().any() or (frame <= 0).any().any():
        raise ValueError(f"Invalid September predictions: {path}")
    return frame.set_axis(dates, axis=0)


def compare_reproductions(archive: Path, output: Path) -> dict[str, pd.DataFrame]:
    originals = {v: archive / "01_scored_submissions" / file for v, file in ORIGINALS.items()}
    summary = []
    for v, original in originals.items():
        reproduced = output / f"raw-{v}" / f"{v}_reproduced.csv"
        a, b = _submission(original), _submission(reproduced)
        diff = b - a
        relative = diff.abs() / a
        pd.concat({"archive": a, "reproduced": b, "signed_diff_fen": diff, "absolute_relative_diff": relative},
                  axis=1).to_csv(output / f"{v}_reproduction_daily.csv", index_label="date")
        for target in TARGETS:
            summary.append({
                "version": v, "target": target, "archive_sha256": sha256(original),
                "reproduced_sha256": sha256(reproduced), "mae_fen": diff[target].abs().mean(),
                "mean_absolute_relative_diff": relative[target].mean(),
                "max_absolute_relative_diff": relative[target].max(),
                "archive_total_fen": a[target].sum(), "reproduced_total_fen": b[target].sum(),
                "archive_mean_fen": a[target].mean(), "reproduced_mean_fen": b[target].mean(),
                "exact_days": diff[target].eq(0).sum(),
            })
    pd.DataFrame(summary).to_csv(output / "reproduction_summary.csv", index=False)
    return {f"gemini_{v}": _submission(path) for v, path in originals.items()}


def september_comparison(originals: dict[str, pd.DataFrame], output: Path) -> None:
    submissions = {
        **originals,
        "stage2_backup": _submission(ROOT / "results/submissions/stage2/stage2_backup.csv"),
        **{f"stage3_{name}": _submission(ROOT / f"results/submissions/stage3/stage3_{name}.csv")
           for name in ("primary", "backup")},
    }
    joined = pd.concat(submissions, axis=1)
    joined.to_csv(output / "september_predictions_comparison.csv", index_label="date")
    stats = []
    for model, forecast in submissions.items():
        for target, series in forecast.items():
            weekday = series.groupby(series.index.dayofweek)
            # Variation that remains after removing each model's own weekday mean.
            within_weekday = (series - weekday.transform("mean")).std(ddof=0)
            stats.append({
                "model": model, "target": target, "mean_fen": series.mean(), "total_fen": series.sum(),
                "unique_amounts": series.nunique(), "sd_fen": series.std(ddof=0),
                "within_weekday_sd_fen": within_weekday,
                "mon_to_fri_mean_fen": series[series.index.dayofweek < 5].mean(),
                "sat_sun_mean_fen": series[series.index.dayofweek >= 5].mean(),
            })
    pd.DataFrame(stats).to_csv(output / "september_prediction_stats.csv", index=False)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.6, 4.4), layout="constrained")
    lines = ("gemini_v1", "gemini_v2", "stage3_primary")
    for model, label in zip(lines, ("Gemini V1", "Gemini V2", "Stage 2/3 redeem")):
        ax.plot(SEPTEMBER.day, submissions[model]["redeem"] / 1e8, label=label, lw=1.8)
    ax.axvspan(5.5, 8.5, alpha=0.12, color="steelblue", label="Mid-Autumn holiday")
    ax.axvline(28, color="0.5", linestyle=":", label="Make-up day")
    ax.set(xlabel="September 2014 day", ylabel="Redemption (million CNY)", xticks=[1, 6, 9, 14, 21, 28, 30])
    ax.legend(ncols=2, frameon=False)
    fig.savefig(output / "september_redeem_comparison.png", dpi=160)
    plt.close(fig)


def selection_simulation(metrics: pd.DataFrame) -> pd.DataFrame:
    """Freeze the candidate pool and compare equal against linearly recent fold weights."""
    model_ids = ("route_special", "redeem_level_28", "redeem_level_56", "redeem_level_84")
    month = metrics["fold"].str.endswith(("_selection", "_holdout"))
    runs = metrics.loc[month & metrics["model"].isin(model_ids)]
    pivot = runs.pivot(index="fold", columns="model", values="redeem_mape").sort_index()
    if pivot.shape != (5, 4) or pivot.isna().any().any():
        raise ValueError("Model selection requires all five complete calendar folds")
    rows = []
    for index in range(2, len(pivot)):
        past, next_fold = pivot.iloc[:index], pivot.iloc[index]
        for rule, weights in (("equal", np.ones(index)), ("linear_recent", np.arange(1, index + 1))):
            ranking = past.mul(weights, axis=0).sum(axis=0) / weights.sum()
            selected = ranking.idxmin()
            rows.append({"rule": rule, "evaluation_fold": next_fold.name, "selected": selected,
                         "training_folds": "|".join(past.index), "redeem_mape": next_fold[selected],
                         "route_special_redeem_mape": next_fold["route_special"]})
    return pd.DataFrame(rows)


def draft_comparison(archive: Path, draft_dir: Path) -> None:
    manifest = json.loads((draft_dir / "manifest.json").read_text(encoding="utf-8"))
    predictions = {}
    statistics = []
    for draft in manifest["drafts"]:
        model = draft["model"]
        label = DRAFT_LABELS.get(model, model)
        path = draft_dir / draft["file"]
        if sha256(path) != draft["sha256"]:
            raise ValueError(f"Draft fingerprint changed: {path}")
        frame = _submission(path)
        predictions[label] = frame
        statistics.append({"candidate": label, **draft, **{f"{t}_mean_fen": frame[t].mean() for t in TARGETS}})
    predictions["Gemini V1"] = _submission(archive / "01_scored_submissions" / ORIGINALS["v1"])
    predictions["Stage 3 primary"] = _submission(ROOT / "results/submissions/stage3/stage3_primary.csv")
    pd.DataFrame(statistics).to_csv(draft_dir / "draft_stats.csv", index=False)
    pd.concat(predictions, axis=1).to_csv(draft_dir / "september_comparison.csv", index_label="date")

    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if font in installed), None)
    colors = {"Candidate A": "#1f77b4", "Candidate B": "#d77a13", "Gemini V1": "#2f8b58",
              "Stage 3 primary": "#9c4848"}
    with plt.rc_context({"font.family": chinese} if chinese else {}):
        figure, axes = plt.subplots(2, 1, figsize=(10.8, 7.2), sharex=True, layout="constrained")
        same_purchase = (
            {"Candidate A", "Candidate B"}.issubset(predictions)
            and predictions["Candidate A"]["purchase"].equals(predictions["Candidate B"]["purchase"])
        )
        for ax, target, axis in zip(axes, TARGETS, ("申购（万元）", "赎回（万元）"), strict=True):
            for label, values in predictions.items():
                if same_purchase and target == "purchase" and label == "Candidate B":
                    continue
                display = "Candidate A / B" if same_purchase and target == "purchase" and label == "Candidate A" else label
                ax.plot(SEPTEMBER.day, values[target] / 1e6, label=display, color=colors.get(label), lw=1.7)
            ax.axvspan(5.5, 8.5, color="steelblue", alpha=0.12)
            ax.axvline(28, color="0.5", linestyle=":")
            ax.set_ylabel(axis if chinese else f"{target.capitalize()} (10,000 CNY)")
            ax.legend(frameon=False, loc="upper center", ncols=2)
        axes[-1].set(xlabel="2014 年 9 月日期" if chinese else "September 2014 day",
                     xticks=[1, 6, 9, 14, 21, 28, 30])
        figure.savefig(draft_dir / "september_comparison.png", dpi=165)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=Path("data/cache/stage35"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold-metrics", type=Path)
    mode.add_argument("--draft-dir", type=Path)
    args = parser.parse_args()
    if args.draft_dir:
        draft_comparison(args.archive, args.draft_dir)
        return
    originals = compare_reproductions(args.archive, args.output)
    september_comparison(originals, args.output)
    selected = selection_simulation(pd.read_csv(args.fold_metrics))
    selected.to_csv(args.output / "selection_simulation.csv", index=False)


if __name__ == "__main__":
    main()
