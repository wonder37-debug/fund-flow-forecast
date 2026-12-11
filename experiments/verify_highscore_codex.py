"""Verify study artifacts and measure monthly-level versus daily-shape effects."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.highscore_codex import (
    CONFIG, ROOT, SCORED, SCORED_SHA256, TARGETS, digest, frozen_columns, score_block,
)
from src.features.calendar import build_calendar
from experiments.cahe_purchase_huber import PROTECTION


def verify(metrics, submissions, replay_metrics=None, replay_submissions=None):
    manifest = json.loads((metrics / "manifest.json").read_text(encoding="utf8"))
    if digest(CONFIG) != manifest["config_sha256"] or digest(SCORED) != SCORED_SHA256:
        raise ValueError("Study configuration or frozen submission hash mismatch")
    for name, expected in manifest["inputs"].items():
        normalized_path = ROOT / name.replace("\\", "/")
        if digest(normalized_path) != expected:
            raise ValueError(f"Fingerprint mismatch for {normalized_path}")
    frozen, frame = frozen_columns(SCORED)
    exported = {record["path"] for record in manifest["candidates"]}
    if exported != {path.name for path in submissions.glob("*.csv")}:
        raise ValueError("Candidate directory and manifest differ")
    if not 3 <= len(exported) <= 5:
        raise ValueError("Expected three to five single-target candidates")
    if len({rec["family"] for rec in manifest["candidates"]}) != len(exported):
        raise ValueError("Candidates repeat a mechanism")
    for record in manifest["candidates"]:
        path = submissions / record["path"]
        raw, candidate = frozen_columns(path)
        field = 2 if record["target"] == "purchase" else 1
        if digest(path) != record["sha256"] or any(a[field] != b[field] for a, b in zip(raw, frozen, strict=True)):
            raise ValueError(f"Frozen target bytes or candidate digest differ: {path.name}")
        delta = candidate[record["target"]] / frame[record["target"]] - 1
        if delta.abs().max() == 0 or record["online_score"] is not None:
            raise ValueError(f"Unexpected candidate change or online score: {path.name}")
    if (replay_metrics is None) != (replay_submissions is None):
        raise ValueError("Provide both replay directories")
    if replay_metrics is not None:
        count = 0
        for root, replay, names in (
            (metrics, replay_metrics, ("daily.csv", "folds.csv", "date_types.csv",
                                       "outliers.csv", "fit_details.jsonl", "candidate_ranking.csv",
                                       "september_profiles.csv", "september_daily.csv", "september_standalone.csv")),
            (submissions, replay_submissions, sorted(exported)),
        ):
            for name in names:
                if digest(root / name) != digest(replay / name):
                    raise ValueError(f"Independent repeat differs: {name}")
                count += 1
        other = json.loads((replay_metrics / "manifest.json").read_text(encoding="utf8"))
        for key in ("inputs", "config_sha256", "raw_sha256", "weights", "candidates", "fit_rows"):
            if other[key] != manifest[key]:
                raise ValueError(f"Independent repeat has different manifest field {key}")
        print(f"{count} deterministic output files match byte for byte")
    print(f"{len(exported)} candidate hashes verified, 30 untouched target fields per file")
    return manifest


def level_shape_ablation(metrics, manifest):
    daily = pd.read_csv(metrics / "daily.csv", parse_dates=["date"])
    folds = pd.read_csv(metrics / "folds.csv").query("horizon == 'fixed30'").set_index(["model", "fold"])
    rows = []
    for (model, fold), group in daily.loc[daily.model.isin(
            candidate["model"] for candidate in manifest["candidates"]
    )].groupby(["model", "fold"]):
        group = group.set_index("date", verify_integrity=True).sort_index().iloc[:30]
        target = next(c["target"] for c in manifest["candidates"] if c["model"] == model)
        y, baseline, estimate = (
            pd.DataFrame({col: group[f"{col}_{suffix}"] for col in TARGETS})
            for suffix in ("actual", "base", "pred"))
        shifted = estimate[target]
        base = baseline[target]
        scale = shifted.sum() / base.sum()
        calendar = build_calendar(group.index[0], group.index[-1]).set_index("report_date")
        protected = calendar[PROTECTION].any(axis=1)
        modes = {
            "full": shifted,
            "shape_only": shifted / scale,
            "level_only": base * scale,
            "ordinary_only": shifted.where(~protected, base),
            "protected_only": shifted.where(protected, base),
        }
        for name, series in modes.items():
            row = score_block(baseline.assign(**{target: series}), y, baseline)
            if name == "full":
                np.testing.assert_allclose(row["delta_proxy"], folds.loc[(model, fold), "delta_proxy"],
                                           rtol=0, atol=1e-9)
            rows.append({"model": model, "fold": fold, "target": target, "ablation": name, **row})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results/metrics/highscore_codex")
    parser.add_argument("--submissions", type=Path, default=ROOT / "results/submissions/highscore_codex")
    parser.add_argument("--replay-metrics", type=Path)
    parser.add_argument("--replay-submissions", type=Path)
    parser.add_argument("--ablation-output", type=Path, help="Write level/shape diagnostics to a fresh CSV")
    args = parser.parse_args()
    manifest = verify(args.metrics, args.submissions, args.replay_metrics, args.replay_submissions)
    if args.ablation_output:
        with args.ablation_output.open("x", encoding="utf8", newline="") as output:
            level_shape_ablation(args.metrics, manifest).to_csv(output, index=False, lineterminator="\n")
        print(f"Level/shape ablation written to {args.ablation_output}")
