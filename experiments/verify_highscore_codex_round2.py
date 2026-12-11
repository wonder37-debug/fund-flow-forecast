"""Check archive provenance, frozen target bytes and deterministic replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.highscore_codex_round2 import (
    CONFIG, DEFAULT_METRICS, DEFAULT_SUBMISSIONS, EDA, ROOT, SCORED, TARGETS, digest, frozen_columns, score_block,
)


ARTIFACTS = (
    "daily.csv", "folds.csv", "offset_daily.csv", "offset_folds.csv", "date_types.csv",
    "candidate_ranking.csv", "outliers.csv", "coefficients.csv", "september.csv", "activity_summary.csv",
    "fit_details.jsonl", "offset_fit_details.jsonl", "period_provenance.jsonl", "structure.jsonl", "manifest.json",
)


def verify(metrics, submissions, archived, replay_metrics=None, replay_submissions=None):
    manifest = json.loads((metrics / "manifest.json").read_text(encoding="utf8"))
    assert manifest["config_sha256"] == digest(CONFIG)
    assert manifest["eda_sha256"] == digest(EDA)
    assert manifest["selection_uses_september_labels_or_online_scores"] is False
    for path, fingerprint in manifest["inputs"].items():
        assert digest(ROOT / path) == fingerprint, path
    historical = json.loads(archived.read_text(encoding="utf8"))["submissions"][0]
    for key in ("csv", "config", "manifest"):
        path = historical["run_manifest"] if key == "manifest" else historical[f"{key}_path"]
        assert digest(ROOT / path) == historical[f"{key}_sha256"], path
    assert historical["score"] == 149.6218 and historical["score_source"] == "user_reported"

    old, scored = frozen_columns(SCORED)
    round1, original = frozen_columns(ROOT / historical["csv_path"])
    assert [x[2] for x in old] == [x[2] for x in round1]
    sep = pd.read_csv(metrics / "september.csv", parse_dates=["date"]).set_index(["model", "date"])
    np.testing.assert_array_equal(np.rint(sep.loc["stl_round1", "purchase"]), original.purchase)
    records = manifest["candidates"]
    assert 3 <= len(records) <= 5 and len({r["family"] for r in records}) == len(records)
    assert {r["csv"] for r in records} == {p.name for p in submissions.glob("*.csv")}
    for r in records:
        path = submissions / r["csv"]
        assert digest(path) == r["sha256"] and r["online_score"] is None
        raw, frame = frozen_columns(path)
        other = 2 if r["target"] == "purchase" else 1
        assert all(a[other] == b[other] for a, b in zip(raw, old, strict=True))
        assert not frame[r["target"]].equals(scored[r["target"]])
        np.testing.assert_array_equal(frame[r["target"]], np.rint(sep.loc[r["model"], r["target"]]))

    daily = pd.read_csv(metrics / "daily.csv", parse_dates=["date"])
    folds = pd.read_csv(metrics / "folds.csv").query("horizon == 'fixed30'").set_index(["model", "fold"])
    chosen = [r["model"] for r in records] + ["cahe", "cahe_cp_huber", "stl_round1",
                                             "stl_level_only", "stl_shape_only"]
    checked = 0
    for (model, fold), block in daily[daily.model.isin(chosen)].groupby(["model", "fold"]):
        block = block.set_index("date", verify_integrity=True).sort_index().iloc[:30]
        prediction, truth, base = (pd.DataFrame({t: block[f"{t}_{suffix}"] for t in TARGETS})
                                   for suffix in ("pred", "actual", "base"))
        recomputed = score_block(prediction, truth, base)
        for key in ("weighted_proxy", "delta_proxy", "delta_without_best", "weighted_wape"):
            np.testing.assert_allclose(recomputed[key], folds.loc[(model, fold), key], rtol=0, atol=1e-8)
        checked += 1

    def cutoff_rows(filename):
        return [json.loads(row) for row in (metrics / filename).read_text(encoding="utf8").splitlines()]

    for row in cutoff_rows("period_provenance.jsonl"):
        assert pd.Timestamp(row["history_end"]) <= min(
            pd.Timestamp(row["cutoff"]), pd.Timestamp(row["month"]) - pd.Timedelta(days=1))
    for row in cutoff_rows("fit_details.jsonl") + cutoff_rows("offset_fit_details.jsonl"):
        for inner_cutoff in row.get("inner_cutoffs", []):
            assert pd.Timestamp(inner_cutoff) + pd.Timedelta(days=30) <= pd.Timestamp(row["cutoff"])
    print(f"Verified historic CSV, {len(records)} candidate hashes and frozen fields, {checked} fold scores, and cutoff provenance")

    if (replay_metrics is None) != (replay_submissions is None):
        raise ValueError("Supply both replay directories")
    if replay_metrics:
        for folder, replay, names in ((metrics, replay_metrics, ARTIFACTS),
                                      (submissions, replay_submissions, [r["csv"] for r in records])):
            for name in names:
                assert digest(folder / name) == digest(replay / name), name
        print(f"Byte-identical replay for {len(ARTIFACTS) + len(records)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--submissions", type=Path, default=DEFAULT_SUBMISSIONS)
    parser.add_argument("--archive", type=Path, default=DEFAULT_METRICS / "round1_online_result.json")
    parser.add_argument("--replay-metrics", type=Path)
    parser.add_argument("--replay-submissions", type=Path)
    args = parser.parse_args()
    verify(args.metrics, args.submissions, args.archive, args.replay_metrics, args.replay_submissions)
