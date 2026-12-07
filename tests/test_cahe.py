import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.deep_closeout_evaluation import pack
from experiments.final_deep_evaluation import FROZEN_METRICS, check_report_destination, save_candidate
from experiments.final_deep_replay import forecast_groups
from experiments.verify_cahe import ARCHIVE, SUBMISSIONS, verify


def test_cahe_scored_files_reproduce_and_output_is_safe(tmp_path):
    verify(tmp_path)
    verify(tmp_path)
    for name, digest in SUBMISSIONS.items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
        assert (tmp_path / name).read_bytes() == (ARCHIVE / name).read_bytes()
    path = tmp_path / next(iter(SUBMISSIONS))
    path.write_bytes(b"earlier result")
    with pytest.raises(FileExistsError):
        verify(tmp_path)
    assert path.read_bytes() == b"earlier result"


def test_candidate_cleanup_protects_scored_files(tmp_path):
    candidate = tmp_path / "selected.csv"
    candidate.write_bytes(b"stale")
    save_candidate(candidate, None)
    save_candidate(candidate, None)
    assert not candidate.exists()
    release = ARCHIVE / next(iter(SUBMISSIONS))
    with pytest.raises(ValueError, match="historical submission"):
        save_candidate(release, None)
    with pytest.raises(ValueError, match="frozen metrics archive"):
        check_report_destination(FROZEN_METRICS / "deep_closeout")


def test_cahe_is_frozen_online_champion():
    ledger = json.loads((ARCHIVE.parent / "online_submissions.json").read_text(encoding="utf8"))
    scores = (119.6580, 116.8634, 157.1242)
    entries = {row["submitted_filename"]: row for row in ledger["submissions"] if "submitted_filename" in row}
    for (name, digest), score in zip(SUBMISSIONS.items(), scores, strict=True):
        assert entries[name]["csv_sha256"] == digest
        assert entries[name]["online"]["score"] == score
        assert entries[name]["online"]["score_source"] == "user_reported"
    champion = entries["final_mech1_neural_pair_P10.csv"]
    assert ledger["champion_submission_id"] == champion["id"]
    assert champion["formal_name"] == "CAHE"


def test_inventory_checks_matching_keys_and_complete_days():
    keys = ["fold", "seed"]
    manifest = pd.DataFrame({"fold": ["sep", "sep"], "seed": [42, 77], "file": ["a", "b"]})
    forecasts = pd.DataFrame(
        [(row.fold, row.seed, date) for row in manifest.itertuples()
         for date in pd.date_range("2014-09-01", periods=30)], columns=keys + ["date"]
    )
    assert forecast_groups(manifest, forecasts, keys, "file", "test").ngroups == 2
    for records, daily in (
        (manifest.iloc[:1], forecasts),
        (manifest.assign(seed=[42, 314]), forecasts),
        (manifest.assign(file=["a", "a"]), forecasts),
        (manifest, forecasts.iloc[:-1]),
        (manifest, pd.concat([forecasts, forecasts.iloc[:1]])),
    ):
        with pytest.raises(ValueError, match="inventory"):
            forecast_groups(records, daily, keys, "file", "test")


def test_same_directory_pack_twice_clears_stale_candidate(tmp_path, monkeypatch):
    from argparse import Namespace

    checkpoint = tmp_path / "run.pt"
    checkpoint.write_bytes(b"test checkpoint")
    row = {"config": "i", "stage": "screen", "seed": 42, "issue": "2014-04-01", "step": 80}
    pd.DataFrame([{**row, "file": checkpoint.name, "sha256": hashlib.sha256(b"test checkpoint").hexdigest()}]
                 ).to_csv(tmp_path / "screen_i_weights.csv", index=False)
    pd.DataFrame([{**row, "train_p": 1, "valid_p": 1, "train_r": 1, "valid_r": 1}]
                 ).to_csv(tmp_path / "screen_i_curves.csv", index=False)
    pd.DataFrame([{**row, "date": date} for date in pd.date_range("2014-04-01", periods=30)]
                 ).to_csv(tmp_path / "screen_i_daily.csv", index=False)
    (tmp_path / "design.json").write_text(json.dumps({"dev": [], "checks": [80]}), encoding="utf8")
    (tmp_path / "shortlist.csv").write_text("target\n", encoding="utf8")

    def evaluate(daily, choices, out):
        assert len(daily) == 30
        (out / "ensemble_daily.csv").write_text("fold,date\nseptember,2014-09-01\n")
        (out / "folds.csv").write_text("fold\nseptember\n")
        return {"purchase": {"nominate": False}}, None, None

    monkeypatch.setattr("experiments.deep_closeout_evaluation.evaluate", evaluate)
    monkeypatch.setattr("experiments.deep_closeout_evaluation.plot", lambda *args: None)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "protected_pair.csv").write_bytes(b"stale")
    args = Namespace(runs=tmp_path, out=tmp_path, weights=tmp_path, sub=sub)
    pack(args)
    prior = (tmp_path / "daily.csv").read_bytes()
    pack(args)
    assert (tmp_path / "daily.csv").read_bytes() == prior
    assert not (sub / "protected_pair.csv").exists()
