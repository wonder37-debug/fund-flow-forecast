import numpy as np
import pandas as pd
import pytest



def test_inputs_and_training_labels_ignore_post_cutoff_amounts_and_rates():
    pytest.importorskip("torch")
    from experiments.softs import make_batch
    from src.models.softs import CONFIGS

    history = pd.date_range("2014-01-01", periods=150, name="report_date")
    fields = ["purchase", "redeem", "consume", "transfer"]
    frame = pd.DataFrame(np.arange(600).reshape(-1, 4), index=history, columns=fields)
    grouped = pd.concat({key: frame[key].to_frame(False).assign(large=0) for key in fields}, axis=1)
    macro = frame.iloc[:, :3].set_axis(["mfd_7daily_yield", "Interest_O_N", "Interest_1_W"], axis=1)
    dates = history[120:150]
    original = make_batch(CONFIGS["financial"], frame, grouped, macro, dates)
    grouped.loc[dates] = 999999
    macro.loc[dates] = -999999
    changed = make_batch(CONFIGS["financial"], frame, grouped, macro, dates)
    for a, b in zip(original, changed, strict=True):
        np.testing.assert_array_equal(a, b)


def test_standardization_uses_only_origin_and_last_label_matures():
    pytest.importorskip("torch")
    from src.models.softs import samples

    arr = np.arange(80, dtype=float)[:, None]
    cal = np.arange(110)[:, None]
    x, future, y, center, scale = samples(arr, cal, 1, 28, 30)
    assert len(y) == 23 and len(x) == 24
    np.testing.assert_array_equal(future[-1], cal[80:])
    np.testing.assert_allclose(y[-1] * arr[22:50].std() + arr[22:50].mean(), arr[50:])
    np.testing.assert_allclose(x[-1] * scale + center, arr[-28:])
    arr[28:] += 1000
    np.testing.assert_array_equal(samples(arr, cal, 1, 28, 30)[0][0], x[0])


def test_later_threshold_crossing_does_not_reclassify_history():
    pytest.importorskip("torch")
    from src.models.softs import causal_groups

    ledger = pd.DataFrame(dict(user_id=[1, 1], report_date=pd.date_range("2014-01-01", periods=2),
                               purchase=[10, 20], redeem=[1, 5_000_000], consume=[0, 0], transfer=[1, 5_000_000]))
    grouped = causal_groups(ledger.iloc[::-1])
    assert grouped["purchase"].values.tolist() == [[10, 0], [0, 20]]

def test_published_results_match_daily_predictions_and_mature_selection():
    import json
    from experiments.chronos2 import development_scores
    from experiments.stage4 import ROOT, fold_windows, summarize_fold
    from experiments.chronos2 import sha256_file

    OUT = ROOT / "results/metrics/softs"

    manifest = json.loads((OUT / "best_config.json").read_text())
    assert {"experiments/softs.py", "src/models/softs.py", "experiments/softs_cache.py",
            "experiments/stage4.py", "src/evaluation.py"} <= manifest["sha256"].keys()
    group = manifest["configs"]["groups"]
    assert manifest["configs"]["groups_no_calendar"] == dict(group, calendar=False)
    daily = pd.read_csv(OUT / "daily_predictions.csv", parse_dates=["date"])
    metrics = pd.read_csv(OUT / "fold_metrics.csv").dropna(subset=["seed"]).set_index(["model", "fold", "seed"])
    windows = fold_windows()
    assert len(metrics) == len(manifest["configs"]) * len(windows) * 4
    assert not daily.duplicated(["model", "fold", "seed", "date"]).any()
    for key, group in daily.groupby(["model", "fold", "seed"]):
        assert pd.DatetimeIndex(group.date).equals(windows[key[1]][1])
        result = summarize_fold(group[["purchase_actual", "redeem_actual"]].to_numpy(),
                                group[["purchase", "redeem"]].to_numpy())
        assert result["cliff"] == pytest.approx(metrics.loc[key, "cliff"])
    ensembles = metrics.reset_index().query("seed == 'ensemble'")
    assert development_scores(ensembles, windows).idxmax() == manifest["best"]
    submission = ROOT / "results/submissions/softs/best.csv"
    assert sha256_file(submission) == manifest["submission_sha256"]
    dates = pd.read_csv(submission, header=None)[0].astype(str)
    assert dates.tolist() == pd.date_range("2014-09-01", periods=30).strftime("%Y%m%d").tolist()


@pytest.mark.parametrize("changed", ["experiments", "models", "dependency"])
def test_cache_signature_tracks_each_source(tmp_path, changed):
    from experiments.softs_cache import cache_signature

    paths = {}
    for folder in ("experiments", "models", "dependency"):
        directory = tmp_path / folder
        directory.mkdir()
        paths[folder] = directory / "softs.py"
        paths[folder].write_text("original")
    manifest = {}
    original = cache_signature(manifest, paths.values(), tmp_path)
    assert len(manifest["sha256"]) == 3
    cache = tmp_path / "cache"
    checkpoint = cache / original / "completed.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("{}")
    assert (cache / cache_signature({}, paths.values(), tmp_path) / checkpoint.name).exists()
    paths[changed].write_text("changed")
    updated = cache_signature({}, paths.values(), tmp_path)
    assert updated != original
    assert not (cache / updated / checkpoint.name).exists()
