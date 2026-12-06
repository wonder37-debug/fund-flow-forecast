import numpy as np
import pandas as pd
import pytest


def test_original_rates_are_frozen_per_issue():
    pytest.importorskip("torch")
    from experiments.deep_closeout import RAW, original_future
    from src.models.chuanyu_reconstructed import P_COL, R_COL, build_chuanyu_features

    dates = pd.date_range("2014-01-01", "2014-08-31")
    t = np.arange(len(dates), dtype=float)
    daily = pd.DataFrame(
        {P_COL: (50 + t) * (1 + dates.weekday / 12), R_COL: 15 + (t % 19) ** 2}, index=dates
    )
    issue = pd.Timestamp("2014-06-16")
    forecast = original_future(daily, [issue])[0]
    truth = build_chuanyu_features(daily, cutoff=issue - pd.Timedelta(days=1))
    np.testing.assert_allclose(forecast, truth.loc[pd.date_range(issue, periods=30), RAW].astype(float))
    daily.loc[issue:] *= 10
    np.testing.assert_array_equal(forecast, original_future(daily, [issue])[0])


def test_split_network_has_disjoint_target_parameters():
    torch = pytest.importorskip("torch")
    from experiments.deep_closeout import CONFIG, Network

    for name in ("inverted_separate", "mlp_separate"):
        net = Network(CONFIG[name], 4, 6).eval()
        x = torch.randn(3, 28, 4)
        f = torch.randn(3, 30, 6)
        with torch.no_grad():
            first = net(x, f)
            x[:, :, 1] += 50
            for p in net.parts[1].parameters():
                p.add_(0.1)
            second = net(x, f)
        torch.testing.assert_close(first[:, :, 0], second[:, :, 0])
        assert not torch.equal(first[:, :, 1], second[:, :, 1])


def test_confirmation_matches_frozen_selection_and_archive():
    import json
    from pathlib import Path

    from experiments.deep_closeout_evaluation import SEEDS, summarize

    root = Path(__file__).resolve().parents[1] / "results/metrics/deep_closeout"
    config = json.loads((root / "design.json").read_text())
    curves = pd.read_csv(root / "curves.csv")
    choices = pd.read_csv(root / "shortlist.csv")
    development = curves[curves.stage.eq("screen") & curves.step.isin(config["checks"])]
    assert set(development.issue) == set(config["dev"])
    assert set(development.seed) == set(SEEDS[:2])
    assert len(development) == len(config["configs"]) * 3 * 2 * 4
    for row in choices.itertuples():
        members = [v["name"] for v in config["configs"] if v["family"] == row.family]
        col = {"purchase": "valid_p", "redeem": "valid_r"}[row.target]
        rank = development[development.config.isin(members)].groupby(["config", "step"])[col].mean()
        assert (row.config, row.step) == rank.idxmin()
    manifest = pd.read_csv(root / "weights.csv")
    assert manifest.file.is_unique and manifest.sha256.str.fullmatch("[a-f0-9]{64}").all()
    confirm = manifest[manifest.stage == "confirm"]
    for row in choices.itertuples():
        group = confirm[(confirm.config == row.config) & (confirm.step == row.step)]
        assert len(group) == 60 and set(group.seed) == set(SEEDS) and group.issue.nunique() == 12
    score = pd.read_csv(root / "folds.csv")
    decision = json.loads((root / "decision.json").read_text())
    actual = summarize(score)
    for target in actual:
        assert actual[target]["checks"] == decision[target]["checks"]
        assert actual[target]["nominate"] == decision[target]["nominate"]
        np.testing.assert_allclose(
            [actual[target][m] for m in ["july", "august", "weekly_mean"]],
            [decision[target][m] for m in ["july", "august", "weekly_mean"]],
        )
