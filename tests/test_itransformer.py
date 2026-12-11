"""Unit tests for Stage 6.5 iTransformer module, anti-leakage guarantees & no-attention control.

Core data, covariate, anti-leakage and artifact tests run cleanly without `torch` in CI;
PyTorch forward/training/no-attention-mask tests run automatically when `torch` is installed.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.reference import calendar_inputs
from src.models.itransformer import (
    ITransformerConfig,
    ITransformerForecaster,
    count_model_parameters,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_panel(grouped: bool = False, n_days: int = 120) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    dates = pd.date_range("2014-03-01", periods=n_days, freq="D")
    future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=30, freq="D")
    segs = ["small", "large"] if grouped else ["all"]
    rows = []
    rng = np.random.default_rng(19)
    for seg in segs:
        mult = 0.55 if seg == "small" else (0.45 if seg == "large" else 1.0)
        for d in dates:
            wd_factor = 0.7 if d.weekday() >= 5 else 1.1
            p = float(mult * wd_factor * (2.6e8 + rng.normal(0, 1.5e7)))
            c = float(mult * wd_factor * (0.6e8 + rng.normal(0, 5e6)))
            t = float(mult * wd_factor * (1.9e8 + rng.normal(0, 1.5e7)))
            rows.append(
                {
                    "segment": seg,
                    "report_date": d,
                    "purchase": max(p, 1e6),
                    "redeem": max(c + t, 1e6),
                    "consume": max(c, 1e5),
                    "transfer": max(t, 1e5),
                    "balance": 1e10 * mult,
                    "users": int(5000 * mult),
                }
            )
    panel = pd.DataFrame(rows).set_index(["segment", "report_date"]).sort_index()
    return panel, future


def _make_macro(start: str = "2014-03-01", periods: int = 180) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="D")
    df = pd.DataFrame(
        {
            "mfd_7daily_yield": np.linspace(4.5, 4.1, periods),
            "Interest_O_N": np.linspace(2.8, 3.2, periods),
            "Interest_1_W": np.linspace(3.5, 3.9, periods),
        },
        index=dates,
    )
    df.loc[df.index.weekday >= 5, ["Interest_O_N", "Interest_1_W"]] = np.nan
    return df


def test_itransformer_base_only_works_without_torch():
    """Pure statistical base controls must run deterministically without torch."""
    panel, future = _make_panel(grouped=False, n_days=120)
    for transform in ("resid_periodic", "resid_champion"):
        cfg = ITransformerConfig(base_only=True, transform=transform)
        pred, detail = ITransformerForecaster(cfg).predict(panel, future)
        assert pred.index.equals(future)
        assert np.isfinite(pred.to_numpy()).all() and (pred.to_numpy() > 0).all()
        assert detail.index.equals(future)


def test_itransformer_rejects_future_date_leakage():
    panel, _ = _make_panel(grouped=False, n_days=100)
    model = ITransformerForecaster(ITransformerConfig(base_only=True, transform="resid_periodic"))
    bad_dates = pd.date_range("2014-05-15", periods=30, freq="D")
    with pytest.raises(ValueError, match="immediately follow cutoff"):
        model.predict(panel, bad_dates)


def test_covariate_builder_invariant_to_post_cutoff_macro_perturbation():
    """Perturbing macro covariates strictly after cutoff must have zero effect on past_cov."""
    panel, future = _make_panel(grouped=False, n_days=120)
    cutoff = panel.index.get_level_values("report_date").max()
    hc, fc = calendar_inputs(panel, future)
    seg_full = panel.xs("all", level="segment").sort_index()

    macro_clean = _make_macro("2014-03-01", periods=180)
    macro_clean.iloc[0, :] = np.nan
    macro_pert = macro_clean.copy()
    post_mask = macro_pert.index > cutoff
    assert post_mask.any()
    macro_pert.loc[post_mask, :] = macro_pert.loc[post_mask, :].fillna(1.0) * 500.0 + 99999.0

    cfg = ITransformerConfig(use_calendar=True, use_business=True, use_macro=True)
    p_clean, c_clean = ITransformerForecaster(cfg, macro_df=macro_clean)._build_covariate_arrays(
        seg_full, seg_full, hc, fc, ["purchase", "redeem"]
    )
    p_pert, c_pert = ITransformerForecaster(cfg, macro_df=macro_pert)._build_covariate_arrays(
        seg_full, seg_full, hc, fc, ["purchase", "redeem"]
    )
    np.testing.assert_array_equal(p_clean, p_pert)
    np.testing.assert_array_equal(c_clean, c_pert)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in core CI environment")
def test_no_attention_control_has_identical_params_and_blocks_cross_channel():
    """No-attention control must match parameter count exactly and block cross-channel mixing."""
    import torch
    from src.models.itransformer import _build_torch_itransformer

    cfg_attn = ITransformerConfig(d_model=32, n_heads=2, e_layers=1, d_ff=64, dropout=0.0, use_attention=True)
    cfg_no = ITransformerConfig(d_model=32, n_heads=2, e_layers=1, d_ff=64, dropout=0.0, use_attention=False)

    assert count_model_parameters(28, 30, 2, 0, cfg_attn) == count_model_parameters(28, 30, 2, 0, cfg_no)

    torch.manual_seed(0)
    m_no = _build_torch_itransformer(28, 30, 2, 0, cfg_no).eval()
    x_a = torch.randn(2, 28, 2)
    x_b = x_a.clone()
    x_b[:, :, 1] = x_b[:, :, 1] * 5.0 + 10.0  # Perturb channel 1 only

    with torch.no_grad():
        y_a = m_no(x_a)
        y_b = m_no(x_b)
    # Channel 0 output must be strictly invariant when cross-channel attention is disabled
    np.testing.assert_allclose(y_a[:, :, 0].numpy(), y_b[:, :, 0].numpy(), atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in core CI environment")
@pytest.mark.parametrize(
    "cfg",
    [
        ITransformerConfig(d_model=16, n_heads=2, e_layers=1, d_ff=32, epochs=5),
        ITransformerConfig(d_model=16, n_heads=2, e_layers=1, d_ff=32, epochs=5, use_attention=False),
        ITransformerConfig(d_model=16, n_heads=2, e_layers=1, d_ff=32, epochs=5, use_calendar=True, use_business=True, use_macro=True),
        ITransformerConfig(d_model=16, n_heads=2, e_layers=1, d_ff=32, epochs=5, mode="split_redeem", grouped=True),
        ITransformerConfig(d_model=16, n_heads=2, e_layers=1, d_ff=32, epochs=5, transform="resid_periodic", use_calendar=True),
    ],
)
def test_itransformer_torch_training_end_to_end(cfg: ITransformerConfig):
    panel, future = _make_panel(grouped=cfg.grouped, n_days=100)
    model = ITransformerForecaster(cfg, macro_df=_make_macro())
    pred, detail = model.predict(panel, future)
    assert pred.index.equals(future)
    assert list(pred.columns) == ["purchase", "redeem"]
    assert np.isfinite(pred.to_numpy()).all() and (pred.to_numpy() >= 0).all()
    assert model.last_train_stats["param_count"] > 0
    assert detail.index.equals(future)


def test_saved_itransformer_artifacts_if_present():
    root = Path(__file__).resolve().parents[1]
    sub = root / "results/submissions/itransformer/best.csv"
    cfg_path = root / "results/metrics/itransformer/best_config.json"
    if sub.exists() and cfg_path.exists():
        df = pd.read_csv(sub, header=None, names=["date", "purchase", "redeem"])
        assert len(df) == 30
        assert df["date"].iloc[0] == 20140901 and df["date"].iloc[-1] == 20140930
        assert (df["purchase"] > 0).all() and (df["redeem"] > 0).all()
        meta = json.loads(cfg_path.read_text())
        assert "selected_model" in meta and "submission_sha256" in meta and "param_count" in meta


def test_stage65_artifacts_exist_and_consistent():
    """Verify generated Stage 6.5 metrics, logs, ablation table, and submission CSV (torch-free)."""
    import json
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    out = root / "results/metrics/itransformer"
    sub = root / "results/submissions/itransformer/best.csv"

    for fn in [
        "summary.csv",
        "fold_metrics.csv",
        "ablation.csv",
        "train_log.csv",
        "september_comparison.csv",
        "best_config.json",
        "reproducibility.json",
    ]:
        assert (out / fn).exists(), f"Missing artifact: {fn}"

    best_cfg = json.loads((out / "best_config.json").read_text())
    summary = pd.read_csv(out / "summary.csv", index_col=0)
    assert best_cfg["selected_model"] in summary.index
    assert bool(summary.loc[best_cfg["selected_model"], "selected"]) is True
    assert "base_periodic_only" in summary.index
    assert "base_champion_only" in summary.index
    assert "m1_official_base" in summary.index
    assert "m3_light_no_attn" in summary.index

    # Verify identical parameter counts for paired no-attention controls
    ab = pd.read_csv(out / "ablation.csv").set_index("model")
    for no_attn_model in ["m3_light_no_attn", "a4_resid_periodic_no_attn", "a6_enhanced_no_attn"]:
        assert ab.loc[no_attn_model, "param_count"] == ab.loc[no_attn_model, "parent_param_count"]

    # Verify September submission format (30 days, positive finite amounts, YYYYMMDD)
    df_sub = pd.read_csv(sub, header=None, names=["report_date", "purchase", "redeem"])
    assert len(df_sub) == 30
    assert int(df_sub["report_date"].iloc[0]) == 20140901
    assert int(df_sub["report_date"].iloc[-1]) == 20140930
    assert (df_sub["purchase"] > 0).all() and (df_sub["redeem"] > 0).all()


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in core CI environment")
def test_no_cross_target_attention_blocks_targets_preserves_calendar():
    """Verify no_cross_target mask blocks target<->target mixing (even at e_layers=2) while preserving calendar access."""
    import torch
    from src.models.itransformer import _build_torch_itransformer

    cfg_full = ITransformerConfig(
        d_model=16, n_heads=2, e_layers=2, d_ff=32, dropout=0.0,
        use_norm=False, attention_mode="full", use_calendar=True,
    )
    cfg_nct = ITransformerConfig(
        d_model=16, n_heads=2, e_layers=2, d_ff=32, dropout=0.0,
        use_norm=False, attention_mode="no_cross_target", use_calendar=True,
    )
    assert count_model_parameters(14, 7, 2, 10, cfg_full) == count_model_parameters(14, 7, 2, 10, cfg_nct)

    torch.manual_seed(7)
    model = _build_torch_itransformer(14, 7, 2, 10, cfg_nct)
    model.eval()
    x_past = torch.randn(2, 14, 2)
    x_fut = torch.randn(2, 7, 10)
    with torch.no_grad():
        y0 = model(x_past, x_fut)
        # 1. Perturb target 1 -> target 0 output must be strictly invariant
        x_p1 = x_past.clone()
        x_p1[:, :, 1] += 10.0
        y1 = model(x_p1, x_fut)
        assert torch.allclose(y0[:, :, 0], y1[:, :, 0], atol=1e-6)
        assert not torch.allclose(y0[:, :, 1], y1[:, :, 1], atol=1e-4)

        # 2. Perturb target 0 -> target 1 output must be strictly invariant
        x_p0 = x_past.clone()
        x_p0[:, :, 0] -= 10.0
        y2 = model(x_p0, x_fut)
        assert torch.allclose(y0[:, :, 1], y2[:, :, 1], atol=1e-6)

        # 3. Perturb future calendar -> both targets MUST respond (calendar accessibility preserved)
        x_f_pert = x_fut.clone()
        x_f_pert[:, :, 0] += 5.0
        y3 = model(x_past, x_f_pert)
        assert not torch.allclose(y0[:, :, 0], y3[:, :, 0], atol=1e-5)
        assert not torch.allclose(y0[:, :, 1], y3[:, :, 1], atol=1e-5)


def test_stage65_multiseed_and_prefix_artifacts():
    """Verify multi-seed (42, 1024, 2024) artifacts, matched no_cross_target control, and pre-fix snapshots (torch-free)."""
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    out = root / "results/metrics/itransformer"
    sub = root / "results/submissions/itransformer"

    for fn in [
        "multiseed_summary.csv",
        "multiseed_fold_metrics.csv",
        "multiseed_september.csv",
        "pre_fix_summary.csv",
        "pre_fix_best_config.json",
    ]:
        assert (out / fn).exists(), f"Missing artifact: {fn}"
    assert (sub / "best_pre_fix_seed42.csv").exists()

    ms = pd.read_csv(out / "multiseed_summary.csv")
    for m in [
        "a4_resid_periodic_nonorm",
        "a4_resid_periodic",
        "a4_resid_periodic_nonorm_no_cross_target",
        "a4_resid_periodic_nonorm_diag",
    ]:
        seeds_present = set(ms.loc[ms["model"] == m, "seed"].astype(str))
        assert {"42", "1024", "2024", "seed_avg"}.issubset(seeds_present), f"Incomplete seeds for {m}: {seeds_present}"

    ab = pd.read_csv(out / "ablation.csv").set_index("model")
    assert ab.loc["a4_resid_periodic_nonorm_no_cross_target", "param_count"] == ab.loc["a4_resid_periodic_nonorm_no_cross_target", "parent_param_count"]
    assert ab.loc["a4_resid_periodic_nonorm_diag", "param_count"] == ab.loc["a4_resid_periodic_nonorm_diag", "parent_param_count"]


def test_stage65_daily_recomputation_seed_avg_selection_and_sha256():
    """Verify daily->fold/summary metric recomputation, 3-seed average identity, final selection, and SHA256 (torch-free)."""
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd

    from experiments.stage4 import fold_windows, summarize_fold

    root = Path(__file__).resolve().parents[1]
    out = root / "results/metrics/itransformer"
    sub = root / "results/submissions/itransformer/best.csv"

    ms_daily = pd.read_csv(out / "multiseed_daily_backtest.csv")
    ms_folds = pd.read_csv(out / "multiseed_fold_metrics.csv")
    ms_summary = pd.read_csv(out / "multiseed_summary.csv")
    ms_sep = pd.read_csv(out / "multiseed_september.csv", index_col=0)
    best_cfg = json.loads((out / "best_config.json").read_text())
    repro = json.loads((out / "reproducibility.json").read_text())

    # 1. Recompute fold metrics directly from multiseed_daily_backtest.csv and verify exact match
    ms_folds_idx = ms_folds.set_index(["model", "seed", "fold"])
    for (model, seed, fold), grp in ms_daily.groupby(["model", "seed", "fold"]):
        truth = grp[["purchase_actual", "redeem_actual"]].to_numpy(dtype=float)
        pred = grp[["purchase", "redeem"]].to_numpy(dtype=float)
        recomp = summarize_fold(truth, pred)
        row = ms_folds_idx.loc[(model, str(seed), fold)]
        for k in ["cliff", "purchase_cliff", "redeem_cliff"]:
            assert abs(float(row[k]) - float(recomp[k])) < 1e-3, f"Mismatch {model}/{seed}/{fold}/{k}"
        p_mape = float(np.mean(np.abs(pred[:, 0] / truth[:, 0] - 1.0)))
        r_mape = float(np.mean(np.abs(pred[:, 1] / truth[:, 1] - 1.0)))
        assert abs(float(row["purchase_mape"]) - p_mape) < 1e-4
        assert abs(float(row["redeem_mape"]) - r_mape) < 1e-4

    # 2. Verify 3-seed average daily predictions equal exact mean of seeds (42, 1024, 2024)
    learned_ms_models = [
        "a4_resid_periodic_nonorm",
        "a4_resid_periodic",
        "a4_resid_periodic_nonorm_no_cross_target",
        "a4_resid_periodic_nonorm_diag",
    ]
    for m in learned_ms_models:
        sub_m = ms_daily[ms_daily["model"] == m]
        for fold, fgrp in sub_m.groupby("fold"):
            s_frames = [
                fgrp[fgrp["seed"].astype(str) == sd].sort_values("report_date")[["purchase", "redeem"]].to_numpy()
                for sd in ("42", "1024", "2024")
            ]
            avg_expected = sum(s_frames) / 3.0
            avg_actual = fgrp[fgrp["seed"].astype(str) == "seed_avg"].sort_values("report_date")[["purchase", "redeem"]].to_numpy()
            assert np.allclose(avg_expected, avg_actual, rtol=1e-5, atol=1.0), f"3-seed avg mismatch: {m}/{fold}"

        # Also verify September 3-seed average consistency
        for target in ("purchase", "redeem"):
            exp_sep = (ms_sep[f"{m}_s42_{target}"] + ms_sep[f"{m}_s1024_{target}"] + ms_sep[f"{m}_s2024_{target}"]) / 3.0
            assert np.allclose(exp_sep.to_numpy(), ms_sep[f"{m}_avg_{target}"].to_numpy(), rtol=1e-5, atol=1.0)

    # 3. Recompute mature selection_cliff (50% 3 month folds + 50% 2 weekly folds) & verify final selection
    windows = fold_windows()
    mature = [k for k, (_, d) in windows.items() if d[-1] <= pd.Timestamp("2014-07-31")]
    ms_avg_scores = {}
    for m in learned_ms_models:
        grp = ms_folds[(ms_folds["model"] == m) & (ms_folds["seed"].astype(str) == "seed_avg") & (ms_folds["fold"].isin(mature))]
        sc = float(grp.groupby("family")["cliff"].mean().mean())
        ms_avg_scores[m] = sc
        row_s = ms_summary[(ms_summary["model"] == m) & (ms_summary["seed"].astype(str) == "seed_avg")].iloc[0]
        assert abs(float(row_s["selection_cliff"]) - sc) < 1e-4

    expected_winner = max(ms_avg_scores, key=ms_avg_scores.get)
    assert best_cfg["selected_model"] == expected_winner
    assert best_cfg["selection_mode"] == "3seed_avg"
    assert abs(float(best_cfg["selection_cliff"]) - ms_avg_scores[expected_winner]) < 1e-4

    # 4. Verify submission CSV matches selected model's September 3-seed average & SHA256
    df_sub = pd.read_csv(sub, header=None, names=["report_date", "purchase", "redeem"])
    assert np.allclose(df_sub["purchase"].to_numpy(), ms_sep[f"{expected_winner}_avg_purchase"].to_numpy(), rtol=1e-5, atol=2.0)
    assert np.allclose(df_sub["redeem"].to_numpy(), ms_sep[f"{expected_winner}_avg_redeem"].to_numpy(), rtol=1e-5, atol=2.0)

    actual_sha = hashlib.sha256(sub.read_bytes()).hexdigest()
    assert actual_sha == best_cfg["submission_sha256"]
    assert actual_sha == repro["submission_sha256"]
