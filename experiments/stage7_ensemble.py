"""Stage C (Stage 7): Target-Specific Heterogeneous Ensemble & Hard-Cliff Calibration.

Combines 5 aligned candidate models spanning 4 independent model families:
  - Family 1 (`stage52`): Stage 5.2 Hybrid (`masked_p_v1_r_hybrid`, LB 141.0157)
  - Family 2 (`stage4_lgbm`): Stage 4 LGBM (`mixed_base_lgbm_leaf12`, LB 136.9298)
  - Family 3 (`ledger_family`): Stage A `ledger_m2e` + Stage B `b2_lgbm_hard_cliff`
      (explicitly grouped into ONE family since B2 is a residual corrector on Stage A)
  - Family 4 (`itransformer`): Stage 6.5 iTransformer 3-seed avg (LB 125.5343)

Strictly excludes Chronos-2, SOFTS, and Global TFT.
Enforces:
  - Target-specific non-negative convex weights (Purchase / Redeem separately) with L2
    regularization and family-level caps;
  - Strict chronological expanding-origin out-of-sample (OOS) weight validation;
  - Generic calendar-category special-day routing (holiday / makeup workday, zero
    September-date hardcoding);
  - Paired ablation of linear vs exponential (`cliff_points`-consistent) causal
    `bayes_var` decoders (`use_bias=False`, deduplicated `<= cutoff` residuals);
  - August strictly frozen as holdout; September drift gates & 16-anchor fitting strictly
    diagnostic (never used for weight search or inverse fitting).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.kernel_ridge import KernelRidge

from experiments.stage4 import ROOT, cliff_points, fold_windows, summarize_fold
from src.features.calendar import build_calendar
from src.models.hard_cliff_bayes import (
    BayesDecoderConfig,
    fit_causal_bayes_multipliers,
)
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / "results/metrics/stage7"
RAW = ROOT / "Purchase Redemption Data"
SUB_DIR = ROOT / "results/submissions/stage7"
SUB = SUB_DIR / "best.csv"

MEMBERS = (
    "stage52_hybrid",
    "stage4_lgbm",
    "ledger_m2e",
    "b2_lgbm_hard_cliff",
    "itransformer",
)
FAMILIES = {
    "stage52_hybrid": "stage52",
    "stage4_lgbm": "stage4_lgbm",
    "ledger_m2e": "ledger_family",
    "b2_lgbm_hard_cliff": "ledger_family",
    "itransformer": "itransformer",
}

# Fixed baseline weight vectors (order matches MEMBERS)
W_EQUAL_MODEL = np.array([0.20, 0.20, 0.20, 0.20, 0.20], dtype=float)
W_EQUAL_FAMILY = np.array([0.25, 0.25, 0.125, 0.125, 0.25], dtype=float)
W_STAGE52_ANCHORED = np.array([0.50, 0.15, 0.12, 0.08, 0.15], dtype=float)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_sub_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["report_date", "purchase", "redeem"])
    df["report_date"] = pd.to_datetime(df["report_date"], format="%Y%m%d")
    return df.set_index("report_date").loc[SUBMISSION_DATES]


def load_aligned_members() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load and strictly align 11-fold daily backtests and September forecasts for all 5 members."""
    replayed = pd.read_csv(OUT / "replayed_stage4_stage52_daily.csv")
    replayed["report_date"] = pd.to_datetime(replayed["report_date"])

    la = pd.read_csv(ROOT / "results/metrics/ledger_bottom_up/daily_backtest.csv")
    la["report_date"] = pd.to_datetime(la["report_date"])
    la = la[la["model"] == "m2e_accounting_cohorts_turnover"].copy()
    la["model"] = "ledger_m2e"

    b2 = pd.read_csv(ROOT / "results/metrics/hard_cliff_bayes/daily_backtest.csv")
    if "report_date" not in b2.columns:
        b2 = b2.rename(columns={b2.columns[0]: "report_date"})
    b2["report_date"] = pd.to_datetime(b2["report_date"])
    b2 = b2[b2["model"] == "b2_lgbm_hard_cliff"].copy()

    it = pd.read_csv(ROOT / "results/metrics/itransformer/multiseed_daily_backtest.csv")
    it["report_date"] = pd.to_datetime(it["report_date"])
    it = it[(it["model"] == "a4_resid_periodic_nonorm_no_cross_target") & (it["seed"].astype(str) == "seed_avg")].copy()
    it["model"] = "itransformer"

    daily_map = {
        "stage52_hybrid": replayed[replayed["model"] == "stage52_hybrid"].copy(),
        "stage4_lgbm": replayed[replayed["model"] == "stage4_lgbm"].copy(),
        "ledger_m2e": la,
        "b2_lgbm_hard_cliff": b2,
        "itransformer": it,
    }

    # Strict alignment verification across all 11 folds & actual labels
    windows = fold_windows()
    ref_df = daily_map["stage52_hybrid"].sort_values(["fold", "report_date"]).reset_index(drop=True)
    for m in MEMBERS:
        df = daily_map[m].sort_values(["fold", "report_date"]).reset_index(drop=True)
        assert len(df) == len(ref_df) == sum(len(d) for _, d in windows.values()), f"Row mismatch for {m}"
        assert (df["fold"].values == ref_df["fold"].values).all()
        assert (df["report_date"].values == ref_df["report_date"].values).all()
        np.testing.assert_allclose(df["purchase_actual"].to_numpy(), ref_df["purchase_actual"].to_numpy(), rtol=0, atol=1.0)
        np.testing.assert_allclose(df["redeem_actual"].to_numpy(), ref_df["redeem_actual"].to_numpy(), rtol=0, atol=1.0)
        daily_map[m] = df

    # September forecasts for all 5 members
    b2_sep_comp = pd.read_csv(ROOT / "results/metrics/hard_cliff_bayes/september_comparison.csv", index_col=0)
    b2_sep_comp.index = pd.to_datetime(b2_sep_comp.index)
    b2_sep = b2_sep_comp[["b2_lgbm_hard_cliff_purchase", "b2_lgbm_hard_cliff_redeem"]].rename(
        columns={"b2_lgbm_hard_cliff_purchase": "purchase", "b2_lgbm_hard_cliff_redeem": "redeem"}
    ).loc[SUBMISSION_DATES]

    sep_map = {
        "stage52_hybrid": _load_sub_csv(ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv"),
        "stage4_lgbm": _load_sub_csv(ROOT / "results/submissions/stage4/mixed_base_lgbm_leaf12.csv"),
        "ledger_m2e": _load_sub_csv(ROOT / "results/submissions/ledger_bottom_up/best.csv"),
        "b2_lgbm_hard_cliff": b2_sep,
        "itransformer": _load_sub_csv(ROOT / "results/submissions/itransformer/best.csv"),
    }
    return daily_map, sep_map


def optimize_target_weights(
    pred_mat: np.ndarray,
    actual_vec: np.ndarray,
    prior_w: np.ndarray = W_EQUAL_FAMILY,
    l2_reg: float = 25.0,
    family_cap: float = 0.60,
    ledger_family_cap: float = 0.45,
) -> np.ndarray:
    """Learn non-negative convex weights for one target maximizing exponential cliff minus L2 penalty.

    `pred_mat`: shape (n_days, 5), `actual_vec`: shape (n_days,).
    Applies family-level constraints so `ledger_m2e + b2_lgbm_hard_cliff <= ledger_family_cap`
    and no single independent family exceeds `family_cap`.
    """
    n_models = pred_mat.shape[1]
    if len(actual_vec) < 15:
        return prior_w.copy()

    def _obj(w: np.ndarray) -> float:
        blend = pred_mat @ w
        err = np.abs(blend - actual_vec) / actual_vec
        # Project primary exponential cliff score (scaled to 300) minus L2 shrinkage toward family-equal prior
        sc = float(300.0 * cliff_points(err).mean())
        reg = l2_reg * float(np.sum((w - prior_w) ** 2))
        return -(sc - reg)

    bounds = [(0.0, family_cap)] * n_models
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        # Family 3 combined cap: ledger_m2e (idx 2) + b2_lgbm_hard_cliff (idx 3) <= ledger_family_cap
        {"type": "ineq", "fun": lambda w: ledger_family_cap - (w[2] + w[3])},
    ]

    best_res = None
    for init in (prior_w, W_STAGE52_ANCHORED, W_EQUAL_MODEL):
        res = minimize(_obj, init, method="SLSQP", bounds=bounds, constraints=constraints, options={"ftol": 1e-6, "maxiter": 200})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    w_opt = np.clip(best_res.x, 0.0, 1.0)
    w_opt = w_opt / max(w_opt.sum(), 1e-12)
    return w_opt


def compute_residual_correlations(daily_map: dict[str, pd.DataFrame], cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute target-specific log-residual correlation matrices strictly on deduplicated dates <= cutoff."""
    p_cols, r_cols = {}, {}
    for m in MEMBERS:
        df = daily_map[m]
        sub = df[df["report_date"] <= cutoff].groupby("report_date")[["purchase", "redeem", "purchase_actual", "redeem_actual"]].mean()
        p_cols[m] = np.log(np.maximum(sub["purchase"], 1.0) / np.maximum(sub["purchase_actual"], 1.0))
        r_cols[m] = np.log(np.maximum(sub["redeem"], 1.0) / np.maximum(sub["redeem_actual"], 1.0))
    return pd.DataFrame(p_cols).corr(), pd.DataFrame(r_cols).corr()


def _blend_fold(daily_map: dict[str, pd.DataFrame], fold: str, dates: pd.DatetimeIndex, wp: np.ndarray, wr: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    p_mat = np.column_stack([daily_map[m][daily_map[m]["fold"] == fold].set_index("report_date").reindex(dates)["purchase"].to_numpy() for m in MEMBERS])
    r_mat = np.column_stack([daily_map[m][daily_map[m]["fold"] == fold].set_index("report_date").reindex(dates)["redeem"].to_numpy() for m in MEMBERS])
    act_df = daily_map["stage52_hybrid"][daily_map["stage52_hybrid"]["fold"] == fold].set_index("report_date").reindex(dates)
    pred = pd.DataFrame({"purchase": p_mat @ wp, "redeem": r_mat @ wr}, index=dates)
    pred.index.name = "report_date"
    truth = act_df[["purchase_actual", "redeem_actual"]].rename(columns={"purchase_actual": "purchase", "redeem_actual": "redeem"})
    return pred, truth


def _blend_sep(sep_map: dict[str, pd.DataFrame], wp: np.ndarray, wr: np.ndarray) -> pd.DataFrame:
    p_mat = np.column_stack([sep_map[m]["purchase"].to_numpy() for m in MEMBERS])
    r_mat = np.column_stack([sep_map[m]["redeem"].to_numpy() for m in MEMBERS])
    df = pd.DataFrame({"purchase": p_mat @ wp, "redeem": r_mat @ wr}, index=SUBMISSION_DATES)
    df.index.name = "report_date"
    return df


def _apply_generic_special_routing(
    pred_df: pd.DataFrame,
    cal: pd.DataFrame,
    cal_strong_df: pd.DataFrame,
    alpha_hol: float = 0.65,
    alpha_makeup: float = 0.75,
) -> pd.DataFrame:
    """Generic calendar-category routing: increase weight on calendar-strong models on holidays/makeup workdays."""
    out = pred_df.copy()
    sub_cal = cal.reindex(out.index)
    is_hol = sub_cal["is_holiday"].astype(bool).to_numpy()
    is_mk = sub_cal["is_makeup_workday"].astype(bool).to_numpy()

    for col in ("purchase", "redeem"):
        base_v = out[col].to_numpy(dtype=float)
        strong_v = cal_strong_df[col].reindex(out.index).to_numpy(dtype=float)
        routed = base_v.copy()
        routed[is_hol] = (1.0 - alpha_hol) * base_v[is_hol] + alpha_hol * strong_v[is_hol]
        routed[is_mk] = (1.0 - alpha_makeup) * base_v[is_mk] + alpha_makeup * strong_v[is_mk]
        out[col] = routed
    return out


def development_scores(metrics: pd.DataFrame, windows: dict, col: str = "cliff") -> pd.Series:
    mature = [key for key, (_, dates) in windows.items() if dates[-1] <= pd.Timestamp("2014-07-31")]
    return metrics.loc[metrics.fold.isin(mature)].groupby(["model", "family"])[col].mean().groupby("model").mean()


def run_16anchor_diagnostic(sep_preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Diagnostic-only 16-anchor RBF-KRR & HardCliff-MC scoring (never used for weight fitting)."""
    def _load(p: Path):
        for h in [None, 0]:
            df = pd.read_csv(p, header=h)
            if len(df) == 30 and df.shape[1] >= 3:
                v = df.iloc[:, 1:3].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                if np.isfinite(v).all():
                    return v
        return None

    parent_out = ROOT.parent / "artifacts/file_generation/ttl=63d/output"
    anchor_specs = [
        ("stage52_hybrid", ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv", 141.0157),
        ("v1_p_half", ROOT / "results/submissions/stage51/v1_purchase_half.csv", 140.9074),
        ("gemini_v1", parent_out / "comp_predict_table.csv", 140.6838),
        ("blend_4fam", parent_out / "most_promising_sep2014_blend.csv", 137.6020),
        ("gemini_v3", parent_out / "comp_predict_table_v3.csv", 137.3736),
        ("stage4_lgbm", ROOT / "results/submissions/stage4/mixed_base_lgbm_leaf12.csv", 136.9298),
        ("gemini_v2", parent_out / "comp_predict_table_v2.csv", 133.7200),
        ("chuanyu_repro", parent_out / "chuanyu_143_5_repro.csv", 127.5714),
        ("itransformer_best", ROOT / "results/submissions/itransformer/best.csv", 125.5343),
        ("stage3_primary", ROOT / "results/submissions/stage3/stage3_primary.csv", 112.4350),
        ("tabpfn_ts", ROOT / "results/submissions/stage61/tabpfn_ts.csv", 112.2319),
        ("stage2_backup", ROOT / "results/submissions/stage2/stage2_backup.csv", 111.9770),
        ("champ_bal_scale", ROOT / "results/submissions/reference/reference_balance_scale.csv", 110.0305),
        ("ci_prreg_best", ROOT / "results/submissions/ci_prreg/best.csv", 104.7471),
        ("chronos2_best", ROOT / "results/submissions/chronos2/best.csv", 99.1412),
    ]
    arrs_list, lbs_list = [], []
    for _, p, lb in anchor_specs:
        if p.exists():
            a = _load(p)
            if a is not None:
                arrs_list.append(a)
                lbs_list.append(lb)
    res = subprocess.run(["git", "show", "origin/feature/softs:results/submissions/softs/best.csv"], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        df_s = pd.read_csv(StringIO(res.stdout), header=None)
        if len(df_s) == 30:
            arrs_list.append(df_s.iloc[:, 1:3].to_numpy(dtype=float))
            lbs_list.append(97.0927)

    arrs = np.asarray(arrs_list)
    lbs = np.asarray(lbs_list)
    ref = arrs[0]
    N = len(lbs)

    X_log = np.array([np.concatenate([np.log(a[:, 0] / ref[:, 0]), np.log(a[:, 1] / ref[:, 1])]) for a in arrs])
    best_mae, best_p = 1e9, (0.3, 0.7)
    for alpha in [0.05, 0.1, 0.3, 1.0, 3.0]:
        for gamma in [0.1, 0.3, 0.7, 1.5, 3.0]:
            errs = [
                abs(KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(X_log[np.arange(N) != j], lbs[np.arange(N) != j]).predict(X_log[j : j + 1])[0] - lbs[j])
                for j in range(N)
            ]
            if np.mean(errs) < best_mae:
                best_mae, best_p = float(np.mean(errs)), (alpha, gamma)
    krr = KernelRidge(alpha=best_p[0], kernel="rbf", gamma=best_p[1]).fit(X_log, lbs)

    def _lin_cliff(pred, truth):
        ep = np.abs(pred[..., 0] / truth[..., 0] - 1.0)
        er = np.abs(pred[..., 1] / truth[..., 1] - 1.0)
        return np.where(ep <= 0.3, (1 - ep / 0.3) * 10, 0).sum(axis=-1) * 0.45 + np.where(er <= 0.3, (1 - er / 0.3) * 10, 0).sum(axis=-1) * 0.55

    rng = np.random.default_rng(2026)
    center = 0.5 * arrs[0] + 0.3 * arrs[min(2, N - 1)] + 0.2 * arrs[min(5, N - 1)]
    truths = center[None] * np.exp(rng.normal(0, 0.16, (15000, 30, 2)) + rng.normal(0, 0.045, (15000, 1, 2)))
    anc_sim = np.array([_lin_cliff(a[None], truths) for a in arrs])
    errs_mc = np.sum(((anc_sim - lbs[:, None]) / 8.0) ** 2, axis=0)
    w_mc = np.exp(-0.5 * (errs_mc - errs_mc.min()))
    w_mc /= w_mc.sum()

    rows = []
    for name, df_p in sep_preds.items():
        arr = df_p[["purchase", "redeem"]].to_numpy(dtype=float)
        tl = np.concatenate([np.log(arr[:, 0] / ref[:, 0]), np.log(arr[:, 1] / ref[:, 1])])
        pk = float(krr.predict(tl[None])[0])
        pmc = float(np.sum(w_mc * _lin_cliff(arr[None], truths)))
        p_mean = float(arr[:, 0].mean() / 1e8)
        r_mean = float(arr[:, 1].mean() / 1e8)
        net = float((arr[:, 0].sum() - arr[:, 1].sum()) / 1e8)
        p_ok = 2.48 <= p_mean <= 2.65
        r_ok = 2.55 <= r_mean <= 2.70
        n_ok = -4.5 <= net <= 1.0
        rows.append(
            {
                "candidate": name,
                "n_anchors": N,
                "rbf_krr_fit": pk,
                "hardcliff_mc_fit": pmc,
                "P_mean_M": p_mean,
                "R_mean_M": r_mean,
                "Net_sum_M": net,
                "P_0908_vs_S52%": (arr[7, 0] / ref[7, 0] - 1.0) * 100,
                "R_0908_vs_S52%": (arr[7, 1] / ref[7, 1] - 1.0) * 100,
                "R_0928_vs_S52%": (arr[27, 1] / ref[27, 1] - 1.0) * 100,
                "R_2930_vs_S52%": (arr[28:30, 1].mean() / ref[28:30, 1].mean() - 1.0) * 100,
                "passes_drift_gate": bool(p_ok and r_ok and n_ok),
            }
        )
    return pd.DataFrame(rows)


def run(raw_dir: Path = RAW, out_dir: Path = OUT, sub_dir: Path = SUB_DIR):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    windows = fold_windows()
    daily_map, sep_map = load_aligned_members()

    cal = build_calendar(pd.Timestamp("2014-01-01"), pd.Timestamp("2014-09-30"))
    cal["report_date"] = pd.to_datetime(cal["report_date"])
    cal = cal.set_index("report_date").sort_index()

    # 1. Target-specific log-residual correlations strictly on <= 2014-07-31 deduplicated dates
    corr_p, corr_r = compute_residual_correlations(daily_map, pd.Timestamp("2014-07-31"))
    corr_p.to_csv(out_dir / "corr_purchase.csv", float_format="%.4f")
    corr_r.to_csv(out_dir / "corr_redeem.csv", float_format="%.4f")

    score_rows, daily_frames = [], []
    sep_preds: dict[str, pd.DataFrame] = {}

    def _record(fold: str, family: str, model: str, dates: pd.DatetimeIndex, pred: pd.DataFrame, truth: pd.DataFrame):
        t_arr = truth.to_numpy(dtype=float)
        p_arr = pred.to_numpy(dtype=float)
        err = np.abs(p_arr / t_arr - 1.0)
        zp = int((err[:, 0] > 0.30).sum())
        zr = int((err[:, 1] > 0.30).sum())
        score_rows.append(
            dict(
                fold=fold,
                family=family,
                model=model,
                purchase_mape=float(err[:, 0].mean()),
                redeem_mape=float(err[:, 1].mean()),
                zero_p_days=zp,
                zero_r_days=zr,
                zero_total_days=zp + zr,
                **summarize_fold(t_arr, p_arr),
            )
        )
        daily_frames.append(pred.join(truth, rsuffix="_actual").assign(fold=fold, model=model))

    # 2. Record all 5 individual base members across 11 folds
    for m in MEMBERS:
        for fold, (family, dates) in windows.items():
            f_df = daily_map[m][daily_map[m]["fold"] == fold].set_index("report_date").reindex(dates)
            pred = f_df[["purchase", "redeem"]].copy()
            truth = f_df[["purchase_actual", "redeem_actual"]].rename(columns={"purchase_actual": "purchase", "redeem_actual": "redeem"})
            _record(fold, family, f"member_{m}", dates, pred, truth)
        sep_preds[f"member_{m}"] = sep_map[m].copy()

    # 3. Learn target-specific regularized convex weights strictly on mature deduplicated dates <= 2014-07-31
    mature_cutoff = pd.Timestamp("2014-07-31")
    mat_p = np.column_stack([
        daily_map[m][daily_map[m]["report_date"] <= mature_cutoff].groupby("report_date")["purchase"].mean().to_numpy()
        for m in MEMBERS
    ])
    mat_r = np.column_stack([
        daily_map[m][daily_map[m]["report_date"] <= mature_cutoff].groupby("report_date")["redeem"].mean().to_numpy()
        for m in MEMBERS
    ])
    act_mat_p = daily_map["stage52_hybrid"][daily_map["stage52_hybrid"]["report_date"] <= mature_cutoff].groupby("report_date")["purchase_actual"].mean().to_numpy()
    act_mat_r = daily_map["stage52_hybrid"][daily_map["stage52_hybrid"]["report_date"] <= mature_cutoff].groupby("report_date")["redeem_actual"].mean().to_numpy()

    w_opt_p = optimize_target_weights(mat_p, act_mat_p, prior_w=W_EQUAL_FAMILY, l2_reg=25.0, family_cap=0.60, ledger_family_cap=0.45)
    w_opt_r = optimize_target_weights(mat_r, act_mat_r, prior_w=W_EQUAL_FAMILY, l2_reg=25.0, family_cap=0.60, ledger_family_cap=0.45)

    weight_policies: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "ens_equal_model": (W_EQUAL_MODEL, W_EQUAL_MODEL),
        "ens_equal_family": (W_EQUAL_FAMILY, W_EQUAL_FAMILY),
        "ens_stage52_anchored": (W_STAGE52_ANCHORED, W_STAGE52_ANCHORED),
        "ens_reg_opt_frozen": (w_opt_p, w_opt_r),
    }

    # Save weights table
    w_rows = []
    for pname, (wp, wr) in weight_policies.items():
        for i, m in enumerate(MEMBERS):
            w_rows.append({"policy": pname, "member": m, "family": FAMILIES[m], "w_purchase": float(wp[i]), "w_redeem": float(wr[i])})
    pd.DataFrame(w_rows).to_csv(out_dir / "weights.csv", index=False, float_format="%.6f")

    ens_daily_store: dict[str, list[pd.DataFrame]] = {k: [] for k in weight_policies}
    for pname, (wp, wr) in weight_policies.items():
        for fold, (family, dates) in windows.items():
            pred, truth = _blend_fold(daily_map, fold, dates, wp, wr)
            _record(fold, family, pname, dates, pred, truth)
            ens_daily_store[pname].append(pred.join(truth, rsuffix="_actual").assign(fold=fold))
        sep_preds[pname] = _blend_sep(sep_map, wp, wr)

    # 4. Strict chronological expanding-origin OOS weight validation (`ens_reg_opt_chrono_oos`)
    chrono_rows, chrono_w_log = [], []
    for fold, (family, dates) in windows.items():
        cutoff = dates[0] - pd.Timedelta(days=1)
        # Strictly use ONLY deduplicated historical OOS dates <= cutoff (from earlier folds)
        sub_p_list, sub_r_list = [], []
        for m in MEMBERS:
            sub = daily_map[m][daily_map[m]["report_date"] <= cutoff].groupby("report_date")[["purchase", "redeem", "purchase_actual", "redeem_actual"]].mean()
            sub_p_list.append(sub["purchase"].to_numpy())
            sub_r_list.append(sub["redeem"].to_numpy())
        n_hist = len(sub_p_list[0])
        if n_hist >= 25:
            act_p_c = daily_map["stage52_hybrid"][daily_map["stage52_hybrid"]["report_date"] <= cutoff].groupby("report_date")["purchase_actual"].mean().to_numpy()
            act_r_c = daily_map["stage52_hybrid"][daily_map["stage52_hybrid"]["report_date"] <= cutoff].groupby("report_date")["redeem_actual"].mean().to_numpy()
            wp_c = optimize_target_weights(np.column_stack(sub_p_list), act_p_c, prior_w=W_EQUAL_FAMILY, l2_reg=25.0, family_cap=0.60, ledger_family_cap=0.45)
            wr_c = optimize_target_weights(np.column_stack(sub_r_list), act_r_c, prior_w=W_EQUAL_FAMILY, l2_reg=25.0, family_cap=0.60, ledger_family_cap=0.45)
        else:
            wp_c, wr_c = W_EQUAL_FAMILY.copy(), W_EQUAL_FAMILY.copy()
        chrono_w_log.append({"fold": fold, "n_hist_days": n_hist, **{f"wp_{m}": float(wp_c[i]) for i, m in enumerate(MEMBERS)}, **{f"wr_{m}": float(wr_c[i]) for i, m in enumerate(MEMBERS)}})
        pred, truth = _blend_fold(daily_map, fold, dates, wp_c, wr_c)
        _record(fold, family, "ens_reg_opt_chrono_oos", dates, pred, truth)
        chrono_rows.append(pred.join(truth, rsuffix="_actual").assign(fold=fold))
    pd.DataFrame(chrono_w_log).to_csv(out_dir / "chrono_oos_weights.csv", index=False, float_format="%.6f")
    sep_preds["ens_reg_opt_chrono_oos"] = sep_preds["ens_reg_opt_frozen"].copy()

    # Select best raw ensemble strictly on <= 2014-07-31 mature windows (using chrono_oos for reg_opt fairness!)
    tmp_m = pd.DataFrame(score_rows)
    dev_all = development_scores(tmp_m, windows, col="cliff")
    raw_ens_candidates = ["ens_equal_model", "ens_equal_family", "ens_stage52_anchored", "ens_reg_opt_chrono_oos"]
    best_raw_ens = str(dev_all.loc[raw_ens_candidates].idxmax())
    print(f"[RAW ENSEMBLE SELECT] {best_raw_ens} (dev={dev_all[best_raw_ens]:.2f})", flush=True)

    # Retrieve daily backtest & Sep forecast of best_raw_ens
    if best_raw_ens == "ens_reg_opt_chrono_oos":
        raw_ens_db = pd.concat(chrono_rows).reset_index()
    else:
        raw_ens_db = pd.concat(ens_daily_store[best_raw_ens]).reset_index()
    raw_ens_sep = sep_preds[best_raw_ens]

    # 5. Generic calendar-category special-day routing ablation on best_raw_ens
    # Calendar-strong reference = 0.70 * stage52_hybrid + 0.30 * stage4_lgbm (both have strong holiday/makeup curves)
    cal_strong_sep = 0.70 * sep_map["stage52_hybrid"] + 0.30 * sep_map["stage4_lgbm"]
    routed_frames = []
    for fold, (family, dates) in windows.items():
        f_raw = raw_ens_db[raw_ens_db["fold"] == fold].set_index("report_date").reindex(dates)
        pred_raw = f_raw[["purchase", "redeem"]].copy()
        truth = f_raw[["purchase_actual", "redeem_actual"]].rename(columns={"purchase_actual": "purchase", "redeem_actual": "redeem"})
        s52_f = daily_map["stage52_hybrid"][daily_map["stage52_hybrid"]["fold"] == fold].set_index("report_date").reindex(dates)[["purchase", "redeem"]]
        s4_f = daily_map["stage4_lgbm"][daily_map["stage4_lgbm"]["fold"] == fold].set_index("report_date").reindex(dates)[["purchase", "redeem"]]
        cal_strong_f = 0.70 * s52_f + 0.30 * s4_f
        pred_rt = _apply_generic_special_routing(pred_raw, cal, cal_strong_f, alpha_hol=0.65, alpha_makeup=0.75)
        _record(fold, family, "ens_special_route", dates, pred_rt, truth)
        routed_frames.append(pred_rt.join(truth, rsuffix="_actual").assign(fold=fold))
    routed_db = pd.concat(routed_frames).reset_index()
    sep_preds["ens_special_route"] = _apply_generic_special_routing(raw_ens_sep, cal, cal_strong_sep, alpha_hol=0.65, alpha_makeup=0.75)

    # 6. Paired ablation of causal Bayes-optimal Hard-Cliff decoders: linear vs exponential (project cliff_points!)
    dec_cfgs = [
        ("ens_bayes_var_linear", raw_ens_db, raw_ens_sep, BayesDecoderConfig(use_bias=False, cliff_type="linear", sigma_shrink=12.0)),
        ("ens_bayes_var_exp", raw_ens_db, raw_ens_sep, BayesDecoderConfig(use_bias=False, cliff_type="exp", sigma_shrink=12.0)),
        ("ens_special_route_bayes_exp", routed_db, sep_preds["ens_special_route"], BayesDecoderConfig(use_bias=False, cliff_type="exp", sigma_shrink=12.0)),
    ]
    for dname, src_db, src_sep, dcfg in dec_cfgs:
        for fold, (family, dates) in windows.items():
            cutoff = dates[0] - pd.Timedelta(days=1)
            f_src = src_db[src_db["fold"] == fold].set_index("report_date").reindex(dates)
            pred_s = f_src[["purchase", "redeem"]].copy()
            truth = f_src[["purchase_actual", "redeem_actual"]].rename(columns={"purchase_actual": "purchase", "redeem_actual": "redeem"})
            # Strictly causal <= cutoff OOS residuals (deduplicated inside fit_causal_bayes_multipliers)
            hist_src = src_db[src_db["report_date"] <= cutoff].copy()
            kp, kr, _ = fit_causal_bayes_multipliers(hist_src, cal, cal.loc[dates], cutoff, dcfg)
            pred_d = pd.DataFrame({"purchase": pred_s["purchase"].to_numpy() * kp, "redeem": pred_s["redeem"].to_numpy() * kr}, index=dates)
            pred_d.index.name = "report_date"
            _record(fold, family, dname, dates, pred_d, truth)

        cutoff_sep = pd.Timestamp("2014-08-31")
        kp_s, kr_s, _ = fit_causal_bayes_multipliers(src_db[src_db["report_date"] <= cutoff_sep], cal, cal.loc[SUBMISSION_DATES], cutoff_sep, dcfg)
        sep_preds[dname] = pd.DataFrame({"purchase": src_sep["purchase"].to_numpy() * kp_s, "redeem": src_sep["redeem"].to_numpy() * kr_s}, index=SUBMISSION_DATES)
        sep_preds[dname].index.name = "report_date"

    # 7. Compile full metrics, summary & paired ablation tables
    all_m = pd.DataFrame(score_rows)
    all_d = pd.concat(daily_frames)
    all_m.to_csv(out_dir / "fold_metrics.csv", index=False, float_format="%.6f")
    all_d.to_csv(out_dir / "daily_backtest.csv", float_format="%.4f")

    summary = all_m.groupby(["model", "family"]).mean(numeric_only=True).unstack("family")
    summary.columns = ["_".join(k) for k in summary.columns]
    summary["selection_cliff"] = development_scores(all_m, windows, col="cliff")
    summary["selection_p_cliff"] = development_scores(all_m, windows, col="purchase_cliff")
    summary["selection_r_cliff"] = development_scores(all_m, windows, col="redeem_cliff")
    summary["total_zero_days_11f"] = all_m.groupby("model")["zero_total_days"].sum()
    summary["mean_p_mape_11f"] = all_m.groupby("model")["purchase_mape"].mean()
    summary["mean_r_mape_11f"] = all_m.groupby("model")["redeem_mape"].mean()
    summary["mean_p_bias_11f"] = all_m.groupby("model")["purchase_bias"].mean()
    summary["mean_r_bias_11f"] = all_m.groupby("model")["redeem_bias"].mean()
    aug_m = all_m.loc[all_m["fold"] == "month_2014-08"].set_index("model")
    aug_w = all_m.loc[all_m["fold"] == "weekly_2014-08-02"].set_index("model")
    summary["aug_month_cliff"] = aug_m["cliff"]
    summary["aug_weekly_cliff"] = aug_w["cliff"]

    # Final selection strictly on mature windows <= 2014-07-31 among valid Stage 7 candidates (excluding in-sample frozen reg_opt)
    stage7_candidates = [
        "ens_equal_model",
        "ens_equal_family",
        "ens_stage52_anchored",
        "ens_reg_opt_chrono_oos",
        "ens_special_route",
        "ens_bayes_var_linear",
        "ens_bayes_var_exp",
        "ens_special_route_bayes_exp",
    ]
    best_stage7 = str(summary.loc[stage7_candidates, "selection_cliff"].idxmax())
    summary["selected"] = summary.index == best_stage7
    summary = summary.sort_values("selection_cliff", ascending=False)
    summary.to_csv(out_dir / "summary.csv", float_format="%.6f")

    # Paired ablation table
    ab_pairs = [
        ("ens_equal_model", "member_stage52_hybrid", "ensemble_vs_s52"),
        ("ens_equal_family", "ens_equal_model", "family_weighting"),
        ("ens_stage52_anchored", "member_stage52_hybrid", "ensemble_vs_s52"),
        ("ens_reg_opt_chrono_oos", "ens_equal_family", "chrono_oos_opt"),
        ("ens_special_route", best_raw_ens, "special_day_routing"),
        ("ens_bayes_var_linear", best_raw_ens, "bayes_linear_decoder"),
        ("ens_bayes_var_exp", best_raw_ens, "bayes_exp_decoder"),
        ("ens_special_route_bayes_exp", "ens_special_route", "bayes_exp_on_routed"),
    ]
    ab_rows = []
    for m, par, grp in ab_pairs:
        ab_rows.append(
            {
                "model": m,
                "parent": par,
                "group": grp,
                "delta_selection_cliff": float(summary.loc[m, "selection_cliff"] - summary.loc[par, "selection_cliff"]),
                "delta_aug_month": float(summary.loc[m, "aug_month_cliff"] - summary.loc[par, "aug_month_cliff"]),
                "delta_month_mean": float(summary.loc[m, "cliff_month"] - summary.loc[par, "cliff_month"]),
                "delta_weekly_mean": float(summary.loc[m, "cliff_weekly"] - summary.loc[par, "cliff_weekly"]),
                "delta_zero_days_11f": int(summary.loc[m, "total_zero_days_11f"] - summary.loc[par, "total_zero_days_11f"]),
            }
        )
    pd.DataFrame(ab_rows).to_csv(out_dir / "ablation.csv", index=False, float_format="%.4f")

    # 8. Write candidate September CSVs & diagnostic 16-anchor audit
    write_submission(sep_preds[best_stage7].reset_index(), sub_dir / "best.csv", raw_dir / "comp_predict_table.csv")
    write_submission(sep_preds["ens_stage52_anchored"].reset_index(), sub_dir / "stage52_anchored.csv", raw_dir / "comp_predict_table.csv")
    write_submission(sep_preds["ens_special_route"].reset_index(), sub_dir / "special_route.csv", raw_dir / "comp_predict_table.csv")
    write_submission(sep_preds["ens_bayes_var_exp"].reset_index(), sub_dir / "bayes_exp.csv", raw_dir / "comp_predict_table.csv")

    sep_comp = pd.DataFrame(index=SUBMISSION_DATES)
    sep_comp.index.name = "report_date"
    for k, df_p in sep_preds.items():
        sep_comp = sep_comp.join(df_p.add_prefix(f"{k}_"))
    sep_comp.to_csv(out_dir / "september_comparison.csv", float_format="%.2f")

    diag_df = run_16anchor_diagnostic(sep_preds)
    diag_df.to_csv(out_dir / "september_diagnostic.csv", index=False, float_format="%.4f")

    best_sha = sha256_file(sub_dir / "best.csv")
    best_cfg = {
        "selected_model": best_stage7,
        "best_raw_ensemble": best_raw_ens,
        "selection_cliff": float(summary.loc[best_stage7, "selection_cliff"]),
        "aug_month_cliff": float(summary.loc[best_stage7, "aug_month_cliff"]),
        "month_mean_cliff": float(summary.loc[best_stage7, "cliff_month"]),
        "weekly_mean_cliff": float(summary.loc[best_stage7, "cliff_weekly"]),
        "total_zero_days_11f": int(summary.loc[best_stage7, "total_zero_days_11f"]),
        "frozen_opt_weights_purchase": {m: round(float(w_opt_p[i]), 4) for i, m in enumerate(MEMBERS)},
        "frozen_opt_weights_redeem": {m: round(float(w_opt_r[i]), 4) for i, m in enumerate(MEMBERS)},
        "submission_sha256": best_sha,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_cfg, indent=2, ensure_ascii=False))
    print(f"[DONE] Stage 7 selected {best_stage7} (sel={best_cfg['selection_cliff']:.2f}, aug={best_cfg['aug_month_cliff']:.2f}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sub-dir", type=Path, default=SUB_DIR)
    args = parser.parse_args()
    run(args.raw, args.out, args.sub_dir)
