"""Run chronological backtest, ablations, and September 2014 generation for CAHE Causal v2 & Route A."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cahe_purchase_huber import (
    EDA,
    MECH_DAILY,
    NEURAL_DAILY,
    PANEL,
    PROTECTION,
    ROOT,
    SHORTLIST,
    _model_block,
    _neural_means,
    load_daily_series_from_eda,
    purchase_ab,
)
from experiments.final_deep_evaluation import MECH
from experiments.stage4 import cliff_points, fold_windows
from experiments.verify_cahe import DATES
from experiments.verify_cahe_purchase_huber import CUTOFF as SEP_CUTOFF
from experiments.verify_cahe_purchase_huber import SCORED as CAHE_SEP_CSV
from src.features.calendar import build_calendar
from src.models.cahe_expert_causal import (
    HYBRID_SURGICAL_RULES,
    SURGICAL_P0_RULES,
    SURGICAL_P1_RULES,
    CaheCausalUpgradeConfig,
    apply_causal_ipo_redeem_calibration,
    apply_surgical_expert_rules,
    predict_causal_purchase_huber,
)
from src.models.chuanyu_reconstructed import P_COL, R_COL

SUBMISSION_DIR = ROOT / "results/submissions/cahe_expert_causal"
METRICS_DIR = ROOT / "results/metrics/cahe_expert_causal"


def _score_series(pred: pd.Series, actual: pd.Series) -> dict[str, float]:
    err = (pred - actual).abs() / actual
    pts = 30.0 * cliff_points(err).mean()
    wape = float((pred - actual).abs().sum() / actual.sum())
    bad_days = int((err > 0.30).sum())
    return {"proxy_300": float(pts), "wape": wape, "bad_days": bad_days}


def _score_combined(
    pred_p: pd.Series,
    actual_p: pd.Series,
    pred_r: pd.Series,
    actual_r: pd.Series,
) -> dict[str, float]:
    ps = _score_series(pred_p, actual_p)
    rs = _score_series(pred_r, actual_r)
    return {
        "purchase_proxy_300": ps["proxy_300"],
        "redeem_proxy_300": rs["proxy_300"],
        "combined_proxy_300": 0.45 * ps["proxy_300"] + 0.55 * rs["proxy_300"],
        "purchase_wape": ps["wape"],
        "redeem_wape": rs["wape"],
        "weighted_wape": 0.45 * ps["wape"] + 0.55 * rs["wape"],
        "purchase_bad_days": ps["bad_days"],
        "redeem_bad_days": rs["bad_days"],
    }


def _write_submission(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.loc[:, ["date", "purchase", "redeem"]].copy()
    out["date"] = pd.to_numeric(out["date"]).astype(int)
    out["purchase"] = np.rint(out["purchase"]).astype(np.int64)
    out["redeem"] = np.rint(out["redeem"]).astype(np.int64)
    expected_dates = [int(d.strftime("%Y%m%d")) for d in DATES]
    if out["date"].tolist() != expected_dates:
        raise ValueError(f"Submission {path.name} dates do not match 20140901..20140930")
    if (out["purchase"] < 0).any() or (out["redeem"] < 0).any():
        raise ValueError(f"Submission {path.name} contains negative values")
    payload = out.to_csv(header=False, index=False, lineterminator="\n").encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def run_backtest_ablation(
    daily: pd.DataFrame,
    mech: pd.DataFrame,
    archive: pd.DataFrame,
    raw: pd.DataFrame,
    choices: pd.DataFrame,
    protected_days: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 4-month chronological backtest (2014-05..08) across pure-causal ablations."""
    variants = {
        "cahe_cp_huber_base": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            ridge_alpha=0.0,
            use_causal_ipo_redeem=False,
        ),
        "causal_ipo_only": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
        ),
        "route_b_v1_spillover_ipo": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=True,
            use_payday_10_15_work=False,
            ridge_alpha=0.0,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
        ),
        "huber_ridge_1.5_only": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=False,
            ridge_alpha=1.5,
            use_causal_ipo_redeem=False,
        ),
        "huber_ridge_1.5_payday1015": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=1.5,
            use_causal_ipo_redeem=False,
        ),
        "causal_v2_huber_ridge_ipo": CaheCausalUpgradeConfig(
            use_payday_spillover_next_mon=False,
            use_payday_10_15_work=True,
            ridge_alpha=1.5,
            use_causal_ipo_redeem=True,
            ipo_shrink=0.40,
        ),
    }

    fold_rows: list[dict[str, object]] = []
    for variant_name, cfg in variants.items():
        for fold, (kind, dates) in fold_windows().items():
            if kind != "month":
                continue
            cutoff = dates[0] - pd.Timedelta(days=1)
            pair, fit = predict_causal_purchase_huber(daily, cutoff=cutoff, pred_dates=dates, config=cfg)
            protected = protected_days.loc[dates]
            ref = _model_block(mech, MECH, fold, ["purchase", "redeem"]).reindex(dates)
            inverted, mlp = _neural_means(raw, archive, choices, fold, dates)
            full = purchase_ab(ref.purchase, pair.cp_huber, inverted, mlp, ref.redeem, protected)

            pred_r, ipo_mult, _ = apply_causal_ipo_redeem_calibration(
                full.b_redeem, daily, cutoff=cutoff, config=cfg
            )
            truth = daily.loc[dates]
            metrics = _score_combined(full.b_purchase, truth[P_COL], pred_r, truth[R_COL])
            fold_rows.append({
                "variant": variant_name,
                "fold": fold,
                "cutoff": cutoff.strftime("%Y-%m-%d"),
                "fit_status": fit.status,
                "ipo_multiplier": round(ipo_mult, 4),
                **metrics,
            })

    folds_df = pd.DataFrame(fold_rows)
    ablation_rows: list[dict[str, object]] = []
    for variant_name, grp in folds_df.groupby("variant", sort=False):
        g68 = grp[grp["fold"].isin(["month_2014-06", "month_2014-07", "month_2014-08"])]
        g8 = grp[grp["fold"] == "month_2014-08"].iloc[0]
        ablation_rows.append({
            "variant": variant_name,
            "mean4_purchase_proxy": float(grp["purchase_proxy_300"].mean()),
            "mean4_redeem_proxy": float(grp["redeem_proxy_300"].mean()),
            "mean4_combined_proxy": float(grp["combined_proxy_300"].mean()),
            "mean6_8_purchase_proxy": float(g68["purchase_proxy_300"].mean()),
            "mean6_8_redeem_proxy": float(g68["redeem_proxy_300"].mean()),
            "mean6_8_combined_proxy": float(g68["combined_proxy_300"].mean()),
            "aug_combined_proxy": float(g8["combined_proxy_300"]),
            "mean4_weighted_wape": float(grp["weighted_wape"].mean()),
            "aug_weighted_wape": float(g8["weighted_wape"]),
            "total_bad_days_4m": int(grp["purchase_bad_days"].sum() + grp["redeem_bad_days"].sum()),
        })
    ablation_df = pd.DataFrame(ablation_rows)
    return folds_df, ablation_df


def _build_causal_september(
    daily: pd.DataFrame,
    inverted: pd.Series,
    mlp: pd.Series,
    frozen_redeem: pd.Series,
    sep_protected: pd.Series,
    cfg: CaheCausalUpgradeConfig,
) -> tuple[pd.DataFrame, object, float, list[dict[str, float | str]]]:
    pair, fit = predict_causal_purchase_huber(daily, cutoff=SEP_CUTOFF, pred_dates=DATES, config=cfg)
    if fit.status != "converged":
        raise RuntimeError(f"September Huber fit did not converge: {fit.status}")
    blended = purchase_ab(pair.cp_ols, pair.cp_huber, inverted, mlp, frozen_redeem, sep_protected)
    redeem_cal, ipo_mult, ipo_records = apply_causal_ipo_redeem_calibration(
        blended.b_redeem, daily, cutoff=SEP_CUTOFF, config=cfg
    )
    frame = pd.DataFrame({
        "date": [int(d.strftime("%Y%m%d")) for d in DATES],
        "purchase": np.rint(blended.b_purchase.to_numpy()).astype(np.int64),
        "redeem": np.rint(redeem_cal.to_numpy()).astype(np.int64),
    })
    return frame, fit, ipo_mult, ipo_records


def generate_september_candidates(
    daily: pd.DataFrame,
    archive: pd.DataFrame,
    raw: pd.DataFrame,
    choices: pd.DataFrame,
    *,
    submission_dir: Path = SUBMISSION_DIR,
    metrics_dir: Path = METRICS_DIR,
    reference_v105: Path | None = None,
) -> dict[str, object]:
    """Generate September 2014 CSVs for Pure Causal v2, Pure Causal IPO-only, v1, and Route A."""
    cahe_sep = pd.read_csv(CAHE_SEP_CSV, header=None, names=["date", "purchase", "redeem"])
    cahe_sep["date"] = cahe_sep["date"].astype(int)
    frozen_redeem = pd.Series(cahe_sep["redeem"].to_numpy(dtype=float), index=DATES)

    inverted, mlp = _neural_means(raw, archive, choices, "september", DATES)
    sep_cal = build_calendar(DATES[0], DATES[-1]).set_index("report_date")
    sep_protected = sep_cal[PROTECTION].any(axis=1)

    # 1. Pure Causal v2 (Recommended): Huber-Ridge(1.5) + is_payday_10_15_work + Causal IPO
    cfg_v2 = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=True,
        ridge_alpha=1.5,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
    )
    causal_v2_df, fit_v2, sep_ipo_mult, ipo_records = _build_causal_september(
        daily, inverted, mlp, frozen_redeem, sep_protected, cfg_v2
    )

    # 2. Pure Causal IPO-only: exact CAHE Purchase + Causal IPO Redeem only
    cfg_ipo = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=False,
        use_payday_10_15_work=False,
        ridge_alpha=0.0,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
    )
    causal_ipo_df, _, _, _ = _build_causal_september(
        daily, inverted, mlp, frozen_redeem, sep_protected, cfg_ipo
    )

    # 3. Legacy Route B v1 (kept for reproducibility; scored 157.1092 on Tianchi)
    cfg_b_v1 = CaheCausalUpgradeConfig(
        use_payday_spillover_next_mon=True,
        use_payday_10_15_work=False,
        ridge_alpha=0.0,
        use_causal_ipo_redeem=True,
        ipo_shrink=0.40,
        ipo_cap=1.30,
    )
    route_b_v1_df, _, _, _ = _build_causal_september(
        daily, inverted, mlp, frozen_redeem, sep_protected, cfg_b_v1
    )

    # 4. Route A Manual Surgical (P0 scored 160.8376 on Tianchi) & Hybrid
    route_a_p0_df = apply_surgical_expert_rules(cahe_sep, SURGICAL_P0_RULES, enforce_trap_guard=True)
    route_a_p0_p1_df = apply_surgical_expert_rules(
        cahe_sep, SURGICAL_P0_RULES + SURGICAL_P1_RULES, enforce_trap_guard=True
    )
    route_ab_hybrid_df = apply_surgical_expert_rules(
        route_b_v1_df, HYBRID_SURGICAL_RULES, enforce_trap_guard=True
    )

    candidates = {
        "cahe_causal_v2_huber_ridge_ipo": causal_v2_df,
        "cahe_causal_ipo_only": causal_ipo_df,
        "cahe_causal_upgrade_b": route_b_v1_df,
        "cahe_surgical_p0": route_a_p0_df,
        "cahe_surgical_p0_p1": route_a_p0_p1_df,
        "cahe_causal_plus_surgical": route_ab_hybrid_df,
    }

    sha256_map: dict[str, str] = {}
    for name, frame in candidates.items():
        sha256_map[name] = _write_submission(frame, submission_dir / f"{name}.csv")

    v105_df = None
    if reference_v105 is not None and reference_v105.exists():
        v105_df = pd.read_csv(reference_v105, header=None, names=["date", "purchase", "redeem"])
        v105_df["date"] = v105_df["date"].astype(int)

    cahe_p_int = np.rint(cahe_sep["purchase"]).astype(np.int64)
    cahe_r_int = np.rint(cahe_sep["redeem"]).astype(np.int64)
    comp_rows = []
    for name, frame in [("cahe_cp_huber_champion", cahe_sep), *candidates.items()]:
        p_diff_cahe = (frame["purchase"] - cahe_sep["purchase"]).abs() / cahe_sep["purchase"]
        r_diff_cahe = (frame["redeem"] - cahe_sep["redeem"]).abs() / cahe_sep["redeem"]
        row = {
            "candidate": name,
            "purchase_sum": int(np.rint(frame["purchase"]).sum()),
            "redeem_sum": int(np.rint(frame["redeem"]).sum()),
            "changed_p_days_vs_cahe": int((np.rint(frame["purchase"]).astype(np.int64) != cahe_p_int).sum()),
            "changed_r_days_vs_cahe": int((np.rint(frame["redeem"]).astype(np.int64) != cahe_r_int).sum()),
            "mape_p_vs_cahe_pct": float(p_diff_cahe.mean() * 100),
            "mape_r_vs_cahe_pct": float(r_diff_cahe.mean() * 100),
            "sha256_prefix": sha256_map.get(name, "")[:16],
        }
        if v105_df is not None:
            p_diff_v105 = (frame["purchase"] - v105_df["purchase"]).abs() / v105_df["purchase"]
            r_diff_v105 = (frame["redeem"] - v105_df["redeem"]).abs() / v105_df["redeem"]
            row["mape_p_vs_v105_pct"] = float(p_diff_v105.mean() * 100)
            row["mape_r_vs_v105_pct"] = float(r_diff_v105.mean() * 100)
            row["weighted_mape_vs_v105_pct"] = float((0.45 * p_diff_v105 + 0.55 * r_diff_v105).mean() * 100)
        comp_rows.append(row)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comp_rows).to_csv(metrics_dir / "september_comparison.csv", index=False, lineterminator="\n")

    daily_tbl = pd.DataFrame({
        "date": cahe_sep["date"],
        "cahe_p": cahe_sep["purchase"],
        "cahe_r": cahe_sep["redeem"],
        "causal_v2_p": causal_v2_df["purchase"],
        "causal_v2_r": causal_v2_df["redeem"],
        "causal_ipo_p": causal_ipo_df["purchase"],
        "causal_ipo_r": causal_ipo_df["redeem"],
        "route_b_p": route_b_v1_df["purchase"],
        "route_b_r": route_b_v1_df["redeem"],
        "p0_p": route_a_p0_df["purchase"],
        "p0_r": route_a_p0_df["redeem"],
        "p0_p1_p": route_a_p0_p1_df["purchase"],
        "p0_p1_r": route_a_p0_p1_df["redeem"],
    })
    if v105_df is not None:
        daily_tbl["v105_p"] = v105_df["purchase"]
        daily_tbl["v105_r"] = v105_df["redeem"]
    daily_tbl.to_csv(metrics_dir / "september_daily_diff.csv", index=False, lineterminator="\n")

    return {
        "september_ipo_multiplier": round(sep_ipo_mult, 6),
        "historical_ipo_calibration_records": ipo_records,
        "causal_v2_huber_ridge_iterations": fit_v2.iterations,
        "causal_v2_n_samples": fit_v2.n_samples,
        "causal_v2_n_features": fit_v2.n_features,
        "submissions_sha256": sha256_map,
        "september_comparison": comp_rows,
    }


def main(
    *,
    submission_dir: Path = SUBMISSION_DIR,
    metrics_dir: Path = METRICS_DIR,
    reference_v105: Path | None = None,
) -> dict[str, object]:
    daily = load_daily_series_from_eda(EDA)
    mech = pd.read_csv(MECH_DAILY, parse_dates=["report_date"]).rename(columns={"report_date": "date"})
    archive = pd.read_csv(PANEL, parse_dates=["date"])
    raw = pd.read_csv(NEURAL_DAILY, parse_dates=["issue", "date"])
    choices = pd.read_csv(SHORTLIST).query("target == 'purchase'")
    cal = build_calendar("2014-04-01", "2014-09-30").set_index("report_date")
    protected_days = cal[PROTECTION].any(axis=1)

    folds_df, ablation_df = run_backtest_ablation(daily, mech, archive, raw, choices, protected_days)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(metrics_dir / "backtest_folds.csv", index=False, lineterminator="\n")
    ablation_df.to_csv(metrics_dir / "feature_ablation.csv", index=False, lineterminator="\n")

    sep_summary = generate_september_candidates(
        daily,
        archive,
        raw,
        choices,
        submission_dir=submission_dir,
        metrics_dir=metrics_dir,
        reference_v105=reference_v105,
    )
    summary = {
        "backtest_ablation": ablation_df.to_dict(orient="records"),
        **sep_summary,
    }
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-dir", type=Path, default=SUBMISSION_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--reference-v105", type=Path, default=None)
    args = parser.parse_args()
    res = main(
        submission_dir=args.submission_dir,
        metrics_dir=args.metrics_dir,
        reference_v105=args.reference_v105,
    )
    print(json.dumps(res, indent=2))
