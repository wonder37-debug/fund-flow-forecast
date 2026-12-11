"""Compare CP-OLS and CP-Huber on four full natural months using frozen CAHE inputs."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from experiments.chuanyu_reconstructed import load_daily_series_from_eda
from experiments.deep_closeout_evaluation import SEEDS, protected_blend
from experiments.final_deep_evaluation import MECH, PROTECTION
from experiments.stage4 import ROOT, cliff_points, fold_windows
from experiments.verify_cahe import ARCHIVE, PANEL, SUBMISSIONS, verify
from src.features.calendar import build_calendar
from src.models.cahe_purchase_huber import (
    CONFIG, FIT_TOLERANCE, HUBER_K, MAD_FACTOR, MAX_ITERATIONS, predict_purchase_pair,
)
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r
from src.models.chuanyu_reconstructed import P_COL, R_COL

FROZEN = ROOT / "results/metrics"
EDA = ROOT / "results/eda/daily_activity.csv"
MECH_DAILY = FROZEN / "chuanyu_generalization/daily_backtest.csv"
TNE_DAILY = FROZEN / "stage7/daily_backtest.csv"
NEURAL_DAILY = PANEL.with_name("daily.csv")
SHORTLIST = PANEL.with_name("shortlist.csv")
LEDGER = ARCHIVE.parent / "online_submissions.json"
CHAMPION = ARCHIVE / "final_mech1_neural_pair_P10.csv"
MATCH_TOLERANCE = {"rtol": 1e-12, "atol": 1e-5}  # Amounts in cents.


def purchase_ab(ols, huber, inverted, mlp, redeem, protected):
    if not ols.index.is_unique or any(
        not ols.index.equals(series.index) for series in (huber, inverted, mlp, redeem, protected)
    ):
        raise ValueError("Purchase fusion requires aligned, unique dates")
    pair = (inverted + mlp) / 2
    return pd.DataFrame({
        "a_purchase": protected_blend(ols, pair, protected),
        "b_purchase": protected_blend(huber, pair, protected),
        "a_redeem": redeem,
        "b_redeem": redeem,
    })


def compare_fold(actual, a, b, protected):
    if not actual.index.is_unique or any(
        not actual.index.equals(series.index) for series in (a, b, protected)
    ):
        raise ValueError("Fold scoring requires aligned, unique dates")
    frame = pd.DataFrame({"actual": actual, "a": a, "b": b, "protected": protected})
    if not np.isfinite(frame.actual).all() or frame.actual.le(0).any():
        raise ValueError("The purchase proxy requires positive, finite actuals")
    frame["delta_amount"] = frame.b - frame.a
    for label in ("a", "b"):
        estimate = frame[label]
        error = (estimate - frame.actual).abs() / frame.actual
        frame[label + "_relative_error"] = error
        frame[label + "_points"] = np.where(np.isfinite(estimate), cliff_points(error), np.nan)
    frame["delta_points"] = frame.b_points - frame.a_points

    rows = []
    for name, group in [("all", frame), ("ordinary", frame[~protected]),
                        ("protected", frame[protected])]:
        row = {"day_type": name, "days": len(group), "actual_sum": group.actual.sum()}
        for label in ("a", "b"):
            complete = not group.empty and np.isfinite(group[label]).all()
            total = group[label].sum() if complete else np.nan
            row[label + "_sum"] = total
            row[label + "_bias"] = total / row["actual_sum"] - 1 if complete else np.nan
            row[label + "_wape"] = (
                (group[label] - group.actual).abs().sum() / row["actual_sum"] if complete else np.nan
            )
            row[label + "_proxy"] = 30 * group[label + "_points"].mean() if complete else np.nan
        row["delta_proxy"] = row["b_proxy"] - row["a_proxy"]
        row["delta_wape"] = row["b_wape"] - row["a_wape"]
        row["delta_bias"] = row["b_bias"] - row["a_bias"]
        row["max_positive_delta_date"] = None
        row["max_positive_delta_points"] = np.nan
        row["delta_proxy_without_max_day"] = np.nan
        row["contribution_to_month_delta"] = np.nan
        if not group.empty and np.isfinite(group.delta_points).all():
            positive = group.delta_points[group.delta_points.gt(0)]
            maximum = positive.max() if not positive.empty else 0.0
            row["max_positive_delta_date"] = (
                f"{positive.idxmax():%Y-%m-%d}" if not positive.empty else None
            )
            row["max_positive_delta_points"] = maximum
            row["delta_proxy_without_max_day"] = 30 * (group.delta_points.sum() - maximum) / len(group)
            row["contribution_to_month_delta"] = 30 * group.delta_points.sum() / len(frame)
        rows.append(row)
    return frame, rows


def _score_checks(months):
    dev = months.loc[["month_2014-06", "month_2014-07"], "delta_proxy"]
    august = months.loc["month_2014-08"]
    return {
        "no_june_july_regression": bool(dev.ge(0).all()) if dev.notna().all() else None,
        "june_july_mean_at_least_one": bool(dev.mean() >= 1) if dev.notna().all() else None,
        "august_gain_at_least_one": (
            bool(august.delta_proxy >= 1) if pd.notna(august.delta_proxy) else None
        ),
        "august_wape_no_worse": (
            bool(august.delta_wape <= 0) if pd.notna(august.delta_wape) else None
        ),
        "august_positive_without_best_day": (
            bool(august.delta_proxy_without_max_day > 0)
            if pd.notna(august.delta_proxy_without_max_day) else None
        ),
    }


def gate(folds):
    expected = [f"month_2014-{month:02d}" for month in range(5, 9)]
    months = folds.set_index("fold", verify_integrity=True).reindex(expected)
    complete = months.complete_cahe.eq(True)
    fit_eligible = months.fit_eligible.eq(True)
    eligible = complete & fit_eligible
    columns = ["delta_proxy", "delta_wape", "delta_proxy_without_max_day"]
    checks = {
        "full_cahe_all_months": bool(complete.all()),
        "fit_eligible_june_to_august": bool(
            fit_eligible.loc[expected[1:]].all()
        ),
        **_score_checks(months[columns].where(eligible, axis=0)),
    }
    passed = all(value is True for value in checks.values())
    return {"status": "PASS" if passed else "NO-GO", "pass": passed, "checks": checks}


def _model_block(frame, model, fold, columns):
    return frame.loc[frame.model.eq(model) & frame.fold.eq(fold), ["date", *columns]].set_index(
        "date", verify_integrity=True
    )


def _neural_means(raw, archive, choices, fold, dates):
    means = {}
    for choice in choices.itertuples():
        rows = raw.loc[
            raw.stage.eq("confirm") & raw.issue.eq(dates[0]) & raw.config.eq(choice.config)
            & raw.step.eq(choice.step) & raw.seed.isin(SEEDS)
        ]
        by_seed = rows.pivot(index="date", columns="seed", values="purchase").reindex(
            index=dates, columns=SEEDS
        )
        valid = np.isfinite(by_seed).all(axis=1) & by_seed.gt(0).all(axis=1)
        mean = (sum(by_seed[seed] for seed in SEEDS) / len(SEEDS)).where(valid)
        packed = _model_block(archive, choice.family, fold, ["purchase"]).purchase.reindex(dates)
        np.testing.assert_allclose(mean, packed, **MATCH_TOLERANCE)
        means[choice.family] = packed
    return means["inverted"], means["mlp"]


def _frozen_champion():
    verify()
    ledger = json.loads(LEDGER.read_text(encoding="utf8"))
    entry = next(e for e in ledger["submissions"] if e["id"] == ledger["champion_submission_id"])
    if (entry["csv_path"] != CHAMPION.relative_to(ROOT).as_posix()
            or entry["csv_sha256"] != SUBMISSIONS[CHAMPION.name]
            or entry["online"]["score"] != 157.1242):
        raise ValueError("CAHE champion identity does not match the frozen ledger")
    return entry


def run(out):
    if out.exists():
        raise FileExistsError(f"Use a fresh experiment directory: {out}")
    champion = _frozen_champion()
    daily = load_daily_series_from_eda(EDA)
    mech = pd.read_csv(MECH_DAILY, parse_dates=["report_date"]).rename(columns={"report_date": "date"})
    tne = pd.read_csv(TNE_DAILY, parse_dates=["Unnamed: 0"]).rename(columns={"Unnamed: 0": "date"})
    archive = pd.read_csv(PANEL, parse_dates=["date"])
    raw = pd.read_csv(NEURAL_DAILY, parse_dates=["issue", "date"])
    choices = pd.read_csv(SHORTLIST).query("target == 'purchase'")
    calendar = build_calendar("2014-05-01", "2014-08-31").set_index("report_date")
    protected_days = calendar[PROTECTION].any(axis=1)
    rows, blocks = [], []
    for fold, (kind, dates) in fold_windows().items():
        if kind != "month":
            continue
        cutoff = dates[0] - pd.Timedelta(days=1)
        history = daily.loc[:cutoff]
        pair, fit = predict_purchase_pair(history, cutoff=cutoff, pred_dates=dates)
        # Pull the same fold's frozen TNE+WHC and verify its pre-WHC lineage.
        protected = protected_days.loc[dates]
        ref = _model_block(mech, MECH, fold, ["purchase", "purchase_actual", "redeem", "redeem_actual"])
        tne_redeem = _model_block(tne, "member_stage52_hybrid", fold, ["redeem"]).redeem.reindex(dates)
        ref = ref.reindex(dates)
        truth = daily.loc[dates]
        np.testing.assert_array_equal(ref[["purchase_actual", "redeem_actual"]], truth[[P_COL, R_COL]])
        np.testing.assert_allclose(pair.cp_ols, ref.purchase, **MATCH_TOLERANCE)
        redeem = ref.redeem
        whc = apply_causal_weekday_holiday_calibration_r(
            history, cutoff=cutoff, pred_dates=dates, base_redeem_pred=tne_redeem.to_numpy()
        )
        np.testing.assert_allclose(whc, redeem, **MATCH_TOLERANCE)

        inverted, mlp = _neural_means(raw, archive, choices, fold, dates)
        missing = dates[~protected & ~(np.isfinite(inverted) & np.isfinite(mlp))]
        complete = not len(missing) and bool(np.isfinite(redeem).all() and redeem.gt(0).all())
        common = {
            "fold": fold, "cutoff": f"{cutoff:%Y-%m-%d}",
            "start": f"{dates[0]:%Y-%m-%d}", "end": f"{dates[-1]:%Y-%m-%d}",
            "diagnostic": dates[0].month == 5, "complete_cahe": complete,
            "missing_ordinary_neural_dates": " ".join(missing.strftime("%Y-%m-%d")),
            "neural_days": int((np.isfinite(inverted) & np.isfinite(mlp)).sum()),
            "n_samples": fit.n_samples, "n_features": fit.n_features, "ols_centered_rank": fit.ols_rank,
            "huber_centered_rank": fit.rank, "scale": fit.scale, "threshold": HUBER_K * fit.scale,
            "iterations": fit.iterations, "converged": fit.converged, "fit_status": fit.status,
            "fit_eligible": fit.status == "converged",  # Exact fit has no positive robust scale.
            "downweighted_rows": int((fit.weights < 1).sum()) if fit.weights is not None else None,
            "minimum_weight": fit.weights.min() if fit.weights is not None else None,
            "cp_ols_archive_max_abs_delta": (pair.cp_ols - ref.purchase).abs().max(),
        }
        forecasts = {"component": (pair.cp_ols, pair.cp_huber)}
        if complete:
            full = purchase_ab(pair.cp_ols, pair.cp_huber, inverted, mlp, redeem, protected)
            packed = _model_block(archive, "mix_pair", fold, ["purchase"]).purchase
            np.testing.assert_allclose(full.a_purchase.loc[packed.index], packed, **MATCH_TOLERANCE)
            np.testing.assert_array_equal(full.a_redeem, full.b_redeem)
            forecasts["full_cahe"] = (full.a_purchase, full.b_purchase)

        for scope, (a, b) in forecasts.items():
            frame, scores = compare_fold(truth[P_COL], a, b, protected)
            chosen = scope == ("full_cahe" if complete else "component")
            rows.extend({**common, "scope": scope, "primary": chosen, **score} for score in scores)
            details = frame.join(pair).assign(cp_itransformer=inverted, cp_mlp=mlp)
            if scope == "full_cahe":
                details = details.join(full[["a_redeem", "b_redeem"]])
            blocks.append(details.rename_axis("date").reset_index().assign(
                fold=fold, cutoff=common["cutoff"], scope=scope, primary=chosen
            ))
    folds = pd.DataFrame(rows)
    decision = gate(folds[folds.primary & folds.day_type.eq("all")])
    components = folds[folds.scope.eq("component") & folds.day_type.eq("all")].set_index("fold")
    score_columns = ["delta_proxy", "delta_wape", "delta_proxy_without_max_day"]
    valid_components = components[score_columns].where(components.fit_eligible, axis=0)
    decision["component_diagnostics"] = _score_checks(valid_components)
    out.mkdir(parents=True)
    folds.to_csv(out / "folds.csv", index=False, lineterminator="\n")
    pd.concat(blocks, ignore_index=True).to_csv(out / "daily.csv", index=False, lineterminator="\n")
    manifest = {
        "champion": {"path": champion["csv_path"], "sha256": champion["csv_sha256"], "online": 157.1242},
        "inputs": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (EDA, MECH_DAILY, TNE_DAILY, PANEL, NEURAL_DAILY, SHORTLIST, LEDGER)},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "design": {"feature_start": CONFIG.feature_start, "train_start": CONFIG.train_start,
                   "mad_factor": MAD_FACTOR, "huber_k": HUBER_K, "max_iterations": MAX_ITERATIONS,
                   "fitted_value_tolerance_in_scales": FIT_TOLERANCE, "neural_seeds": SEEDS},
        "decision": decision,
    }
    (out / "decision.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
