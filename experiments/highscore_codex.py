"""Run the external high-score study against archival CAHE forecasts."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels

from sklearn.ensemble import GradientBoostingRegressor

from experiments.cahe_purchase_huber import CHAMPION, EDA, MECH, MECH_DAILY, PANEL, PROTECTION
from experiments.chuanyu_reconstructed import load_daily_series_from_eda
from experiments.stage4 import ROOT, WEIGHTS, cliff_points
from experiments.verify_cahe import ARCHIVE, DATES, SUBMISSIONS
from experiments.verify_cahe_purchase_huber import SCORED, SCORED_SHA256
from src.features.calendar import CONFIG as HOLIDAY_CONFIG, build_calendar
from src.models.cahe_purchase_huber import CONFIG as CP_CONFIG, predict_purchase_pair
from src.models.chuanyu_reconstructed import P_COL, R_COL, prepare_chuanyu_window
from src.models.highscore_champion import active_cohorts, project_exposure, stl_forecast
from src.models.highscore_codex import (
    arima_forecast, calendar_columns, calendar_design, compact_columns, holt_winters,
    local_level_with_calendar, regress, select_groups,
)

CONFIG = ROOT / "configs/highscore_codex.json"
TARGETS = {"purchase": P_COL, "redeem": R_COL}
PAIR = "mix_pair"
MODEL_FILE = ROOT / "src/models/highscore_codex.py"
RUNNER_FILE = Path(__file__).resolve()
STL_FILE = ROOT / "src/models/highscore_champion.py"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_components(path, daily, threshold):
    """Aggregate transaction components without learning a user or amount threshold."""
    raw_columns = ["user_id", "report_date", P_COL, R_COL, "direct_purchase_amt", "consume_amt",
                   "purchase_bank_amt", "tftocard_amt", "transfer_amt"]
    accum, active = [], []
    for chunk in pd.read_csv(path, usecols=raw_columns, dtype={"report_date": str}, chunksize=250_000):
        amounts = chunk.drop(columns=["user_id", "report_date"])
        if amounts[[P_COL, R_COL]].isna().any().any() or (amounts.fillna(0) < 0).any().any():
            raise ValueError("Unexpected missing target or negative amount in the raw ledger")
        # Exclude passive interest-only rows from counting active users. Those
        # amounts still contribute to daily totals and to the grouped reconstruction.
        ledger = chunk[["user_id", "report_date", P_COL, R_COL]].copy()
        ledger["report_date"] = ledger.report_date.astype("int32")
        ledger["active"] = amounts.direct_purchase_amt.gt(0) | amounts[R_COL].gt(0)
        active.append(ledger)
        daily_parts = chunk[["report_date", P_COL, R_COL, "transfer_amt"]].copy()
        for target, component, bank in (
            (P_COL, "direct_purchase_amt", "purchase_bank_amt"),
            (R_COL, "consume_amt", "tftocard_amt"),
        ):
            daily_parts[f"{target}_component"] = amounts[component].fillna(0)
            daily_parts[f"{target}_large"] = amounts[target].where(amounts[target].ge(threshold), 0)
            daily_parts[f"{target}_bank"] = amounts[bank].fillna(0)
        accum.append(daily_parts.groupby("report_date", sort=True).sum())
    parts = pd.concat(accum).groupby(level=0).sum()
    parts.index = pd.to_datetime(parts.index, format="%Y%m%d")
    pd.testing.assert_frame_equal(parts[list(TARGETS.values())], daily, check_dtype=False, check_names=False)
    for target in TARGETS.values():
        for split in ("component", "large", "bank"):
            field = f"{target}_{split}"
            parts[f"{field}_rest"] = parts[target] - parts[field]
            if parts[f"{field}_rest"].lt(0).any():
                raise ValueError(f"Daily target is smaller than its {split} component")
    pd.testing.assert_series_equal(parts[f"{R_COL}_component_rest"], parts.transfer_amt,
                                   check_names=False, check_dtype=False)
    return parts, pd.concat(active, ignore_index=True)


def paper_calendar(x, calendar):
    # Table 6 uses feature groups 1, 2, 4 and 5. The paper leaves their encoding open.
    result = x[calendar_columns(["holiday"])].copy()
    months = x.index.month
    result["middle_four_months"] = (months >= 5) & (months <= 8)
    result["last_four_months"] = months >= 9
    # Holiday ordinal is computed from the published span, including its first day.
    marked = calendar.is_holiday
    ordinal = marked.groupby((~marked).cumsum()).cumsum().reindex(x.index)
    result["holiday_ordinal"] = ordinal
    return result.astype(float)


def predict_standalone(history, dates, calendar, components, cohorts, config):
    """The caller supplies past-only data. Every model sees the same known calendar."""
    cutoff = dates[0] - pd.Timedelta(days=1)
    if (history.empty or history.index[-1] != cutoff or history.index.max() >= dates[0]
            or not history.index.equals(pd.date_range(history.index[0], cutoff))):
        raise ValueError("History must be consecutive and end immediately before the forecast")
    options = config["options"]
    design = calendar_design(calendar)
    future = design.loc[dates]
    matched = history.loc[config["matched_start"]:]
    stable = history.loc[config["paper_start"]:]
    train_x = design.loc[matched.index]
    stable_x = design.loc[stable.index]
    protected = calendar[PROTECTION].any(axis=1)
    cp_train, cp_future = prepare_chuanyu_window(history, cutoff=cutoff, pred_dates=dates, config=CP_CONFIG)
    forecasts = {}
    fits, outliers = [], []

    for target, col in TARGETS.items():
        y = matched[col]

        def add(model, values, info):
            values = np.full(len(dates), np.nan) if values is None else np.asarray(values, float)
            negative = int((values <= 0).sum())
            fits.append({"cutoff": str(cutoff.date()), "target": target, "model": model,
                         "nonpositive_predictions": negative, **info})
            forecasts.setdefault(model, pd.DataFrame(index=dates))[target] = np.maximum(values, 1)

        def linear(model, x, f, response, method, *, detail=None):
            protect = protected.loc[x.index]
            fit = regress(x, f, response, method, protect=protect, options=options)
            ess = fit.weights.sum()**2 / (fit.weights @ fit.weights)
            info = {"status": fit.status, "train_start": str(x.index[0].date()), "n": len(x),
                    "p": x.shape[1], "rank_before": fit.rank_before, "rank_after": fit.rank_after,
                    "condition": fit.condition, "mad_scale": fit.scale, "iterations": fit.iterations,
                    "n_nonzero": int(np.count_nonzero(fit.weights)), "effective_n": float(ess),
                    "columns": list(x.columns), **(detail or {})}
            flagged = fit.diagnostics[fit.diagnostics.flagged].copy()
            if not flagged.empty:
                cal = calendar.loc[flagged.index]
                flagged["amount_cents"] = response.loc[flagged.index]
                fields = ["weekday", "is_weekend", "is_workday", "is_holiday", "holiday", "is_makeup_workday",
                          "is_pre_holiday", "is_post_holiday", "shopping_event"]
                flagged = flagged.join(cal[fields])
                flagged["day_of_month"] = flagged.index.day
                flagged["days_to_month_end"] = flagged.index.days_in_month - flagged.index.day
                flagged["action"] = np.select(
                    [flagged.protected_from_exclusion, flagged.weight.eq(0), flagged.weight.lt(1 - 1e-12),
                     flagged.weight.gt(1 + 1e-12)],
                    ["calendar_protected", "removed_or_zero_weight", "downweighted", "upweighted"],
                    default="diagnosed_only")
                flagged = flagged.assign(reason=method, model=model, target=target, cutoff=cutoff,
                                         rank_before=fit.rank_before, rank_after=fit.rank_after,
                                         n_before=len(x), n_nonzero=info["n_nonzero"], effective_n=ess)
                outliers.append(flagged.rename_axis("date").reset_index())
            add(model, fit.future, info)
            return fit

        for label, groups in config["calendar_variants"].items():
            columns = calendar_columns(groups)
            linear(label, train_x[columns], future[columns], y, "ols")

        core = calendar_columns(["holiday", "work", "month"])
        compact = compact_columns(train_x[core])
        cal_fits = {}
        for method in config["methods_calendar"]:
            cal_fits[method] = linear(f"cal_{method}", train_x[core], future[core], y, method)
        linear("cal_compact", train_x[compact], future[compact], y, "ols",
               detail={"removed_redundant": [column for column in core if column not in compact]})

        for method in ("ols", "mad_guard", "tukey"):
            keep, windows, score = select_groups(train_x, y, protected.loc[y.index], method=method,
                                                score=cliff_points, options=options)
            columns = compact_columns(train_x[calendar_columns(keep)])
            linear(f"select_{method}", train_x[columns], future[columns], y, method,
                   detail={"selected_groups": keep, "inner_windows": windows, "inner_proxy": score})

        cp_columns = list(CP_CONFIG.purchase_features if target == "purchase" else CP_CONFIG.redeem_features)
        for method in config["methods_cp"]:
            linear(f"cp_{method}", cp_train[cp_columns], cp_future[cp_columns], y, method)
        add("robust_pool", np.mean([cal_fits[m].future for m in ("ols", "huber", "mad_guard", "tukey")], axis=0),
            {"status": "ok", "members": ["cal_ols", "cal_huber", "cal_mad_guard", "cal_tukey"]})

        def time_series(model, response, orders, **kwargs):
            prediction, info = arima_forecast(response, len(dates), orders,
                                              maxiter=config["sarimax_maxiter"], **kwargs)
            add(model, prediction, {**info, "train_start": str(response.index[0].date()), "n": len(response)})
            return prediction

        time_series("arima", y, config["arima_orders"])
        time_series("arimax", y, config["arima_orders"], x=train_x[compact], future_x=future[compact])
        time_series("seasonal_sarimax", y, config["seasonal_orders"], seasonal=(1, 0, 1, 7),
                    x=train_x[compact], future_x=future[compact])
        time_series("weekly_sarima", y, config["seasonal_orders"], seasonal=(1, 0, 1, 7))
        sql_columns = calendar_columns([])
        time_series("peizhe_d2_weekly", y, config["peizhe_orders"], seasonal=(1, 0, 0, 7),
                    x=train_x[sql_columns], future_x=future[sql_columns])

        for method in ("ols", "huber"):
            fit = cal_fits[method]
            residual = y - fit.fitted
            correction, info = arima_forecast(residual, len(dates), config["error_orders"],
                                             maxiter=config["sarimax_maxiter"])
            model = {"ols": "calendar_arima_errors", "huber": "robust_arima_errors"}[method]
            add(model, None if correction is None else fit.future + correction, info)

        hw, info = holt_winters(np.log(y), len(dates), damped=False)
        add("holt_winters", np.exp(hw) if info["status"] == "ok" else None,
            {**info, "scale": "log", "back_transform": "exp"})
        smoothed, info = holt_winters(y - cal_fits["ols"].fitted, len(dates), use_season=False)
        add("hw_regression", cal_fits["ols"].future + smoothed if info["status"] == "ok" else None, info)
        mix = 0.5 * (forecasts["holt_winters"][target] + forecasts["arimax"][target])
        add("peizhe_hw_mix", mix, {"status": "ok" if mix.notna().all() else "missing_member",
                                   "members": ["holt_winters", "arimax"]})

        paper_train = paper_calendar(stable_x, calendar)
        paper_future = paper_calendar(future, calendar)
        linear("paper_calendar", paper_train, paper_future, stable[col], "ols")
        time_series("paper_arima", stable[col], [config["paper_orders"][target]])
        gbdt = GradientBoostingRegressor(**config["paper_gbdt"]).fit(paper_train, stable[col])
        add("paper_gbdt", gbdt.predict(paper_future), {"status": "ok", "columns": list(paper_train)})
        for model, columns in (("calendar_local_level", compact), ("weekly_local_level", calendar_columns([]))):
            forecast, info = local_level_with_calendar(train_x[columns], future[columns], y,
                                                       protected.loc[y.index], options=options)
            add(model, forecast, info)

        for name, split in (("components", "component"), ("transaction_size", "large"), ("bank_channel", "bank")):
            first = f"{col}_{split}"
            subcolumns = calendar_columns(["holiday", "work", "month"])
            season_dates = matched.index[-84:]
            parts = []
            for component in (first, f"{first}_rest"):
                values = components.loc[season_dates, component].astype(float)
                forecast, info = local_level_with_calendar(
                    design.loc[season_dates, subcolumns], future[subcolumns], values,
                    protected.loc[season_dates], options=options)
                parts.append(np.maximum(forecast, 0))
                fits.append({"cutoff": str(cutoff.date()), "target": target, "model": name,
                             "component": component, "mean_cents": float(values.mean()),
                             "train_start": str(season_dates[0].date()), **info})
            add(name, sum(parts), {"status": "ok", "components": [first, f"{first}_rest"]})

        # The champion's score-based monthly correction has no causal replay.
        stl_options = config["champion_stl"]
        stl_train = history.loc[config["paper_start"]:, col]
        recent_groups = ["previous_month", "recent"]
        for level_mode in recent_groups:
            prediction, info = stl_forecast(stl_train, dates, calendar,
                                            matched_start=config["matched_start"],
                                            weekly_days=stl_options["weekly_days"],
                                            level_days=stl_options["level_days"], level_mode=level_mode)
            add(f"champion_stl_{level_mode}", prediction, info)

        if target == "purchase":
            split_prediction = forecasts["champion_stl_previous_month"][target].to_numpy()
        else:
            stl_dates = stl_train.index
            split_predictions = []
            for part in (f"{col}_component", "transfer_amt"):
                prediction, info = stl_forecast(components.loc[stl_dates, part], dates, calendar,
                                                matched_start=config["matched_start"],
                                                weekly_days=stl_options["weekly_days"],
                                                level_days=stl_options["level_days"],
                                                level_mode="previous_month")
                split_predictions.append(prediction)
                fits.append({"cutoff": str(cutoff.date()), "target": target, "model": "champion_stl_split",
                             "component": part, **info})
            split_prediction = sum(split_predictions)
        add("champion_stl_split", split_prediction, {"status": "ok", "split_redemption": True})

        grouped = []
        for large, cohort in cohorts.items():
            cohort = cohort.loc[config["paper_start"]:]
            exposure = cohort.exposure
            per_user = cohort[col].div(exposure.where(exposure.gt(0)))
            prediction, info = stl_forecast(per_user, dates, calendar, matched_start=config["matched_start"],
                                            weekly_days=stl_options["weekly_days"],
                                            level_days=stl_options["level_days"], level_mode="previous_month")
            future_exposure = project_exposure(exposure, len(dates), stl_options["exposure_days"])
            grouped.append(prediction * future_exposure)
            fits.append({"cutoff": str(cutoff.date()), "target": target, "model": "champion_stl_groups",
                         "large_user": large, "last_exposure": int(exposure.iloc[-1]),
                         "last_forecast_exposure": float(future_exposure[-1]), **info})
        add("champion_stl_groups", sum(grouped), {"status": "ok",
                                               "max_redeem_threshold_cents": stl_options["cohort_threshold"]})

        wangfin = history.loc["2014-02-01":, col]
        if target == "purchase":
            time_series("wangfin_arma", wangfin, [(8, 0, 0)])
        else:
            arma_parts, arma_details = [], []
            for part, order in ((f"{col}_component", (8, 0, 0)), ("transfer_amt", (7, 0, 0))):
                prediction, info = arima_forecast(components.loc[wangfin.index, part], len(dates), [order])
                if prediction is not None:
                    arma_parts.append(prediction)
                arma_details.append({"part": part, **info})
            add("wangfin_arma", sum(arma_parts) if len(arma_parts) == 2 else None,
                {"status": "ok" if len(arma_parts) == 2 else "missing_component", "fits": arma_details})

        if target == "purchase":
            pair, _ = predict_purchase_pair(history, cutoff=cutoff, pred_dates=dates)
            # Confirm that scaling the response in the generic fit leaves CP predictions intact.
            for method in ("ols", "huber"):
                np.testing.assert_allclose(forecasts[f"cp_{method}"][target], pair[f"cp_{method}"],
                                           rtol=1e-8, atol=0.25)

    return forecasts, fits, outliers


def frozen_columns(path):
    payload = [line.split(b",") for line in path.read_bytes().splitlines()]
    expected = [date.encode("ascii") for date in DATES.strftime("%Y%m%d")]
    if any(len(line) != 3 for line in payload) or [line[0] for line in payload] != expected:
        raise ValueError(f"Invalid frozen submission: {path}")
    values = np.asarray([row[1:] for row in payload], float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"Invalid frozen prediction: {path}")
    return payload, pd.DataFrame(values, index=DATES, columns=TARGETS)


def frozen_references(standalone, dates, calendar, truth, panel, mech, scored, champion):
    if dates[0] == DATES[0]:
        return {"cahe": champion, "cahe_cp_huber": scored}
    fold = f"month_{dates[0]:%Y-%m}"
    fields = ["purchase_actual", "redeem_actual"]
    ref = mech.loc[(MECH, fold)].reindex(dates)
    np.testing.assert_array_equal(ref[fields].to_numpy(), truth.to_numpy())
    cahe_archive = panel.loc[(PAIR, fold)].reindex(dates).purchase
    protected = calendar.loc[dates, PROTECTION].any(axis=1)
    ols, huber = (standalone[f"cp_{m}"].purchase for m in ("ols", "huber"))
    np.testing.assert_allclose(ols, ref.purchase, rtol=1e-8, atol=.25)
    cahe = pd.DataFrame({"purchase": cahe_archive.where(~protected, ols), "redeem": ref.redeem})
    huber_purchase = cahe.purchase + (huber - ols) * np.where(protected, 1.0, .90)
    return {"cahe": cahe, "cahe_cp_huber": cahe.assign(purchase=huber_purchase)}


def date_types(calendar):
    dates = calendar.index
    return pd.DataFrame({
        "calendar_type": np.select(
            [calendar.is_holiday, calendar.is_makeup_workday, calendar.is_pre_holiday,
             calendar.is_post_holiday, calendar.is_regular_weekend],
            ["holiday", "makeup_workday", "pre_holiday", "post_holiday", "regular_weekend"],
            default="regular_workday"),
        "month_phase": np.select([dates.day <= 3, dates.day >= dates.days_in_month - 2],
                                 ["month_start", "month_end"], default="midmonth"),
        "weekday": dates.day_name(),
    }, index=dates)


def score_block(pred, truth, baseline):
    p, y, b = (frame.to_numpy() for frame in (pred, truth, baseline))
    row = {"n": len(pred), "n_complete": int(np.isfinite(p).all(axis=1).sum())}
    with np.errstate(invalid="ignore"):
        for i, target in enumerate(TARGETS):
            forecast, actual, ref = p[:, i], y[:, i], b[:, i]
            error = np.abs(forecast - actual) / actual
            complete = np.isfinite(forecast).all()
            row.update({f"{target}_{name}": value for name, value in {
                "proxy": 30 * cliff_points(error).mean() if complete else np.nan,
                "mape": error.mean(),
                "wape": np.abs(forecast - actual).sum() / actual.sum(),
                "bias": forecast.sum() / actual.sum() - 1,
                "bad_day": (error > .30).mean() if complete else np.nan,
                "delta_total": forecast.sum() / ref.sum() - 1,
                "shape_l1": np.abs(forecast / forecast.sum() - ref / ref.sum()).sum() / 2,
            }.items()})
        error = np.abs(p - y) / y
        points = np.where(np.isfinite(p), cliff_points(error), np.nan)
        row["weighted_proxy"] = 30 * float((points @ WEIGHTS).mean())
        row["weighted_linear_proxy"] = 30 * float((10 * np.maximum(1 - error / .30, 0) @ WEIGHTS).mean())
        row["weighted_mape"] = float(error.mean(axis=0) @ WEIGHTS)
        row["weighted_wape"] = float((np.abs(p - y).sum(axis=0) / y.sum(axis=0)) @ WEIGHTS)
        row["weighted_bad_day"] = float((error > .30).mean(axis=0) @ WEIGHTS) if np.isfinite(p).all() else np.nan
        basepoints = np.where(np.isfinite(b), cliff_points(np.abs(b - y) / y), np.nan)
        delta = (points - basepoints) @ WEIGHTS
        if np.isfinite(delta).all():
            best = int(np.argmax(delta))
            lift = max(float(delta[best]), 0)
            row.update(delta_proxy=float(30 * delta.mean()),
                       delta_without_best=float(30 * (delta.sum() - lift) / len(delta)),
                       best_day=str(pred.index[best].date()) if lift else "",
                       best_day_points=lift)
    return row


def day_block(pred, truth, baseline, types):
    err = (pred - truth).abs() / truth
    point = pd.DataFrame(cliff_points(err), index=pred.index, columns=pred.columns).where(pred.notna())
    for target in TARGETS:
        base_error = (baseline[target] - truth[target]).abs() / truth[target]
        types[f"{target}_actual"] = truth[target]
        types[f"{target}_pred"] = pred[target]
        types[f"{target}_relative_error"] = err[target]
        types[f"{target}_points"] = point[target]
        types[f"{target}_base"] = baseline[target]
        base_points = pd.Series(cliff_points(base_error), index=pred.index).where(baseline[target].notna())
        types[f"{target}_points_delta"] = point[target] - base_points
    types["weighted_points"] = point.to_numpy() @ WEIGHTS
    return types.rename_axis("date").reset_index()


def transferred(standalone, base, calendar, config):
    predictions = {}
    parms = {}
    protection = calendar.loc[base.index, PROTECTION].any(axis=1)
    cp = standalone["cp_huber"].purchase
    for family, models in config["candidate_families"].items():
        for model in models:
            for target in TARGETS:
                alternative = standalone[model][target]
                variants = {
                    f"blend{int(weight * 100)}": (1 - weight) * base[target] + weight * alternative
                    for weight in config["blend_weights"]
                }
                if target == "purchase" and family == "robust_influence" and model.startswith("cp_"):
                    variants["replace_cp"] = base.purchase + (alternative - cp) * np.where(protection, 1, .90)
                for mode, value in variants.items():
                    variant = f"{target}__{model}__{mode}"
                    predictions[variant] = base.assign(**{target: value.clip(lower=1)})
                    parms[variant] = {"target": target, "upstream": model, "family": family, "transfer": mode}
    return predictions, parms


def select_candidates(folds, metadata, count):
    table = folds.loc[folds.horizon.eq("fixed30")].set_index(["model", "fold"])
    base = table.xs("cahe_cp_huber").sort_index()
    rows = []
    for name, spec in metadata.items():
        data = table.xs(name).sort_index()
        if len(data) != len(base) or data.weighted_proxy.isna().any():
            continue
        delta = data.delta_proxy
        # May is a short-window stress test. June/July give the ranking mean; August
        # contributes a bounded penalty, so a small August loss alone never excludes.
        dev = delta.iloc[1:-1]
        last = delta.iloc[-1]
        drop = data.delta_without_best
        linear = data.weighted_linear_proxy - base.weighted_linear_proxy
        rank = dev.mean() + .35 * min(last, 0) + .25 * min(drop.iloc[1:].mean(), 0)
        target = spec["target"]
        target_delta = data[f"{target}_proxy"] - base[f"{target}_proxy"]
        rows.append({"model": name, **spec, "rank_score": rank, "all_mean_delta": delta.mean(),
                     "dev_mean_delta": dev.mean(), "aug_delta": last, "min_delta": delta.min(),
                     "delta_std": delta.std(), "win_folds": int(delta.gt(0).sum()),
                     "mean_ex_best": drop.mean(), "aug_ex_best": drop.iloc[-1],
                     "linear_delta_mean": linear.mean(), "target_mean_delta": target_delta.mean(),
                     "mean_wape_delta": (data.weighted_wape - base.weighted_wape).mean(),
                     "mean_bad_day_delta": (data.weighted_bad_day - base.weighted_bad_day).mean(),
                     **{f"delta_{fold}": value for fold, value in delta.items()}})
    order = pd.DataFrame(rows).sort_values(
        ["rank_score", "all_mean_delta", "model"], ascending=[False, False, True])
    # Choose at most one transfer per mechanism and keep weaker options visible in the ranking.
    shortlist = order.drop_duplicates("family").head(count).copy()
    order["selected"] = order.model.isin(shortlist.model)
    return order, shortlist


def submission_payload(frozen, prediction, target):
    column = 1 if target == "purchase" else 2
    if not prediction.index.equals(DATES) or not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("Candidate must provide 30 finite positive September forecasts")
    rows = [line.copy() for line in frozen]
    for fields, amount in zip(rows, prediction, strict=True):
        fields[column] = str(int(np.rint(amount))).encode("ascii")
    return b"\n".join(b",".join(fields) for fields in rows) + b"\n"


def run(path, raw, out, submissions):
    if out.exists() or submissions.exists():
        raise FileExistsError("Use fresh experiment and submission directories")
    config = json.loads(path.read_text(encoding="utf8"))
    if config["horizon"] != 30 or pd.Timestamp(config["submission_start"]) != DATES[0]:
        raise ValueError("This experiment scores fixed 30-day windows and forecasts archived September dates")
    daily = load_daily_series_from_eda(EDA)
    parts, ledger = raw_components(raw, daily, config["large_transaction_cents"])
    calendar = build_calendar(daily.index[0], DATES[-1]).set_index("report_date")
    types = date_types(calendar)
    panel = pd.read_csv(PANEL, parse_dates=["date"]).set_index(["model", "fold", "date"]).sort_index()
    mech = pd.read_csv(MECH_DAILY, parse_dates=["report_date"]).set_index(["model", "fold", "report_date"]).sort_index()
    if digest(SCORED) != SCORED_SHA256 or digest(CHAMPION) != SUBMISSIONS[CHAMPION.name]:
        raise ValueError("Frozen baseline hash mismatch")
    raw_scored, scored = frozen_columns(SCORED)
    raw_champion, champion = frozen_columns(CHAMPION)
    if [row[2] for row in raw_scored] != [row[2] for row in raw_champion]:
        raise ValueError("The two archived forecasts must have identical redemption fields")

    daily_rows, folds, date_rows, fits, outliers = [], [], [], [], []
    for start in pd.to_datetime([*config["fold_starts"], config["submission_start"]]):
        cutoff = start - pd.Timedelta(days=1)
        print(f"{start:%Y-%m} | cutoff={cutoff.date()}", flush=True)
        dates = pd.date_range(start, start + pd.offsets.MonthEnd(), freq="D")
        cohorts = active_cohorts(ledger, cutoff, config["champion_stl"]["cohort_threshold"], (P_COL, R_COL))
        pd.testing.assert_frame_equal(cohorts[False][[P_COL, R_COL]] + cohorts[True][[P_COL, R_COL]],
                                      daily.loc[:cutoff], check_dtype=False, check_names=False,
                                      check_freq=False, check_exact=True)
        standalone, fit, alerts = predict_standalone(
            daily.loc[:cutoff], dates, calendar, parts.loc[:cutoff], cohorts, config)
        fits.extend(fit)
        outliers.extend(alerts)
        truth = daily.reindex(dates).rename(columns={value: key for key, value in TARGETS.items()})
        references = frozen_references(standalone, dates, calendar, truth, panel, mech, scored, champion)
        base = references["cahe_cp_huber"]
        blend, meta = transferred(standalone, base, calendar, config)
        if start == DATES[0]:
            september, sep_standalone, sep_meta = blend, standalone, meta
            continue
        for name, prediction in (standalone | references | blend).items():
            common = {"fold": str(start.date())[:7], "cutoff": str(cutoff.date()), "model": name}
            daily_rows.append(day_block(prediction, truth, base, types.loc[dates].copy()).assign(**common))
            for mode, window in {"fixed30": dates[:30], "month": dates}.items():
                slices = prediction.loc[window], truth.loc[window], base.loc[window]
                folds.append({**common, "horizon": mode, **score_block(*slices)})
                if mode == "fixed30":
                    for column in types:
                        for label, group in types.loc[window].groupby(column):
                            subset = tuple(frame.loc[group.index] for frame in slices)
                            date_rows.append({**common, "group_type": column, "group": label, **score_block(*subset)})

    fold_metrics = pd.DataFrame(folds)
    # Failed September optimizer runs remain in the fit log and cannot be exported.
    eligible = {name: spec for name, spec in sep_meta.items() if september[name].notna().all().all()}
    ranking, shortlist = select_candidates(fold_metrics, eligible, config["candidate_count"])
    out.mkdir(parents=True)
    submissions.mkdir(parents=True)
    provenance, profiles, september_daily = [], [], []
    for rec in shortlist.to_dict(orient="records"):
        name, target = rec["model"], rec["target"]
        pred = september[name]
        payload = submission_payload(raw_scored, pred[target], target)
        filename = submissions / f"{name}.csv"
        filename.write_bytes(payload)
        _, exported = frozen_columns(filename)
        base_target, forecast = scored[target], exported[target]
        scale_shift = forecast.sum() / base_target.sum() - 1
        daily_change = forecast / base_target - 1
        shape_l1 = (forecast / forecast.sum() - base_target / base_target.sum()).abs().sum() / 2
        september_daily.append(exported.add_suffix("_export").join(scored.add_suffix("_base")).join(
            sep_standalone[rec["upstream"]].add_suffix("_standalone")).join(types.loc[DATES]).assign(
                model=name, target=target, relative_change=daily_change).rename_axis("date").reset_index())
        profiles.append({"model": name, "target": target, "baseline_total_cents": base_target.sum(),
                         "new_total_cents": forecast.sum(), "total_ratio_change": scale_shift,
                         "shape_l1": shape_l1, "daily_min": daily_change.min(), "daily_max": daily_change.max()})
        provenance.append({**rec, "path": str(filename.name), "sha256": digest(filename),
                           "september_total_ratio_change": float(scale_shift), "september_shape_l1": float(shape_l1),
                           "other_target_identical_fields": 30, "online_score": None})
        print(f"{filename.name} | rank={rec['rank_score']:.3f} | aug={rec['aug_delta']:+.3f}", flush=True)

    def csv(data, name):
        data.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")

    csv(pd.concat(daily_rows, ignore_index=True), "daily")
    csv(fold_metrics, "folds")
    csv(pd.DataFrame(date_rows), "date_types")
    csv(pd.concat(outliers, ignore_index=True), "outliers")
    csv(ranking, "candidate_ranking")
    csv(pd.DataFrame(profiles), "september_profiles")
    csv(pd.concat(september_daily, ignore_index=True), "september_daily")
    csv(pd.concat([frame.assign(model=name) for name, frame in sep_standalone.items()])
        .rename_axis("date").reset_index(), "september_standalone")
    (out / "fit_details.jsonl").write_text(
        "".join(json.dumps(record, allow_nan=False, default=str) + "\n" for record in fits), encoding="utf8",
        newline="\n")
    manifest = {
        "base_commit": config["base_commit"],
        "head_at_execution": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": {str(item.relative_to(ROOT)): digest(item) for item in
                   (EDA, MECH_DAILY, PANEL, ARCHIVE.parent / "online_submissions.json", SCORED, CHAMPION,
                    HOLIDAY_CONFIG, MODEL_FILE, STL_FILE, RUNNER_FILE)},
        "config_sha256": digest(path), "raw_name": raw.name, "raw_sha256": digest(raw),
        "config": config, "weights": WEIGHTS.tolist(),
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "statsmodels": statsmodels.__version__,
                        "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "device": "CPU"},
        "fit_rows": len(fits), "candidates": provenance,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                       encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--raw", type=Path, default=ROOT / "Purchase Redemption Data/user_balance_table.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/metrics/highscore_codex")
    parser.add_argument("--submissions", type=Path, default=ROOT / "results/submissions/highscore_codex")
    args = parser.parse_args()
    run(args.config, args.raw, args.out, args.submissions)
