"""Reproduce second-round forecasts and export single-target candidate artifacts."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LinearRegression
from statsmodels.stats.diagnostic import het_breuschpagan

from experiments.highscore_codex import (
    CHAMPION, EDA, PROTECTION, ROOT, SCORED, SCORED_SHA256, TARGETS, WEIGHTS,
    cliff_points, date_types, day_block, digest, frozen_columns, score_block, submission_payload,
)
from experiments.verify_cahe import DATES, SUBMISSIONS
from src.features.calendar import CONFIG as CALENDAR_CONFIG, build_calendar
from src.models.cahe_purchase_huber import CONFIG as CP_CONFIG, fit_huber
from src.models.chuanyu_reconstructed import P_COL, R_COL, prepare_chuanyu_window
from src.models.highscore_champion import stl_forecast
from src.models.highscore_codex import influence
from src.models.highscore_round2 import (
    fit_robust, grouped_columns, lemondy_design, lemondy_source_columns, lemondy_step, variance_weights,
)
from src.models.highscore_round2_features import periodic_rates, recent_signals, stability


CONFIG = ROOT / "configs/highscore_codex_round2.json"
ROUND1 = ROOT / "results/metrics/highscore_codex"
DEFAULT_METRICS = ROOT / "results/metrics/highscore_codex_round2"
DEFAULT_SUBMISSIONS = ROOT / "results/submissions/highscore_codex_round2"
TERMS = {"fixed_huber": "fixed", "joint_huber": "joint", "day_scale_huber": "day_scale",
         "relative_huber": "relative", "student_t": "student_t", "mm_lts": "mm_lts",
         "huber_taper": "huber_taper", "gm_leverage": "gm"}
PERIODS = ["mean", "median", "huber", "ordinary", "normalized", "joint", "recent_joint"]
NESTED = {
    "nested_loss": ["fixed_huber", "joint_huber", "day_scale_huber", "relative_huber",
                    "student_t", "mm_lts", "huber_taper", "gm_leverage"],
    "nested_period": ["fixed_huber", "phase_ordinary", "phase_normalized", "phase_joint",
                      "phase_recent_joint", "phase_joint_ols", "phase_mm"],
    "nested_state": ["fixed_huber", "exp_decay", "local_regression", "break_weight",
                     "dynamic_intercept", "weekday_drift", "activity_two_part", "activity_level"],
    "nested_lemondy": ["fixed_huber", "lemondy_step", "lemondy_cook_step",
                       "lemondy_wls_step", "lemondy_protected_step",
                       "lemondy_source_step", "lemondy_source_wls"],
}
ABLADE = ["stl_week", "stl_week_month", "stl_week_holiday", "stl_all_previous", "stl_all_recent",
           "stl_round1", "stl_level_only", "stl_shape_only"]


def training_data(path):
    fields = ["purchase", "redeem", "purchase_users", "redeem_users", "observed_users", "first_observed_users"]
    activity = pd.read_csv(path, usecols=["report_date", *fields], parse_dates=["report_date"]).set_index("report_date")
    if not activity.index.equals(pd.date_range(activity.index[0], activity.index[-1])):
        raise ValueError("Daily activity must have consecutive dates")
    if (activity[fields[:4]] <= 0).any().any():
        raise ValueError("Daily amounts and active counts must be positive")
    labels = activity[["purchase", "redeem"]].rename(columns=TARGETS)
    return activity, labels


def calibration_adjustment(pred, drift, settings):
    return pred * np.exp(np.clip(settings["level_shrink"] * np.asarray(drift),
                                 -settings["level_clip"], settings["level_clip"]))


class Window:
    """Fit all registered methods from one explicit information set."""

    def __init__(self, activity, labels, dates, calendar, config, audit=False):
        self.cutoff = dates[0] - pd.Timedelta(days=1)
        self.dates = dates
        self.activity = activity.loc[:self.cutoff]
        self.history = labels.loc[:self.cutoff]
        self.calendar = calendar
        self.config = config
        self.audit = audit
        self.options = config["fit"]
        self.train, self.future = prepare_chuanyu_window(self.history, cutoff=self.cutoff,
                                                         pred_dates=dates, config=CP_CONFIG)
        if len(self.train) < 28 or self.train.index[-1] != self.cutoff or (
            self.future[[P_COL, R_COL]].notna().any().any()
        ):
            raise ValueError("Invalid cutoff in the CP design window")
        self.protected = calendar.protected
        self.training_types = calendar.loc[self.train.index, "fit_day_type"]
        self.outputs = {}
        self.details = []
        self.row_audit, self.coefs, self.period_audit = [], [], []
        self.weekend_shapes = []
        self._period_cache = {}

    def add(self, name, target, value, **metadata):
        v = np.asarray(value, dtype=float)
        if v.shape != (len(self.dates),) or not np.isfinite(v).all():
            raise ValueError(f"Invalid prediction at {self.cutoff}: {target} {name}")
        self.outputs.setdefault(name, pd.DataFrame(index=self.dates))[target] = np.maximum(v, 1)
        self.details.append({"model": name, "target": target, "cutoff": str(self.cutoff.date()),
                             "nonpositive_clipped": int((v <= 0).sum()), **metadata})

    def regression(self, name, target, x, f, y, kind, **kwargs):
        t = self.training_types.loc[x.index]
        protected = self.protected.loc[x.index]
        result = fit_robust(x.astype(float), f.astype(float), y, kind, t, protected, self.options, **kwargs)
        self.add(name, target, result.forecast, columns=list(x.columns), **result.info)
        if self.audit:
            self.coefs.extend({"date": str(self.cutoff.date()), "target": target, "model": name,
                               "column": col, "coefficient_per_training_sd": float(coef)}
                              for col, coef in zip(x.columns, result.coefficients, strict=True))
            if name in {"fixed_huber", "joint_huber", "day_scale_huber", "relative_huber", "student_t", "mm_lts",
                        "gm_leverage", "svd_huber", "phase_mm", "lemondy_wls_step"}:
                cal = self.calendar.loc[x.index]
                amount = y.to_numpy()
                output_level = np.mean(np.maximum(result.forecast, 1))
                safe_del = np.where(np.isfinite(result.influence), result.influence, 0.)
                delete_level = -safe_del.mean(axis=0) / output_level
                delete_shape = (np.abs(safe_del - safe_del.mean(axis=0)) / output_level).mean(axis=0)
                base = pd.DataFrame({
                    "amount_cents": amount, "fitted_cents": result.fitted, "residual_cents": amount - result.fitted,
                    "residual_scale_cents": result.scale, "weight": result.weight, "prior": result.prior,
                    "leverage": result.leverage, "conditional_deletion_total_delta": delete_level,
                    "conditional_deletion_shape_l1": delete_shape,
                    "deletion_estimable": np.isfinite(result.influence).all(axis=0),
                    "protected": cal.protected, "calendar_type": cal.fit_day_type,
                    "holiday": cal.holiday, "weekday": cal.index.day_name(),
                    "t_day_of_month": cal.index.day,
                }, index=x.index)
                self.row_audit.append(base.rename_axis("date").reset_index().assign(
                    cutoff=self.cutoff, target=target, model=name, **{
                        key: result.info[key] for key in ("original_rank", "retained_rank", "n", "effective_n")
                    }))
        return result

    def periodic_window(self, variant):
        if variant not in self._period_cache:
            index = self.train.index.union(self.future.index)
            rates, evidence = periodic_rates(self.history, index, self.calendar, self.cutoff, variant,
                                             self.config["period"])
            train = self.train.assign(**{c: rates.loc[self.train.index, c] for c in rates})
            future = self.future.assign(**{c: rates.loc[self.future.index, c] for c in rates})
            if self.audit:
                self.period_audit.extend({"cutoff": str(self.cutoff.date()), "variant": variant, **row}
                                         for row in evidence)
            self._period_cache[variant] = train, future
        return self._period_cache[variant]

    def fit_lemondy(self, target, y):
        original = lemondy_design(self.calendar)
        x, f = original.loc[self.train.index], original.loc[self.dates]
        opts = self.options
        weekdays = list(x.columns[:7])
        self.regression("chaos_weekday", target, x[weekdays], f[weekdays], y, "ols")
        initial = self.regression("lemondy_full", target, x, f, y, "ols")
        raw = x.to_numpy()
        ols = LinearRegression().fit(raw, y)
        residual = y.to_numpy() - ols.predict(raw)
        matrix = np.column_stack((np.ones(len(x)), x.to_numpy()))
        independent = np.linalg.svd(x.to_numpy() - x.mean().to_numpy(), full_matrices=False)[0][
            :, :initial.info["retained_rank"] - 1]
        exog = np.column_stack((np.ones(len(x)), independent))
        bp_p = float(het_breuschpagan(residual, exog)[1])
        if self.audit:
            self.details.append({"model": "lemondy_diagnostics", "target": target,
                                 "cutoff": str(self.cutoff.date()), "breusch_pagan_p": bp_p})
        all_rows = np.ones(len(x), dtype=bool)
        columns, steps = lemondy_step(x, y, all_rows)
        self.regression("lemondy_step", target, x[columns], f[columns], y, "ols")
        weights = variance_weights(x, residual, y, opts["scale_floor"])
        self.regression("lemondy_wls", target, x, f, y, "ols", weights=weights)
        self.regression("lemondy_wls_step", target, x[columns], f[columns], y, "ols", weights=weights)
        diagnostics, _ = influence(x.to_numpy(), y.to_numpy(), ols)
        flags = diagnostics.cook.to_numpy() > 4 / len(x)
        guard = self.protected.loc[x.index].to_numpy()
        for name, mask in (("lemondy_cook_step", flags), ("lemondy_protected_step", flags & ~guard)):
            keep = ~mask
            # Refit only if the reduced data still identify the original calendar.
            rank_changed = (keep.sum() < len(columns) + 3
                            or np.linalg.matrix_rank(matrix[keep]) != initial.info["original_rank"])
            if rank_changed:
                keep = all_rows
            subset, path = lemondy_step(x, y, keep)
            self.regression(name, target, x.loc[keep, subset], f[subset], y.loc[keep], "ols")
            if self.audit:
                self.details.append({"model": name + "_screen", "target": target,
                                     "cutoff": str(self.cutoff.date()), "fallback_for_rank": bool(rank_changed),
                                     "flagged": x.index[mask].strftime("%Y-%m-%d").tolist(),
                                     "removed": x.index[~keep].strftime("%Y-%m-%d").tolist(), "step_path": path})
                if mask.any():
                    cal = self.calendar.loc[x.index[mask]]
                    self.row_audit.append(pd.DataFrame({
                        "date": x.index[mask], "cutoff": self.cutoff, "model": name, "target": target,
                        "amount_cents": y.to_numpy()[mask], "residual_cents": residual[mask],
                        "cook_distance": diagnostics.cook.to_numpy()[mask], "protected": cal.protected.to_numpy(),
                        "calendar_type": cal.fit_day_type.to_numpy(), "removed": (~keep)[mask],
                    }))
        if self.audit:
            self.details.append({"model": "lemondy_step_path", "target": target,
                                 "cutoff": str(self.cutoff.date()), "path": steps})
        native = lemondy_design(self.calendar, disjoint=False)
        source_x, source_f = native.loc[x.index], native.loc[f.index]
        formula = lemondy_source_columns(target, "full")
        source = self.regression("lemondy_source_ols", target, source_x[formula], source_f[formula], y, "ols")
        subset, steps = lemondy_step(source_x[formula], y, all_rows)
        self.regression("lemondy_source_step", target, source_x[subset], source_f[subset], y, "ols")
        if target == "purchase":
            subset = lemondy_source_columns(target, "wls")
        source_weights = variance_weights(source_x, y - source.fitted, y, opts["scale_floor"])
        self.regression("lemondy_source_wls", target, source_x[subset], source_f[subset], y, "ols",
                        weights=source_weights)
        if self.audit:
            self.details.append({"model": "lemondy_source_selection", "target": target,
                                 "cutoff": str(self.cutoff.date()), "unweighted_step_path": steps})

    def fit_activity(self, target, x, f, y, cp_fitted):
        opts, settings = self.options, self.config["regime"]
        flags = self.protected.loc[x.index]
        ages = (x.index[-1] - x.index).days.to_numpy()
        prior_exp = np.exp2(-ages / settings["half_life"])
        self.regression("exp_decay", target, x, f, y, "fixed", weights=prior_exp)
        weight_local = np.maximum((1 - np.minimum(ages / settings["local_bandwidth"], 1)**3)**3,
                                  settings["decay_minimum"])
        self.regression("local_regression", target, x, f, y, "fixed", weights=weight_local, penalty=2)
        signals = recent_signals(self.activity, self.protected, target, cp_fitted, settings)
        if signals["break_week_ending"] is None:
            weights = np.ones(len(x))
        else:
            weights = np.where(x.index < pd.Timestamp(signals["break_week_ending"]),
                               settings["break_discount"], 1.)
        self.regression("break_weight", target, x, f, y, "fixed", weights=weights)
        cp = self.outputs["cp_huber"][target]
        self.add("dynamic_intercept", target, calibration_adjustment(cp, signals["residual_log_drift"], settings))
        drift = self.dates.dayofweek.map(signals["weekday_log_drift"]).to_numpy(float)
        drift = np.where(np.isfinite(drift), drift, signals["residual_log_drift"])
        drift[self.protected.loc[self.dates].to_numpy()] = signals["residual_log_drift"]
        self.add("weekday_drift", target, calibration_adjustment(cp, drift, settings))
        self.add("activity_level", target, calibration_adjustment(cp, signals["flow_log_drift"], settings))
        active = self.activity.loc[x.index, f"{target}_users"].to_numpy()
        X, F = x.loc[:, ~x.columns.str.endswith("rate")], f.loc[:, ~f.columns.str.endswith("rate")]
        log_active = np.log(active)
        log_ticket = np.log(y.to_numpy() / active)
        t = self.training_types
        fit_count = fit_robust(X, F, log_active, "joint", t, flags, opts, penalty=2.)
        fit_ticket = fit_robust(X, F, log_ticket, "student_t", t, flags, opts, penalty=2.)
        self.add("activity_two_part", target, np.exp(fit_count.forecast + fit_ticket.forecast),
                 count=fit_count.info, ticket=fit_ticket.info)
        if self.audit:
            self.weekend_shapes.append({"target": target, "cutoff": str(self.cutoff.date()), **signals})

    def fit(self):
        for target, label in TARGETS.items():
            groups = grouped_columns(target)
            columns = [name for names in groups.values() for name in names]
            original = CP_CONFIG.purchase_features if target == "purchase" else CP_CONFIG.redeem_features
            raw_x, raw_f = self.train[list(original)].to_numpy(float), self.future[list(original)].to_numpy(float)
            y = self.train[label].astype(float)
            ols = LinearRegression().fit(raw_x, y)
            self.add("cp_ols", target, ols.predict(raw_f))
            frozen = fit_huber(raw_x, y, ols)
            if frozen.coef is None:
                raise ValueError(f"Frozen Huber failed at {self.cutoff}: {frozen.status}")
            self.add("cp_huber", target, frozen.predict(raw_f), fit_status=frozen.status)
            cp_fitted = pd.Series(frozen.predict(raw_x), index=y.index)
            x, f = self.train[columns].astype(float), self.future[columns].astype(float)
            for name, kind in TERMS.items():
                self.regression(name, target, x, f, y, kind)
            self.regression("svd_huber", target, x, f, y, "fixed", svd_cut=self.options["svd_cut"])
            self.regression("ridge_joint", target, x, f, y, "joint", penalty=self.options["ridge_penalty"])
            kept = {group: [column for g, names in groups.items() if group != g for column in names]
                    for group in groups}
            for group, names in kept.items():
                self.regression(f"drop_{group}", target, x[names], f[names], y, "fixed")
            for alpha in self.options["elastic_alphas"]:
                self.regression(f"elastic_{alpha:g}", target, x, f, y, "fixed", elastic_alpha=alpha)
            frequencies, group_freq = stability(x, y, groups, self.options)
            selected = [c for g, names in groups.items() if group_freq[g] >= self.options["bootstrap_group_min"]
                        for c in names if frequencies[c] >= self.options["bootstrap_column_min"]]
            selected = list(dict.fromkeys([*groups["weekday"], *groups["holiday"], *selected]))
            self.regression("group_stable", target, x[selected], f[selected], y, "joint", penalty=1.5)
            if self.audit:
                self.details.append({"model": "bootstrap_stability", "target": target,
                                     "cutoff": str(self.cutoff.date()), "group_frequency": group_freq,
                                     "column_frequency": frequencies, "columns": selected})
            interaction = self.calendar.assign(
                month_edge_workday=(self.calendar.index.day <= 3) & self.calendar.is_workday,
                holiday_workweek=self.calendar.is_holiday & ~self.calendar.is_weekend,
                makeup_weekend=self.calendar.is_makeup_workday & self.calendar.is_weekend,
            )[["month_edge_workday", "holiday_workweek", "makeup_weekend"]].astype(float)
            self.regression("interactions_ridge", target, x.join(interaction), f.join(interaction), y,
                            "joint", penalty=self.options["ridge_penalty"])
            for variant in PERIODS:
                p, q = self.periodic_window(variant)
                self.regression(f"phase_{variant}", target, p[columns], q[columns], y, "fixed")
            p, q = self.periodic_window("joint")
            self.regression("phase_joint_ols", target, p[columns], q[columns], y, "ols")
            self.regression("phase_mm", target, p[columns], q[columns], y, "mm_lts")
            self.fit_activity(target, x, f, y, cp_fitted)
            self.fit_lemondy(target, y)
        return self


def internal_select(window, labels, candidates, mode):
    settings = window.config["inner"]
    variants = {name: [] for name in candidates}
    anchors = []
    for i in range(settings["max_windows"]):
        end = window.cutoff - pd.Timedelta(days=i * settings["spacing"])
        dates = pd.date_range(end=end, periods=settings["days"])
        pseudo_cutoff = dates[0] - pd.Timedelta(days=1)
        start = pd.Timestamp(window.config["train_start"])
        if (pseudo_cutoff - start).days + 1 < settings["min_train"]:
            continue
        reference = mode[dates[0]].outputs
        anchors.append(str(pseudo_cutoff.date()))
        for name in candidates:
            variants[name].append((reference[name], reference["cp_huber"], labels.loc[dates]))
    return variants, anchors


def select_nested(window, labels, get_window):
    choices = {
        **NESTED,
        "nested_groups": ["fixed_huber", "group_stable", "svd_huber", "ridge_joint",
                          *[f"drop_{group}" for group in grouped_columns("purchase")]],
        "elastic_huber_cv": ["fixed_huber", *[f"elastic_{alpha:g}" for alpha in window.options["elastic_alphas"]]],
    }
    settings = window.config["inner"]
    mode = {}
    for i in range(settings["max_windows"]):
        end = window.cutoff - pd.Timedelta(days=i * settings["spacing"])
        dates = pd.date_range(end=end, periods=settings["days"])
        start = pd.Timestamp(window.config["train_start"])
        if (dates[0] - start).days >= settings["min_train"]:
            mode[dates[0]] = get_window(dates)
    for name, candidates in choices.items():
        data, anchors = internal_select(window, labels, candidates, mode)
        for target, label in TARGETS.items():
            scores = {}
            for model, blocks in data.items():
                gains = []
                for pred, base, truth in blocks:
                    a, b, y = pred[target].to_numpy(), base[target].to_numpy(), truth[label].to_numpy()
                    ae, be = np.abs(a - y) / y, np.abs(b - y) / y
                    gains.append(30 * (cliff_points(ae) - cliff_points(be)).mean() * settings["proxy_weight"]
                                 + 100 * (be - ae).mean() * (1 - settings["proxy_weight"]))
                scores[model] = float(np.mean(gains)) if gains else None
            selected = max(scores, key=scores.get) if anchors else "fixed_huber"
            if anchors and scores[selected] < settings["minimum_improvement"]:
                selected = "fixed_huber"
            window.add(name, target, window.outputs[selected][target], selected_model=selected,
                       inner_cutoffs=anchors, inner_scores=scores)


def round1_stl(window, baseline, archive):
    """Ablate components under the original 50% transfer, independent of model selection."""
    history = window.history.loc["2014-03-01":, P_COL]
    variants = {
        "stl_week": (False, False, "previous_month"),
        "stl_week_month": (True, False, "previous_month"),
        "stl_week_holiday": (False, True, "previous_month"),
        "stl_all_previous": (True, True, "previous_month"),
        "stl_all_recent": (True, True, "recent"),
    }
    for name, (month, holiday, level) in variants.items():
        pred, _ = stl_forecast(history, window.dates, window.calendar, matched_start="2014-04-01",
                               weekly_days=56, level_days=28, level_mode=level,
                               use_month=month, holiday_adjust=holiday)
        baseline_p = baseline.purchase
        window.outputs[name] = baseline.assign(purchase=(baseline_p + pred) / 2)
    stl = window.outputs["stl_all_recent"].purchase
    if archive is not None:
        np.testing.assert_allclose(stl, archive.purchase, rtol=3e-9, atol=.6, equal_nan=True)
    window.outputs["stl_round1"] = baseline.assign(purchase=stl)
    reference = baseline.purchase
    days = window.dates[:30]
    known = reference.loc[days].notna() & stl.loc[days].notna()
    scale = stl.loc[days][known].sum() / reference.loc[days][known].sum()
    window.outputs["stl_level_only"] = baseline.assign(purchase=reference * scale)
    window.outputs["stl_shape_only"] = baseline.assign(purchase=stl / scale)


def transfer(outputs, base, calendar, cfg):
    predictions, info = {}, {}
    days = base.index[:cfg["fixed_days"]]
    protected = calendar.loc[base.index, "protected"]
    for family, models in cfg["categories"].items():
        for model in models:
            for target in TARGETS:
                raw, reference = outputs[model][target], base[target]
                for mode in cfg["transfer_modes"]:
                    if mode == "component":
                        if target != "purchase" or family == "lemondy":
                            continue
                        mix = reference + (outputs[model][target] - outputs["cp_huber"][target]) * np.where(
                            protected, 1., .9)
                    elif mode == "shape60":
                        common = raw.loc[days].notna() & reference.loc[days].notna()
                        factor = reference.loc[days][common].sum() / raw.loc[days][common].sum()
                        mix = .40 * reference + .60 * raw * factor
                    elif mode == "ordinary60":
                        mix = (.40 * reference + .60 * raw).where(~protected, reference)
                    else:
                        ratio = int(mode.removeprefix("blend")) / 100
                        mix = (1 - ratio) * reference + ratio * raw
                    name = f"{target}__{model}__{mode}"
                    predictions[name] = base.assign(**{target: mix.clip(lower=1)})
                    info[name] = {"family": family, "mechanism": model, "target": target, "transfer": mode}
    return predictions, info


def rank_transfers(folds, offset, meta, config):
    p = config["ranking"]
    table = folds.loc[folds.horizon.eq("fixed30")].set_index(["model", "fold"])
    off = offset.set_index(["model", "fold"])
    rows = []
    for name, spec in meta.items():
        d = table.xs(name).sort_index()
        deltas = d.delta_proxy
        if d.weighted_proxy.isna().any():
            continue
        month_proxy = (p["dev_mean_weight"] * deltas.iloc[1:3].mean()
                       + p["median_weight"] * deltas.iloc[1:].median()
                       + p["aug_weight"] * deltas.iloc[-1]
                       + p["trim_median_weight"] * d.delta_without_best.iloc[1:].median()
                       + p["all_mean_weight"] * deltas.mean())
        upstream = off.xs(spec["mechanism"])
        target = spec["target"]
        off_deltas = upstream[f"{target}_proxy"] - off.xs("cp_huber")[f"{target}_proxy"]
        offset_evidence = float(off_deltas.median())
        rank_score = month_proxy + p["offset_weight"] * np.clip(offset_evidence, -p["offset_cap"], p["offset_cap"])
        base = table.xs("cahe_cp_huber")
        if (d[f"{target}_shape_l1"].max() + d[f"{target}_delta_total"].abs().max()) < 1e-7:
            continue
        rows.append({"model": name, **spec, "rank_score": rank_score, "mean_delta": deltas.mean(),
                     "aug_delta": deltas.iloc[-1], "min_delta": deltas.min(),
                     "wins_june_aug": int((deltas.iloc[1:] > 0).sum()),
                     "trimmed_aug": d.delta_without_best.iloc[-1],
                     "mean_wape_delta": (d.weighted_wape - base.weighted_wape).mean(),
                     "linear_delta": (d.weighted_linear_proxy - base.weighted_linear_proxy).mean(),
                     "offset_median_target_delta": offset_evidence, "offset_target_wins": int((off_deltas > 0).sum()),
                     **{f"delta_{fold}": value for fold, value in deltas.items()}})
    ordered = pd.DataFrame(rows)
    supported = (ordered.wins_june_aug >= 2) & (ordered.mean_delta > 0)
    ordered["evidence_tier"] = np.where(supported, "supported", "exploratory")
    ordered = ordered.sort_values(["rank_score", "mean_delta", "model"], ascending=[False, False, True])
    stable = ordered.loc[ordered.evidence_tier.eq("supported")].drop_duplicates("family")
    if len(stable) < 3:
        backups = ordered.loc[~ordered.family.isin(stable.family)].drop_duplicates("family")
        stable = pd.concat([stable, backups.head(3 - len(stable))])
    selected = stable.head(p["limit"]).copy()
    selected["breakthrough"] = (
        selected.transfer.map({"blend30": .3, "blend60": .6, "component": 1.,
                               "ordinary60": .6, "shape60": .6}).ge(p["breakthrough_min_transfer"])
        & selected.mean_delta.ge(p["breakthrough_min_delta"]) & selected.wins_june_aug.ge(2)
    )
    ordered["selected"] = ordered.model.isin(selected.model)
    return ordered, selected


def archived_projection(tables, start, dates, champion, scored):
    if dates.equals(DATES):
        return {"cahe": champion, "cahe_cp_huber": scored}
    label = str(start.date())[:7]
    return {name: tables.loc[(name, label)].reindex(dates)[["purchase_pred", "redeem_pred"]]
            .set_axis(list(TARGETS), axis=1) for name in ("cahe", "cahe_cp_huber")}


def activity_summary(activity, calendar):
    frame = activity.loc["2014-01-01":"2014-08-31"].copy()
    frame["month"] = frame.index.to_period("M").astype(str)
    frame["day_type"] = calendar.loc[frame.index, "fit_day_type"]
    frame["weekday"] = frame.index.day_name()
    frame["purchase_ticket"] = frame.purchase / frame.purchase_users
    frame["redeem_ticket"] = frame.redeem / frame.redeem_users
    fields = ["purchase", "redeem", "purchase_users", "redeem_users", "purchase_ticket", "redeem_ticket",
              "observed_users", "first_observed_users"]
    blocks = []
    for col in ("day_type", "weekday"):
        groups = frame.groupby(["month", col])
        stats = groups[fields].median().assign(days=groups.size())
        blocks.append(stats.reset_index().rename(columns={col: "group"}).assign(group_by=col))
    all_days = frame.groupby("month")
    medians = all_days[fields].median().assign(days=all_days.size())
    blocks.append(medians.reset_index().assign(group="all", group_by="all"))
    return pd.concat(blocks, ignore_index=True)


def write_csv(data, directory, name):
    data.to_csv(directory / f"{name}.csv", index=False, lineterminator="\n")


def run(config_path, data_path, out, submissions):
    if (out / "manifest.json").exists() or submissions.exists():
        raise FileExistsError("Choose a fresh results and submission directory")
    cfg = json.loads(config_path.read_text(encoding="utf8"))
    if cfg["fixed_days"] != 30:
        raise ValueError("Competition submission and archived anchors require 30 days")
    if digest(SCORED) != SCORED_SHA256 or digest(CHAMPION) != SUBMISSIONS[CHAMPION.name]:
        raise ValueError("Frozen submission hashes differ")
    frozen, scored = frozen_columns(SCORED)
    _, champion = frozen_columns(CHAMPION)
    activity, labels = training_data(data_path)
    cal = build_calendar(activity.index[0], DATES[-1]).set_index("report_date")
    cal["protected"] = cal[PROTECTION].any(axis=1)
    cal["fit_day_type"] = np.select(
        [cal.is_holiday, cal.is_makeup_workday | cal.is_pre_holiday | cal.is_post_holiday,
         cal.is_regular_weekend], ["holiday", "holiday_adjacent", "weekend"], default="workday")
    types = date_types(cal)
    archive = pd.read_csv(ROUND1 / "daily.csv", parse_dates=["date"]).set_index(["model", "fold", "date"]).sort_index()
    sep = pd.Timestamp(cfg["submission_start"])
    if sep != DATES[0]:
        raise ValueError("Configured submission start differs")
    windows = {}

    def get_window(dates):
        key = (dates[0], len(dates))
        if key not in windows:
            windows[key] = Window(activity, labels, dates, cal, cfg).fit()
        return windows[key]

    metrics, daily, grouped, audited, offset_folds, offset_daily = [], [], [], [], [], []
    for start in pd.to_datetime([*cfg["fold_starts"], cfg["submission_start"]]):
        dates = pd.date_range(start, start + pd.offsets.MonthEnd())
        window = Window(activity, labels, dates, cal, cfg, audit=True).fit()
        select_nested(window, labels, get_window)
        audited.append(window)
        base_pair = archived_projection(archive, start, dates, champion, scored)
        baseline = base_pair["cahe_cp_huber"]
        fold = str(start.date())[:7]
        ref_stl = None
        if start != sep:
            ref_stl = archive.loc[("purchase__champion_stl_recent__blend50", fold)].reindex(dates)[
                ["purchase_pred", "redeem_pred"]].set_axis(list(TARGETS), axis=1)
        round1_stl(window, baseline, ref_stl)
        transferred, meta = transfer(window.outputs, baseline, cal, cfg)
        print(f"{fold}: {len(window.outputs)} upstream variants; {len(transferred)} transfer variants", flush=True)
        if start == sep:
            sep_outputs, sep_transfer = window.outputs | base_pair, transferred
            continue
        combined = window.outputs | base_pair | transferred
        truth = labels.loc[dates].rename(columns={value: key for key, value in TARGETS.items()})
        for name, pred in combined.items():
            common = {"model": name, "fold": fold, "cutoff": str(window.cutoff.date())}
            daily.append(day_block(pred, truth, baseline, types.loc[dates].copy()).assign(**common))
            for horizon, indices in (("fixed30", dates[:30]), ("month", dates)):
                metrics.append({**common, "horizon": horizon,
                                **score_block(pred.loc[indices], truth.loc[indices], baseline.loc[indices])})
            for column in ("calendar_type", "month_phase", "weekday"):
                for group, block in types.loc[dates[:30]].groupby(column):
                    d = block.index
                    grouped.append({**common, "group_by": column, "group": group,
                                    **score_block(pred.loc[d], truth.loc[d], baseline.loc[d])})

    for start in pd.to_datetime(cfg["offset_starts"]):
        dates = pd.date_range(start, periods=30)
        window = get_window(dates)
        select_nested(window, labels, get_window)
        print(f"{start.date()}: offset sensitivity vs refitted CP-Huber components", flush=True)
        truth = labels.loc[dates].rename(columns={value: key for key, value in TARGETS.items()})
        base = window.outputs["cp_huber"]
        for name, frame in window.outputs.items():
            common = {"model": name, "fold": str(start.date()), "cutoff": str(window.cutoff.date())}
            offset_folds.append({**common, **score_block(frame, truth, base)})
            offset_daily.append(day_block(frame, truth, base, types.loc[dates].copy()).assign(**common))
    folds, offset = pd.DataFrame(metrics), pd.DataFrame(offset_folds)
    order, selected = rank_transfers(folds, offset, meta, cfg)
    out.mkdir(parents=True, exist_ok=True)
    submissions.mkdir(parents=True)
    catalog = []
    for choice in selected.to_dict(orient="records"):
        name, target = choice["model"], choice["target"]
        predicted = sep_transfer[name][target]
        payload = submission_payload(frozen, predicted, target)
        column = 1 if target == "purchase" else 2
        actual_rows = [line.split(b",") for line in payload.splitlines()]
        assert all(a[3 - column] == b[3 - column] for a, b in zip(actual_rows, frozen, strict=True))
        path = submissions / (name + ".csv")
        with path.open("xb") as stream:
            stream.write(payload)
        amount = np.array([int(x[column]) for x in actual_rows])
        base = scored[target].to_numpy()
        total = float(amount.sum() / base.sum() - 1)
        shape = float(np.abs(amount / amount.sum() - base / base.sum()).sum() / 2)
        catalog.append({**choice, "csv": path.name, "sha256": digest(path), "online_score": None,
                        "september_total_ratio_change": total, "september_shape_l1": shape})
        print(f"{path.name}: Δ avg={choice['mean_delta']:+.3f}; Aug={choice['aug_delta']:+.3f}", flush=True)

    for name, frame in (
        ("daily", pd.concat(daily, ignore_index=True)), ("folds", folds),
        ("offset_daily", pd.concat(offset_daily, ignore_index=True)), ("offset_folds", offset),
        ("date_types", pd.DataFrame(grouped)), ("candidate_ranking", order),
        ("outliers", pd.concat([f for w in audited for f in w.row_audit], ignore_index=True)),
        ("coefficients", pd.DataFrame([r for w in audited for r in w.coefs])),
        ("activity_summary", activity_summary(activity, cal)),
        ("september", pd.concat([f.assign(model=name) for name, f in (sep_outputs | sep_transfer).items()])
         .rename_axis("date").reset_index()),
    ):
        write_csv(frame, out, name)
    for name, records in (
        ("fit_details", [r for w in audited for r in w.details]),
        ("offset_fit_details", [r for key, w in windows.items() if str(key[0].date()) in cfg["offset_starts"]
                                for r in w.details]),
        ("period_provenance", [r for w in audited for r in w.period_audit]),
        ("structure", [r for w in audited for r in w.weekend_shapes]),
    ):
        with (out / f"{name}.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, default=str, allow_nan=False) + "\n")
    # Sep is not used by rank_transfers: no labels, scores, or levels enter those diagnostics.
    manifest = {
        "config": cfg, "config_sha256": digest(config_path), "eda_sha256": digest(data_path),
        "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in (
            CALENDAR_CONFIG, SCORED, CHAMPION, ROUND1 / "daily.csv",
            Path(__file__).resolve(), ROOT / "src/models/highscore_round2.py",
            ROOT / "src/models/highscore_round2_features.py",
            ROOT / "src/models/highscore_champion.py", ROOT / "src/models/chuanyu_reconstructed.py",
            ROOT / "src/models/cahe_purchase_huber.py",
        )},
        "evaluation_weights": WEIGHTS.tolist(), "selection_uses_september_labels_or_online_scores": False,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "device": "CPU",
                        "numpy": np.__version__, "scipy": scipy.__version__,
                        "scikit_learn": sklearn.__version__, "pandas": pd.__version__},
        "candidates": catalog,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                       encoding="utf8", newline="\n")
    print(f"{len(folds)} monthly rows; {len(offset)} offset rows; {len(catalog)} candidates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=EDA)
    parser.add_argument("--out", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--submissions", type=Path, default=DEFAULT_SUBMISSIONS)
    args = parser.parse_args()
    run(args.config, args.data, args.out, args.submissions)
