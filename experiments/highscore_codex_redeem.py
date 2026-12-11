"""Audit Stage 5.2 redemption and test paired, causal upgrades to the frozen ensemble."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.highscore_codex import (
    CHAMPION, DATES, ROOT, SCORED, SCORED_SHA256, day_block, date_types, digest,
    frozen_columns, score_block,
)
from experiments.highscore_redeem_members import CONFIG, MEMBERS, windows
from experiments.stage4 import cliff_points
from experiments.stage7 import hybrid_values, purchase_ratios
from src.features.calendar import build_calendar
from src.models.chuanyu_generalization import R_COL, _holiday_date_set, apply_causal_weekday_holiday_calibration_r
from src.models.highscore_redeem import (
    CHANNELS, ROLES, event_bank, event_calendar, holiday_estimate, mature_residuals, ordinary,
    ordinary_levels, project_components, regime_anchor, residual_design, residual_prediction, select_holiday, select_residual,
)

METRICS = ROOT / "results/metrics/highscore_codex_redeem"
SUBMISSIONS = ROOT / "results/submissions/highscore_codex_redeem"
ROUND2 = ROOT / "results/metrics/highscore_codex_round2"
STAGE52 = ROOT / "results/submissions/stage52/masked_p_v1_r_hybrid.csv"
HYBRID = ROOT / "results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv"
MECH = ROOT / "results/submissions/chuanyu_generalization/mech1_chP_s52R_weekdayHolidayCal.csv"
R2_PURCHASE = "purchase__phase_joint__blend30"
R2_REDEEM = "redeem__svd_huber__ordinary60"


def write_csv(table, out, name):
    table.to_csv(out / (name + ".csv"), index=False, lineterminator="\n")


def candidate_payload(frozen, prediction, target):
    if target not in ("purchase", "redeem") or not prediction.index.equals(DATES):
        raise ValueError("Submission requires a single target on the 30 official forecast dates")
    values = prediction[target].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Submission requires positive finite amounts")
    column = 1 if target == "purchase" else 2
    rows = [line.copy() for line in frozen]
    for fields, value in zip(rows, values, strict=True):
        if value != float(fields[column]):
            fields[column] = str(int(np.rint(value))).encode("ascii")
    return b"\n".join(b",".join(fields) for fields in rows) + b"\n"


def date_frame(path, field):
    frame = pd.read_csv(path, parse_dates=[field])
    return frame


def with_whc(history, date_index, pred):
    return apply_causal_weekday_holiday_calibration_r(
        history[["redeem"]].rename(columns={"redeem": R_COL}), cutoff=date_index[0] - pd.Timedelta(days=1),
        pred_dates=date_index, base_redeem_pred=np.asarray(pred),
    )


def audit_chain(history, saved, scored, v1_path):
    originals = {path.name: {"sha256": digest(path)} for path in (STAGE52, HYBRID, MECH, CHAMPION, SCORED)}
    _, v1 = frozen_columns(v1_path)
    if digest(v1_path) != "069d5a3f674c08ebbbc7f6cfb8e75861bece79c32ec66cf16499d20aa4ceba8f":
        raise ValueError("Original scored V1 hash differs")
    originals[v1_path.name] = {"sha256": digest(v1_path)}
    _, tne = frozen_columns(STAGE52)
    np.testing.assert_array_equal(v1.redeem, tne.redeem)
    _, hybrid = frozen_columns(HYBRID)
    _, mech = frozen_columns(MECH)
    _, cahe = frozen_columns(CHAMPION)
    np.testing.assert_array_equal(tne.redeem, hybrid.redeem)
    np.testing.assert_array_equal(mech.redeem, cahe.redeem)
    np.testing.assert_array_equal(cahe.redeem, scored.redeem)
    archive = saved.loc[saved.fold.eq("september")].set_index("date")
    assert archive[["actual_purchase", "actual_redeem"]].isna().all(axis=None)
    archived_mean = archive[[name + "_redeem" for name in MEMBERS]].mean(axis=1)
    np.testing.assert_allclose(archived_mean, tne.redeem, rtol=.002, atol=1.0)
    enhanced = with_whc(history, DATES, tne.redeem)
    np.testing.assert_allclose(enhanced, mech.redeem, atol=1, rtol=0)
    changes = pd.DataFrame({
        "date": DATES, "member_mean": archived_mean.to_numpy(), "stage52": tne.redeem.to_numpy(),
        "whc_recomputed": enhanced, "scored": scored.redeem.to_numpy(),
    })
    dates = sorted(set(history.loc["2014-04-01":].index) & _holiday_date_set())
    ratios = {str(day.date()): history.at[day, "redeem"] /
              history.loc[day - pd.Timedelta(days=28):day - pd.Timedelta(days=1), "redeem"].mean()
              for day in dates}
    return {"files": originals, "whc_hist_ratios": ratios, "whc_median": float(np.median(list(ratios.values()))),
            "whc_pre28_mean": float(history.redeem.tail(28).mean()),
            "whc_changed": changes.loc[changes.whc_recomputed.ne(changes.stage52), "date"].dt.strftime("%F").tolist(),
            "max_v1_to_tne_fen": float(np.abs(archived_mean - tne.redeem).max()),
            "max_whc_to_scored_fen": float(np.abs(enhanced - scored.redeem).max())}, changes


def read_history(path, raw_path, threshold):
    history = pd.read_parquet(path)
    index = pd.to_datetime(history.report_date.astype(str))
    history = history.set_index(index.rename("date")).sort_index().loc[:"2014-08-31"]
    if not history.index.equals(pd.date_range("2013-07-01", "2014-08-31")):
        raise ValueError("Require complete observed daily history")
    np.testing.assert_array_equal(history[CHANNELS].sum(axis=1), history.redeem)
    fields = ["report_date", "total_redeem_amt"]
    parts = []
    for chunk in pd.read_csv(raw_path, usecols=fields, chunksize=300_000):
        chunk = chunk.loc[chunk.report_date.between(20130701, 20140831)]
        redeem = chunk.total_redeem_amt
        part = chunk.assign(large=redeem.where(redeem >= threshold, 0), total=redeem)
        parts.append(part.groupby("report_date")[["large", "total"]].sum())
    totals = pd.concat(parts).groupby(level=0).sum()
    totals.index = pd.to_datetime(totals.index.astype(str), format="%Y%m%d")
    np.testing.assert_array_equal(totals.loc[history.index, "total"], history.redeem)
    return history.assign(large_redeem=totals.large, large_share=totals.large / totals.total)


def monthly_channels(history, calendar):
    table = history.assign(ticket=history.redeem / history.redeem_users)
    for channel in CHANNELS:
        table[channel + "_share"] = table[channel] / table["redeem"]
    fields = ["redeem", "redeem_users", "ticket", "large_share"] + [c + "_share" for c in CHANNELS]
    result = []
    for kind, panel in (("all", table), ("ordinary", table.loc[ordinary(calendar.loc[table.index])])):
        dates = panel.index
        result.append(panel.assign(month=dates.strftime("%Y-%m"), weekday=dates.day_name(), panel=kind)
                      .groupby(["panel", "month", "weekday"])[fields].agg("median").reset_index())
        result.append(panel.assign(month=dates.strftime("%Y-%m"), weekday="all", panel=kind)
                      .groupby(["panel", "month", "weekday"])[fields].agg("median").reset_index())
    return pd.concat(result, ignore_index=True)


def event_replay(bank, config):
    rows, summary = [], []
    for event, holdout in bank.groupby("event", sort=False):
        cutoff = holdout.event_origin.iat[0] - pd.Timedelta(days=1)
        donors = bank.loc[bank.event_end.le(cutoff)]
        shrink, _ = select_holiday(bank, cutoff, config["holiday_shrink"])
        dates = holdout.index
        fields = CHANNELS + ["redeem"]
        base = holdout[["base_" + col for col in fields]].set_axis(fields, axis=1)
        predictions = {
            "local_ordinary": base.redeem,
            "pooled_total": holiday_estimate(donors, holdout, base, ["redeem"], shrink),
            "pooled_channels": holiday_estimate(donors, holdout, base, CHANNELS, shrink),
        }
        for name, pred in predictions.items():
            error = (pred / holdout.redeem - 1).abs()
            score = cliff_points(error)
            rows.append(holdout[ROLES].assign(date=dates, event=event, cutoff=cutoff, model=name,
                                            donors=donors.event.nunique(), shrink=shrink, actual=holdout.redeem,
                                            forecast=pred, relative_error=error, points=score))
            summary.append({"event": event, "model": name, "n": len(dates), "donors": donors.event.nunique(),
                            "mape": error.mean(), "proxy_points_per_day": score.mean()})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summary)


def run(args):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    out, submissions = args.output, args.submissions
    if out.exists() or submissions.exists():
        raise FileExistsError("Choose fresh results and submission directories")
    if digest(SCORED) != SCORED_SHA256:
        raise ValueError("Frozen baseline hash differs")
    frozen, scored = frozen_columns(SCORED)
    _, cahe = frozen_columns(CHAMPION)
    history = read_history(args.daily, args.raw, config["large_redeem_fen"])
    calendar = build_calendar(history.index[0], "2014-10-07").set_index("report_date")
    events = event_calendar(calendar)
    history_events = event_bank(history, calendar, events)
    event_days, event_folds = event_replay(history_events, config)
    cached = date_frame(args.archive_members, "date")
    native = date_frame(args.native_members, "date")
    old_columns, new_columns = ([prefix + name for name in MEMBERS] for prefix in ("old_", "new_"))
    ratios = purchase_ratios(cached)
    for target in ("purchase", "redeem"):
        archive_actual = cached.loc[cached["actual_" + target].notna()]
        np.testing.assert_array_equal(archive_actual["actual_" + target], history.loc[archive_actual.date, target])
    audit, chain = audit_chain(history, cached, scored, args.v1_scored)
    details = native.merge(cached[["date", "fold", *[name + "_redeem" for name in MEMBERS]]],
                           on=["date", "fold"], how="left", validate="one_to_one")
    deltas = details[old_columns].to_numpy() - details[[name + "_redeem" for name in MEMBERS]].to_numpy()
    for i, name in enumerate(MEMBERS):
        details["runtime_delta_" + name] = deltas[:, i]
    r2 = date_frame(ROUND2 / "daily.csv", "date").set_index(["model", "fold", "date"]).sort_index()
    r2_deploy = date_frame(ROUND2 / "september.csv", "date").set_index(["model", "date"]).sort_index()
    bank = pd.DataFrame(columns=["date", "fold", "origin"])
    metrics, day_records, selection, anomalies, refs, roster, regimes = [], [], [], [], [], [], []
    deploy = None
    for fold, (family, dates) in sorted(windows().items(), key=lambda pair: pair[1][1][0]):
        start = dates[0]
        cutoff = start - pd.Timedelta(days=1)
        past = history.loc[:cutoff]
        label = f"{start:%Y-%m}"
        run = details.loc[details.fold.eq(fold)].set_index("date").loc[dates]
        archived = run[[name + "_redeem" for name in MEMBERS]]
        original = run[old_columns].to_numpy()
        new = run[new_columns].to_numpy()
        prewhc = archived.mean(axis=1).fillna(pd.Series(original.mean(axis=1), index=dates)).to_numpy()
        if family == "deploy":
            prewhc = frozen_columns(STAGE52)[1].redeem.to_numpy()
        whc = with_whc(past, dates, prewhc)
        same_horizon_whc = with_whc(past, dates, original.mean(axis=1))
        comparison = pd.DataFrame(index=dates)
        month_family = family in ("month", "fixed30")
        if family == "deploy":
            comparison = scored.copy()
            comparison_cahe = cahe
        elif month_family:
            comparison = r2.loc[("cahe_cp_huber", label), ["purchase_pred", "redeem_pred"]].loc[dates]
            comparison = comparison.set_axis(["purchase", "redeem"], axis=1)
            comparison_cahe = r2.loc[("cahe", label), ["purchase_pred", "redeem_pred"]].loc[dates]
            comparison_cahe = comparison_cahe.set_axis(["purchase", "redeem"], axis=1)
            if family == "fixed30":
                comparison = comparison.assign(redeem=whc)
                comparison_cahe = comparison_cahe.assign(redeem=whc)
        else:
            old = cached.loc[cached.fold.eq(fold)].set_index("date").loc[dates]
            p = (old[[name + "_purchase" for name in MEMBERS]].mean(axis=1).to_numpy()
                 if family == "warm" else hybrid_values(old, ratios, start)[:, 0])
            comparison = pd.DataFrame({"purchase": p, "redeem": whc}, index=dates)
            comparison_cahe = comparison
        base = comparison.redeem.to_numpy()
        x = residual_design(dates, np.arange(1, len(dates) + 1), original)
        covariates = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
        special = events.loc[dates, ROLES].any(axis=1).to_numpy()
        protected = special | calendar.loc[dates, "shopping_event"].notna().to_numpy()
        new_bank = covariates.assign(date=dates, origin=cutoff, fold=fold, base=base, eligible=~protected)
        if family != "deploy":
            new_bank["log_error"] = np.log(history.loc[dates, "redeem"].to_numpy() / base)
        mature = mature_residuals(bank, cutoff)
        mature = mature.loc[mature.eligible] if not mature.empty else mature
        method, inner_errors = select_residual(mature, config)
        pred = {"tne_without_whc": prewhc, "tne_refit_plus_whc": same_horizon_whc}
        for model in ("huber_level", "date_huber", "relative_huber", "student", method):
            shift = residual_prediction(mature, x, model, cutoff, config)
            pred["residual_" + model] = base * np.exp(shift * ~protected)
        pred["residual_nested"] = pred["residual_" + method]
        selection.append({"fold": fold, "cutoff": cutoff, "layer": "residual", "rows": len(mature),
                          "selected": method, "inner": json.dumps(inner_errors)})
        median_delta = with_whc(past, dates, prewhc + .5 * (np.median(original, axis=1) - original.mean(axis=1))) - whc
        pred["tne_median"] = base + median_delta
        for i, name in enumerate(MEMBERS):
            change = with_whc(past, dates, prewhc + .25 * (new[:, i] - original[:, i])) - whc
            pred["native_" + name] = base + change
        local_delta = .25 * (run.new_lgbm_local.to_numpy() - run.old_lgbm_amount.to_numpy())
        pred["native_lgbm_local"] = base + with_whc(past, dates, prewhc + local_delta) - whc
        combined = .25 * (new - original)
        pred["native_all"] = base + with_whc(past, dates, prewhc + combined.sum(axis=1)) - whc
        pred["native_neural"] = base + with_whc(past, dates, prewhc + combined[:, 2:].sum(axis=1)) - whc

        if family == "warm":
            bank = new_bank
            continue
        split, audit_rows = project_components(past, dates, calendar, CHANNELS, config)
        channel_ols, _ = project_components(past, dates, calendar, CHANNELS, config, robust=False)
        channel_static, _ = project_components(past, dates, calendar, CHANNELS, config, weighted=False)
        channel_week, _ = project_components(past, dates, calendar, CHANNELS, config, phase=False)
        regime, regime_rows = regime_anchor(past, dates, calendar, channel_static)
        regimes.extend(dict(row, fold=fold, cutoff=cutoff) for row in regime_rows)
        total, extra = project_components(past, dates, calendar, ["redeem"], config)
        roster.append(pd.DataFrame({"date": dates, "fold": fold, "tne": prewhc, "whc": whc,
                                   "effective_base": base}).join(split.reset_index(drop=True)))
        for row in audit_rows + extra:
            day = row["date"]
            row.update(fold=fold, cutoff=cutoff, large_share=past.at[day, "large_share"],
                       transfer_card_share=past.at[day, "tftocard_amt"] / past.at[day, "redeem"],
                       redeem_users=past.at[day, "redeem_users"])
        anomalies.extend(audit_rows + extra)
        alternatives = {"split_huber": split.sum(axis=1), "split_log_ols": channel_ols.sum(axis=1),
                        "split_no_decay": channel_static.sum(axis=1), "split_weekday": channel_week.sum(axis=1),
                        "total_huber": total.redeem, "split_regime": regime.sum(axis=1)}
        for name, values in alternatives.items():
            pred["member_" + name] = np.where(protected, base, .5 * base + .5 * values)
        for name, values in (("static", channel_static.sum(axis=1).to_numpy()),
                             ("weekday", channel_week.sum(axis=1).to_numpy())):
            normalizer = base[~protected].sum() / values[~protected].sum()
            pred["member_shape_" + name] = np.where(special, base, .5 * base + .5 * values * normalizer)
        for alpha in config["member_blend"]:
            pred[f"member_fraction_{alpha:g}"] = np.where(special, base, (1 - alpha) * base + alpha * alternatives["split_huber"])
        event_donors = history_events.loc[history_events.event_end.le(cutoff)]
        shrink, holiday_scores = select_holiday(history_events, cutoff, config["holiday_shrink"])
        selection.append({"fold": fold, "cutoff": cutoff, "layer": "holiday", "rows": event_donors.event.nunique(),
                          "selected": shrink, "inner": json.dumps(holiday_scores)})
        level = ordinary_levels(past, dates, calendar, CHANNELS + ["redeem"])
        holiday_rows = events.loc[dates]
        main = holiday_rows["holiday"].to_numpy()
        shoulders = (holiday_rows.pre | holiday_rows.post).to_numpy()
        for name, columns in (("total", ["redeem"]), ("channels", CHANNELS)):
            anchor = holiday_estimate(event_donors, holiday_rows, level, columns, shrink)
            pred["holiday_" + name] = np.where(special, .5 * base + .5 * anchor, base)
            pred["holiday_core_" + name] = np.where(main, .5 * base + .5 * anchor, base)
            pred["holiday_side_" + name] = np.where(special & ~main, .5 * base + .5 * anchor, base)
            pred["holiday_shoulders_" + name] = np.where(shoulders, .5 * base + .5 * anchor, base)
        if family == "deploy":
            cp_ols = r2_deploy.loc["cp_ols"].loc[dates]
            p_candidate = r2_deploy.loc[R2_PURCHASE].loc[dates, "purchase"]
            r2_candidate = r2_deploy.loc[R2_REDEEM].loc[dates, "redeem"]
        elif month_family:
            cp_ols = r2.loc[("cp_ols", label)].loc[dates, ["purchase_pred", "redeem_pred"]]
            cp_ols = cp_ols.set_axis(["purchase", "redeem"], axis=1)
            p_candidate = r2.loc[(R2_PURCHASE, label)].loc[dates, "purchase_pred"]
            r2_old = r2.loc[(R2_REDEEM, label)].loc[dates]
            r2_candidate = base + (r2_old.redeem_pred - r2_old.redeem_base)
        forecasts = {name: comparison.assign(redeem=values) for name, values in pred.items()}
        forecasts["baseline"] = comparison
        if month_family or family == "deploy":
            forecasts.update(cahe=comparison_cahe, cp_ols=cp_ols, purchase_phase=comparison.assign(purchase=p_candidate),
                             prior_round2_huber=comparison.assign(redeem=r2_candidate))
        if family == "deploy":
            deploy = forecasts
            continue
        if family != "fixed30":
            bank = pd.concat([bank, new_bank], ignore_index=True)
        truth = history.loc[dates, ["purchase", "redeem"]]
        attrs = {"fold": fold, "family": family, "cutoff": cutoff}
        horizons = {"natural": dates} if family == "month" and len(dates) == 31 else {"fixed30": dates}
        if family == "month" and len(dates) == 30:
            horizons["natural"] = dates
        dates_table = date_types(calendar.loc[dates]).join(events.loc[dates, ["event", *ROLES]])
        for name, frame in forecasts.items():
            refs.append({"fold": fold, "model": name, "purchase_reference": "Stage52" if family == "weekly" else "CAHE family"})
            day_records.append(day_block(frame, truth, comparison, dates_table.copy()).assign(model=name, **attrs))
            for span, subset in horizons.items():
                stats = score_block(frame.loc[subset], truth.loc[subset], comparison.loc[subset])
                metrics.append({**attrs, "model": name, "horizon": span, **stats})
        print(f"{fold}: {len(forecasts)} variants, {len(mature)} mature residuals, "
              f"method={method}, {event_donors.event.nunique()} prior events, shrink={shrink}", flush=True)
    if deploy is None:
        raise ValueError("Missing September forecasts")
    out.mkdir(parents=True)
    submissions.mkdir(parents=True)
    if args.candidates:
        mapping = json.loads(args.candidates.read_text(encoding="utf-8"))
    else:
        mapping = {}
    hashes = {}
    for name, target in mapping.items():
        path = submissions / (name + ".csv")
        path.write_bytes(candidate_payload(frozen, deploy[name], target))
        candidate, _ = frozen_columns(path)
        other = 1 if target == "redeem" else 2
        if [line[other] for line in candidate] != [line[other] for line in frozen]:
            raise ValueError("Candidate changed the frozen target")
        hashes[path.name] = {"sha256": digest(path), "target_changed": target}
    fold_table = pd.DataFrame(metrics)
    daily = pd.concat(day_records, ignore_index=True)
    september = pd.concat([frame.assign(model=name, date=frame.index) for name, frame in deploy.items()], ignore_index=True)
    tables = {"folds": fold_table, "daily": daily, "september": september,
              "selection": pd.DataFrame(selection), "anomalies": pd.DataFrame(anomalies),
              "reference_policy": pd.DataFrame(refs), "channels": monthly_channels(history, calendar),
              "events_daily": event_days, "events_folds": event_folds, "regimes": pd.DataFrame(regimes),
              "member_comparison": details, "chain": chain, "layer_values": pd.concat(roster, ignore_index=True)}
    for name, table in tables.items():
        write_csv(table, out, name)
    grouped = daily.groupby(["family", "model", "calendar_type"])[
        ["redeem_relative_error", "redeem_points", "redeem_points_delta", "purchase_relative_error"]].agg(["size", "mean"])
    grouped.columns = ["_".join(col) for col in grouped.columns]
    write_csv(grouped.reset_index(), out, "calendar_breakdown")
    audit.update({"native_members_sha256": digest(args.native_members),
                  "archived_members_sha256": digest(args.archive_members), "raw_sha256": digest(args.raw),
                  "daily_sha256": digest(args.daily), "config_sha256": digest(CONFIG),
                  "max_runtime_delta_fen": {name: float(np.nanmax(np.abs(deltas[:, i]))) for i, name in enumerate(MEMBERS)},
                  "candidates": hashes})
    (out / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--archive-members", type=Path, required=True)
    parser.add_argument("--v1-scored", type=Path, required=True)
    parser.add_argument("--native-members", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output", type=Path, default=METRICS)
    parser.add_argument("--submissions", type=Path, default=SUBMISSIONS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
