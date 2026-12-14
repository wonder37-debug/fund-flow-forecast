"""Run the fixed CAHE Ensemble release. No scored files are inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cahe import TARGETS, load_daily
from src.models.cahe_ensemble import ABLATIONS, ORIGINS, SENSITIVITY, calendar, calibrate_redemption, blend_purchase

FILENAME = "cahe_ensemble_201409.csv"


def submission(frame):
    if (not frame.index.equals(pd.date_range(ORIGINS[-1], periods=30))
            or list(frame) != ["purchase", "redeem"] or not np.isfinite(frame).all().all()
            or frame.le(0).any().any()):
        raise ValueError("Invalid September submission")
    return np.rint(frame).astype("int64").to_csv(
        header=False, date_format="%Y%m%d", lineterminator="\n").encode("ascii")


def variants(frame, past, panels, cal, p, r):
    yield "frozen", "cahe_ensemble", p, r
    for name, options in {
        "no_payday": dict(base="no_payday"), "cp_ols": dict(base="cp_ols"),
        "no_neural": dict(weight=0.), "no_protection": dict(protect=False),
        "no_mlp": dict(network="cp_itransformer"), "no_itransformer": dict(network="cp_mlp"),
    }.items():
        yield "ablation", name, blend_purchase(frame, **options), r
    for w in (.05, .15):
        yield "sensitivity", f"neural_{w:.2f}", blend_purchase(frame, weight=w), r
    for kind, settings in (("ablation", ABLATIONS), ("sensitivity", SENSITIVITY)):
        for name, cfg in settings.items():
            adjusted, _ = calibrate_redemption(past, panels, frame.redeem, cal, cfg)
            yield kind, name, p, adjusted
    # Remove a layer at the current origin, keeping previously issued forecasts fixed.
    for name, raw in [("no_whc", frame.tne), ("no_tne_cal_or_whc", frame.equal_mean)]:
        adjusted, _ = calibrate_redemption(past, panels, raw, cal)
        yield "ablation", name, p, adjusted


def evaluate(kind, name, p, r, actual):
    pred = pd.DataFrame({"purchase": p, "redeem": r})
    if not pred.index.equals(actual.index) or not np.isfinite(pred).all().all() or pred.le(0).any().any():
        raise ValueError(f"Invalid forecasts: {name}")
    day = pred.copy()
    summary = dict(issue=str(p.index[0].date()), kind=kind, variant=name,
                   proxy=0., wape=0., bad_cells=0)
    for side, target, weight in zip(pred, TARGETS, (.45, .55), strict=True):
        y = actual[target]
        if not np.isfinite(y).all() or y.le(0).any():
            raise ValueError("Invalid evaluation labels")
        err = (pred[side] - y).abs() / y
        points = np.where(err <= .30, 10 * np.exp(-err / .25), 0.)
        day[side + "_actual"], day[side + "_error"], day[side + "_points"] = y, err, points
        summary[side + "_proxy"] = 30 * points.mean()
        summary[side + "_wape"] = (pred[side] - y).abs().sum() / y.sum()
        summary["proxy"] += weight * summary[side + "_proxy"]
        summary["wape"] += weight * summary[side + "_wape"]
        summary["bad_cells"] += int((err > .30).sum())
    return summary, day.assign(kind=kind, variant=name)


def analyze(raw, out):
    history = load_daily(raw, ORIGINS[-1] - pd.Timedelta(days=1))
    cal = calendar()
    panels, audits, folds, daily = {}, {}, [], []
    for issue in ORIGINS:
        frame = pd.read_csv(out / "training" / f"{issue:%Y%m%d}.csv", index_col="date",
                            parse_dates=["date"], float_precision="round_trip")
        past = history.loc[history.index < issue].copy()
        p = blend_purchase(frame)
        r, audit = calibrate_redemption(past, panels, frame.redeem, cal)
        audits[str(issue.date())] = audit
        if issue == ORIGINS[-1]:
            forecast = pd.DataFrame({"purchase": p, "redeem": r})
            payload = submission(forecast)
            (out / FILENAME).write_bytes(payload)
            print(FILENAME, hashlib.sha256(payload).hexdigest(), flush=True)
            break
        for kind, name, pv, rv in variants(frame, past, panels, cal, p, r):
            metrics, rows = evaluate(kind, name, pv, rv, history.loc[frame.index, TARGETS])
            folds.append(metrics)
            daily.append(rows)
        panels[issue] = frame[["redeem"]].copy()
    (out / "audit.json").write_text(json.dumps(audits, indent=2, allow_nan=False) + "\n",
                                    encoding="utf8", newline="\n")
    pd.concat(daily).rename_axis("date").to_csv(out / "daily.csv", lineterminator="\n")
    scores = pd.DataFrame(folds)
    scores["delta_vs_cahe_ensemble"] = scores.proxy - scores.issue.map(
        scores[scores.variant == "cahe_ensemble"].set_index("issue").proxy)
    scores.to_csv(out / "folds.csv", index=False, lineterminator="\n")
    grouped = scores.groupby(["kind", "variant"], sort=False)
    means = grouped[["proxy", "delta_vs_cahe_ensemble", "wape", "purchase_proxy", "redeem_proxy"]].mean()
    means["bad_cells"] = grouped.bad_cells.sum()
    means.to_csv(out / "summary.csv", lineterminator="\n")
    print(means.to_string())


def run(raw, out):
    from experiments.train_cahe_ensemble import train

    out.mkdir(parents=True, exist_ok=False)
    train(raw, out / "training")
    analyze(raw, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.raw, args.out)
