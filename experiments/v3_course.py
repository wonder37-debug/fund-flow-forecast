"""Train the full course model. Only historical annotations, raw competition tables and public holidays."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.v3_refit import origins, train
from src.models.chuanyu_reconstructed import P_COL, R_COL
from src.models.v3_ipo import HISTORY, calibrate, evidence, observed_peaks, surface, timing
from src.models.v3_refit import ALPHAS
from src.submission import SUBMISSION_DATES, read_sample


def read_panels(folder):
    panels = {}
    for issue in origins():
        frame = pd.read_csv(folder / f"{issue:%Y%m%d}.csv", parse_dates=["date"], index_col="date")
        if (not frame.index.equals(pd.date_range(issue, periods=30))
                or not np.isfinite(frame).all().all() or frame.le(0).any().any()):
            raise ValueError(f"Invalid refit panel {issue}")
        panels[issue] = frame
    return panels


def points(error):
    return np.where(error <= .30, 10 * np.exp(-error / .25), 0.)


def select_alpha(panels, daily, issue):
    if "p_1.5" not in panels[issue]:
        return .5  # Frozen experiment retains the original v3 selection.
    completed = [p for t, p in panels.items() if t.day == 1 and p.index[-1] < issue]
    if not completed:
        return ALPHAS[0]
    return max(ALPHAS, key=lambda a: np.mean([
        points(abs(p[f"p_{a}"] / daily.loc[p.index, P_COL] - 1)).mean() for p in completed]))


def issue_forecasts(panels, daily, issue, *, scenario=None):
    panel = panels[issue]
    dates = panel.index
    alpha = select_alpha(panels, daily, issue)
    past = daily.loc[daily.index < issue]
    prediction = panel[f"p_{alpha}"]
    outputs, choices, observations, drops = {}, [], [], []
    detected = observed_peaks(past, panels, issue)
    for mode, events in [("history", HISTORY[HISTORY < issue]), ("detected", detected), ("issued", detected)]:
        signal = timing(dates, events)
        rows = evidence(past, panels, issue, events, issued=mode == "issued")
        grid = surface(past[R_COL], events)
        ratios, audit = calibrate(grid, rows)
        choices.extend(dict(mode=mode, **row) for row in audit)
        observations.extend(dict(mode=mode, **{k: row[k] for k in
                                ("date", "base", "actual", "signal", "informative")}) for row in rows)
        if issue == SUBMISSION_DATES[0]:
            for month in sorted({r["month"] for r in rows}):
                subset = [r for r in rows if r["month"] != month]
                reduced, _ = calibrate(grid, subset)
                drops.extend(dict(mode=mode, excluded=month, method=k, multiplier=v)
                             for k, v in reduced.items())

        def add(method, target, multiplier, purchase=prediction, redeem=panel.redeem):
            mask = dates.isin(target)
            values = pd.DataFrame({"purchase": purchase, "redeem": redeem * np.where(mask, multiplier, 1.)})
            if not np.isfinite(values).all().all() or values.le(0).any().any():
                raise ValueError("Invalid prediction")
            outputs[method] = values.round().astype("int64").assign(trigger=mask, multiplier=multiplier)

        for name, ratio in ratios.items():
            add(f"{mode}_{name}", signal, ratio)
        if mode == "history":
            for lag in (-1, 1):
                add(f"shift_{lag}", signal + pd.Timedelta(days=lag), ratios["balanced"])
            if "tne" in panel:
                add("no_whc", signal, ratios["balanced"], redeem=panel.tne)
                for col in ("p_None", "p_0.0", "p_0.5", "cp_only"):
                    add(col, signal, ratios["balanced"], purchase=panel[col])
            # The reference dates enter only this explicitly conditional comparison.
            if scenario is not None:
                for name, ratio in ratios.items():
                    add("given_" + name, scenario, ratio, purchase=panel["p_0.5"])
    return outputs, choices, observations, drops, alpha


def evaluate(panels, daily, out, track, scenario=None):
    destination = out / "submissions"
    destination.mkdir(parents=True, exist_ok=False)
    blocks, selections, events, sensitivity, manifest = [], [], [], [], []
    for issue in origins():
        bank, audit, observations, drops, alpha = issue_forecasts(panels, daily, issue, scenario=scenario)
        selections.extend(dict(issue=issue, **r) for r in audit)
        events.extend(dict(issue=issue, **r) for r in observations)
        sensitivity.extend(drops)
        priority = ("issued_squared", "history_balanced", "detected_balanced", "given_balanced")
        def rank(item):
            return priority.index(item[0]) if item[0] in priority else len(priority)

        for method, pred in sorted(bank.items(), key=rank):
            frame = pred.rename_axis("date").reset_index().assign(issue=issue, method=method, alpha=alpha)
            if issue == SUBMISSION_DATES[0]:
                blocks.append(frame.assign(family="deploy"))
                if method.startswith(("p_", "shift_", "cp_only", "no_whc", "detected_off")):
                    continue
                if track == "frozen" and not method.startswith("given_"):
                    continue
                if track == "course" and method.startswith("given_"):
                    continue
                data = pred[["purchase", "redeem"]].to_csv(header=False, date_format="%Y%m%d",
                                                          lineterminator="\n").encode("ascii")
                digest = hashlib.sha256(data).hexdigest()
                filename = next((r["file"] for r in manifest if r["sha256"] == digest), None)
                if filename is None:
                    filename = f"{track}_{method}.csv"
                    path = destination / filename
                    path.write_bytes(data)
                    if read_sample(path) != 30:
                        raise ValueError("Invalid submission")
                manifest.append(dict(method=method, file=filename, sha256=digest,
                                     multiplier=pred.multiplier.iloc[0], alpha=alpha))
            else:
                actual = daily.loc[pred.index, [P_COL, R_COL]]
                blocks.append(frame.assign(family="month" if issue.day == 1 else "weekly",
                                           actual_p=actual[P_COL].values, actual_r=actual[R_COL].values))
    for name, table in [("daily", pd.concat(blocks)), ("parameters", pd.DataFrame(selections)),
                        ("events", pd.DataFrame(events)), ("sensitivity", pd.DataFrame(sensitivity)),
                        ("manifest", pd.DataFrame(manifest))]:
        table.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g")


def run(raw, out):
    if out.exists():
        raise FileExistsError(out)
    daily = train(raw, out / "training")
    evaluate(read_panels(out / "training"), daily, out, "course")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.raw, args.out)
