"""Reproduce Roge-hyj v105 and backtest a raw-data reconstruction of v40a."""

import argparse
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.rog_v105_rules import RULES, TARGETS, apply_expert_rules
from src.submission import DATE_FORMAT, SUBMISSION_DATES, read_sample

ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT / "results/submissions/rog_v105"
METRICS = ROOT / "results/metrics/rog_v105"
RAW = ROOT / "Purchase Redemption Data/user_balance_table.csv"
UPSTREAM = "f61a4ba1698071688d72010c69aead26bcfc1e69"
BASE_HASH = "6d82fd6259ce6e45a986e3748f0c5c5a6340b7e442bd949b44f417ddb43b5b1b"
CHECKPOINTS = (
    (3, "v53_precision_dampen", "891699132446c44f84331207a8061f3348c01bc2b5ac18115553a0640e81377f"),
    (5, "v56_breakthrough", "dfd356669dd675011063c708db1072fa76cc3a9ca026d5edac796157ba7e91af"),
    (6, "v58_post_holiday_spike", "b033bcd11fad99a23c3dcea828ebd7ba3e6103055d1878974b671f981dcaf590"),
    (8, "v60_safe_valley", "848f221b8b88876ad77e604048ab730ad6aad06ec655188f9cbbc5d5d940fdc8"),
    (11, "v71_merged_v57", "ba65727c01e592386971805cb34a417f1afa7b1c052d7dccc3d5bba5a03e1820"),
    (12, "v73_working_sunday", "063c800a3e4efaa49e3613ee239fe5a327ea71fb7e9ee996b8a5f79afcefba7a"),
    (None, "v93_purge_sat_salary", "640a518c02a99e49268156399369171f430c8ac0f61ad1146974f0ec10ac7a94"),
    (13, "v94_purge_sat_salary_r", "f73381f7c5a650c560e4bc110372f2058c846939b43b74f2a90489f3eefb309c"),
    (14, "v100_purge_11_spillover", "1abdea63b6c38d1e135cabf79b719976b1fa5732ee1b5356e4e8b755b433d378"),
    (15, "v103_restore_12_purchase", "4e4c2f15d3c180f84caeb869977c7b7a711dc20658da2d0a9cf7bbe373902bc7"),
    (16, "v105_restore_22_purchase", "7972217a938a2ed89dc7821ba39fa382188be52edc1202fb0a501f4bb9cc7a66"),
)
CAHE = ROOT / "results/submissions/cahe_purchase_huber/cahe_cp_huber_201409_NO-GO.csv"
CAHE_HISTORY = ROOT / "results/metrics/cahe_purchase_huber/daily.csv"
CAHE_HASH = "e26d3676b85acb185814edd0c8371b021bf7abbd99bf4d8bb28ac28967271a72"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def submission_bytes(frame):
    if (not frame.index.equals(SUBMISSION_DATES) or tuple(frame.columns) != TARGETS
            or any(dtype.kind not in "iu" for dtype in frame.dtypes) or frame.lt(0).any().any()):
        raise ValueError("Submission needs 30 ordered September dates and two nonnegative integer targets")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerows((f"{day:%Y%m%d}", purchase, redeem)
                     for day, (purchase, redeem) in zip(frame.index, frame.itertuples(index=False, name=None)))
    return output.getvalue().encode("ascii")


def read_reference(path, digest, *, dtype="int64"):
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA256 for {path}")
    frame = pd.read_csv(io.BytesIO(payload), header=None, names=["date", *TARGETS],
                        dtype={"date": str}).set_index("date")
    frame.index = pd.to_datetime(frame.index, format=DATE_FORMAT)
    if not frame.index.equals(SUBMISSION_DATES):
        raise ValueError(f"Unexpected reference dates in {path}")
    return frame.astype(dtype)


def reproduce_exact(reference_dir=None):
    base = read_reference(SUBMISSIONS / "v40a_moderate.csv", BASE_HASH)
    trace = {}
    exact = apply_expert_rules(base, trace=trace)
    for step, name, expected in CHECKPOINTS:
        if step is None:
            # Step 13 contains both v93's purchase and v94's redeem changes.
            checkpoint = trace[RULES[11]].assign(purchase=trace[RULES[12]].purchase)
        else:
            checkpoint = trace[RULES[step - 1]]
        payload = submission_bytes(checkpoint)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Expert replay differs from upstream {name}")
        if reference_dir is not None:
            path = reference_dir / f"{name}.csv"
            if payload != path.read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError(f"Expert replay differs from reference file {path}")
    return base, exact


def _fold_scores(actual, prediction):
    from experiments.stage4 import cliff_points, summarize_fold

    if not prediction.index.equals(actual.index):
        raise ValueError("Backtest dates are not aligned")
    if prediction.shape[1] == 2:
        result = summarize_fold(actual.to_numpy(), prediction.to_numpy())
    else:
        error = (prediction.purchase - actual.purchase).abs() / actual.purchase
        result = {"purchase_cliff": float(30 * cliff_points(error).mean()),
                  "purchase_bias": float(prediction.purchase.sum() / actual.purchase.sum() - 1)}
    for target in prediction:
        result[f"{target}_wape"] = float((prediction[target] - actual[target]).abs().sum() / actual[target].sum())
    return result


def backtest(daily, calendar):
    from experiments.stage4 import fold_windows
    from src.models.rog_v105 import MODEL_WEIGHTS, blend, fit_members, integer_cents

    archived = pd.read_csv(CAHE_HISTORY, parse_dates=["date"])
    rows, details = [], []
    for fold, (kind, dates) in fold_windows().items():
        if kind != "month":
            continue
        # Each month is issued once, with no updates from actuals inside the horizon.
        cutoff = dates[0] - pd.Timedelta(days=1)
        actual = daily.loc[dates]
        members = fit_members(daily, dates, calendar)
        base = integer_cents(blend(members))
        experts = apply_expert_rules(base)
        variants = {name: integer_cents(frame) for name, frame in members.items()}
        variants.update(blend=base, blend_experts_dom=experts)
        variants.update({f"blend_without_{name}": integer_cents(blend(members, omit=name))
                         for name in MODEL_WEIGHTS})
        variants.update({f"experts_without_{name}": apply_expert_rules(base, omit=[name]) for name in RULES})

        cahe = archived.loc[archived.fold.eq(fold) & archived.primary].set_index("date", verify_integrity=True)
        if not cahe.index.equals(dates) or not np.array_equal(cahe.actual, actual.purchase):
            raise ValueError(f"CAHE actuals or dates differ from raw data for {fold}")
        if cahe.scope.eq("full_cahe").all() and cahe.b_redeem.notna().all():
            variants["cahe_cp_huber"] = cahe[["b", "b_redeem"]].set_axis(TARGETS, axis=1)
        elif cahe.scope.eq("component").all():
            variants["cahe_cp_huber_purchase_component"] = cahe[["b"]].rename(columns={"b": "purchase"})
        else:
            raise ValueError(f"Unexpected CAHE comparison scope for {fold}")

        full_score = _fold_scores(actual, experts)["cliff"]
        for name, pred in variants.items():
            label = "purchase_component" if pred.shape[1] == 1 else "both_targets"
            scores = _fold_scores(actual, pred)
            rows.append({"fold": fold, "cutoff": f"{cutoff:%Y-%m-%d}", "days": len(dates),
                         "method": name, "scope": label, **scores,
                         "omission_delta_cliff": (scores["cliff"] - full_score
                                                  if name.startswith("experts_without_") else None)})
            if not name.startswith(("experts_without_", "blend_without_")):
                details.append(actual.add_suffix("_actual").join(pred.add_suffix("_forecast")).assign(
                    fold=fold, method=name, scope=label,
                ))
        base_score = _fold_scores(actual, base)["cliff"]
        print(f"{fold}: blend proxy {base_score:.3f}, after expert rules {full_score:.3f}", flush=True)
    return pd.DataFrame(rows), pd.concat(details).rename_axis("date").reset_index()


def compare_september(forecasts):
    pairs = (
        ("v40a_frozen", "v105_original"), ("v105_exact", "v105_original"),
        ("v40a_rebuilt", "v40a_frozen"), ("v105_end_to_end", "v105_original"),
        ("v105_end_to_end", "v40a_rebuilt"), ("v105_original", "cahe_cp_huber"),
        ("v105_end_to_end", "cahe_cp_huber"),
    )
    joined = pd.DataFrame(index=SUBMISSION_DATES.rename("date"))
    for name, frame in forecasts.items():
        joined = joined.join(frame.add_prefix(f"{name}_"))
    summaries = []
    for candidate, reference in pairs:
        delta = forecasts[candidate] - forecasts[reference]
        tag = f"{candidate}_minus_{reference}"
        joined = joined.join(delta.add_prefix(f"{tag}_"))
        for target in TARGETS:
            difference = delta[target]
            ref = forecasts[reference][target]
            summaries.append({
                "candidate": candidate, "reference": reference, "target": target,
                "changed_days": int(difference.ne(0).sum()), "mean_abs_delta_cents": difference.abs().mean(),
                "mean_abs_relative_delta": (difference.abs() / ref).mean(), "bias_vs_reference": difference.sum() / ref.sum(),
                "max_abs_delta_cents": difference.abs().max(),
                "max_delta_date": f"{difference.abs().idxmax():%Y-%m-%d}" if difference.ne(0).any() else None,
            })
    return joined.reset_index(), pd.DataFrame(summaries)


def run(args):
    if args.sample is not None:
        read_sample(args.sample)
    base, exact = reproduce_exact(args.reference_dir)
    args.submissions.mkdir(parents=True, exist_ok=True)
    exact_path = args.submissions / "v105_exact.csv"
    exact_path.write_bytes(submission_bytes(exact))
    print(f"{exact_path}: {len(exact) * len(TARGETS)} values verified across {len(CHECKPOINTS)} upstream checkpoints")
    if args.mode == "exact":
        return

    from src.features.calendar import build_calendar
    from src.models.rog_v105 import (
        MODEL_WEIGHTS,
        blend,
        fit_members,
        integer_cents,
        load_daily,
    )

    cutoff = SUBMISSION_DATES[0] - pd.Timedelta(days=1)
    daily = load_daily(args.raw, cutoff)
    calendar = build_calendar(daily.index[0], "2014-10-07").set_index("report_date")
    members = fit_members(daily, SUBMISSION_DATES, calendar)
    rebuilt = integer_cents(blend(members))
    end_to_end = apply_expert_rules(rebuilt)
    (args.submissions / "v105_end_to_end.csv").write_bytes(submission_bytes(end_to_end))

    original = (read_reference(args.reference_dir / "v105_restore_22_purchase.csv", CHECKPOINTS[-1][2])
                if args.reference_dir is not None else exact)
    cahe = read_reference(CAHE, CAHE_HASH, dtype=float)
    september, differences = compare_september({
        "v40a_frozen": base, "v105_original": original, "v105_exact": exact,
        "v40a_rebuilt": rebuilt, "v105_end_to_end": end_to_end, "cahe_cp_huber": cahe,
    })
    september = september.merge(
        pd.concat(members, axis=1).set_axis(
            [f"member_{name}_{target}" for name in members for target in TARGETS], axis=1,
        ).rename_axis("date").reset_index(), on="date", validate="one_to_one",
    )
    folds, fold_daily = backtest(daily, calendar)
    args.metrics.mkdir(parents=True, exist_ok=True)
    tables = {"september_daily": september, "september_differences": differences,
              "backtest_folds": folds, "backtest_daily": fold_daily}
    for name, data in tables.items():
        data.to_csv(args.metrics / f"{name}.csv", index=False, lineterminator="\n", float_format="%.10f")

    manifest = {
        "upstream_commit": UPSTREAM, "frozen_base_sha256": BASE_HASH,
        "verified_checkpoints": {name: digest for _, name, digest in CHECKPOINTS},
        "raw_sha256": file_hash(args.raw), "history_days": len(daily), "cutoff": f"{cutoff:%Y-%m-%d}",
        "cahe_september_sha256": CAHE_HASH, "cahe_backtest_sha256": file_hash(CAHE_HISTORY),
        "weights": MODEL_WEIGHTS, "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "lightgbm", "statsmodels")},
        "output_sha256": {name: file_hash(args.submissions / name)
                          for name in ("v105_exact.csv", "v105_end_to_end.csv")},
    }
    (args.metrics / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("exact", "all"), default="all")
    parser.add_argument("--raw", type=Path, default=RAW, help="Tianchi user_balance_table.csv")
    parser.add_argument("--sample", type=Path, help="Optional local sample to validate the submission format")
    parser.add_argument("--reference-dir", type=Path, help="Optional results/ from the pinned upstream commit")
    parser.add_argument("--submissions", type=Path, default=SUBMISSIONS)
    parser.add_argument("--metrics", type=Path, default=METRICS)
    run(parser.parse_args())
