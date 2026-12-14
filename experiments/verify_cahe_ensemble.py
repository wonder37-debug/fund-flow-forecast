"""Read-only checks on a finished release. Never called by training or prediction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cahe_ensemble import FILENAME, submission
from src.data.cahe import load_daily
from src.models.cahe_ensemble import ORIGINS, blend_purchase

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics"
SUB = ROOT / "results/submissions"
REFERENCE = SUB / "cahe_expert_causal/cahe_causal_v6_no_ridge_peak_ens_calR.csv"
ORIGINAL_HASH = "6492258d70eb4e36830e399ab7254a08308b30a52cfd4dc6a11f0d47291a8713"
SIDES = ["purchase", "redeem"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    frame = pd.read_csv(path, header=None, names=["date", *SIDES], index_col="date",
                        parse_dates=["date"], date_format="%Y%m%d", float_precision="round_trip")
    if not frame.index.equals(pd.date_range(ORIGINS[-1], periods=30)):
        raise ValueError("Expected September dates")
    return frame


def compare(metrics, delivery):
    ledger = json.loads((SUB / "online_submissions.json").read_bytes())
    records = {entry["id"]: entry for entry in ledger["submissions"]}
    course = records[ledger["coursework_submission_id"]]
    research = records[course["reference_submission_id"]]
    if sha(delivery) != course["csv_sha256"] or ROOT / course["csv_path"] != delivery:
        raise ValueError("Incorrect CAHE Ensemble submission")
    if research["csv_sha256"] != ORIGINAL_HASH or sha(REFERENCE) != ORIGINAL_HASH:
        raise ValueError("Incorrect original file")
    old, new = read_csv(REFERENCE), read_csv(delivery)
    for frame, file in ((old, REFERENCE), (new, delivery)):
        if submission(frame) != file.read_bytes():
            raise ValueError(f"Non-canonical cents or line endings: {file.name}")
    table = old.add_suffix("_old").join(new.add_suffix("_new"))
    info = {"original_sha256": sha(REFERENCE), "original_user_reported_score": research["online"]["score"],
            "refit_sha256": sha(delivery), "refit_score": course["online"]["score"], "identical": sha(delivery) == sha(REFERENCE)}
    for col in SIDES:
        diff = new[col] - old[col]
        ratio = diff / old[col]
        table[col + "_delta"], table[col + "_rel_delta"] = diff, ratio
        info[col] = dict(changed=int(diff.ne(0).sum()), mean_abs=float(diff.abs().mean()),
                         max_abs=int(diff.abs().max()), max_abs_day=str(diff.abs().idxmax().date()),
                         max_relative=float(ratio.abs().max()), max_relative_day=str(ratio.abs().idxmax().date()),
                         net_delta=int(diff.sum()))

    # Diagnose the old and new network contributions using the same refitted CP.
    frame = pd.read_csv(metrics / "training/20140901.csv", parse_dates=["date"],
                        index_col="date", float_precision="round_trip")
    archived = pd.read_csv(METRICS / "deep_closeout/ensemble_daily.csv", parse_dates=["date"])
    networks = archived.query("fold == 'september'").pivot(index="date", columns="model", values="purchase")
    for name, key in [("cp_itransformer", "inverted"), ("cp_mlp", "mlp")]:
        table[name + "_contribution_delta"] = (.05 * (frame[name] - networks[key])).mask(frame.protected, 0.)
    old_mix = blend_purchase(frame.assign(cp_itransformer=networks.inverted, cp_mlp=networks.mlp))
    np.testing.assert_array_equal(np.rint(old_mix), old.purchase)
    np.testing.assert_array_equal(np.rint(blend_purchase(frame)), new.purchase)
    table["protected"] = frame.protected
    table["purchase_source"] = np.where(frame.protected, "CP-Huber", "CP-Huber+CP-iTransformer+CP-MLP")

    base = read_csv(SUB / "cahe_purchase_huber/cahe_cp_huber_201409_NO-GO.csv").redeem
    old_audit = json.loads((METRICS / "cahe_expert_causal/summary.json").read_bytes())
    new_audit = json.loads((metrics / "audit.json").read_bytes())[str(ORIGINS[-1].date())]
    table["redeem_base_old"], table["redeem_base_new"] = base, frame.redeem
    table["redeem_base_delta"] = frame.redeem - base
    table["redeem_source"] = "TNE+WHC"
    for label, peak, actions, initial, expected in [
        ("old", old_audit["september_v6_peak_ensemble_audit"], old_audit["september_calendar_redeem_audit"],
         base, old.redeem),
        ("new", new_audit["peak"], new_audit["calendar_actions"], frame.redeem, new.redeem),
    ]:
        info[label + "_peak"] = dict(dates=peak["applied_dates"], multiplier=peak["multiplier"],
                                     components=[v["multiplier"] for v in peak["records"][:2]])
        factors = pd.Series(1., index=table.index)
        for date in peak["applied_dates"]:
            factors.at[pd.Timestamp(date)] = peak["multiplier"]
            table.loc[date, "redeem_source"] = "TNE+WHC+peak"
        for action in actions:
            if action["status"] == "applied":
                date = action["date"]
                factors.at[pd.Timestamp(date)] = action["multiplier"]
                table.loc[date, "redeem_source"] = "TNE+WHC+" + action["event_type"]
        np.testing.assert_array_equal(np.rint(initial * factors), expected)
        table["redeem_multiplier_" + label] = factors
    table["redeem_level_effect"] = table.redeem_base_delta * table.redeem_multiplier_old
    table["redeem_factor_effect"] = frame.redeem * (table.redeem_multiplier_new - table.redeem_multiplier_old)
    return table, info


def verify_run(run):
    reference = METRICS / "cahe_ensemble"
    paths = ["daily.csv", "folds.csv", "summary.csv", "audit.json", "training/training.jsonl",
             *[f"training/{d:%Y%m%d}.csv" for d in ORIGINS]]
    for name in paths:
        if sha(run / name) != sha(reference / name):
            raise ValueError(f"Independent rerun differs: {name}")
    if sha(run / FILENAME) != sha(SUB / "cahe_ensemble" / FILENAME):
        raise ValueError("Independent CSV differs from the published refit")
    print(f"Matched {len(paths)} files and {FILENAME}")


def verify_history(raw):
    """Separately aggregate truncated files and check every feature used for calibration."""
    end = ORIGINS[-1] - pd.Timedelta(days=1)
    daily = load_daily(raw, end)
    for issue in ORIGINS[:-1]:
        past = load_daily(raw, issue - pd.Timedelta(days=1))
        pd.testing.assert_frame_equal(past, daily.loc[daily.index < issue], check_exact=True)
        print(f"{issue.date()}: {len(past)} days x {past.shape[1]} fields match cutoff-only aggregation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-run", type=Path)
    parser.add_argument("--check-raw", type=Path)
    parser.add_argument("--write-comparison", type=Path)
    args = parser.parse_args()
    if args.check_run:
        verify_run(args.check_run)
    if args.check_raw:
        verify_history(args.check_raw)
    daily, summary = compare(METRICS / "cahe_ensemble", SUB / "cahe_ensemble" / FILENAME)
    print(json.dumps(summary, indent=2))
    if args.write_comparison:
        args.write_comparison.mkdir(parents=True, exist_ok=False)
        daily.to_csv(args.write_comparison / "differences.csv", lineterminator="\n")
        (args.write_comparison / "comparison.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n")
