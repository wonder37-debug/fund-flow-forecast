"""Construct the post-score ablation from verified, immutable September forecasts."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from experiments.cahe_reference_audit import amounts
from experiments.stage4 import ROOT
from experiments.verify_cahe_purchase_huber import SCORED, SCORED_SHA256
from src.submission import write_submission

ARCHIVE = ROOT / "results/submissions/cahe_candidates"
RANKING = ROOT / "results/metrics/cahe_candidates/ranking.csv"
FILENAME = "rest_salary_calendar_no25.csv"


def reconstruct():
    ranking = pd.read_csv(RANKING, index_col="method")
    if hashlib.sha256(SCORED.read_bytes()).hexdigest() != SCORED_SHA256:
        raise ValueError("Unexpected CAHE-CP-Huber baseline")
    base = amounts(SCORED)
    bank = {}
    for name in ("flat_25", "rest_and_salary", "joint_events", "calendar_redeem"):
        path = ARCHIVE / ranking.at[name, "file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != ranking.at[name, "sha256"]:
            raise ValueError(f"Unexpected fingerprint for {name}")
        bank[name] = amounts(path)

    flat, rest, joint = (bank[name] for name in ("flat_25", "rest_and_salary", "joint_events"))
    if not flat.purchase.equals(joint.purchase) or not rest.redeem.equals(flat.redeem):
        raise ValueError("The scored pairs are not isolated target edits")
    p_delta = rest.purchase - flat.purchase
    r_delta = joint.redeem - flat.redeem
    if (not flat.redeem.equals(base.redeem)
            or base.index[flat.purchase.ne(base.purchase)].day.tolist() != [25]
            or base.index[p_delta.ne(0)].day.tolist() != [13, 14, 15, 27]
            or base.index[r_delta.ne(0)].day.tolist() != [8, 28]):
        raise ValueError("Unexpected changed dates")
    controls = base.assign(redeem=base.redeem + r_delta)
    pd.testing.assert_frame_equal(controls, bank["calendar_redeem"])
    return controls.assign(purchase=base.purchase + p_delta)


def export(output):
    output.mkdir(parents=True, exist_ok=False)
    pred = reconstruct().rename_axis("report_date").reset_index()
    return write_submission(pred, output / FILENAME, ARCHIVE / "S_joint_events.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(export(parser.parse_args().out))
