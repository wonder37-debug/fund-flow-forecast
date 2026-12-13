"""Rebuild the post-forecast audit from the two pinned public archives, without running their code."""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.verify_cahe_purchase_huber import SCORED
from src.models.cahe_route_a import TARGETS
from src.submission import SUBMISSION_DATES

# Values transcribed from STRATEGY_153.md and comments naming the parent score.
# Leave all other branches unscored, even when the filename implies an improvement.
SCORES = {
    53: 148.5329, 56: 149.2324, 58: 152.7669, 60: 153.2967, 71: 153.9821,
    72: 150.9843, 73: 157.4080, 74: 156.7503, 75: 153.6216, 76: 153.6081,
    77: 156.6209, 78: 155.6884, 79: 156.3892, 83: 155.6625, 87: 150.6219,
    93: 160.8975, 94: 163.7188, 100: 165.2303, 103: 166.0424, 105: 167.3019,
}
V105 = "7972217a938a2ed89dc7821ba39fa382188be52edc1202fb0a501f4bb9cc7a66"
ROUND80 = "0861ef4ddb5ccbc48cea0431692c1d0b78bb8e5dd696715489521800908f7928"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def amounts(path):
    frame = pd.read_csv(path, header=None, names=["date", *TARGETS], dtype={"date": str})
    frame.index = pd.to_datetime(frame.pop("date"), format="%Y%m%d")
    if (not frame.index.equals(SUBMISSION_DATES) or not np.isfinite(frame).all().all()
            or frame.le(0).any().any()):
        raise ValueError(f"Invalid September predictions in {path}")
    return frame.round().astype("int64")


def audit(source, round80, out):
    root = source / "results"
    v105 = root / "v105_restore_22_purchase.csv"
    if digest(v105) != V105 or digest(round80) != ROUND80:
        raise ValueError("Unexpected public prediction fingerprint")
    rows, edits = [], []
    for script in sorted(source.glob("v[0-9]*_*.py")):
        code = script.read_text(encoding="utf8")
        match = re.search(r'read_csv\(RESULTS / "(v\d+[^"]*\.csv)"', code)
        if not match:
            continue  # No explicit archived prediction parent (e.g. a fresh fit).
        parent = root / match[1]
        old = amounts(parent)
        previous = int(re.match(r"v(\d+)", parent.name)[1])
        number = int(re.match(r"v(\d+)", script.name)[1])
        for child in sorted(root.glob(f"v{number}_*.csv")):
            delta = amounts(child) - old
            count = int(delta.ne(0).sum().sum())
            change = (SCORES[number] - SCORES[previous]
                      if number in SCORES and previous in SCORES else None)
            rows.append(dict(version=number, script=script.name, parent=parent.name, child=child.name,
                             parent_sha256=digest(parent), child_sha256=digest(child),
                             score=SCORES.get(number), score_delta=change, changed=count))
            for target in TARGETS:
                for date, value in delta.loc[delta[target].ne(0), target].items():
                    edits.append(dict(child=child.name, date=date, target=target, delta_cents=value))
    lineage = pd.DataFrame(rows).sort_values("version", kind="stable")
    if not set(SCORES).issubset(lineage.version):
        raise ValueError("Scored branches missing from public archive")
    out.mkdir(parents=True, exist_ok=False)
    lineage.to_csv(out / "lineage.csv", index=False, float_format="%.4f", lineterminator="\n")
    pd.DataFrame(edits).to_csv(out / "edits.csv", index=False, lineterminator="\n")
    base = amounts(SCORED)
    gaps = pd.concat({name: (amounts(path) - base).stack() for name, path in
                      [("rog_gap", v105), ("lebmar_gap", round80)]}, axis=1)
    gaps.index.names = ["date", "target"]
    gaps.to_csv(out / "gaps.csv", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("round80", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.source, args.round80, args.out)
