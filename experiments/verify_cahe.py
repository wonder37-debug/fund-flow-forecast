"""Reproduce the three scored September submissions from frozen predictions."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT
from experiments.final_deep_evaluation import PROTECTION
from experiments.verify_mech1 import EXPECTED, RELEASE
from src.features.calendar import build_calendar

ARCHIVE = ROOT / "results/submissions/deep_closeout"
PANEL = ROOT / "results/metrics/deep_closeout/ensemble_daily.csv"
SUBMISSIONS = {
    "final_itransformer_5seed.csv": "032c4bfac87f271002087715d2a4f9b15ad3d89f1b252e79fb502f30937aa133",
    "final_neural_pair_5seed.csv": "11bedbf4b2272ec3c440de26b6b844f6a7be87dd776a8e5828133b0c75470f18",
    "final_mech1_neural_pair_P10.csv": "98e645b44519404a2790536519a61a74327971aa92d3b6aae7a2f96fe759138a",
}
DATES = pd.date_range("2014-09-01", "2014-09-30")


def reproduce():
    base_bytes = RELEASE.read_bytes()
    if hashlib.sha256(base_bytes).hexdigest() != EXPECTED:
        raise ValueError("CAHE-Base SHA256 mismatch")
    base = pd.read_csv(RELEASE, header=None, names=["date", "purchase", "redeem"], dtype=str)
    if list(base.date) != list(DATES.strftime("%Y%m%d")):
        raise ValueError("Invalid CAHE-Base dates")

    archive = pd.read_csv(PANEL, dtype=str)
    september = archive.loc[archive.fold.eq("september")]
    models = {}
    for name in ("inverted", "mlp", "pair", "mix_pair"):
        frame = september.loc[september.model.eq(name), ["date", "purchase", "redeem"]]
        if list(frame.date) != list(DATES.strftime("%Y-%m-%d")):
            raise ValueError(f"Invalid September dates for {name}")
        if not np.isfinite(frame[["purchase", "redeem"]].astype(float)).all().all():
            raise ValueError(f"Invalid September prediction for {name}")
        models[name] = frame.reset_index(drop=True)

    fields = ["purchase", "redeem"]
    pair = models["pair"][fields].astype(float)
    np.testing.assert_array_equal(
        pair, (models["inverted"][fields].astype(float) + models["mlp"][fields].astype(float)) / 2
    )
    calendar = build_calendar(DATES[0], DATES[-1])
    protected = calendar[PROTECTION].any(axis=1)
    ordinary = ~protected
    mix = models["mix_pair"].purchase
    np.testing.assert_allclose(
        mix[ordinary].astype(float),
        0.9 * base.purchase[ordinary].astype(float) + 0.1 * pair.purchase[ordinary],
        rtol=1e-15, atol=0,
    )
    np.testing.assert_allclose(
        mix[protected].astype(float), base.purchase[protected].astype(float), rtol=1e-15, atol=0
    )

    inverted_csv = models["inverted"][fields].astype(float).round().astype("int64")
    pair_csv = pair.round().astype("int64")
    champion = base[fields].copy()
    # Use frozen decimal strings for the blend and preserve the base strings on protected days.
    champion.loc[ordinary, "purchase"] = mix[ordinary]
    return {
        name: frame.assign(date=base.date)[["date", *fields]]
        .to_csv(header=False, index=False, lineterminator="\n").encode("ascii")
        for name, frame in zip(SUBMISSIONS, (inverted_csv, pair_csv, champion), strict=True)
    }


def verify(output: Path | None = None):
    files = reproduce()
    for name, data in files.items():
        digest = hashlib.sha256(data).hexdigest()
        if digest != SUBMISSIONS[name] or (ARCHIVE / name).read_bytes() != data:
            raise ValueError(f"Scored submission differs: {name} ({digest})")
        print(f"{name}  SHA256 {digest}")
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        destinations = {name: output / name for name in files}
        for name, path in destinations.items():
            if (path.exists() or path.is_symlink()) and path.read_bytes() != files[name]:
                raise FileExistsError(f"Existing output differs: {path}")
        for name, path in destinations.items():
            try:
                with path.open("xb") as stream:
                    stream.write(files[name])
            except FileExistsError:
                if path.read_bytes() != files[name]:
                    raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional directory for verified CSV copies")
    verify(parser.parse_args().output)
