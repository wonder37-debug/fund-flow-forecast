"""Independently reload the local CUDA checkpoints and audit all released forecasts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.deep_closeout import CONFIG, Network, load_panel
from experiments.final_deep import CHANNEL
from experiments.final_deep_replay import forecast_groups


@torch.inference_mode()
def replay(args):
    origins, past, features, anchor, _ = load_panel(args.daily)
    keys = ["config", "stage", "seed", "issue", "step"]
    day = pd.read_csv(args.out / "daily.csv", parse_dates=["date"])
    weights = pd.read_csv(args.out / "weights.csv")
    groups = forecast_groups(weights, day, keys, "file", "deep_closeout")
    if len(weights) != 768:
        raise ValueError("Expected 768 frozen checkpoints")
    log = []
    for name, rows in weights.groupby("config"):
        cfg = CONFIG[name]
        k = {"full": past.shape[-1], "business": 2 + len(CHANNEL), "targets": 2}[cfg.history]
        x = past[:, -cfg.days :, :k]
        f = features[cfg.features]
        model = Network(cfg, k, f.shape[-1]).cuda().eval()
        for row in rows.itertuples():
            path = args.weights / row.file
            if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
                raise ValueError(f"Checkpoint SHA256 mismatch: {row.file}")
            model.load_state_dict(torch.load(path, weights_only=True))
            idx = origins.get_loc(row.issue)
            pred = anchor[idx] * model(x[idx : idx + 1], f[idx : idx + 1])[0].clamp(-1, 1).exp()
            archived = groups.get_group(tuple(getattr(row, key) for key in keys)).sort_values("date")
            if not pd.DatetimeIndex(archived.date).equals(pd.date_range(row.issue, periods=30)):
                raise ValueError(f"Forecast dates differ for {row.file}")
            ref = archived[["purchase", "redeem"]].to_numpy()
            actual = pred.cpu().numpy()
            np.testing.assert_allclose(actual, ref, rtol=1e-6, atol=0)
            log.append({"file": row.file, "max_relative_error": np.abs(actual / ref - 1).max()})
    if args.report is not None:
        pd.DataFrame(log).to_csv(args.report, index=False, mode="x")
    print(f"{len(log)} CUDA checkpoints reproduced; max relative error "
          f"{max(row['max_relative_error'] for row in log):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/deep_closeout"))
    parser.add_argument("--out", type=Path, default=Path("results/metrics/deep_closeout"))
    parser.add_argument("--report", type=Path, help="Optional new report path")
    replay(parser.parse_args())
