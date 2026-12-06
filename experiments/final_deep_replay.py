"""Check every archived checkpoint hash and replay its 30-day CUDA forecast."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.final_deep import MACRO, SPECS, build_model, tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/metrics/final_deep"))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/final_deep"))
    args = parser.parse_args()
    daily = pd.read_parquet(args.daily).set_index("report_date")
    daily[MACRO] = daily[MACRO].ffill().fillna(0)
    rows = []
    for spec in SPECS:
        origins, (x, f, anchor, _) = tensors(daily, spec)
        model = build_model(spec, x.shape[-1], f.shape[-1]).cuda().eval()
        issued = pd.read_csv(args.out/f"daily_{spec.name}.csv", parse_dates=["date"])
        for record in pd.read_csv(args.out/f"training_{spec.name}.csv").itertuples():
            path = args.weights/record.weights
            if hashlib.sha256(path.read_bytes()).hexdigest() != record.sha256:
                raise ValueError(f"Digest mismatch for {path}")
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cuda"))
            forecast = issued[(issued.fold == record.fold) & (issued.seed == record.seed)].sort_values("date")
            idx = origins.get_loc(forecast.date.iloc[0])
            with torch.no_grad():
                replay = (anchor[idx] * model(x[idx:idx+1], f[idx:idx+1])[0].clamp(-1, 1).exp()).cpu().numpy()
            expected = forecast[["purchase", "redeem"]].to_numpy()
            np.testing.assert_allclose(replay, expected, rtol=1e-6)
            rows.append(dict(model=spec.name, fold=record.fold, seed=record.seed,
                             max_relative_error=np.max(np.abs(replay/expected-1))))
    pd.DataFrame(rows).to_csv(args.out/"checkpoint_replay.csv", index=False)
    print(f"{len(rows)} checkpoint forecasts verified")


if __name__ == "__main__":
    main()
