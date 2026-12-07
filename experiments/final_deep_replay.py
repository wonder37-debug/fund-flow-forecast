"""Check every archived checkpoint hash and replay its 30-day CUDA forecast."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

def forecast_groups(weights, issued, keys, file_column, label):
    if (
        weights.empty or weights[keys + [file_column]].isna().any().any()
        or weights.duplicated(keys).any() or weights[file_column].duplicated().any()
        or issued[keys + ["date"]].isna().any().any()
        or issued.duplicated(keys + ["date"]).any()
    ):
        raise ValueError(f"{label}: invalid or duplicate checkpoint inventory")
    groups = issued.groupby(keys)
    expected = pd.MultiIndex.from_frame(weights[keys])
    actual = groups.size().index
    if not expected.sort_values().equals(actual.sort_values()) or not groups.size().eq(30).all():
        raise ValueError(f"{label}: checkpoint inventory differs from forecast inventory")
    return groups


def main():
    import torch

    from experiments.final_deep import MACRO, SEEDS, SPECS, build_model, tensors
    from experiments.final_deep_evaluation import reference

    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/metrics/final_deep"))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/final_deep"))
    parser.add_argument("--report", type=Path, help="Optional new report path")
    args = parser.parse_args()
    daily = pd.read_parquet(args.daily).set_index("report_date")
    daily[MACRO] = daily[MACRO].ffill().fillna(0)
    dates = reference().reset_index().groupby("fold").date.min()
    expected_keys = pd.MultiIndex.from_product([dates.index, SEEDS]).sort_values()
    keys = ["fold", "seed"]
    rows = []
    for spec in SPECS:
        issued = pd.read_csv(args.out/f"daily_{spec.name}.csv", parse_dates=["date"])
        records = pd.read_csv(args.out/f"training_{spec.name}.csv")
        groups = forecast_groups(records, issued, keys, "weights", spec.name)
        if not expected_keys.equals(groups.size().index.sort_values()):
            raise ValueError(f"{spec.name}: missing frozen fold or seed")
        origins, (x, f, anchor, _) = tensors(daily, spec)
        model = build_model(spec, x.shape[-1], f.shape[-1]).cuda().eval()
        for record in records.itertuples():
            path = args.weights/record.weights
            if hashlib.sha256(path.read_bytes()).hexdigest() != record.sha256:
                raise ValueError(f"Digest mismatch for {path}")
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cuda"))
            forecast = groups.get_group((record.fold, record.seed)).sort_values("date")
            issue = dates.loc[record.fold]
            if not pd.DatetimeIndex(forecast.date).equals(pd.date_range(issue, periods=30)):
                raise ValueError(f"Forecast dates differ for {path}")
            idx = origins.get_loc(issue)
            with torch.no_grad():
                replay = (anchor[idx] * model(x[idx:idx+1], f[idx:idx+1])[0].clamp(-1, 1).exp()).cpu().numpy()
            expected = forecast[["purchase", "redeem"]].to_numpy()
            np.testing.assert_allclose(replay, expected, rtol=1e-6)
            rows.append(dict(model=spec.name, fold=record.fold, seed=record.seed,
                             max_relative_error=np.max(np.abs(replay/expected-1))))
    if args.report is not None:
        pd.DataFrame(rows).to_csv(args.report, index=False, mode="x")
    print(f"{len(rows)} checkpoint forecasts verified; max relative error "
          f"{max(row['max_relative_error'] for row in rows):.3g}")


if __name__ == "__main__":
    main()
