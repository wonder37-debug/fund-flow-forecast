"""CAHE Ensemble. Fit each monthly origin from the three raw tables on CPU."""
import argparse
import hashlib
import json
import platform
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.deep_closeout import SEEDS, prepare_panel
from src.data.cahe import load_daily
from src.models.cahe_expert_causal import predict_causal_purchase_huber as predict_cp_huber
from src.models.cahe_ensemble import ENSEMBLE_CONFIG, ORIGINS, PROTECTED, calendar
from src.models.cahe_tne import apply_whc, predict_tne
from src.models.cahe_neural import NETWORKS, fit_purchase_network

INPUTS = ("user_balance_table.csv", "mfd_day_share_interest.csv", "mfd_bank_shibor.csv")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def refit(past, issue):
    dates = pd.date_range(issue, periods=30, name="date")
    cutoff = issue - pd.Timedelta(days=1)
    if not past.index.equals(pd.date_range("2013-07-01", cutoff)):
        raise ValueError("The training history must end exactly one day before issue")
    panel = prepare_panel(past, device="cpu")
    if panel[0][-1] != issue or not torch.isnan(panel[-1][-1]).all():
        raise ValueError("Forecast labels must be unavailable")
    out = pd.DataFrame(index=dates)
    log = []
    for name in NETWORKS:
        keys = []
        for seed in SEEDS:
            keys.append(f"{name}_{seed}")
            out[keys[-1]] = fit_purchase_network(panel, issue, name, seed, log)
        out[name] = out[keys].mean(axis=1)

    for name, cfg in [
        ("cp_huber", ENSEMBLE_CONFIG),
        ("no_payday", replace(ENSEMBLE_CONFIG, use_payday_10_15_work=False)),
    ]:
        if name == "no_payday" and issue == ORIGINS[-1]:
            continue
        cp, fit = predict_cp_huber(past, cutoff=cutoff, pred_dates=dates, config=cfg)
        if not fit.converged:
            raise ArithmeticError(f"{issue}: {name} {fit.status}")
        log.append(dict(model=name, step=fit.iterations, rows=fit.n_samples, status=fit.status,
                        rank=int(fit.rank), features=fit.n_features, scale=fit.scale))
        out[name] = cp.cp_huber
        if name == "cp_huber":
            out["cp_ols"] = cp.cp_ols
    out = out.join(predict_tne(past, dates, log))
    out["redeem"] = apply_whc(past, dates, out.tne.to_numpy())
    if not np.isfinite(out).all().all() or out[["cp_huber", *NETWORKS, "redeem"]].le(0).any().any():
        raise ArithmeticError("Invalid component forecasts")
    out["protected"] = calendar().set_index("report_date").loc[dates, PROTECTED].any(axis=1)
    return out, log


def train(raw, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    metadata = {
        "model": "CAHE Ensemble", "python": platform.python_version(), "os": platform.platform(),
        "machine": platform.machine(), "device": "cpu", "torch_threads": torch.get_num_threads(),
        "packages": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "torch", "scikit-learn", "lightgbm", "catboost",
            "threadpoolctl", "joblib", "statsmodels", "pyarrow", "pytest", "matplotlib")},
        "inputs_sha256": {name: digest(raw / name) for name in INPUTS},
        "calendar_sha256": digest(Path(__file__).resolve().parents[1] / "configs/holiday_calendar.json"),
        "config": asdict(ENSEMBLE_CONFIG), "seeds": SEEDS,
        "networks": [dict(asdict(cfg), name=name) for name, cfg in NETWORKS.items()],
        "horizon": 30, "origins": ORIGINS.strftime("%Y-%m-%d").tolist(),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8", newline="\n")
    for issue in ORIGINS:
        cutoff = issue - pd.Timedelta(days=1)
        past = load_daily(raw, cutoff)
        frame, log = refit(past, issue)
        frame.to_csv(output / f"{issue:%Y%m%d}.csv", lineterminator="\n")
        with (output / "training.jsonl").open("a", encoding="utf8", newline="\n") as stream:
            for row in log:
                stream.write(json.dumps(dict(issue=str(issue.date()), cutoff=str(cutoff.date()), **row),
                                        allow_nan=False) + "\n")
        print(f"{issue.date()}: trained 7 families, {len(past)} observed days, last {cutoff.date()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.raw, args.out)
