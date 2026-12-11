"""Paired CPU refits of the four archived V1 redemption members."""
import argparse
import json
from functools import partial
from importlib.metadata import version
from pathlib import Path
import platform
import warnings

import numpy as np
import pandas as pd

from experiments.highscore_codex import DATES, ROOT, digest
from experiments.stage3 import read_daily
from experiments.stage35_ensemble import archive_inputs, load_pipeline
from experiments.stage4 import END, fold_windows
from experiments.stage4_models import AMOUNTS, archive_run
from experiments.stage52_members import MEMBERS

CONFIG = ROOT / "configs/highscore_codex_redeem.json"


def windows():
    result = {"april": ("warm", pd.date_range("2014-04-01", periods=30)), **fold_windows(),
              "september": ("deploy", DATES)}
    for name, (family, dates) in list(result.items()):
        if family == "month" and len(dates) != 30:
            result[f"{name}_fixed"] = ("fixed30", dates[:30])
    return result


def smooth_direct(module, series, horizon, model_cls, epochs, lr, decay, beta):
    """Same windows, seed and optimizer as V1, with SmoothL1 on log units."""
    torch = module.torch
    x, y = [], []
    for i in range(len(series) - 28 - horizon + 1):
        x.append(series[i:i + 28])
        y.append(series[i + 28:i + 28 + horizon])
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    torch.manual_seed(module.SEED)
    model = model_cls(28, horizon)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = torch.nn.functional.smooth_l1_loss(model(x), y, beta=beta)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        last = torch.as_tensor(series[-28:][None], dtype=torch.float32)
        return model(last).numpy()[0, :, 1]


def upgraded(module, future, state, config):
    train, x, f = (state[key] for key in ("tr_trunc", "Xr_tr", "Xr_tg"))
    y = state["yr_tr"]
    tr, tg = state["br_tr"], state["br_tg"]
    delta = config["native_log_delta"]
    catboost = module.CatBoostRegressor(
        loss_function=f"Huber:delta={delta}", iterations=150, learning_rate=.04,
        depth=3, l2_leaf_reg=5, random_seed=module.SEED, verbose=0,
    )
    catboost.fit(x, state["zr_tr"])
    # Center the target so LightGBM's Huber threshold is measured relative to a typical day.
    level = np.median(y)
    lgb_values = {}
    for suffix, alpha in zip(("lgbm_amount", "lgbm_local"), config["native_lgb_alpha"], strict=True):
        lightgbm = module.lgb.LGBMRegressor(
            objective="huber", alpha=alpha, n_estimators=80, learning_rate=.05,
            max_depth=3, num_leaves=7, min_child_samples=8, subsample=.8, colsample_bytree=.8,
            random_state=module.SEED, verbose=-1,
        )
        lightgbm.fit(x[:, :17], (y - level) / level)
        lgb_values[suffix] = level * (1 + lightgbm.predict(f[:, :17]))
    predictions = {
        "catboost": tg * np.exp(np.clip(catboost.predict(f), -.4, .4)),
        **lgb_values,
        "nlinear": np.exp(smooth_direct(module, state["y2d_log"], len(future), module.NLinearModel,
                                       150, .01, .01, delta)),
        "minisofts": tg * np.exp(np.clip(smooth_direct(module, state["multi_ch"], len(future),
                                                       module.MiniSOFTS, 120, .005, .02, delta), -.4, .4)),
    }
    return {name: module.apply_isomorphic_holiday_calibration(train, future, tr, tg, pred, AMOUNTS[1])[0]
            for name, pred in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--daily", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    module = load_pipeline(args.archive.resolve(), "v1")
    module.torch.set_num_threads(2)
    module.lgb.LGBMRegressor = partial(module.lgb.LGBMRegressor, n_jobs=2)
    module.CatBoostRegressor = partial(module.CatBoostRegressor, allow_writing_files=False, thread_count=2)
    daily = read_daily(args.daily.resolve(), END)
    rows = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "X does not have valid feature names", UserWarning)
        for name, (family, dates) in windows().items():
            print(f"Refit {name}, {len(dates)} days, cutoff {(dates[0] - pd.Timedelta(days=1)).date()}", flush=True)
            source, future = archive_inputs(module, "v1", daily.loc[daily.report_date.lt(dates[0])], dates)
            _, _, members, state = archive_run(module, source, future)
            newer = upgraded(module, future, state, config)
            frame = pd.DataFrame({"date": dates, "fold": name, "family": family, "origin": dates[0]})
            for member in MEMBERS:
                before, _ = module.apply_isomorphic_holiday_calibration(
                    state["tr_trunc"], future, state["br_tr"], state["br_tg"], members[member][:, 1], AMOUNTS[1]
                )
                frame["old_" + member] = before
                frame["new_" + member] = newer[member]
            frame["new_lgbm_local"] = newer["lgbm_local"]
            rows.append(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(output, lineterminator="\n", index=False)
    output.with_suffix(".json").write_text(json.dumps({
        "archive_sha256": digest(Path(module.__file__)), "aggregate_sha256": digest(args.daily),
        "python": platform.python_version(), "platform": platform.platform(), "torch_threads": 2,
        "versions": {name: version(name) for name in ("numpy", "pandas", "torch", "catboost", "lightgbm")},
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
