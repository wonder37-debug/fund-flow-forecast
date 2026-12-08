"""Run Stage 6.4 with an unmodified, pinned upstream SOFTS checkout."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from experiments.chronos2 import RAW, development_scores, sha256_file
from experiments.softs_cache import cache_signature
from experiments.stage35_ensemble import DEFAULT_ARCHIVE, load_pipeline
from experiments.stage4 import ROOT, fold_windows, summarize_fold
from experiments.stage52_members import calendar_features, periodic_windows
from src.data.reference import load_ledger
from src.models.chronos2 import align_macro_strictly_past, load_macro_series, MACRO_COLS
from src.models.softs import CONFIGS, PARENTS, SEEDS, causal_groups, samples, train
from src.submission import SUBMISSION_DATES, write_submission

REV = "f5d35fd7c3e716b6383ce6d3cc42c131e32c3c44"
OUT = ROOT / "results/metrics/softs"
TARGETS = ["purchase", "redeem"]


def mini_batch(module, actual, dates, bases):
    past = actual.loc["2014-01-01":dates[0] - pd.Timedelta(days=1), TARGETS]
    frame = past.rename(columns=dict(zip(TARGETS, ["total_purchase_amt", "total_redeem_amt"])))
    source = module.add_calendar_features(frame.rename_axis("dt").reset_index())
    windows = periodic_windows(module, source, bases)
    known = module.add_calendar_features(pd.DataFrame({"dt": past.index.append(dates)}))
    cal = known[["is_workday", "is_holiday", "wd_sin", "wd_cos"]].to_numpy()
    h = len(dates)
    x, y = [], []
    for i in [*range(28, len(past) - h + 1), len(past)]:
        residual, base = windows[i]
        x.append(np.column_stack([residual, cal[i-28:i]]))
        if i < len(past):
            y.append(np.column_stack([np.log(past.iloc[i:i+h].to_numpy() / base[:h]), cal[i:i+h]]))
    return x, np.zeros((len(x), h, 1)), y, None, base[:h]


def make_batch(cfg, actual, grouped, macro, dates):
    cutoff = dates[0] - pd.Timedelta(days=1)
    fields = ["purchase", "consume", "transfer"] if cfg.split else TARGETS
    series = (grouped if cfg.groups else actual).loc[:cutoff, fields]
    if cfg.history:
        series = series.tail(cfg.history)
    n_targets = series.shape[1]
    values = series.to_numpy(dtype=float)
    if cfg.financial:
        future_safe = align_macro_strictly_past(macro, series.index, series.index, cutoff)
        values = np.column_stack([values, future_safe[list(MACRO_COLS)].to_numpy()])
    calendar = calendar_features(series.index.append(dates))
    return samples(values, calendar, n_targets, cfg.lookback, len(dates))


def controls(windows):
    sources = [("stage52/fold_metrics.csv", "minisofts"), ("stage52/hybrid_fold_metrics.csv", "masked_p_v1_r_hybrid"),
               ("reference_repair/fold_metrics.csv", "repair_recent28_amount_scale_purchase"),
               ("reference_repair/fold_metrics.csv", "original"), ("chronos2/fold_metrics.csv", "e6_target_specific_best"),
               ("stage61/fold_metrics.csv", "history_route_residual_ensemble4")]
    rows = []
    for source, name in sources:
        df = pd.read_csv(OUT.parent / source)
        df = df.loc[df.model.eq(name)].copy()
        if len(df) != len(windows) or set(zip(df.fold, df.family)) != {(k, v[0]) for k, v in windows.items()}:
            raise ValueError(f"Invalid control {name}")
        rows.append(df.assign(model="ref_" + name))
    return pd.concat(rows, ignore_index=True)


def run(upstream):
    git = ["git", "-C", str(upstream)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != REV:
        raise ValueError("Unexpected upstream revision")
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "models", "layers"], check=True)
    sys.path.insert(0, str(upstream.resolve()))
    from models.SOFTS import Model
    module = load_pipeline(DEFAULT_ARCHIVE, "v1")
    ledger, actual = load_ledger(RAW)
    grouped = causal_groups(ledger)
    for field in ["purchase", "redeem", "consume", "transfer"]:
        np.testing.assert_array_equal(grouped[field].sum(axis=1), actual[field])
    macro = load_macro_series(RAW)
    windows = fold_windows()
    manifest = dict(revision=REV, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    numpy=np.__version__, pandas=pd.__version__, seeds=SEEDS,
                    configs={k: asdict(v) for k, v in CONFIGS.items()})
    paths = [Path(__file__), ROOT / "src/models/softs.py", Path(module.__file__),
             ROOT / "experiments/stage52_members.py", ROOT / "src/features/calendar.py",
             ROOT / "configs/holiday_calendar.json", ROOT / "src/data/reference.py", ROOT / "src/models/chronos2.py",
             *(RAW / f for f in ["user_balance_table.csv", "mfd_day_share_interest.csv", "mfd_bank_shibor.csv"])]
    paths.extend(ROOT / name for name in (
        "experiments/softs_cache.py", "experiments/chronos2.py", "experiments/stage35_ensemble.py", "experiments/stage4.py",
        "experiments/stage4_models.py", "src/data/inputs.py", "src/evaluation.py",
        "src/submission.py", "src/models/baselines.py"))
    signature = cache_signature(manifest, paths, ROOT)
    manifest["cache_signature"] = signature
    cache = ROOT / "data/cache/softs" / signature
    cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    bases, scores, daily, logs = {}, [], [], []

    def predict(name, fold, dates):
        cfg = CONFIGS[name]
        batch = None
        preds = []
        for seed in SEEDS:
            path = cache / f"{fold}-{name}-{seed}.json"
            if path.exists():
                record = json.loads(path.read_text())
            else:
                if batch is None:
                    batch = (mini_batch(module, actual, dates, bases) if cfg.kind == "mini" else
                             make_batch(cfg, actual, grouped, macro, dates))
                pred, log = train(cfg, seed, Model, module.MiniSOFTS, batch, len(dates))
                if cfg.groups:
                    components = pred.reshape(len(dates), -1, 2).sum(axis=2)
                    pred = np.column_stack([components[:, 0], components[:, 1:].sum(axis=1)])
                record = dict(pred=pred.tolist(), **log)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, allow_nan=False))
                tmp.replace(path)
            preds.append(np.array(record["pred"]))
            logs.append(dict(fold=fold, model=name, seed=seed, **{k:v for k,v in record.items() if k != "pred"}))
        return [*preds, np.mean(preds, axis=0)]

    for fold, (family, dates) in windows.items():
        truth = actual.loc[dates, TARGETS].to_numpy()
        for name in CONFIGS:
            for seed, pred in zip([*SEEDS, "ensemble"], predict(name, fold, dates), strict=True):
                scores.append(dict(fold=fold, family=family, model=name, seed=str(seed), **summarize_fold(truth, pred)))
                daily.append(pd.DataFrame(dict(date=dates, fold=fold, model=name, seed=seed,
                            purchase=pred[:, 0], redeem=pred[:, 1], purchase_actual=truth[:, 0], redeem_actual=truth[:, 1])))
        print(fold, flush=True)
    metrics = pd.DataFrame(scores)
    ensembles = metrics.loc[metrics.seed.eq("ensemble")]
    best = development_scores(ensembles, windows).idxmax()
    sept = predict(best, "september", SUBMISSION_DATES)[-1]
    submission = write_submission(pd.DataFrame(sept, columns=TARGETS).assign(report_date=SUBMISSION_DATES),
                                  ROOT / "results/submissions/softs/best.csv", RAW / "comp_predict_table.csv")
    manifest.update(best=best, selected_config=asdict(CONFIGS[best]), submission_sha256=sha256_file(submission))
    (OUT / "best_config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "training.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logs), encoding="utf-8")
    pd.concat(daily).to_csv(OUT / "daily_predictions.csv", index=False)
    combined = pd.concat([ensembles, controls(windows)], ignore_index=True)
    summary = combined.groupby(["model", "family"])[["cliff", "weighted_mape", "bad_day_rate"]].mean().unstack()
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["development"] = development_scores(combined, windows)
    summary.to_csv(OUT / "summary.csv")
    pd.concat([metrics, combined.loc[combined.seed.isna()]], ignore_index=True).to_csv(OUT / "fold_metrics.csv", index=False)
    paired = metrics.pivot(index=["fold", "family", "seed"], columns="model", values="cliff")
    pd.DataFrame({f"{child}-{parent}": paired[child]-paired[parent] for child,parent in [*PARENTS.items(), ("groups", "groups_no_calendar")]}).to_csv(OUT / "ablation.csv")
    print(summary.sort_values("development", ascending=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT / ".venv/official-softs")
    run(parser.parse_args().upstream)
