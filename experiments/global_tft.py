"""Run from repository root with the local CUDA interpreter (see experiment report)."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.stage4 import fold_windows, summarize_fold
from src.data.global_tft import CACHE, DATES, RAW, prepare
from src.features.global_tft import sample
from src.models.global_tft import GlobalTFT
from src.submission import SUBMISSION_DATES, write_submission

OUT = Path("results/metrics/global_tft")
CONFIG = Path("configs/global_tft.json")
OPTIONS = json.loads(CONFIG.read_text())
SEEDS = OPTIONS["seeds"]


def flows(x, cfg):
    if cfg["business"]:
        return torch.stack((x[..., :3].sum(-1), x[..., 3:].sum(-1)), -1)
    return x


def error_loss(pred, actual, mode):
    if mode == "mse":
        return (pred - actual).square().mean()
    if mode == "huber":
        return F.smooth_l1_loss(pred, actual)
    relative = (pred - actual).abs() / actual.abs().clamp_min(.05)
    if mode == "relative":
        return relative.mean()
    return (1 - torch.exp(-relative * 4) * torch.sigmoid((.30-relative)*25)).mean()


def objective(pred, y, scale, cfg):
    local = error_loss(pred, y, cfg["loss"])
    children = slice(None, -1) if cfg["hierarchy"] else slice(None)
    p = flows((pred * scale)[:, children].sum(1), cfg)
    a = flows((y * scale)[:, children].sum(1), cfg)
    s = flows(scale[:, children].sum(1), cfg).clamp_min(1)
    total = error_loss(p / s, a / s, cfg["loss"])
    if cfg["hierarchy"]:
        total = total + F.smooth_l1_loss(p/s, flows((pred*scale)[:, -1], cfg)/s)
    return local + cfg["aggregate_weight"] * total


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(data, cfg, start, seed, directory):
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "forecast.npy"
    if done.exists():
        return np.load(done)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    tic = time.perf_counter()
    # Last two internal forecast origins have fully observed, overlapping labels.
    valid = [start - 38, start - 31]
    train = list(range(max(cfg["lookback"], start-cfg["history"]), valid[0]-30, OPTIONS["stride"]))
    origins = train + valid + [start]
    packs = [sample(data, o, cfg, labels=(o < start)) for o in origins]
    arrays = [torch.from_numpy(np.stack(v)).cuda() for v in zip(*packs)]
    x, z, base, scale, y = arrays
    model = GlobalTFT(x.size(-1), z.size(-1), x.size(1), cfg["hidden"], cfg["dropout"], y.size(-1)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=OPTIONS["lr"])
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=1)
    best, stale, epoch0, logs = float("inf"), 0, 0, []
    checkpoint = directory / "resume.pt"
    if checkpoint.exists():
        ck = torch.load(checkpoint, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        schedule.load_state_dict(ck["schedule"])
        best, stale, epoch0, logs = ck["best"], ck["stale"], ck["next_epoch"], ck["logs"]
    params = sum(p.numel() for p in model.parameters())
    for epoch in range(epoch0, cfg.get("epochs", OPTIONS["epochs"])):
        if stale >= OPTIONS["patience"]:
            break
        torch.manual_seed(seed + epoch)
        model.train()
        losses = []
        for _ in range(cfg.get("updates", OPTIONS["updates"])):
            idx = torch.randint(len(train), (OPTIONS["batch"],), device="cuda")
            pred = base[idx] + model(x[idx], z[idx])
            loss = objective(pred, y[idx], scale[idx], cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            v = slice(-3,-1)
            val = objective(base[v]+model(x[v],z[v]),y[v],scale[v],cfg).item()
        schedule.step(val)
        logs.append(dict(epoch=epoch+1, train=torch.stack(losses).mean().item(), val=val,
                         lr=opt.param_groups[0]["lr"]))
        if val < best:
            best, stale = val, 0
            atomic_save(model.state_dict(), directory / "best.pt")
        else:
            stale += 1
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), schedule=schedule.state_dict(),
            next_epoch=epoch+1, logs=logs, best=best, stale=stale), checkpoint)
    model.load_state_dict(torch.load(directory / "best.pt"))
    model.eval()
    with torch.no_grad():
        parts = ((base[-1:] + model(x[-1:], z[-1:])) * scale[-1:]).clamp_min(0)
        if cfg["hierarchy"]:
            parts = parts[:, :-1]
        result = flows(parts.sum(1), cfg)[0].cpu().numpy()
    util = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    stats = dict(params=params, seconds=time.perf_counter()-tic, util_snapshot=int(util),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20, train_origins=len(train),
                 train_last=train[-1], validation_first=valid[0], logs=logs)
    (directory / "log.json").write_text(json.dumps(stats))
    with done.with_suffix(".tmp").open("wb") as f:
        np.save(f, result)
    done.with_suffix(".tmp").replace(done)
    checkpoint.unlink(missing_ok=True)
    # Retain deployment weights, other completed fits are reproducible from seed.
    if DATES[start] != SUBMISSION_DATES[0]:
        (directory / "best.pt").unlink()
    return result


def run():
    if not torch.cuda.is_available() or "4070 Laptop" not in torch.cuda.get_device_name():
        raise RuntimeError("Stage 6.6 requires the local RTX 4070 Laptop GPU")
    torch.set_float32_matmul_precision("high")
    panel = prepare()
    with np.load(panel) as archive:
        data = dict(archive)
    digest = hashlib.sha256(panel.name.encode())
    for p in [Path(__file__), CONFIG, Path("src/models/global_tft.py"), Path("src/features/global_tft.py")]:
        digest.update(p.read_bytes())
    root = CACHE / digest.hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    windows = fold_windows()
    mature = [f for f, (_, d) in windows.items() if d[-1] <= pd.Timestamp("2014-07-31")]
    configs, rows, metrics, logs = {}, [], [], []
    seen = set()

    def predict(name, cfg, seed, fold, dates):
        start = DATES.get_loc(dates[0])
        parts = []
        for side in (["purchase","redeem"] if cfg["side"] == "independent" else [cfg["side"]]):
            path = root / name / str(seed) / fold / side
            parts.append(fit(data, cfg | {"side":side}, start, seed, path))
            info = json.loads((path / "log.json").read_text())
            epochs = info.pop("logs")
            logs.extend(dict(model=name, seed=seed, fold=fold, side=side, **info, **e) for e in epochs)
        return np.concatenate(parts, axis=-1)[:len(dates)]

    def record(name, seed, fold, forecast):
        family, dates = windows[fold]
        actual = data["truth"][DATES.get_indexer(dates)]
        metrics.append(dict(model=name, seed=seed, fold=fold, family=family, **summarize_fold(actual, forecast)))
        rows.append(pd.DataFrame(dict(date=dates, model=name, seed=seed, fold=fold,
            purchase=forecast[:,0], redeem=forecast[:,1], actual_purchase=actual[:,0], actual_redeem=actual[:,1])))

    def evaluate(names, folds, seeds):
        for name in names:
            for seed in seeds:
                for fold in folds:
                    key = (name,seed,fold)
                    if key in seen:
                        continue
                    record(name,seed,fold,predict(name,configs[name],seed,fold,windows[fold][1]))
                    seen.add(key)
            print(name, len(seen), flush=True)

    def rank(names):
        m = pd.DataFrame(metrics)
        m = m[m.fold.isin(mature) & m.model.isin(names) & (m.seed == 42)]
        return m.groupby(["model","family"]).cliff.mean().groupby("model").mean().idxmax()

    for name, delta in OPTIONS["screen"].items():
        configs[name] = OPTIONS["default"] | delta
    evaluate(list(configs), mature, [42])
    parent = rank(configs)
    for name, delta in OPTIONS["ablate"].items():
        configs[name] = configs[parent] | delta
    evaluate(OPTIONS["ablate"], mature, [42])
    promoted = rank(configs)
    configs["extended"] = configs[promoted] | {"epochs": 24, "updates": 12}
    evaluate(["extended"], mature, [42])
    winner = rank(configs)
    (OUT / "configurations.json").write_text(json.dumps(dict(parent=parent,promoted=promoted,winner=winner,
        configurations=configs, fingerprint=root.name, gpu=torch.cuda.get_device_name(), torch=torch.__version__), indent=2))
    evaluate([winner], mature, SEEDS)
    # Freeze seed pooling on development windows before looking at later folds.
    def averaged(fold):
        subset = pd.concat([df for df in rows if df.fold.iloc[0]==fold and df.model.iloc[0]==winner])
        return subset.groupby("date")[["purchase","redeem"]].mean().to_numpy()
    for f in mature:
        record(winner+"_avg","avg",f,averaged(f))
    m = pd.DataFrame(metrics)
    m = m[m.model.isin([winner,winner+"_avg"]) & m.seed.isin([42,"avg"])]
    use_avg = m.groupby(["model","family"]).cliff.mean().groupby("model").mean().idxmax().endswith("_avg")
    evaluate(configs, windows, [42])
    evaluate([winner], windows, SEEDS)
    for f in windows:
        if f not in mature:
            record(winner+"_avg","avg",f,averaged(f))
    september = [predict(winner,configs[winner],s,"september",SUBMISSION_DATES) for s in SEEDS]
    final = np.mean(september,axis=0) if use_avg else september[0]
    write_submission(pd.DataFrame(final,columns=["purchase","redeem"]).assign(report_date=SUBMISSION_DATES),
                     Path("results/submissions/global_tft/best.csv"), RAW/"comp_predict_table.csv")
    pd.concat([pd.DataFrame(p,columns=["purchase","redeem"]).assign(date=SUBMISSION_DATES,seed=s)
               for s,p in zip(SEEDS,september)]).to_csv(OUT/"september_seeds.csv",index=False)
    pd.concat(rows).to_csv(OUT/"daily.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"fold_metrics.csv",index=False)
    pd.DataFrame(logs).to_csv(OUT/"epochs.csv",index=False)
    (OUT/"deployment.json").write_text(json.dumps(dict(winner=winner,average=bool(use_avg),
        checkpoint_root=str(root / winner),seeds=SEEDS),indent=2))


if __name__ == "__main__":
    run()
