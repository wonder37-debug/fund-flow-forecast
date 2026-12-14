"""Bounded two-stage CUDA search with prospective 30-day labels and frozen finalists."""

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiments.final_deep import BASE, CHANNEL, DAY, MACRO, tensors
from src.models.chuanyu_reconstructed import (
    PURCHASE_FEATURES_24,
    REDEEM_FEATURES_19,
    build_chuanyu_features,
)
from src.models.itransformer import ITransformerConfig, _build_torch_itransformer

DEV = ["2014-04-01", "2014-05-01", "2014-06-01"]
CHECKS = (80, 240, 480, 800)
SEEDS = (42, 1024, 2024, 77, 314)
RATES = ["purchase_weekdayrate", "redeem_dayrate"]
RAW = list(dict.fromkeys(PURCHASE_FEATURES_24 + REDEEM_FEATURES_19))
STATIC = [c for c in RAW if c not in RATES]
DIGEST = "0c1f10537c2e3dfd9120df01c4e5ef28206b9da01ddd7ced82af5c588a3e3ccc"


@dataclass(frozen=True)
class Config:
    name: str = "inverted"
    family: str = "inverted"
    days: int = 28
    width: int = 16
    depth: int = 1
    heads: int = 2
    dropout: float = 0.15
    lr: float = 0.001
    decay: float = 0.01
    cosine: bool = True
    attention: str = "full"
    separate: bool = False
    features: str = "exact"
    history: str = "full"
    loss: str = "huber"


I = Config()
M = replace(I, name="mlp", family="mlp")
GRID = [I, M] + [
    replace(base, name=base.name + "_" + name, **change)
    for base, name, change in [
        (I, "approx", {"features": "approx"}),
        (I, "no_rates", {"features": "no_rates"}),
        (I, "rates_only", {"features": "rates_only"}),
        (I, "no_macro", {"history": "business"}),
        (I, "target_history", {"history": "targets"}),
        (I, "separate", {"separate": True}),
        (I, "masked", {"attention": "no_cross_target"}),
        (I, "diagonal", {"attention": "diagonal"}),
        (I, "long", {"days": 56}),
        (I, "deep", {"depth": 2}),
        (I, "wide", {"width": 32, "heads": 4}),
        (I, "slow", {"lr": 0.00035}),
        (I, "constant", {"cosine": False}),
        (I, "regularized", {"dropout": 0.35, "decay": 0.04}),
        (M, "separate", {"separate": True}),
        (M, "long", {"days": 56}),
        (M, "wide", {"width": 32}),
        (M, "approx", {"features": "approx"}),
        (M, "mae", {"loss": "mae"}),
        (M, "fast", {"lr": 0.003}),
    ]
]
CONFIG = {c.name: c for c in GRID}


def original_future(daily, origins):
    # January-March precede the historical feature_start. Retain causal baseline
    # calendar there, with neutral rates until the original feature grid exists.
    blocks = []
    for issue in origins:
        dates = pd.date_range(issue, periods=30)
        if dates[-1] < pd.Timestamp("2014-03-31"):
            blocks.append(np.full((30, len(RAW)), np.nan))
            continue
        exact = build_chuanyu_features(daily.loc[: issue - DAY], cutoff=issue - DAY)
        blocks.append(exact.reindex(dates)[RAW].to_numpy(float))
    return np.stack(blocks)


def load_panel(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected daily panel")
    daily = pd.read_parquet(path).set_index("report_date")
    daily[MACRO] = daily[MACRO].ffill().fillna(0)
    return prepare_panel(daily)


def prepare_panel(daily, *, device="cuda"):
    origins, (x, f, anchor, y) = tensors(daily, replace(BASE, length=56), device=device)
    original = torch.as_tensor(original_future(daily, origins), dtype=x.dtype, device=x.device)
    calendar = f[:, :, :13]
    static = torch.stack(
        [
            torch.where(
                original[:, :, RAW.index(col)].isnan(),
                f[:, :, 13 + i],
                original[:, :, RAW.index(col)].clamp(0, 10) / 10,
            )
            for i, col in enumerate(STATIC)
        ],
        dim=-1,
    )
    exact = torch.stack([original[:, :, RAW.index(col)].nan_to_num(nan=1.0) for col in RATES], dim=-1)
    approx = f[:, :, [-4, -1]]
    features = {
        k: torch.cat(blocks, -1)
        for k, blocks in {
            "exact": (calendar, static, exact),
            "approx": (calendar, static, approx),
            "no_rates": (calendar, static),
            "rates_only": (calendar, exact),
        }.items()
    }
    if not all(v.isfinite().all() for v in [x, anchor, *features.values()]):
        raise ValueError("Nonfinite input")
    return origins, x, features, anchor, y


class DailyMLP(nn.Module):
    def __init__(self, cfg, hist, future, targets):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(cfg.days * hist, cfg.width),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.width, cfg.width),
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.width + future, cfg.width), nn.GELU(), nn.Linear(cfg.width, targets)
        )

    def forward(self, x, f):
        h = self.encoder(x)[:, None].expand(-1, 30, -1)
        return self.decoder(torch.cat([h, f], -1))


class Network(nn.Module):
    def __init__(self, cfg, hist, future):
        super().__init__()
        self.split = cfg.separate
        self.parts = nn.ModuleList()
        outputs = 1 if self.split else 2
        for _ in range(2 if self.split else 1):
            if cfg.family == "mlp":
                part = DailyMLP(cfg, hist - int(self.split), future, outputs)
            else:
                inv = ITransformerConfig(
                    d_model=cfg.width,
                    n_heads=cfg.heads,
                    e_layers=cfg.depth,
                    d_ff=2 * cfg.width,
                    dropout=cfg.dropout,
                    use_norm=False,
                    attention_mode=cfg.attention,
                )
                part = _build_torch_itransformer(cfg.days, 30, outputs, future, inv)
            self.parts.append(part)

    def forward(self, x, f):
        if not self.split:
            return self.parts[0](x, f)
        return torch.cat(
            [
                part(torch.cat([x[:, :, i : i + 1], x[:, :, 2:]], -1), f)
                for i, part in enumerate(self.parts)
            ],
            -1,
        )


def fit(cfg, seed, issue, checks, panel, stage, weights, logs):
    origins, past, features, anchor, y = panel
    idx = origins.get_loc(issue)
    n = idx - 29
    k = {"full": past.shape[-1], "business": 2 + len(CHANNEL), "targets": 2}[cfg.history]
    # The 56-day normalization is
    # shared across both windows to isolate extra time steps.
    x, f = past[:, -cfg.days :, :k], features[cfg.features]
    z = torch.log(y[:n] / anchor[:n])
    if n < 1 or not z.isfinite().all():
        raise ValueError("Training horizon crosses cutoff")
    torch.manual_seed(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    net = Network(cfg, k, f.shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800, eta_min=0.05 * cfg.lr)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(1, max(checks) + 1):
        ids = torch.randint(n, (32,), generator=generator, device="cuda")
        diff = net(x[ids], f[ids]) - z[ids]
        loss = (
            diff.abs().mean()
            if cfg.loss == "mae"
            else nn.functional.huber_loss(diff, torch.zeros_like(diff), delta=0.25)
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if cfg.cosine:
            schedule.step()
        if step % 40 or (stage == "confirm" and step not in checks):
            continue
        net.eval()
        with torch.no_grad():
            log_pred = net(x[idx : idx + 1], f[idx : idx + 1])[0].clamp(-1, 1)
            pred = anchor[idx] * log_pred.exp()
            val = (torch.log(pred / y[idx])).abs().mean(dim=0).tolist()
            train = (net(x[:n], f[:n]) - z).abs().mean(dim=(0, 1)).tolist()
        tag = {"stage": stage, "config": cfg.name, "seed": seed, "issue": issue, "step": step}
        logs["curves"].append(
            dict(
                **tag,
                train_p=train[0],
                train_r=train[1],
                valid_p=val[0],
                valid_r=val[1],
                lr=opt.param_groups[0]["lr"],
                samples=n,
            )
        )
        if step in checks:
            if not pred.isfinite().all():
                raise ValueError("Nonfinite forecast")
            path = weights / f"{stage}_{cfg.name}_{issue}_{seed}_{step}.pt"
            torch.save(net.state_dict(), path)
            with torch.random.fork_rng(devices=[]):
                replay_net = Network(cfg, k, f.shape[-1]).cuda().eval()
            replay_net.load_state_dict(torch.load(path, weights_only=True))
            with torch.no_grad():
                reproduced = (
                    anchor[idx] * replay_net(x[idx : idx + 1], f[idx : idx + 1])[0].clamp(-1, 1).exp()
                )
                torch.testing.assert_close(reproduced, pred, rtol=1e-6, atol=0)
            logs["weights"].append(
                dict(
                    **tag,
                    file=path.name,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    seconds_cumulative=time.perf_counter() - start,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    params=sum(p.numel() for p in net.parameters()),
                )
            )
            a = pred.detach().cpu().numpy()
            logs["daily"].append(
                pd.DataFrame(
                    dict(**tag, date=pd.date_range(issue, periods=30), purchase=a[:, 0], redeem=a[:, 1])
                )
            )
        net.train()


def shortlist(curves):
    keep = []
    dev = curves[curves.step.isin(CHECKS) & curves.stage.eq("screen")].copy()
    keys = ["config", "issue", "seed", "step"]
    expected = pd.MultiIndex.from_product([list(CONFIG), DEV, SEEDS[:2], CHECKS], names=keys)
    observed = pd.MultiIndex.from_frame(dev[keys])
    if not observed.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or unexpected screening grid")
    if not np.isfinite(dev[["valid_p", "valid_r"]]).all().all():
        raise ValueError("Undefined development loss")
    for target, col in [("purchase", "valid_p"), ("redeem", "valid_r")]:
        for family in ["inverted", "mlp"]:
            pool = dev[dev.config.isin([c.name for c in GRID if c.family == family])]
            scores = pool.groupby(["config", "step"])[col].mean()
            config, step = scores.idxmin()
            keep.append(
                {
                    "target": target,
                    "family": family,
                    "config": config,
                    "step": int(step),
                    "dev": float(scores.min()),
                }
            )
    return pd.DataFrame(keep)


def run(args):
    from experiments.final_deep_evaluation import reference

    args.out.mkdir(exist_ok=True, parents=True)
    args.weights.mkdir(exist_ok=True, parents=True)
    metadata = {
        "configs": [asdict(c) for c in GRID],
        "seeds": SEEDS,
        "checks": CHECKS,
        "dev": DEV,
        "daily_sha256": DIGEST,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (args.out / "design.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    panel = load_panel(args.daily)
    issues = reference().reset_index().groupby("fold").date.min().dt.strftime("%Y-%m-%d").to_list()
    for stage in ("screen", "confirm"):
        if stage == "screen":
            jobs = [(c, DEV, SEEDS[:2], CHECKS) for c in GRID]
        else:
            files = sorted(args.out.glob("screen_*_curves.csv"))
            choices = shortlist(pd.concat([pd.read_csv(f) for f in files]))
            choices.to_csv(args.out / "shortlist.csv", index=False)
            jobs = [
                (CONFIG[name], issues, SEEDS, sorted(group.step.unique().tolist()))
                for name, group in choices.groupby("config")
            ]
        for cfg, dates, seeds, checks in jobs:
            prefix = f"{stage}_{cfg.name}"
            logs = {"curves": [], "weights": [], "daily": []}
            for issue in dates:
                for seed in seeds:
                    fit(cfg, seed, issue, checks, panel, stage, args.weights, logs)
            for key, entries in logs.items():
                df = pd.concat(entries) if key == "daily" else pd.DataFrame(entries)
                df.to_csv(args.out / f"{prefix}_{key}.csv", index=False)
            print(stage, cfg.name, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/cache/deep_closeout"))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/deep_closeout"))
    run(parser.parse_args())
