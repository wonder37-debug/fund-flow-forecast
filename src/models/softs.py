"""Point-in-time SOFTS inputs and bounded GPU training for the Stage 6.4 study."""
from dataclasses import dataclass, replace
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    kind: str = "light"
    lookback: int = 28
    history: int | None = 120
    width: int = 16
    core: int = 8
    layers: int = 1
    epochs: int = 32
    lr: float = .003
    calendar: bool = False
    groups: bool = False
    split: bool = False
    financial: bool = False
    independent: bool = False


LIGHT = Config()
CAL = replace(LIGHT, calendar=True)
GROUP = replace(CAL, groups=True)
SPLIT = replace(GROUP, split=True)
CONFIGS = {
    "official": Config(kind="official", lookback=96, history=None, width=128, core=64,
                       layers=2, epochs=20, lr=.0003),
    "mini_v1_pit": Config(kind="mini", history=None, width=32, core=16, epochs=120, lr=.005),
    "light_full": replace(LIGHT, history=None),
    "light": LIGHT, "calendar": CAL, "groups": GROUP, "groups_no_calendar": replace(GROUP, calendar=False), "groups_split": SPLIT,
    "financial": replace(SPLIT, financial=True),
    "independent": replace(SPLIT, independent=True),
    "width32": replace(SPLIT, width=32),
}
PARENTS = {"groups_no_calendar": "light", "light": "light_full", "calendar": "light", "groups": "calendar",
           "groups_split": "groups", "financial": "groups_split",
           "independent": "groups_split", "width32": "groups_split"}
SEEDS = (42, 1024, 2024)


def causal_groups(ledger):
    """A user joins the large cohort on their first observed threshold crossing."""
    ordered = ledger.sort_values(["user_id", "report_date"])
    large = ordered.groupby("user_id").redeem.cummax().ge(5_000_000)
    fields = ["purchase", "redeem", "consume", "transfer"]
    wide = ordered.groupby(["report_date", large.rename("large")])[fields].sum().unstack(fill_value=0)
    return wide.reindex(columns=pd.MultiIndex.from_product([fields, [False, True]]), fill_value=0)


def samples(history, calendar, n_targets, lookback, horizon):
    """The final unlabeled origin is inference only. Scale each origin from its own input."""
    if len(calendar) != len(history) + horizon or len(history) < lookback + horizon:
        raise ValueError("Calendar alignment or available training history is invalid")
    x, c, y = [], [], []
    origins = [*range(lookback, len(history) - horizon + 1), len(history)]
    for i in origins:
        past = history[i - lookback:i]
        center = past.mean(axis=0)
        scale = np.maximum(past.std(axis=0), 1e-5)
        x.append((past - center) / scale)
        c.append(calendar[i:i + horizon])
        if i < len(history):
            y.append((history[i:i + horizon, :n_targets] - center[:n_targets]) / scale[:n_targets])
    return x, c, y, center[:n_targets], scale[:n_targets]


class Forecaster(nn.Module):
    def __init__(self, official, cfg, horizon, n_targets, calendar_dim):
        super().__init__()
        self.cfg = cfg
        self.n_targets = n_targets
        self.net = official(SimpleNamespace(seq_len=cfg.lookback, pred_len=horizon, d_model=cfg.width,
                            d_core=cfg.core, dropout=.1, use_norm=True, e_layers=cfg.layers,
                            d_ff=2 * cfg.width, activation="gelu"))
        # Keep head capacity fixed for the calendar on/off pair.
        self.calendar = nn.Linear(calendar_dim, 1, bias=False) if cfg.kind == "light" else None

    def forward(self, x, calendar):
        if self.cfg.independent:
            b, length, channels = x.shape
            each = x.transpose(1, 2).reshape(-1, length, 1)
            out = self.net(each, None, None, None).reshape(b, channels, -1).transpose(1, 2)
        else:
            out = self.net(x, None, None, None)
        out = out[:, :, :self.n_targets]
        if self.calendar is not None:
            out = out + self.calendar(calendar if self.cfg.calendar else torch.zeros_like(calendar))
        return out


def train(cfg, seed, official, mini, batch, horizon):
    x, calendar, y, center, scale = batch
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    x, calendar, y = (torch.as_tensor(np.asarray(v), dtype=torch.float32, device="cuda")
                      for v in (x, calendar, y))
    is_mini = cfg.kind == "mini"
    model = (mini(cfg.lookback, horizon) if is_mini else
             Forecaster(official, cfg, horizon, y.shape[-1], calendar.shape[-1])).cuda()
    if cfg.kind == "official":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=.02)
        scheduler = None
    losses = []
    for _ in range(cfg.epochs):
        batches = (torch.randperm(len(y), device="cuda").split(32) if cfg.kind == "official"
                   else [slice(0, len(y))])
        epoch_loss = torch.zeros((), device="cuda")
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            pred = model(x[idx]) if is_mini else model(x[idx], calendar[idx])
            loss = (nn.functional.mse_loss if scheduler else nn.functional.l1_loss)(pred, y[idx])
            loss.backward()
            opt.step()
            epoch_loss += loss.detach() * len(pred)
        losses.append(float(epoch_loss / len(y)))
        if scheduler:
            scheduler.step()
    model.eval()
    with torch.no_grad():
        out = model(x[-1:]) if is_mini else model(x[-1:], calendar[-1:])
    end.record()
    end.synchronize()
    pred = out[0].cpu().numpy()
    pred = scale * np.exp(pred[:, :2].clip(-.4, .4)) if is_mini else (pred * scale + center).clip(0)
    if not np.isfinite(pred).all() or not np.isfinite(losses).all():
        raise ValueError("Nonfinite training result")
    return pred, dict(loss=losses, samples=len(y), parameters=sum(p.numel() for p in model.parameters()),
                      gpu_seconds=begin.elapsed_time(end) / 1000, wall_seconds=time.perf_counter() - start,
                      peak_mib=torch.cuda.max_memory_allocated() / 2**20)
