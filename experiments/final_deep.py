"""Direct 30-day CUDA residual forecasts. Run from the repository root."""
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

from src.features.calendar import build_calendar
from src.models.chuanyu_reconstructed import PURCHASE_FEATURES_24, REDEEM_FEATURES_19, build_chuanyu_features
from src.models.itransformer import ITransformerConfig, _build_torch_itransformer

TARGET = ["total_purchase_amt", "total_redeem_amt"]
CHANNEL = ["purchase_bank_amt", "purchase_bal_amt", "consume_amt", "tftocard_amt", "tftobal_amt",
           "purchase_users", "redeem_users", "first_observed_users", "tBalance", "yBalance_median"]
MACRO = ["mfd_daily_yield", "mfd_7daily_yield", "Interest_O_N", "Interest_1_W"]
MECH = "mech1_chP_s52R_weekdayHolidayCal"
SEEDS = (42, 1024, 2024)
DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Spec:
    name: str = "inverted"
    arch: str = "inverted"
    length: int = 28
    width: int = 16
    dropout: float = .15
    steps: int = 80
    lr: float = .002
    history: str = "full"
    future: str = "full"
    loss: str = "huber"


BASE = Spec()
SPECS = [BASE, replace(BASE, name="long", length=56, width=32, steps=120, dropout=.25),
         replace(BASE, name="targets", history="targets"), replace(BASE, name="no_macro", history="business"),
         replace(BASE, name="calendar_only", future="calendar"), replace(BASE, name="mae", loss="mae"),
         replace(BASE, name="patch", arch="patch"), replace(BASE, name="mlp", arch="mlp")]


def sample(hist, future, length):
    """hist ends the day before issue; future contains only public calendar."""
    past = hist[TARGET + CHANNEL + MACRO].tail(length).to_numpy(float)
    level = np.maximum(np.abs(past).mean(axis=0), 1e-6)
    x = np.clip(past / level - 1, -5, 5)
    dates = future.index
    trailing = hist[TARGET].tail(56)
    weekday = trailing.groupby(trailing.index.weekday).median().loc[dates.weekday].to_numpy()
    anchor = weekday * (hist[TARGET].tail(14).mean() / trailing.mean()).clip(.7, 1.4).to_numpy()
    cal = np.column_stack([np.eye(7)[dates.weekday], dates.day / 31,
                           future[["is_workday", "is_holiday", "is_makeup_workday", "is_pre_holiday",
                                   "is_post_holiday"]]])
    # Preserve Chuanyu calendar distances/interactions, with issue-frozen weekday/day rates.
    static = list(dict.fromkeys(c for c in PURCHASE_FEATURES_24 + REDEEM_FEATURES_19 if "rate" not in c))
    raw = future[static].to_numpy(float)
    day_profile = hist[TARGET].tail(112)
    day_rate = day_profile.groupby(day_profile.index.day).median().reindex(dates.day)
    rates = np.column_stack([weekday / trailing.mean().to_numpy(),
                             day_rate.fillna(day_profile.median()).to_numpy() / day_profile.mean().to_numpy()])
    return x, cal.astype(float), np.column_stack([np.clip(raw, 0, 10) / 10, rates]), anchor


class PatchOrMLP(nn.Module):
    def __init__(self, spec, n_hist, n_future):
        super().__init__()
        w = spec.width
        self.patch = spec.arch == "patch"
        if self.patch:
            self.embed = nn.Linear(7, w)
            self.position = nn.Parameter(torch.zeros(spec.length // 7, w))
            self.encoder = nn.TransformerEncoderLayer(w, 2, 2*w, spec.dropout, batch_first=True)
            self.context = nn.Linear(n_hist*w, w)
        else:
            self.context = nn.Sequential(nn.Flatten(), nn.Linear(spec.length*n_hist, w), nn.GELU(),
                                         nn.Dropout(spec.dropout), nn.Linear(w, w))
        self.head = nn.Sequential(nn.Linear(w + n_future, w), nn.GELU(), nn.Linear(w, 2))

    def forward(self, x, f):
        if self.patch:
            patches = x.transpose(1, 2).unfold(-1, 7, 7)
            tokens = self.embed(patches.flatten(0, 1)) + self.position
            x = self.encoder(tokens).mean(dim=1).reshape(x.shape[0], -1)
        context = self.context(x)[:, None].expand(-1, 30, -1)
        return self.head(torch.cat([context, f], dim=-1))


def tensors(daily, spec, *, device="cuda"):
    future_end = daily.index[-1] + 30 * DAY
    cal = build_calendar("2014-01-01", future_end).set_index("report_date")
    # Only deterministic columns are consumed from this table; supply no observations.
    blank = daily[TARGET].iloc[:0]
    static = build_chuanyu_features(blank, feature_start="2013-07-01", cutoff="2013-07-01")
    cal = cal.join(static.drop(columns=cal.columns.intersection(static.columns)))
    origins = pd.date_range("2014-01-01", daily.index[-1] + DAY)
    inputs, future, anchors, labels = [], [], [], []
    for issue in origins:
        dates = pd.date_range(issue, periods=30)
        x, c, rates, a = sample(daily.loc[:issue-DAY], cal.loc[dates], spec.length)
        n = {"targets": 2, "business": len(TARGET + CHANNEL), "full": x.shape[1]}[spec.history]
        inputs.append(x[:, :n])
        future.append(c if spec.future == "calendar" else np.column_stack([c, rates]))
        anchors.append(a)
        labels.append(daily[TARGET].reindex(dates).to_numpy())
    return origins, [torch.as_tensor(np.stack(v), dtype=torch.float32, device=device)
                     for v in (inputs, future, anchors, labels)]


def build_model(spec, past_dim, future_dim):
    if spec.arch == "inverted":
        cfg = ITransformerConfig(d_model=spec.width, n_heads=2, d_ff=2*spec.width, dropout=spec.dropout,
                                 use_norm=False)
        model = _build_torch_itransformer(spec.length, 30, 2, future_dim, cfg)
    else:
        model = PatchOrMLP(spec, past_dim, future_dim)
    return model


def train(spec, seed, idx, data):
    x, f, anchor, y = data
    n = idx - 29  # last mature origin index is idx-30 inclusive
    if n <= 0 or not torch.isfinite(y[:n]).all():
        raise ValueError("Incomplete training labels")
    torch.manual_seed(seed)
    model = build_model(spec, x.shape[-1], f.shape[-1])
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=.01)
    actual = torch.log(y[:n] / anchor[:n])
    for step in range(spec.steps):
        batch = torch.randint(n, (32,), device="cuda")
        residual = model(x[batch], f[batch])
        error = residual - actual[batch]
        loss = error.abs().mean() if spec.loss == "mae" else nn.functional.huber_loss(
            residual, actual[batch], delta=.25)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = anchor[idx] * model(x[idx:idx+1], f[idx:idx+1])[0].clamp(-1, 1).exp()
    return model, pred.cpu().numpy(), n, loss.item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--daily", type=Path, default=Path("data/processed/daily.parquet"))
    p.add_argument("--out", type=Path, default=Path("results/metrics/final_deep"))
    p.add_argument("--weights", type=Path, default=Path("checkpoints/final_deep"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.weights.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(args.daily.read_bytes()).hexdigest()
    if digest != "0c1f10537c2e3dfd9120df01c4e5ef28206b9da01ddd7ced82af5c588a3e3ccc":
        raise ValueError("Unexpected daily panel hash")
    daily = pd.read_parquet(args.daily).set_index("report_date")
    daily.index = pd.to_datetime(daily.index)
    daily[MACRO] = daily[MACRO].ffill().fillna(0)
    if not daily.index.equals(pd.date_range("2013-07-01", "2014-08-31")):
        raise ValueError("Incomplete daily history")
    if not np.isfinite(daily[TARGET+CHANNEL+MACRO]).all().all() or (daily[TARGET] <= 0).any().any():
        raise ValueError("Invalid history")
    bank = pd.read_csv("results/metrics/chuanyu_generalization/daily_backtest.csv", parse_dates=["report_date"])
    issues = bank[bank.model == MECH].groupby("fold").report_date.min().to_dict()
    issues["september"] = pd.Timestamp("2014-09-01")
    environment = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                       python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                       daily_sha256=digest, seeds=SEEDS, configs=[asdict(s) for s in SPECS])
    (args.out/"environment.json").write_text(json.dumps(environment, indent=2), encoding="utf8")
    for spec in SPECS:
        origins, data = tensors(daily, spec)
        rows, logs = [], []
        for fold, issue in issues.items():
            idx = origins.get_loc(issue)
            for seed in SEEDS:
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                model, pred, n, loss = train(spec, seed, idx, data)
                rows.append(pd.DataFrame(dict(fold=fold, date=pd.date_range(issue, periods=30), seed=seed,
                                              purchase=pred[:, 0], redeem=pred[:, 1],
                                              anchor_p=data[2][idx,:,0].cpu().numpy(),
                                              anchor_r=data[2][idx,:,1].cpu().numpy())))
                filename = f"{spec.name}_{fold}_{seed}.pt"
                torch.save(model.cpu().state_dict(), args.weights/filename)
                logs.append(dict(fold=fold, seed=seed, samples=n, loss=loss, weights=filename,
                                 sha256=hashlib.sha256((args.weights/filename).read_bytes()).hexdigest(),
                                 parameters=sum(v.numel() for v in model.parameters()),
                                 peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.perf_counter()-start))
        pd.concat(rows).to_csv(args.out/f"daily_{spec.name}.csv", index=False)
        pd.DataFrame(logs).to_csv(args.out/f"training_{spec.name}.csv", index=False)
        print(spec.name, "complete", flush=True)


if __name__ == "__main__":
    main()
