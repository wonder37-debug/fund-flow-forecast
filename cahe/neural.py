"""CAHE purchase neural branches (CP-iTransformer and CP-MLP): training and inference.

Variable tokens follow Liu et al., iTransformer (ICLR 2024), adapted with future
calendar tokens and log-residual prediction. https://github.com/thuml/iTransformer
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cahe.calendar import build_calendar
from cahe.cp import PURCHASE_FEATURES_24, REDEEM_FEATURES_19, build_chuanyu_features
from cahe.data import BUSINESS, MACRO, TARGETS

SEEDS = (42, 1024, 2024, 77, 314)
WINDOW = 56
HORIZON = 30
WIDTH = 16
DROPOUT = 0.15
DEFAULT_STEPS = 80
DEFAULT_LR = 0.001
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_BATCH_SIZE = 32
DEFAULT_HUBER_DELTA = 0.25


def model_inputs(daily, dates):
    """Build point-in-time normalized past tensor, future calendar/CP tensor, and weekday anchor."""
    history = daily.loc[daily.index < dates[0]]
    if len(history) < WINDOW:
        raise ValueError("CP 神经网络至少需要 56 天历史数据")
    values = history[TARGETS + BUSINESS + MACRO].tail(WINDOW).to_numpy(float)
    level = np.maximum(np.abs(values).mean(axis=0), 1e-6)
    past = np.clip(values / level - 1, -5, 5)
    trailing = history[TARGETS].tail(WINDOW)
    weekday_level = trailing.groupby(trailing.index.weekday).median().loc[dates.weekday]
    anchor = (
        weekday_level.to_numpy()
        * (trailing.tail(14).mean() / trailing.mean()).clip(0.7, 1.4).to_numpy()
    )

    calendar = build_calendar(dates[0], dates[-1])
    flags = ["is_workday", "is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]
    rates = ["purchase_weekdayrate", "redeem_dayrate"]
    distances = list(
        dict.fromkeys(
            column for column in PURCHASE_FEATURES_24 + REDEEM_FEATURES_19 if column not in rates
        )
    )
    cp_full = build_chuanyu_features(history, cutoff=history.index[-1])
    cp = cp_full.reindex(dates)
    dist_arr = np.nan_to_num(cp[distances].to_numpy(dtype=float), nan=0.0).clip(0, 10) / 10
    rate_arr = np.nan_to_num(cp[rates].to_numpy(dtype=float), nan=1.0)
    future = np.column_stack(
        (
            np.eye(7)[dates.weekday],
            dates.day / 31,
            calendar[flags].to_numpy(float),
            dist_arr,
            rate_arr,
        )
    )
    if not all(np.isfinite(array).all() for array in (past, future, anchor)):
        raise ValueError("CP 神经网络输入包含非有限数值")
    return past, future, anchor


class InvertedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(WIDTH, 2, dropout=DROPOUT, batch_first=True)
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.drop = nn.Dropout(DROPOUT)
        self.ffn = nn.Sequential(
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(2 * WIDTH, WIDTH),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.drop(out))
        return self.norm2(x + self.ffn(x))


class CPiTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.past_embed = nn.Linear(28, WIDTH)
        self.fut_embed = nn.Linear(HORIZON, WIDTH)
        self.embed_drop = nn.Dropout(DROPOUT)
        self.layers = nn.Sequential(InvertedEncoder())
        self.final_norm = nn.LayerNorm(WIDTH)
        self.projector = nn.Linear(WIDTH, HORIZON)

    def forward(self, past, future):
        purchase = torch.cat([past[:, -28:, :1], past[:, -28:, 2:]], -1)
        x = self.past_embed(purchase.transpose(1, 2))
        f = self.fut_embed(future.transpose(1, 2))
        tokens = self.layers(self.embed_drop(torch.cat((x, f), dim=1)))
        return self.projector(self.final_norm(tokens)[:, :1]).transpose(1, 2)


class CPMLP(nn.Module):
    def __init__(self, n_hist, n_future):
        super().__init__()
        # Keep module hierarchy compatible with the saved two-target training checkpoint.
        self.parts = nn.ModuleList([nn.Module()])
        self.parts[0].encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(WINDOW * n_hist, WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(WIDTH, WIDTH),
        )
        self.parts[0].decoder = nn.Sequential(
            nn.Linear(WIDTH + n_future, WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, 2),
        )

    def forward(self, past, future):
        context = self.parts[0].encoder(past)[:, None].expand(-1, HORIZON, -1)
        return self.parts[0].decoder(torch.cat([context, future], -1))


def _build_training_samples(daily, cutoff, train_origin_start="2014-01-01"):
    """Build daily rolling 30-day samples whose labels end on or before cutoff."""
    cutoff_ts = pd.Timestamp(cutoff)
    last_origin = cutoff_ts - pd.Timedelta(days=HORIZON - 1)
    first_origin = max(
        pd.Timestamp(train_origin_start),
        daily.index.min() + pd.Timedelta(days=WINDOW),
    )
    if last_origin < first_origin:
        raise ValueError("历史样本不足，无法构建 30 天滚动训练集")

    origins = pd.date_range(first_origin, last_origin, freq="D")
    pasts, futures, log_targets = [], [], []
    hist_only = daily.loc[:cutoff_ts]
    for origin in origins:
        window_dates = pd.date_range(origin, periods=HORIZON, freq="D")
        past, future, anchor = model_inputs(hist_only, window_dates)
        y = hist_only.loc[window_dates, TARGETS].to_numpy(float)
        if np.any(y <= 0) or np.any(anchor <= 0):
            continue
        pasts.append(past)
        futures.append(future)
        log_targets.append(np.log(y / anchor))
    if not pasts:
        raise ValueError("未生成有效的滚动训练样本")
    return (
        np.stack(pasts).astype(np.float32),
        np.stack(futures).astype(np.float32),
        np.stack(log_targets).astype(np.float32),
    )


def train_purchase_networks(
    daily,
    dates,
    *,
    seeds=SEEDS,
    steps=DEFAULT_STEPS,
    lr=DEFAULT_LR,
    weight_decay=DEFAULT_WEIGHT_DECAY,
    batch_size=DEFAULT_BATCH_SIZE,
    device="cpu",
    save_path=None,
):
    """Train 5-seed CP-iTransformer and CP-MLP purchase networks strictly on pre-cutoff data."""
    cutoff = dates[0] - pd.Timedelta(days=1)
    x_np, f_np, z_np = _build_training_samples(daily, cutoff)
    x_all = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    f_all = torch.as_tensor(f_np, dtype=torch.float32, device=device)
    z_all = torch.as_tensor(z_np, dtype=torch.float32, device=device)
    n_samples = x_all.shape[0]
    n_hist = x_all.shape[-1]
    n_future = f_all.shape[-1]

    issue_key = dates[0].strftime("%Y-%m-%d")
    trained_states = {issue_key: {"cp_itransformer": {}, "cp_mlp": {}}}

    for name, factory, target_slice in (
        ("cp_itransformer", CPiTransformer, slice(0, 1)),
        ("cp_mlp", lambda: CPMLP(n_hist, n_future), slice(0, 2)),
    ):
        for seed in seeds:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                gen = torch.Generator(device=device).manual_seed(seed)
                net = factory().to(device)
                net.train()
                opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=800, eta_min=0.05 * lr
                )
                for _ in range(steps):
                    ids = torch.randint(n_samples, (batch_size,), generator=gen, device=device)
                    pred = net(x_all[ids], f_all[ids])
                    target = z_all[ids, :, target_slice]
                    loss = nn.functional.huber_loss(pred, target, delta=DEFAULT_HUBER_DELTA)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                    scheduler.step()
                trained_states[issue_key][name][seed] = {
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                }

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(trained_states, out)
    return trained_states


@torch.no_grad()
def predict_purchase_from_states(daily, dates, weights, device="cpu"):
    """Run 5-seed purchase inference for CP-iTransformer and CP-MLP from an in-memory weight dict."""
    past, future, anchor = model_inputs(daily, dates)
    x, f, a = (
        torch.as_tensor(v, dtype=torch.float32, device=device)
        for v in (past[None], future[None], anchor[:, 0])
    )
    issue_key = dates[0].strftime("%Y-%m-%d")
    if issue_key not in weights:
        raise KeyError(f"权重文件中缺少起报日 {issue_key} 对应的参数")
    branch_forecasts = []
    for name, network in (
        ("cp_itransformer", CPiTransformer()),
        ("cp_mlp", CPMLP(past.shape[-1], future.shape[-1])),
    ):
        network.to(device).eval()
        forecasts = []
        for seed in SEEDS:
            network.load_state_dict(weights[issue_key][name][seed])
            forecast = a * network(x, f)[0, :, 0].clamp(-1, 1).exp()
            forecasts.append(np.array([float(str(v)) for v in forecast.cpu().numpy()]))
        branch_forecasts.append(sum(forecasts) / len(SEEDS))
    return branch_forecasts


@torch.no_grad()
def predict_purchase(daily, dates, weight_path, device="cpu"):
    """Load saved 5-seed weights from disk and run purchase inference."""
    weights = torch.load(weight_path, weights_only=True, map_location="cpu")
    return predict_purchase_from_states(daily, dates, weights, device=device)
