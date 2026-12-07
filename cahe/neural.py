"""Frozen CAHE purchase networks and point-in-time inference.

Variable tokens follow Liu et al., iTransformer (ICLR 2024), with the project's
future-calendar tokens and log residuals. https://github.com/thuml/iTransformer
"""

import hashlib

import numpy as np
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
WEIGHTS_SHA256 = "9bbed951e0d8a82fb0e285933d2fbb91bd819d3f21895289c7bc8e427c758073"


def model_inputs(daily, dates):
    history = daily.loc[daily.index < dates[0]]
    if len(history) < WINDOW:
        raise ValueError("CP 神经网络至少需要 56 天历史")
    values = history[TARGETS + BUSINESS + MACRO].tail(WINDOW).to_numpy(float)
    level = np.maximum(np.abs(values).mean(axis=0), 1e-6)
    past = np.clip(values / level - 1, -5, 5)
    trailing = history[TARGETS].tail(WINDOW)
    weekday_level = trailing.groupby(trailing.index.weekday).median().loc[dates.weekday]
    anchor = weekday_level.to_numpy() * (trailing.tail(14).mean() / trailing.mean()).clip(.7, 1.4).to_numpy()

    calendar = build_calendar(dates[0], dates[-1])
    flags = ["is_workday", "is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]
    cp = build_chuanyu_features(history, cutoff=history.index[-1]).loc[dates]
    rates = ["purchase_weekdayrate", "redeem_dayrate"]
    distances = list(dict.fromkeys(
        column for column in PURCHASE_FEATURES_24 + REDEEM_FEATURES_19 if column not in rates
    ))
    future = np.column_stack((
        np.eye(7)[dates.weekday], dates.day / 31, calendar[flags].to_numpy(float),
        cp[distances].to_numpy(float).clip(0, 10) / 10, cp[rates].to_numpy(float),
    ))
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
            nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(2 * WIDTH, WIDTH), nn.Dropout(DROPOUT),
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
        # Keep names compatible with the shared two-target training head.
        self.parts = nn.ModuleList([nn.Module()])
        self.parts[0].encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(WINDOW * n_hist, WIDTH), nn.GELU(),
            nn.Dropout(DROPOUT), nn.Linear(WIDTH, WIDTH),
        )
        self.parts[0].decoder = nn.Sequential(
            nn.Linear(WIDTH + n_future, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2),
        )

    def forward(self, past, future):
        context = self.parts[0].encoder(past)[:, None].expand(-1, HORIZON, -1)
        return self.parts[0].decoder(torch.cat([context, future], -1))


@torch.no_grad()
def predict_purchase(daily, dates, weight_path, device):
    if hashlib.sha256(weight_path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("CP 神经网络权重 SHA256 不匹配")
    weights = torch.load(weight_path, weights_only=True, map_location="cpu")
    past, future, anchor = model_inputs(daily, dates)
    x, f, a = (torch.as_tensor(v, dtype=torch.float32, device=device)
               for v in (past[None], future[None], anchor[:, 0]))
    branch_forecasts = []
    for name, network in (("cp_itransformer", CPiTransformer()),
                          ("cp_mlp", CPMLP(past.shape[-1], future.shape[-1]))):
        network.to(device).eval()
        forecasts = []
        for seed in SEEDS:
            network.load_state_dict(weights[dates[0].strftime("%Y-%m-%d")][name][seed])
            forecast = a * network(x, f)[0, :, 0].clamp(-1, 1).exp()
            # Match the historical per-seed CSV's float32 decimal conversion.
            forecasts.append(np.array([float(str(v)) for v in forecast.cpu().numpy()]))
        branch_forecasts.append(sum(forecasts) / len(SEEDS))
    return branch_forecasts
