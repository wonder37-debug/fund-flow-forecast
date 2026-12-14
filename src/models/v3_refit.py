"""CPU training of the two CAHE finalists, four redemption models and CP ablations."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from experiments.deep_closeout import CONFIG, Network, SEEDS
from src.features.calendar import build_calendar
from src.models.cahe_expert_causal import CaheCausalUpgradeConfig, predict_causal_purchase_huber
from src.models.v3_redemption import apply_whc, predict_tne

PROTECTED = ["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]
ALPHAS = (0.5, 1.5, 3.0)


def purchase_net(panel, issue, name, seed):
    origins, history, views, anchor, labels = panel
    idx = origins.get_loc(issue)
    n = idx - 29
    if n < 1 or origins[n - 1] + pd.Timedelta(days=29) >= issue:
        raise ValueError("Incomplete training horizons")
    cfg = CONFIG[name]
    x, future = history[:, -cfg.days:], views["exact"]
    y = torch.log(labels[:n] / anchor[:n])
    if not torch.isfinite(y).all():
        raise ValueError("Missing matured labels")
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = Network(cfg, x.shape[-1], future.shape[-1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 800, eta_min=.05 * cfg.lr)
    for _ in range(80):
        rows = torch.randint(n, (32,), generator=rng)
        loss = nn.functional.huber_loss(net(x[rows], future[rows]), y[rows], delta=.25)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
    net.eval()
    with torch.no_grad():
        pred = net(x[idx:idx+1], future[idx:idx+1])[0, :, 0].clamp(-1, 1)
        return (anchor[idx, :, 0] * pred.exp()).numpy().astype(float)


def refit(daily, panel, dates):
    issue = dates[0]
    past = daily.loc[daily.index < issue]
    if len(dates) != 30 or past.index[-1] != issue - pd.Timedelta(days=1):
        raise ValueError("Invalid history or horizon")
    result = pd.DataFrame(index=dates)
    for name in ("inverted_separate", "mlp_long"):
        for seed in SEEDS:
            result[f"{name}_{seed}"] = purchase_net(panel, issue, name, seed)
        result[name] = result[[f"{name}_{seed}" for seed in SEEDS]].mean(axis=1)
    neural = (result.inverted_separate + result.mlp_long) / 2
    cal = build_calendar(issue, dates[-1]).set_index("report_date")
    protected = cal[PROTECTED].any(axis=1)
    for alpha in (None, 0., *ALPHAS):
        cfg = CaheCausalUpgradeConfig(use_payday_10_15_work=alpha is not None,
                                      selective_ridge_alpha=alpha or 0., use_causal_ipo_redeem=False)
        cp, fit = predict_causal_purchase_huber(past, cutoff=past.index[-1], pred_dates=dates, config=cfg)
        if not fit.converged:
            raise ArithmeticError(f"{issue}: {fit.status}")
        result[f"p_{alpha}"] = cp.cp_huber.where(protected, .9 * cp.cp_huber + .1 * neural)
        if alpha == .5:
            result["cp_only"] = cp.cp_huber
    result["tne"] = predict_tne(past, dates)
    result["redeem"] = apply_whc(past, dates, result.tne.to_numpy())
    if not np.isfinite(result).all().all() or result.le(0).any().any():
        raise ArithmeticError("Invalid forecast")
    return result
