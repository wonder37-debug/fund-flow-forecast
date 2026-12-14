"""CP-iTransformer and CP-MLP for CAHE Ensemble."""
import pandas as pd
import torch
from torch import nn

from experiments.deep_closeout import CONFIG, Network as CPNetwork

# Reference the original configurations without changing either architecture.
NETWORKS = {"cp_itransformer": CONFIG["inverted_separate"], "cp_mlp": CONFIG["mlp_long"]}


def fit_purchase_network(panel, issue, name, seed, log):
    origins, history, views, anchor, labels = panel
    idx = origins.get_loc(issue)
    n = idx - 29
    if n < 1 or origins[n - 1] + pd.Timedelta(days=29) >= issue:
        raise ValueError("Incomplete training horizons")
    cfg = NETWORKS[name]
    x, future = history[:, -cfg.days:], views["exact"]
    y = torch.log(labels[:n] / anchor[:n])
    if not torch.isfinite(y).all():
        raise ValueError("Missing matured labels")
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = CPNetwork(cfg, x.shape[-1], future.shape[-1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 800, eta_min=.05 * cfg.lr)
    for step in range(80):
        rows = torch.randint(n, (32,), generator=rng)
        loss = nn.functional.huber_loss(net(x[rows], future[rows]), y[rows], delta=.25)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (0, 39, 79):
            log.append(dict(model=name, seed=seed, step=step + 1, loss=loss.item(), rows=n))
    net.eval()
    with torch.no_grad():
        pred = net(x[idx:idx+1], future[idx:idx+1])[0, :, 0].clamp(-1, 1)
        return (anchor[idx, :, 0] * pred.exp()).numpy().astype(float)
