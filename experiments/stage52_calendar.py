"""Small series-core encoder with a shared, calendar-conditioned daily decoder."""
import numpy as np
import torch
from torch import nn


class CalendarSOFTS(nn.Module):
    def __init__(self, features, horizon=None):
        super().__init__()
        self.encoder = nn.Linear(28, 12)
        self.direct = nn.Linear(12, horizon) if horizon is not None else None
        self.core = nn.Sequential(nn.Linear(12, 6), nn.GELU())
        self.decode = nn.Sequential(nn.Linear(18 + features + 1, 12), nn.GELU(), nn.Linear(12, 1))

    def forward(self, history, future):
        tokens = self.encoder(history.transpose(1, 2))
        core = self.core(tokens).mean(dim=1)
        batch, horizon, _ = future.shape
        target = tokens[:, :2, None].expand(-1, -1, horizon, -1)
        shared = torch.cat((core[:, None].expand(-1, horizon, -1), future), dim=-1)
        identity = torch.arange(2, device=history.device, dtype=history.dtype).view(1, 2, 1, 1)
        inputs = torch.cat((target, shared[:, None].expand(-1, 2, -1, -1),
                            identity.expand(batch, -1, horizon, -1)), dim=-1)
        decoded = self.decode(inputs).squeeze(-1)
        if self.direct is not None:
            decoded = decoded + self.direct(tokens[:, :2])
        return decoded.transpose(1, 2)


def residual_window(amounts, origin, horizon):
    # Four observations per weekday, known before the first forecast day.
    past = amounts[origin - 28:origin]
    weekday = np.median(past.reshape(4, 7, 2), axis=0)
    return np.log(past / np.tile(weekday, (4, 1))), weekday[np.arange(horizon) % 7]


def forecast(amounts, calendar, horizon, *, inject, periodic=None):
    if len(calendar) != len(amounts) + horizon or len(amounts) < 28 + horizon:
        raise ValueError('Require contiguous past and future calendar with mature training labels')
    if not np.isfinite(amounts).all() or np.any(amounts <= 0):
        raise ValueError('Positive finite training amounts required')

    def inputs(origin):
        if periodic is None:
            residual, base = residual_window(amounts, origin, horizon)
        else:
            residual, future_base = periodic[origin]
            base = future_base[:horizon]
        past = np.column_stack((residual, calendar[origin - 28:origin]))
        known = calendar[origin:origin + horizon]
        return past, known if inject else np.zeros_like(known), base

    histories, futures, labels = [], [], []
    for origin in range(28, len(amounts) - horizon + 1):
        past, known, base = inputs(origin)
        histories.append(past)
        futures.append(known)
        labels.append(np.log(amounts[origin:origin + horizon] / base))

    def tensor(values):
        return torch.as_tensor(np.asarray(values), dtype=torch.float32)

    x, c, y = map(tensor, (histories, futures, labels))
    torch.manual_seed(42)
    model = CalendarSOFTS(c.shape[-1], horizon if periodic is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.02)
    for _ in range(60):
        opt.zero_grad()
        nn.functional.l1_loss(model(x, c), y).backward()
        opt.step()
    last, known, base = inputs(len(amounts))
    with torch.no_grad():
        residual = model(tensor(last[None]), tensor(known[None])).numpy()[0]
    return base * np.exp(np.clip(residual, -.4, .4))
