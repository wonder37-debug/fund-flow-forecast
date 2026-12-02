"""Point-forecast TFT with static-conditioned variable selection and temporal fusion."""
import torch
from torch import nn


class Selection(nn.Module):
    def __init__(self, features, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(features, hidden) * 0.1)
        self.bias = nn.Parameter(torch.zeros(features, hidden))
        self.logits = nn.Sequential(nn.Linear(features + hidden, hidden), nn.ELU(),
                                    nn.Linear(hidden, features))

    def forward(self, values, context):
        context = context[:, None].expand(-1, values.size(1), -1)
        weights = self.logits(torch.cat((values, context), -1)).softmax(-1)
        return ((weights * values) @ self.weight) + weights @ self.bias


class GatedResidual(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(),
            nn.Dropout(dropout), nn.Linear(hidden, 2 * hidden), nn.GLU())
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):
        return self.norm(x + self.transform(x))


class GlobalTFT(nn.Module):
    def __init__(self, past, known, groups, hidden, dropout, outputs):
        super().__init__()
        self.static = nn.Embedding(groups, hidden)
        self.past = Selection(past, hidden)
        self.future = Selection(known, hidden)
        self.encoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.enrich = GatedResidual(hidden, dropout)
        self.attention = nn.MultiheadAttention(hidden, 4, dropout=dropout, batch_first=True)
        self.fusion = GatedResidual(hidden, dropout)
        self.output = nn.Linear(hidden, outputs)
        nn.init.normal_(self.output.weight, std=0.005)
        nn.init.zeros_(self.output.bias)

    def forward(self, past, known):
        batch, groups, length, features = past.shape
        ctx = self.static.weight.repeat(batch, 1)
        x = self.past(past.reshape(-1, length, features), ctx)
        z = self.future(known.flatten(0, 1), ctx)
        history, state = self.encoder(x)
        steps, _ = self.decoder(z, state)
        seq = self.enrich(torch.cat((history + x, steps + z), dim=1) + ctx[:, None])
        horizon = z.size(1)
        mask = torch.ones(horizon, seq.size(1), dtype=torch.bool, device=x.device).triu(length + 1)
        att, _ = self.attention(seq[:, -horizon:], seq, seq, attn_mask=mask, need_weights=False)
        return self.output(self.fusion(steps + z + att)).reshape(batch, groups, horizon, -1)
