"""The networks we compare. They share the same CNN; only `context` changes."""
import math

import torch
from torch import nn

from .data import N_BINS, N_CLASSES, N_STRINGS


class PositionalEncoding(nn.Module):

    def __init__(self, size, max_len=4096):
        super().__init__()
        pos = torch.arange(max_len)[:, None]
        freq = torch.exp(torch.arange(0, size, 2) * (-math.log(10000.0) / size))
        table = torch.zeros(max_len, size)
        table[:, 0::2] = torch.sin(pos * freq)
        table[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("table", table, persistent=False)

    def forward(self, x):
        return x + self.table[: x.shape[1]]


class TabNet(nn.Module):
    """(batch, frames, 144) -> (batch, frames, 6 strings, 21 classes)"""

    def __init__(self, context="none", size=128, dropout=0.2, plucks=False):
        super().__init__()
        self.context = context
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((1, 2)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((1, 2)),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((1, 2)),
        )
        self.dense = nn.Sequential(nn.Linear(64 * (N_BINS // 8), size), nn.ReLU(),
                                   nn.Dropout(dropout))
        if context in ("transformer", "alone"):
            layer = nn.TransformerEncoderLayer(size, nhead=4, dim_feedforward=256,
                                               dropout=dropout, batch_first=True)
            self.sequence = nn.Sequential(PositionalEncoding(size),
                                          nn.TransformerEncoder(layer, num_layers=2))
        elif context == "none":
            self.sequence = nn.Identity()
        else:
            raise ValueError(f"unknown context: {context}")
        self.head = nn.Linear(size, N_STRINGS * N_CLASSES)
        self.pluck_head = nn.Linear(size, N_STRINGS) if plucks else None

    def forward(self, x):
        h = self.cnn(x[:, None])
        h = h.permute(0, 2, 1, 3).flatten(2)
        h = self.dense(h)
        if self.context == "alone":
            position, transformer = self.sequence
            others = ~torch.eye(h.shape[1], dtype=torch.bool, device=h.device)
            h = transformer(position(h), mask=others)
        else:
            h = self.sequence(h)
        frets = self.head(h).unflatten(-1, (N_STRINGS, N_CLASSES))
        return frets if self.pluck_head is None else (frets, self.pluck_head(h))


@torch.no_grad()
def predict_all(model, x, window=200):
    models = model if isinstance(model, list) else [model]
    for m in models:
        m.eval()
    device = next(models[0].parameters()).device
    x = torch.as_tensor(x, device=device)
    half = window // 2
    chances = torch.zeros(len(x), N_STRINGS, N_CLASSES)
    plucks = torch.zeros(len(x), N_STRINGS)
    has_plucks = all(m.pluck_head is not None for m in models)
    for start in range(0, len(x), half):
        a = max(0, start - half // 2)
        b = min(len(x), a + window)
        a = max(0, b - window)
        end = min(len(x), start + half)
        keep = slice(start - a, end - a)
        outputs = [m(x[None, a:b]) for m in models]
        scores = [o[0] if isinstance(o, tuple) else o for o in outputs]
        chances[start:end] = (sum(s[0].softmax(-1) for s in scores) / len(models)).cpu()[keep]
        if has_plucks:
            plucks[start:end] = (sum(o[1][0].sigmoid() for o in outputs) / len(models)).cpu()[keep]
    return chances.numpy(), plucks.numpy() if has_plucks else None


def predict_clip(model, x, window=200):
    return predict_all(model, x, window)[0].argmax(-1)
