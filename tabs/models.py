"""The two networks we compare. They share the same CNN; only `context` changes."""
import math

import torch
from torch import nn

from .data import N_BINS, N_CLASSES, N_STRINGS


class PositionalEncoding(nn.Module):
    """A Transformer has no sense of order, so we add each frame's position."""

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
    """spectrogram (batch, frames, 144) -> scores (batch, frames, 6 strings, 21 classes)

    context="none":        CNN + dense layer. Sees about 0.16 s around each frame.
    context="transformer": the same, then 2 Transformer layers. Sees the whole window.
    """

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
        if context == "transformer":
            layer = nn.TransformerEncoderLayer(size, nhead=4, dim_feedforward=256,
                                               dropout=dropout, batch_first=True)
            self.sequence = nn.Sequential(PositionalEncoding(size),
                                          nn.TransformerEncoder(layer, num_layers=2))
        elif context == "none":
            self.sequence = nn.Identity()
        else:
            raise ValueError(f"unknown context: {context}")
        self.head = nn.Linear(size, N_STRINGS * N_CLASSES)
        # optional second question per string: is it plucked right now?
        self.pluck_head = nn.Linear(size, N_STRINGS) if plucks else None

    def forward(self, x):
        h = self.cnn(x[:, None])                   # (batch, 64, frames, 18)
        h = h.permute(0, 2, 1, 3).flatten(2)       # (batch, frames, 64 * 18)
        h = self.sequence(self.dense(h))
        frets = self.head(h).unflatten(-1, (N_STRINGS, N_CLASSES))
        return frets if self.pluck_head is None else (frets, self.pluck_head(h))


@torch.no_grad()
def predict_all(model, x, window=200):
    """Predict a full clip, window by window.

    Returns the fret classes (frames, 6) and the pluck probabilities (frames, 6),
    or None instead of the plucks if the model didn't learn them.
    `model` can also be a list of models: their probabilities are averaged.
    """
    models = model if isinstance(model, list) else [model]
    for m in models:
        m.eval()
    device = next(models[0].parameters()).device
    x = torch.as_tensor(x, device=device)
    half = window // 2
    frets = torch.zeros(len(x), N_STRINGS, dtype=torch.long)
    plucks = torch.zeros(len(x), N_STRINGS)
    has_plucks = all(m.pluck_head is not None for m in models)
    # windows overlap by half; we keep the middle, where context exists on both sides
    for start in range(0, len(x), half):
        a = max(0, start - half // 2)
        b = min(len(x), a + window)
        a = max(0, b - window)
        end = min(len(x), start + half)
        keep = slice(start - a, end - a)
        outputs = [m(x[None, a:b]) for m in models]
        scores = [o[0] if isinstance(o, tuple) else o for o in outputs]
        frets[start:end] = sum(s[0].softmax(-1) for s in scores).argmax(-1).cpu()[keep]
        if has_plucks:
            plucks[start:end] = (sum(o[1][0].sigmoid() for o in outputs) / len(models)).cpu()[keep]
    return frets.numpy(), plucks.numpy() if has_plucks else None


def predict_clip(model, x, window=200):
    """Only the fret classes (frames, 6)."""
    return predict_all(model, x, window)[0]
