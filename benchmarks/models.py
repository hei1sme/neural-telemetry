"""Small models and data shared by the two benchmarks. Needs torch and scikit-learn."""

from __future__ import annotations

import torch
from torch import nn


def digits() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from sklearn.datasets import load_digits

    data = load_digits()
    x = torch.tensor(data.images / 16.0, dtype=torch.float32)[:, None]
    y = torch.tensor(data.target)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    x, y = x[order], y[order]
    return x[:1400], y[:1400], x[1400:], y[1400:]


def mlp(dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Flatten()]
    for a, b in ((64, 128), (128, 128), (128, 64)):
        layers += [nn.Linear(a, b), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout else [])
    return nn.Sequential(*layers, nn.Linear(64, 10))


def cnn(dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Flatten(),
        nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 10),
    )  # fmt: skip


def deep_sigmoid(kind: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    if kind == "cnn":
        for i in range(6):
            layers += [nn.Conv2d(1 if i == 0 else 16, 16, 3, padding=1), nn.Sigmoid()]
        return nn.Sequential(*layers, nn.Flatten(), nn.Linear(1024, 10))
    for _ in range(8):
        layers += [nn.Linear(64, 64), nn.Sigmoid()]
    return nn.Sequential(nn.Flatten(), *layers, nn.Linear(64, 10))


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int = 256, width: int = 256, length: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.position = nn.Embedding(length, width)
        block = nn.TransformerEncoderLayer(width, 4, 4 * width, dropout=0.0, batch_first=True)
        self.blocks = nn.TransformerEncoder(block, 2)
        self.head = nn.Linear(width, vocab)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.blocks(self.embed(tokens) + self.position(positions))
        return self.head(hidden).flatten(0, 1)


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
