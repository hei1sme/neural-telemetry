"""Minimal PyTorch 2-class MLP example streaming live into `neural-telemetry`.

Run in two terminals:
    # Terminal 1: start the visualizer
    neural-telemetry --watch ./runs/pytorch_demo/telemetry.jsonl --app

    # Terminal 2: run this training script
    python examples/pytorch_2class_demo.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from neural_telemetry import TelemetryLogger


def make_two_moons(n: int = 160) -> tuple[list[list[float]], list[int]]:
    xs: list[list[float]] = []
    ys: list[int] = []
    half = n // 2
    for i in range(half):
        t = math.pi * i / max(1, half - 1)
        xs.append([0.65 * math.cos(t) - 0.25, 0.55 * math.sin(t) - 0.1])
        ys.append(0)
        xs.append([0.65 * (1.0 - math.cos(t)) - 0.35, 0.55 * (0.35 - math.sin(t)) + 0.1])
        ys.append(1)
    return xs, ys


def main() -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is required for this example (`pip install torch`).\n"
            "For the zero-dependency built-in demo, run: neural-telemetry --demo"
        ) from exc

    torch.manual_seed(42)
    raw_x, raw_y = make_two_moons(160)
    x_tensor = torch.tensor(raw_x, dtype=torch.float32)
    y_tensor = torch.tensor(raw_y, dtype=torch.long)

    def featurize(xy: torch.Tensor) -> torch.Tensor:
        r2 = (xy[:, 0:1] ** 2 + xy[:, 1:2] ** 2) - 0.5
        wave = torch.sin(2.0 * xy[:, 0:1]) * torch.cos(2.0 * xy[:, 1:2])
        return torch.cat([xy, r2, wave], dim=1)

    features = featurize(x_tensor)
    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.Tanh(),
        nn.Linear(8, 8),
        nn.Tanh(),
        nn.Linear(8, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    criterion = nn.CrossEntropyLoss()

    # Prebuild 20x20 grid for decision boundary visualization
    grid_size = 20
    coords = []
    for r in range(grid_size):
        yv = 1.0 - 2.0 * r / (grid_size - 1)
        for c in range(grid_size):
            xv = -1.0 + 2.0 * c / (grid_size - 1)
            coords.append([xv, yv])
    grid_feats = featurize(torch.tensor(coords, dtype=torch.float32))
    points = [
        {"x": round(p[0], 3), "y": round(p[1], 3), "c": c}
        for p, c in zip(raw_x, raw_y, strict=True)
    ]

    out_path = Path("runs/pytorch_demo/telemetry.jsonl")
    print(f"Streaming PyTorch telemetry to {out_path.resolve()} ...")

    with TelemetryLogger(
        out_path,
        run_name="pytorch-2class-moons",
        mode="classification",
    ) as logger:
        for step in range(1, 251):
            optimizer.zero_grad()
            h1 = torch.tanh(model[0](features))
            h2 = torch.tanh(model[2](h1))
            logits = model[4](h2)
            loss = criterion(logits, y_tensor)
            loss.backward()

            grad_sq = sum(
                float(p.grad.detach().pow(2).sum().item())
                for p in model.parameters()
                if p.grad is not None
            )
            grad_norm = math.sqrt(grad_sq)
            optimizer.step()

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                acc = float((preds == y_tensor).float().mean().item())
                probe = step % len(features)
                probs = torch.softmax(logits[probe], dim=0).tolist()
                grid_probs = torch.softmax(model(grid_feats), dim=1)[:, 0].tolist()
                weights_summary = [
                    layer.weight.detach().flatten().tolist()
                    for layer in (model[0], model[2], model[4])
                ]
                acts = [
                    features[probe].tolist(),
                    h1[probe].tolist(),
                    h2[probe].tolist(),
                    torch.tanh(logits[probe]).tolist(),
                ]

            logger.log(
                step=step,
                epoch=step // 5,
                loss=float(loss.item()),
                metric_name="Accuracy",
                metric=acc,
                grad_norm=grad_norm,
                lr=0.03,
                layers=[4, 8, 8, 2],
                activations=acts,
                weights_summary=weights_summary,
                probs=[
                    {"label": "Class A", "value": probs[0]},
                    {"label": "Class B", "value": probs[1]},
                ],
                plot_2d={
                    "type": "decision_boundary",
                    "grid_size": grid_size,
                    "grid_values": [round(v, 3) for v in grid_probs],
                    "points": points,
                },
            )
            time.sleep(0.08)

    print("Done.")


if __name__ == "__main__":
    main()
