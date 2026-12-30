"""PyTorch helpers against real modules. Skipped where torch is not installed."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import pytest

from neural_telemetry import (
    TelemetryLogger,
    TorchLayerProbe,
    torch_layer_stats,
    torch_model_graph,
)

torch = pytest.importorskip("torch")
nn = torch.nn


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(1, 4, 3), nn.ReLU(inplace=True), nn.Flatten(), nn.Linear(4 * 36, 8), nn.Tanh(),
        nn.Linear(8, 2),
    )  # fmt: skip


def test_layer_stats_match_a_direct_calculation() -> None:
    model = _model()
    model(torch.randn(5, 1, 8, 8)).square().mean().backward()
    rows = {row["id"]: row for row in torch_layer_stats(model)}
    assert list(rows) == ["0", "3", "5"]
    for name, row in rows.items():
        layer = model[int(name)]
        weight = torch.cat([p.detach().flatten() for p in layer.parameters()]).norm()
        grad = torch.cat([p.grad.flatten() for p in layer.parameters()]).norm()
        assert row["weight_norm"] == pytest.approx(float(weight), rel=1e-5)
        assert row["grad_norm"] == pytest.approx(float(grad), rel=1e-5)


def test_probe_reports_inactive_and_saturated_units_and_leaves_no_hooks() -> None:
    model = _model()
    with torch.no_grad():
        model[0].bias[:3] = -100.0  # three of four channels can never fire
        model[3].weight.zero_()
        model[3].bias.copy_(torch.tensor([9.0, -9.0, 0, 0, 0, 0, 0, 0]))
    probe = TorchLayerProbe(model)
    model(torch.randn(5, 1, 8, 8))
    rows = {row["id"]: row for row in probe.layer_stats()}
    assert rows["0"]["dead_frac"] == 0.75
    assert rows["3"]["sat_frac"] == 0.25
    assert "dead_frac" not in rows["5"] and "sat_frac" not in rows["5"]
    assert "grad_norm" not in rows["0"]  # backward() was not called
    probe.close()
    assert not any(m._forward_hooks for m in model.modules())


def test_probe_does_not_change_training() -> None:
    def final(with_probe: bool) -> torch.Tensor:
        model = _model()
        probe = TorchLayerProbe(model) if with_probe else None
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.randn(8, 1, 8, 8, generator=torch.Generator().manual_seed(1))
        for _ in range(5):
            optimizer.zero_grad()
            model(x).square().mean().backward()
            if probe:
                probe.layer_stats()
            optimizer.step()
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    assert torch.equal(final(False), final(True))


def test_diverged_model_and_live_loss_tensor_can_be_logged(tmp_path: Path) -> None:
    model = _model()
    loss = model(torch.full((2, 1, 8, 8), math.inf)).sum()
    loss.backward()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        event = TelemetryLogger(tmp_path / "t.jsonl").log(
            step=1, loss=loss, layer_stats=torch_layer_stats(model)
        )
    assert event["loss"] is None
    assert event["layer_stats"][0]["grad_norm"] is None


def test_graph_names_numbered_layers_and_follows_a_skip_connection() -> None:
    labels = [node["label"] for node in torch_model_graph(_model())["nodes"]]
    assert labels == ["Conv2d 0", "Linear 3", "Linear 5"]

    class Skip(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b, self.c = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.a(x)
            return self.c(y + self.b(y))

    edges = {(e["source"], e["target"]) for e in torch_model_graph(Skip())["edges"]}
    assert edges == {("a", "b"), ("a", "c"), ("b", "c")}
