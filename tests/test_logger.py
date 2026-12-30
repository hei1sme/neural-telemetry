"""Unit tests for TelemetryLogger."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from neural_telemetry.logger import TelemetryLogger


def test_logger_writes_schema_v1_jsonl(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "telemetry.jsonl"
    with TelemetryLogger(out, run_name="unit-exp", mode="classification") as logger:
        ev1 = logger.log(
            step=1,
            epoch=0,
            loss=0.6931,
            metric_name="Accuracy",
            metric=0.51,
            grad_norm=0.42,
            lr=0.001,
            layers=[4, 8, 2],
            activations=[[0.1, -0.2, 0.3, 0.4], [0.0] * 8, [0.6, -0.6]],
            probs=[{"label": "Class A", "value": 0.6}, {"label": "Class B", "value": 0.4}],
        )
        ev2 = logger.log(step=2, loss=0.512)

    assert ev1["schema"] == 1
    assert ev2["step"] == 2

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed1 = json.loads(lines[0])
    parsed2 = json.loads(lines[1])

    assert parsed1["run_name"] == "unit-exp"
    assert parsed1["mode"] == "classification"
    assert parsed1["metric_name"] == "Accuracy"
    assert parsed1["layers"] == [4, 8, 2]
    assert parsed2["step"] == 2
    assert parsed2["loss"] == pytest.approx(0.512)


def test_logger_rejects_invalid_step_and_non_numeric_loss(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path / "telemetry.jsonl")
    with pytest.raises(TypeError):
        logger.log(step=True, loss=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        logger.log(step=1, loss="high")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        logger.log(step=1)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_diverging_run_is_recorded_instead_of_stopped(tmp_path: Path, bad: float) -> None:
    out = tmp_path / "telemetry.jsonl"
    logger = TelemetryLogger(out)
    logger.log(
        step=1, loss=bad, grad_norm=bad, metrics={"ppl": bad, "note": "text"},
        layer_stats=[{"id": "fc", "grad_norm": bad}],
    )
    logger.log_dict({"step": 2, "loss": bad})
    first, second = map(json.loads, out.read_text(encoding="utf-8").splitlines())
    assert first["loss"] is None and first["grad_norm"] is None
    assert first["metrics"] == {"ppl": None}
    assert first["layer_stats"] == [{"id": "fc", "grad_norm": None}]
    assert "loss" in second and second["loss"] is None


def test_write_error_warns_once_and_training_continues(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path / "telemetry.jsonl")
    logger.path = tmp_path  # a directory cannot be opened for appending
    with pytest.warns(UserWarning, match="not being saved") as caught:
        logger.log(step=1, loss=0.5)
        logger.log(step=2, loss=0.4)
    assert len(caught) == 1


def test_array_scalars_are_converted_without_importing_their_library(tmp_path: Path) -> None:
    class FakeArray:
        def tolist(self) -> list[float]:
            return [1.5, math.nan]

    event = TelemetryLogger(tmp_path / "t.jsonl").log(
        step=1, loss=0.5, layer_stats=[{"id": "fc", "activations": FakeArray()}]
    )
    assert event["layer_stats"][0]["activations"] == [1.5, None]


def test_logger_sanitizes_nested_non_finite_values(tmp_path: Path) -> None:
    out = tmp_path / "telemetry.jsonl"
    logger = TelemetryLogger(out)
    logger.log(
        step=1,
        loss=0.25,
        activations=[[0.1, math.nan], [math.inf, -0.5]],
        extra={"custom": [1.0, math.nan]},
    )
    parsed = json.loads(out.read_text(encoding="utf-8").strip())
    assert parsed["activations"] == [[0.1, None], [None, -0.5]]
    assert parsed["custom"] == [1.0, None]


def test_logger_closed_raises(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path / "telemetry.jsonl")
    logger.close()
    with pytest.raises(RuntimeError):
        logger.log(step=1, loss=0.1)
