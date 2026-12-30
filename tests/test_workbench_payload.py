"""Check the public logger contract for architecture-independent telemetry."""

from __future__ import annotations

import json

import pytest

from neural_telemetry.hei_adapter import result_json_to_events
from neural_telemetry.logger import TelemetryLogger


def test_metrics_only_events_preserve_named_graph_and_layer_ids(tmp_path):
    logger = TelemetryLogger(tmp_path / "rl.jsonl")
    graph = {
        "nodes": [{"id": "policy", "kind": "Transformer", "shape": [None, 64]}],
        "edges": [{"source": "policy", "target": "policy"}],
    }
    event = logger.log(
        step=30,
        metrics={"reward": -1.25, "entropy": 0, "invalid": float("nan")},
        model_graph=graph,
        layer_stats=[{"id": "policy", "grad_norm": 0.12}],
    )
    assert "loss" not in event
    assert event["metrics"] == {"reward": -1.25, "entropy": 0, "invalid": None}
    assert event["model_graph"] == graph
    assert event["layer_stats"][0]["id"] == "policy"
    assert logger.log_dict({"step": 31, "metrics": {"reward": -1}})["metrics"] == {"reward": -1}
    with pytest.raises(ValueError, match="named metrics"):
        logger.log_dict({"step": 32, "metrics": {"reward": "n/a"}})


def test_reward_only_hei_result_retains_graph_without_inventing_loss(tmp_path):
    result = tmp_path / "result.json"
    graph = {"nodes": [{"id": "policy", "kind": "Policy"}], "edges": []}
    result.write_text(
        json.dumps(
            {
                "model_graph": graph,
                "history": [
                    {"step": 3, "metrics": {"return": 2.4}, "layer_stats": [{"id": "policy"}]}
                ],
            }
        ),
        encoding="utf-8",
    )
    (sample,) = result_json_to_events(result)
    assert sample["metrics"] == {"return": 2.4}
    assert sample["model_graph"] == graph
    assert sample["layer_stats"] == [{"id": "policy"}]
    assert "loss" not in sample
    assert "proxy" not in sample
