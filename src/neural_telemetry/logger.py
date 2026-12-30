"""Zero-dependency append-only TelemetryLogger for schema-v1 telemetry.jsonl."""

from __future__ import annotations

import json
import math
import threading
import time
import warnings
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def _sanitize_number(value: Any) -> float | None:
    """Convert numeric values to finite floats; return None for NaN/Inf."""
    if value is None or isinstance(value, bool):
        return None
    if hasattr(value, "detach"):  # a torch loss that still carries its graph
        value = value.detach()
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _sanitize_nested(obj: Any) -> Any:
    """Make a structure JSON-safe. NaN and infinity become null, never a made-up number."""
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if obj is None or isinstance(obj, (str, int)):
        return obj
    if hasattr(obj, "tolist"):  # NumPy and torch scalars and arrays, without importing either
        return _sanitize_nested(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nested(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_nested(v) for k, v in obj.items()}
    return obj


def _is_non_finite(value: Any) -> bool:
    """True for a real number that is NaN or infinite (not for text or missing values)."""
    if value is None or isinstance(value, (bool, str)):
        return False
    if hasattr(value, "detach"):
        value = value.detach()
    try:
        return not math.isfinite(float(value))
    except OverflowError:
        return True
    except (TypeError, ValueError):
        return False


def _sanitize_metrics(values: dict[str, Any] | None) -> dict[str, float | None]:
    """Keep numeric metrics. A NaN or infinite metric stays visible as null."""
    if not isinstance(values, dict):
        return {}
    clean: dict[str, float | None] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key.strip():
            continue
        number = _sanitize_number(value)
        if number is not None or _is_non_finite(value):
            clean[key] = number
    return clean


def _put_number(event: dict[str, Any], key: str, value: Any) -> None:
    """Store a finite number, or null for NaN/infinity; leave out anything else."""
    number = _sanitize_number(value)
    if number is not None or _is_non_finite(value):
        event[key] = number


_SHAPE_ATTRS = ("out_features", "out_channels", "hidden_size", "embedding_dim", "num_features")


def _leaf_modules(module: Any) -> list[tuple[str, Any]]:
    """Named leaf modules that own parameters, in registration order (duck-typed)."""
    leaves = []
    for name, child in module.named_modules():
        if not name or any(True for _ in child.children()):
            continue
        if any(True for _ in child.parameters(recurse=False)):
            leaves.append((name, child))
    return leaves


def torch_model_graph(module: Any, *, max_nodes: int = 64) -> dict[str, Any]:
    """Build a ``model_graph`` from any ``torch.nn.Module`` so the topology shows the real model.

    Edges come from ``torch.fx`` dataflow when the model is traceable; otherwise the
    leaf layers are chained in registration order (an approximation for branchy models).
    """
    leaves = _leaf_modules(module)[:max_nodes]
    ids = {name for name, _ in leaves}
    nodes = []
    for name, child in leaves:
        widths = (getattr(child, attr, None) for attr in _SHAPE_ATTRS)
        width = next((w for w in widths if isinstance(w, int)), None)
        kind = type(child).__name__
        # nn.Sequential names its layers 0, 1, 2; "Linear 2" says more than "2".
        label = f"{kind} {name}" if name.replace(".", "").isdigit() else name
        node: dict[str, Any] = {"id": name, "label": label, "kind": kind}
        if width is not None:
            node["shape"] = [None, width]
        nodes.append(node)
    edges: list[dict[str, str]] = []
    try:
        import torch.fx  # only reachable when the caller already uses torch

        traced = torch.fx.symbolic_trace(module)
        nearest: dict[Any, set[str]] = {}
        for fx_node in traced.graph.nodes:
            sources: set[str] = set()
            for arg in fx_node.all_input_nodes:
                sources |= nearest.get(arg, set())
            if fx_node.op == "call_module" and fx_node.target in ids:
                edges.extend({"source": s, "target": fx_node.target} for s in sorted(sources))
                nearest[fx_node] = {fx_node.target}
            else:
                nearest[fx_node] = sources
    except Exception:  # untraceable control flow, or no torch.fx: fall back to a chain
        pairs = zip(nodes, nodes[1:], strict=False)
        edges = [{"source": a["id"], "target": b["id"]} for a, b in pairs]
    return {"nodes": nodes, "edges": edges}


def _to_floats(values: list[Any]) -> list[float]:
    """Read many scalar tensors with one device transfer, so a GPU is not stalled per layer."""
    try:
        import torch

        if values and all(isinstance(v, torch.Tensor) for v in values):
            device = values[0].device
            return torch.stack([v.detach().float().to(device) for v in values]).tolist()
    except ImportError:
        pass
    return [float(v) for v in values]


_DYING = {"ReLU", "ReLU6"}
_SATURATING = {"Tanh", "Sigmoid", "Softsign", "Hardtanh", "Hardsigmoid"}
_OTHER_ACTIVATIONS = {"GELU", "SiLU", "ELU", "SELU", "LeakyReLU", "PReLU", "Mish", "Softplus"}


class TorchLayerProbe:
    """Also report activations: mean, spread, inactive ReLU units and saturated units.

    The probe keeps a reference to each layer's latest output and computes nothing until
    ``layer_stats()`` is called, so steps you do not log cost almost nothing. An activation
    counts towards the layer before it when it is a module (``nn.ReLU``); a functional call
    such as ``F.relu`` cannot be seen, so inactive units are then not reported.
    """

    def __init__(self, module: Any) -> None:
        self._module = module
        self._last: dict[str, tuple[Any, str]] = {}
        self._previous: tuple[str, int] | None = None
        self._handles = [
            child.register_forward_hook(self._layer_hook(name))
            for name, child in _leaf_modules(module)
        ]
        known = _DYING | _SATURATING | _OTHER_ACTIVATIONS
        for _, child in module.named_modules():
            if type(child).__name__ in known:
                self._handles.append(child.register_forward_hook(self._activation_hook))

    def _layer_hook(self, name: str) -> Any:
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            if hasattr(output, "detach"):
                self._last[name] = (output.detach(), "")
                self._previous = (name, id(output))

        return hook

    def _activation_hook(self, module: Any, inputs: Any, output: Any) -> None:
        if self._previous is not None and inputs and id(inputs[0]) == self._previous[1]:
            self._last[self._previous[0]] = (output.detach(), type(module).__name__)
        self._previous = None

    def layer_stats(self) -> list[dict[str, Any]]:
        """Weight, gradient and activation statistics for the latest step."""
        rows = torch_layer_stats(self._module)
        pending: list[tuple[dict[str, Any], str]] = []
        values: list[Any] = []
        for row in rows:
            out, kind = self._last.get(row["id"], (None, ""))
            if out is None or not out.is_floating_point() or out.numel() < 2:
                continue
            pending += [(row, "act_mean"), (row, "act_std")]
            values += [out.mean(), out.std()]
            if kind in _DYING and out.dim() >= 2:
                # Channels are units; sequence models keep features last.
                axis = out.dim() - 1 if out.dim() == 3 else 1
                per_unit = out.movedim(axis, 0).flatten(1).amax(dim=1)
                pending.append((row, "dead_frac"))
                values.append((per_unit <= 0).float().mean())
            elif kind in _SATURATING:
                low = 0.03 if "igmoid" in kind else -0.94
                high = 0.97 if "igmoid" in kind else 0.94
                pending.append((row, "sat_frac"))
                values.append(((out < low) | (out > high)).float().mean())
        for (row, key), value in zip(pending, _to_floats(values), strict=True):
            row[key] = value
        return rows

    def close(self) -> None:
        """Remove the hooks from the model."""
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._last = {}


def torch_layer_stats(module: Any) -> list[dict[str, Any]]:
    """Per-layer weight and gradient norms for any ``torch.nn.Module``.

    Call after ``backward()`` so gradient norms are included.
    """
    stats: list[dict[str, Any]] = []
    slots: list[tuple[int, str]] = []
    squares: list[Any] = []
    for index, (name, child) in enumerate(_leaf_modules(module)):
        stats.append({"id": name})
        for param in child.parameters(recurse=False):
            slots.append((index, "weight_norm"))
            squares.append(param.detach().pow(2).sum())
            if param.grad is not None:
                slots.append((index, "grad_norm"))
                squares.append(param.grad.detach().pow(2).sum())
    for (index, key), value in zip(slots, _to_floats(squares), strict=True):
        stats[index][key] = stats[index].get(key, 0.0) + value
    for row in stats:
        for key in ("weight_norm", "grad_norm"):
            if key in row:
                row[key] = math.sqrt(row[key]) if row[key] >= 0 else math.nan
    return stats


class TelemetryLogger:
    """Drop-in, zero-dependency JSONL telemetry logger for any ML/DL/RL script.

    Usage:
        logger = TelemetryLogger("runs/exp1/telemetry.jsonl", mode="classification")
        logger.log(step=1, epoch=0, loss=0.69, metric_name="Accuracy", metric=0.52)
    """

    def __init__(
        self,
        path: str | Path,
        *,
        run_name: str | None = None,
        mode: str = "generic",
        flush: bool = True,
    ) -> None:
        self.path = Path(path)
        self.run_name = run_name
        self.mode = mode
        self.flush = flush
        self._lock = threading.Lock()
        self._closed = False
        self._write_failed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> TelemetryLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Mark logger closed. No persistent file handle is held between writes."""
        with self._lock:
            self._closed = True

    def log(
        self,
        *,
        step: int,
        loss: float | None = None,
        epoch: int | None = None,
        mode: str | None = None,
        metric_name: str | None = None,
        metric: float | None = None,
        grad_norm: float | None = None,
        lr: float | None = None,
        layers: list[int] | None = None,
        activations: list[list[float]] | None = None,
        weights_summary: list[list[float]] | None = None,
        probs: list[dict[str, Any]] | None = None,
        plot_2d: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
        model_graph: dict[str, Any] | None = None,
        layer_stats: list[dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a single schema-v1 telemetry event to the JSONL file.

        A NaN or infinite value is written as ``null`` so a diverging run is recorded
        instead of being stopped by its own logger.
        """
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an int")
        clean_loss = _sanitize_number(loss)
        if loss is not None and clean_loss is None and not _is_non_finite(loss):
            raise ValueError("loss must be a number")
        clean_metrics = _sanitize_metrics(metrics)
        if loss is None and not clean_metrics:
            raise ValueError("provide loss or at least one named metric")

        event: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "ts": round(time.time(), 4),
            "step": step,
            "mode": mode or self.mode,
        }
        if loss is not None:
            event["loss"] = clean_loss
        if clean_metrics:
            event["metrics"] = clean_metrics
        if model_graph is not None:
            event["model_graph"] = _sanitize_nested(model_graph)
        if layer_stats is not None:
            event["layer_stats"] = _sanitize_nested(layer_stats)
        if self.run_name:
            event["run_name"] = self.run_name
        if epoch is not None:
            event["epoch"] = int(epoch)
        if metric_name is not None:
            event["metric_name"] = str(metric_name)
        _put_number(event, "metric", metric)
        _put_number(event, "grad_norm", grad_norm)
        _put_number(event, "lr", lr)
        if layers is not None:
            event["layers"] = [int(n) for n in layers]
        if activations is not None:
            event["activations"] = _sanitize_nested(activations)
        if weights_summary is not None:
            event["weights_summary"] = _sanitize_nested(weights_summary)
        if probs is not None:
            event["probs"] = _sanitize_nested(probs)
        if plot_2d is not None:
            event["plot_2d"] = _sanitize_nested(plot_2d)
        if extra:
            for key, value in extra.items():
                if key != "loss" and key not in event:
                    event[str(key)] = _sanitize_nested(value)

        return self._append(event)

    def log_dict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Append a pre-constructed telemetry dictionary (ensuring schema v1)."""
        metrics = _sanitize_metrics(payload.get("metrics"))
        step = payload.get("step")
        loss = _sanitize_number(payload.get("loss"))
        if not isinstance(step, int) or isinstance(step, bool):
            raise ValueError("payload must include an integer 'step'")
        has_loss = payload.get("loss") is not None
        if has_loss and loss is None and not _is_non_finite(payload["loss"]):
            raise ValueError("loss must be a number")
        if not has_loss and not metrics:
            raise ValueError("payload must include 'step' and loss or named metrics")
        event = _sanitize_nested(dict(payload))
        if not has_loss:
            event.pop("loss", None)
        else:
            event["loss"] = loss
        if "metrics" in payload:
            event["metrics"] = metrics
        event.setdefault("schema", SCHEMA_VERSION)
        event.setdefault("ts", round(time.time(), 4))
        event.setdefault("mode", self.mode)
        if self.run_name:
            event.setdefault("run_name", self.run_name)
        return self._append(event)

    def _append(self, event: dict[str, Any]) -> dict[str, Any]:
        line = json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n"
        with self._lock:
            if self._closed:
                raise RuntimeError("TelemetryLogger is closed")
            # Open-append-close per line so Windows/WSL readers never hit file locks.
            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError as exc:  # a full disk must not stop the training run
                if not self._write_failed:
                    self._write_failed = True
                    warnings.warn(f"telemetry is not being saved: {exc}", stacklevel=3)
        return event
