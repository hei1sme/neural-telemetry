"""Pure-stdlib real-time 2-class MLP trainer with lab-grade diagnostics for `--demo`."""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Any


def _tanh(x: float) -> float:
    return math.tanh(x)


def _softmax2(a: float, b: float) -> tuple[float, float]:
    m = a if a > b else b
    ea = math.exp(a - m)
    eb = math.exp(b - m)
    s = ea + eb
    return ea / s, eb / s


def _make_dataset(
    kind: str,
    n_per_class: int,
    rng: random.Random,
) -> list[tuple[float, float, int]]:
    """Generate a clean 2D 2-class dataset normalized roughly to [-1, 1]."""
    pts: list[tuple[float, float, int]] = []
    if kind == "spiral":
        for cls in (0, 1):
            for i in range(n_per_class):
                t = i / max(1, n_per_class - 1)
                r = 0.14 + 0.78 * t
                angle = 2.6 * math.pi * t + (math.pi if cls == 1 else 0.0)
                x = r * math.cos(angle) + rng.gauss(0.0, 0.05)
                y = r * math.sin(angle) + rng.gauss(0.0, 0.05)
                pts.append((max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y)), cls))
    elif kind == "rings":
        for cls in (0, 1):
            for i in range(n_per_class):
                angle = (2.0 * math.pi * i) / n_per_class + rng.uniform(-0.1, 0.1)
                r = (0.34 if cls == 0 else 0.76) + rng.gauss(0.0, 0.06)
                x = r * math.cos(angle)
                y = r * math.sin(angle)
                pts.append((max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y)), cls))
    elif kind == "xor":
        centers = [(-0.52, 0.52, 0), (0.52, -0.52, 0), (-0.52, -0.52, 1), (0.52, 0.52, 1)]
        per_quad = max(1, n_per_class // 2)
        for cx, cy, cls in centers:
            for _ in range(per_quad):
                x = cx + rng.gauss(0.0, 0.2)
                y = cy + rng.gauss(0.0, 0.2)
                pts.append((max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y)), cls))
    else:  # moons
        for i in range(n_per_class):
            t = math.pi * i / max(1, n_per_class - 1)
            x0 = 0.62 * math.cos(t) - 0.24 + rng.gauss(0.0, 0.055)
            y0 = 0.58 * math.sin(t) - 0.12 + rng.gauss(0.0, 0.055)
            pts.append((max(-1.0, min(1.0, x0)), max(-1.0, min(1.0, y0)), 0))
            x1 = 0.62 * (1.0 - math.cos(t)) - 0.34 + rng.gauss(0.0, 0.055)
            y1 = 0.58 * (0.35 - math.sin(t)) + 0.08 + rng.gauss(0.0, 0.055)
            pts.append((max(-1.0, min(1.0, x1)), max(-1.0, min(1.0, y1)), 1))
    rng.shuffle(pts)
    return pts


class DemoMLPTrainer:
    """Real 2-class MLP ([4, 8, 8, 2]) trained live with backprop + lab diagnostics."""

    DATASETS = ("moons", "spiral", "rings", "xor")
    # Planted on purpose, so the health checks have something real to find.
    FAULTS = {"frozen": "Hidden 1 stops being updated after step 100"}
    FAULT_STEP = 100
    FEATURE_NAMES = ("x1", "x2", "r^2", "sin*cos")

    def __init__(
        self,
        *,
        seed: int = 42,
        grid_size: int = 20,
        cycle_steps: int = 320,
        lr: float = 0.045,
        dataset: str | None = None,
        fault: str | None = None,
    ) -> None:
        if fault is not None and fault not in self.FAULTS:
            raise ValueError(f"Unknown demo fault: {fault}")
        self.fault = fault
        self.layers = [4, 8, 8, 2]
        self.grid_size = grid_size
        self.cycle_steps = cycle_steps
        self.base_lr = lr
        self._cycle_index = 0
        self._seed = seed
        self._locked_dataset: str | None = dataset if dataset in self.DATASETS else None
        self._lock = threading.Lock()
        self._reset_unlocked()

    def _total_params(self) -> int:
        total = 0
        for fan_in, fan_out in zip(self.layers[:-1], self.layers[1:], strict=True):
            total += fan_in * fan_out + fan_out
        return total

    def _reset_unlocked(self) -> None:
        self._rng = random.Random(self._seed + self._cycle_index * 97)
        if self._locked_dataset is not None:
            self.dataset_name = self._locked_dataset
        else:
            self.dataset_name = self.DATASETS[self._cycle_index % len(self.DATASETS)]
        self.data = _make_dataset(self.dataset_name, 44, self._rng)
        self.val_data = _make_dataset(self.dataset_name, 16, self._rng)
        self.step_count = 0
        self.epoch = 0

        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []
        self.vel_w: list[list[list[float]]] = []
        self.vel_b: list[list[float]] = []
        for fan_in, fan_out in zip(self.layers[:-1], self.layers[1:], strict=True):
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            w = [[self._rng.gauss(0.0, scale) for _ in range(fan_in)] for _ in range(fan_out)]
            b = [0.0 for _ in range(fan_out)]
            self.weights.append(w)
            self.biases.append(b)
            self.vel_w.append([[0.0] * fan_in for _ in range(fan_out)])
            self.vel_b.append([0.0] * fan_out)

    def reset(self, *, dataset: str | None = None) -> None:
        with self._lock:
            if dataset is not None and dataset in self.DATASETS:
                self._locked_dataset = dataset
            self._cycle_index += 1
            self._reset_unlocked()

    def set_lr(self, lr: float) -> None:
        with self._lock:
            self.base_lr = max(0.002, min(0.25, float(lr)))

    @staticmethod
    def _features(x: float, y: float) -> list[float]:
        return [x, y, x * x + y * y - 0.5, math.sin(2.0 * x) * math.cos(2.0 * y)]

    def _forward(self, x: float, y: float) -> tuple[list[list[float]], tuple[float, float]]:
        acts: list[list[float]] = [self._features(x, y)]
        cur = acts[0]
        for layer_idx, (w_mat, b_vec) in enumerate(zip(self.weights, self.biases, strict=True)):
            is_last = layer_idx == len(self.weights) - 1
            nxt: list[float] = []
            for row, bias in zip(w_mat, b_vec, strict=True):
                z = bias + sum(w * a for w, a in zip(row, cur, strict=True))
                nxt.append(z if is_last else _tanh(z))
            acts.append(nxt)
            cur = nxt
        probs = _softmax2(cur[0], cur[1])
        return acts, probs

    def _decision_grid(self) -> list[float]:
        g = self.grid_size
        values: list[float] = []
        for row in range(g):
            y = 1.0 - (2.0 * row) / max(1, g - 1)
            for col in range(g):
                x = -1.0 + (2.0 * col) / max(1, g - 1)
                _, (p0, _p1) = self._forward(x, y)
                values.append(round(p0, 3))
        return values

    def _weight_histogram(self, bins: int = 16, lo: float = -2.0, hi: float = 2.0) -> list[int]:
        counts = [0] * bins
        span = hi - lo
        for w_mat in self.weights:
            for row in w_mat:
                for w in row:
                    idx = int(((w - lo) / span) * bins)
                    idx = max(0, min(bins - 1, idx))
                    counts[idx] += 1
        return counts

    def step(self) -> dict[str, Any]:
        """Run one full-batch gradient step and return a rich schema-v1 event."""
        with self._lock:
            return self._step_unlocked()

    def _step_unlocked(self) -> dict[str, Any]:
        if self.step_count >= self.cycle_steps:
            self._cycle_index += 1
            self._reset_unlocked()

        self.step_count += 1
        self.epoch = self.step_count // 4
        lr = self.base_lr * (0.55 + 0.45 * math.cos(math.pi * self.step_count / self.cycle_steps))

        grad_w = [[[0.0] * len(row) for row in w_mat] for w_mat in self.weights]
        grad_b = [[0.0] * len(b_vec) for b_vec in self.biases]

        total_loss = 0.0
        total_entropy = 0.0
        tp = fp = tn = fn = 0
        sample_acts: list[list[float]] = []
        sample_probs = (0.5, 0.5)
        probe_idx = self.step_count % len(self.data)
        point_errors: list[int] = []

        # Track activation stats across batch per layer
        act_sum = [[0.0] * n for n in self.layers]
        act_sq_sum = [[0.0] * n for n in self.layers]
        sat_count = [0] * len(self.layers)

        n = len(self.data)
        for idx, (x, y, label) in enumerate(self.data):
            acts, (p0, p1) = self._forward(x, y)
            if idx == probe_idx:
                sample_acts = acts
                sample_probs = (p0, p1)

            for l_i, layer_vec in enumerate(acts):
                for u_i, val in enumerate(layer_vec):
                    act_sum[l_i][u_i] += val
                    act_sq_sum[l_i][u_i] += val * val
                    if abs(val) > 0.94:
                        sat_count[l_i] += 1

            prob_true = p0 if label == 0 else p1
            total_loss += -math.log(max(prob_true, 1e-7))
            total_entropy += -(
                p0 * math.log(max(p0, 1e-7)) + p1 * math.log(max(p1, 1e-7))
            )

            pred = 0 if p0 >= p1 else 1
            is_err = 0 if pred == label else 1
            point_errors.append(is_err)
            if label == 0 and pred == 0:
                tp += 1
            elif label == 1 and pred == 0:
                fp += 1
            elif label == 1 and pred == 1:
                tn += 1
            else:
                fn += 1

            delta = [p0 - (1.0 if label == 0 else 0.0), p1 - (1.0 if label == 1 else 0.0)]
            for layer_idx in range(len(self.weights) - 1, -1, -1):
                prev_act = acts[layer_idx]
                w_mat = self.weights[layer_idx]
                gw = grad_w[layer_idx]
                gb = grad_b[layer_idx]
                for out_i, d_out in enumerate(delta):
                    gb[out_i] += d_out
                    row_gw = gw[out_i]
                    for in_j, a_in in enumerate(prev_act):
                        row_gw[in_j] += d_out * a_in

                if layer_idx > 0:
                    next_delta = [0.0] * len(prev_act)
                    for out_i, d_out in enumerate(delta):
                        row_w = w_mat[out_i]
                        for in_j, w_val in enumerate(row_w):
                            next_delta[in_j] += d_out * w_val
                    delta = [
                        nd * (1.0 - a * a) for nd, a in zip(next_delta, prev_act, strict=True)
                    ]

        # Momentum SGD + L2 weight decay + layer-wise norms
        grad_sq = 0.0
        weight_sq = 0.0
        update_sq = 0.0
        inv_n = 1.0 / max(1, n)
        momentum = 0.72
        weight_decay = 1e-3

        layer_w_norms: list[float] = [0.0]
        layer_g_norms: list[float] = [0.0]

        for l_idx in range(len(self.weights)):
            w_mat = self.weights[l_idx]
            b_vec = self.biases[l_idx]
            gw = grad_w[l_idx]
            gb = grad_b[l_idx]
            vw = self.vel_w[l_idx]
            vb = self.vel_b[l_idx]
            lw_sq = 0.0
            lg_sq = 0.0
            frozen = self.fault == "frozen" and l_idx == 0 and self.step_count > self.FAULT_STEP
            layer_lr = 0.0 if frozen else lr
            layer_momentum = 0.0 if frozen else momentum

            for out_i in range(len(w_mat)):
                gb_i = gb[out_i] * inv_n
                grad_sq += gb_i * gb_i
                lg_sq += gb_i * gb_i
                vb[out_i] = layer_momentum * vb[out_i] - layer_lr * gb_i
                b_vec[out_i] += vb[out_i]
                update_sq += vb[out_i] * vb[out_i]

                for in_j in range(len(w_mat[out_i])):
                    w_val = w_mat[out_i][in_j]
                    gw_ij = gw[out_i][in_j] * inv_n + weight_decay * w_val
                    grad_sq += gw_ij * gw_ij
                    lg_sq += gw_ij * gw_ij
                    vw[out_i][in_j] = layer_momentum * vw[out_i][in_j] - layer_lr * gw_ij
                    w_mat[out_i][in_j] += vw[out_i][in_j]
                    update_sq += vw[out_i][in_j] * vw[out_i][in_j]
                    new_w = w_mat[out_i][in_j]
                    weight_sq += new_w * new_w
                    lw_sq += new_w * new_w

            layer_w_norms.append(math.sqrt(lw_sq))  # unrounded: small updates must stay visible
            layer_g_norms.append(round(math.sqrt(lg_sq), 4))

        # Validation pass
        val_loss_sum = 0.0
        for vx, vy, vlabel in self.val_data:
            _, (vp0, vp1) = self._forward(vx, vy)
            vp_true = vp0 if vlabel == 0 else vp1
            val_loss_sum += -math.log(max(vp_true, 1e-7))
        val_loss = val_loss_sum / max(1, len(self.val_data))

        grad_norm = math.sqrt(grad_sq)
        weight_norm = math.sqrt(weight_sq)
        update_ratio = math.sqrt(update_sq) / max(weight_norm, 1e-7)
        loss = total_loss * inv_n
        acc = (tp + tn) * inv_n
        entropy = total_entropy * inv_n

        layer_stats: list[dict[str, Any]] = []
        for l_i, units in enumerate(self.layers):
            name = "IN" if l_i == 0 else ("OUT" if l_i == len(self.layers) - 1 else f"H{l_i}")
            means = [s * inv_n for s in act_sum[l_i]]
            mean_val = sum(means) / max(1, units)
            var_val = max(
                0.0,
                sum(sq * inv_n for sq in act_sq_sum[l_i]) / max(1, units) - mean_val * mean_val,
            )
            row: dict[str, Any] = (
                {
                    "name": name,
                    "units": units,
                    "act_mean": round(mean_val, 3),
                    "act_std": round(math.sqrt(var_val), 3),
                    "weight_norm": layer_w_norms[l_i],
                    "grad_norm": layer_g_norms[l_i],
                }
            )
            if 0 < l_i < len(self.layers) - 1:  # inputs and output logits have no tanh to saturate
                row["sat_frac"] = round(sat_count[l_i] / max(1, n * units), 3)
            layer_stats.append(row)

        weights_summary = [
            [round(w, 3) for row in w_mat for w in row]
            for w_mat in self.weights
        ]
        clean_acts = [
            [round(_tanh(v) if l_idx == len(sample_acts) - 1 else v, 3) for v in layer]
            for l_idx, layer in enumerate(sample_acts)
        ]

        return {
            "schema": 1,
            "ts": round(time.time(), 4),
            "run_name": f"mlp-{self.dataset_name}" + (f"-{self.fault}" if self.fault else ""),
            "step": self.step_count,
            "epoch": self.epoch,
            "mode": "classification",
            "loss": round(loss, 4),
            "val_loss": round(val_loss, 4),
            "metric_name": "Accuracy",
            "metric": round(acc, 4),
            "grad_norm": round(grad_norm, 4),
            "weight_norm": round(weight_norm, 4),
            "update_ratio": round(update_ratio, 6),
            "entropy": round(entropy, 4),
            "lr": round(lr, 5),
            "layers": list(self.layers),
            "activations": clean_acts,
            "weights_summary": weights_summary,
            "weight_hist": self._weight_histogram(),
            "layer_stats": layer_stats,
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "input_features": [
                {"name": fname, "value": round(val, 3)}
                for fname, val in zip(self.FEATURE_NAMES, sample_acts[0], strict=True)
            ],
            "meta": {
                "optimizer": "Momentum SGD",
                "activation": "Tanh",
                "params": self._total_params(),
                "batch_size": n,
                "dataset": self.dataset_name,
            },
            "probs": [
                {"label": "Class A", "value": round(sample_probs[0], 4)},
                {"label": "Class B", "value": round(sample_probs[1], 4)},
            ],
            "plot_2d": {
                "type": "decision_boundary",
                "grid_size": self.grid_size,
                "grid_values": self._decision_grid(),
                "points": [
                    {"x": round(x, 3), "y": round(y, 3), "c": c, "err": err}
                    for (x, y, c), err in zip(self.data, point_errors, strict=True)
                ],
            },
        }
