"""Plant known faults and record telemetry. `node check_faults.mjs` then runs the page's checks.

python benchmarks/faults.py [--workers 4] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402
from models import cnn, deep_sigmoid, digits, mlp  # noqa: E402
from torch import nn  # noqa: E402

from neural_telemetry import TelemetryLogger, TorchLayerProbe, torch_model_graph  # noqa: E402

STEPS, ONSET, EVERY = 400, 200, 5
FAULTS = [
    "dead_units", "lr_jump", "frozen_layer", "not_in_optimizer", "weight_blowup", "inf_input",
    "random_labels", "vanishing",
]  # fmt: skip
HEALTHY = ["constant", "lr_drop", "dropout"]


def train(model_name: str, case: str, seed: int, out: Path) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y, x_test, y_test = digits()
    dropout = 0.2 if case == "dropout" else 0.0
    if case == "vanishing":
        model = deep_sigmoid(model_name)
    else:
        model = {"mlp": mlp, "cnn": cnn}[model_name](dropout)
    hidden = [m for m in model if isinstance(m, (nn.Linear, nn.Conv2d))][1]
    groups = [{"params": list(m.parameters())} for m in model if any(True for _ in m.parameters())]
    target = next(g for g in groups if g["params"][0] is hidden.weight)
    optimizer = (
        torch.optim.SGD(groups, lr=0.05, momentum=0.9)
        if model_name == "mlp"
        else torch.optim.Adam(groups, lr=1e-3)
    )
    batches = torch.Generator().manual_seed(seed + 1000)
    path = out / f"{model_name}-{case}-{seed}.jsonl"
    done = path.with_suffix(".done.json")
    if done.exists():  # an interrupted experiment continues where it stopped
        return json.loads(done.read_text())
    path.unlink(missing_ok=True)
    probe, graph = TorchLayerProbe(model), torch_model_graph(model)
    loss_fn = nn.CrossEntropyLoss()
    with TelemetryLogger(path, run_name=path.stem, mode="classification") as logger:
        for step in range(STEPS):
            pick = torch.randint(len(x), (64,), generator=batches)
            xb, yb = x[pick], y[pick]
            if step == ONSET:
                with torch.no_grad():
                    if case == "dead_units":
                        hidden.bias[: round(0.6 * len(hidden.bias))] = -100.0
                    elif case == "weight_blowup":
                        hidden.weight *= 10
                if case in ("lr_jump", "lr_drop"):
                    for group in optimizer.param_groups:
                        group["lr"] *= 30 if case == "lr_jump" else 0.1
                elif case == "frozen_layer":
                    for p in hidden.parameters():
                        p.requires_grad_(False)
                        p.grad = None
                elif case == "not_in_optimizer":
                    index = next(i for i, g in enumerate(groups) if g is target)
                    optimizer.param_groups[index]["lr"] = 0.0
                elif case == "inf_input":
                    xb = xb.clone()
                    xb[0, 0, 0, 0] = math.inf
            if case == "random_labels" and step >= ONSET:
                yb = torch.randint(10, (64,), generator=batches)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if step % EVERY == 0:
                stats = probe.layer_stats()
                total = math.sqrt(sum(r.get("grad_norm", 0.0) ** 2 for r in stats))
                logger.log(
                    step=step, loss=float(loss), grad_norm=total,
                    lr=optimizer.param_groups[0]["lr"], model_graph=graph, layer_stats=stats,
                )  # fmt: skip
            optimizer.step()
    probe.close()
    model.eval()
    with torch.no_grad():
        accuracy = float((model(x_test).argmax(1) == y_test).float().mean())
    summary = {
        "file": path.name, "model": model_name, "case": case, "seed": seed,
        "test_accuracy": round(accuracy, 4),
    }  # fmt: skip
    done.write_text(json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/runs/faults"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Fault seeds 0-9 and healthy seeds 0-19 judged the first rules, the others the final rules.
    jobs = [(m, c, s) for m in ("mlp", "cnn") for c in FAULTS for s in range(20)]
    jobs += [(m, c, s) for m in ("mlp", "cnn") for c in HEALTHY for s in range(40)]
    jobs += [(m, c, s) for m in ("mlp", "cnn") for c in HEALTHY for s in range(100, 120)]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(train, *job, args.out) for job in jobs]
        runs = [f.result() for f in futures]
    setup = {"steps": STEPS, "onset": ONSET, "every": EVERY, "torch": torch.__version__}
    index = {**setup, "runs": runs}
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(runs)} runs in {args.out}")


if __name__ == "__main__":
    main()
