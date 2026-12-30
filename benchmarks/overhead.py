"""Time, memory and disk cost of logging, against no logging and against TensorBoard.

python benchmarks/overhead.py [--device cpu] [--rounds 40]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from models import TinyTransformer, cnn, digits, mlp, parameters
from torch import nn

from neural_telemetry import (
    TelemetryLogger,
    TorchLayerProbe,
    torch_layer_stats,
    torch_model_graph,
)

SETTINGS = ["none", "scalars", "layers", "layers+act", "tensorboard"]
BLOCK = {"mlp": 100, "cnn": 20, "transformer": 10}


class Task:
    def __init__(self, name: str, device: str) -> None:
        torch.manual_seed(0)
        self.device = device
        if name == "transformer":
            self.model: nn.Module = TinyTransformer()
            tokens = torch.randint(256, (16, 65))
            self.x, self.y = tokens[:, :-1], tokens[:, 1:].flatten()
        else:
            x, y, _, _ = digits()
            self.model, self.x, self.y = {"mlp": mlp, "cnn": cnn}[name](), x[:64], y[:64]
        self.model.to(device)
        self.x, self.y = self.x.to(device), self.y.to(device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-3)
        self.graph = torch_model_graph(self.model)
        self.step = 0

    def train_step(self) -> torch.Tensor:
        self.optimizer.zero_grad()
        loss = nn.functional.cross_entropy(self.model(self.x), self.y)
        loss.backward()
        self.optimizer.step()
        self.step += 1
        return loss.detach()

    def sync(self) -> None:
        if self.device != "cpu":
            torch.cuda.synchronize()


class Recorder:
    """One setting: `begin` attaches what it needs, `log` writes one step."""

    def __init__(self, task: Task, setting: str, folder: Path) -> None:
        self.task, self.setting, self.probe = task, setting, None
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.logged = folder, 0
        if setting == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(folder))
        elif setting != "none":
            self.logger = TelemetryLogger(folder / "telemetry.jsonl", run_name="bench")

    def begin(self) -> None:
        if self.setting in ("layers+act", "tensorboard"):
            self.probe = TorchLayerProbe(self.task.model)

    def end(self) -> None:
        if self.probe:
            self.probe.close()
            self.probe = None

    def log(self, loss: torch.Tensor) -> None:
        task, step = self.task, self.task.step
        self.logged += 1
        if self.setting == "scalars":
            self.logger.log(step=step, loss=float(loss), lr=1e-3)
        elif self.setting == "tensorboard":
            self.writer.add_scalar("loss", float(loss), step)
            self.writer.add_scalar("lr", 1e-3, step)
            for row in self.probe.layer_stats():
                for key, value in row.items():
                    if key != "id":
                        self.writer.add_scalar(f"{row['id']}/{key}", value, step)
        else:
            stats = self.probe.layer_stats() if self.probe else torch_layer_stats(task.model)
            self.logger.log(
                step=step, loss=float(loss), lr=1e-3, model_graph=task.graph, layer_stats=stats
            )

    def bytes_per_step(self) -> float | None:
        if self.setting == "none":
            return None
        if self.setting == "tensorboard":
            self.writer.flush()
        size = sum(f.stat().st_size for f in self.folder.iterdir())
        return round(size / max(1, self.logged))


def run_block(task: Task, recorder: Recorder, steps: int, every: int) -> float:
    recorder.begin()
    task.sync()
    start = time.perf_counter()
    for i in range(steps):
        loss = task.train_step()
        if recorder.setting != "none" and i % every == 0:
            recorder.log(loss)
    task.sync()
    elapsed = time.perf_counter() - start
    recorder.end()
    return elapsed / steps


def interval(values: list[float], rng: random.Random) -> list[float]:
    boots = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(2000))
    return [round(boots[50], 4), round(boots[1949], 4)]


def measure_time(name: str, device: str, rounds: int, folder: Path) -> dict:
    task, rng = Task(name, device), random.Random(0)
    arms = [("none", 1)] + [(s, e) for s in SETTINGS[1:] for e in (1, 10)]
    recorders = {arm: Recorder(task, arm[0], folder / f"{name}-{arm[0]}-{arm[1]}") for arm in arms}
    for recorder in recorders.values():  # warm up
        run_block(task, recorder, BLOCK[name], 1)
    load_before = os.getloadavg()
    table: dict = {arm: [] for arm in arms}
    for _ in range(rounds):
        for arm in rng.sample(arms, len(arms)):
            table[arm].append(run_block(task, recorders[arm], BLOCK[name], arm[1]))
    rows = []
    for arm in arms:
        pairs = list(zip(table[arm], table[("none", 1)], strict=True))
        ratios = [t / base for t, base in pairs]
        extra = [(t - base) * 1e3 * arm[1] for t, base in pairs]
        rows.append({
            "setting": arm[0], "every": arm[1],
            "ms_per_step": round(statistics.median(table[arm]) * 1e3, 4),
            "slowdown_percent": round((statistics.median(ratios) - 1) * 100, 2),
            "slowdown_95": [round((v - 1) * 100, 2) for v in interval(ratios, rng)],
            "extra_ms_per_logged_step": round(statistics.median(extra), 3),
            "bytes_per_logged_step": recorders[arm].bytes_per_step(),
        })  # fmt: skip
    return {
        "model": name, "parameters": parameters(task.model), "layers": len(task.graph["nodes"]),
        "rounds": rounds, "steps_per_block": BLOCK[name],
        "load_average_before": load_before, "load_average_after": os.getloadavg(), "rows": rows,
    }  # fmt: skip


def memory_child(name: str, setting: str, device: str, folder: Path) -> None:
    task = Task(name, device)
    run_block(task, Recorder(task, setting, folder), 200, 1)
    # Not ru_maxrss: Linux lets a child process inherit the peak of its parent there.
    status = Path("/proc/self/status").read_text()
    print(int(status.split("VmHWM:")[1].split()[0]) / 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--models", nargs="+", default=list(BLOCK))
    parser.add_argument("--name", help="result file name, default overhead-DEVICE")
    parser.add_argument("--skip-memory", action="store_true")
    parser.add_argument("--skip-time", action="store_true")
    parser.add_argument("--memory", nargs=2, metavar=("MODEL", "SETTING"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    folder = Path("benchmarks/runs/overhead")
    if args.memory:
        return memory_child(*args.memory, args.device, folder / "-".join(["memory", *args.memory]))
    shutil.rmtree(folder, ignore_errors=True)
    result = {
        "machine": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(), "python": platform.python_version(),
        "torch": torch.__version__, "device": args.device, "threads": 4,
        "gpu": torch.cuda.get_device_name() if args.device != "cpu" else None, "time": [],
    }  # fmt: skip
    for name in args.models if not args.skip_time else []:
        result["time"].append(measure_time(name, args.device, args.rounds, folder))
        for row in result["time"][-1]["rows"]:
            print(name, row)
    memory = []
    for name in args.models if not args.skip_memory else []:
        for setting in SETTINGS:
            command = [sys.executable, __file__, "--device", args.device, "--memory", name, setting]
            peaks = [float(subprocess.check_output(command, text=True)) for _ in range(3)]
            peak = round(statistics.median(peaks))
            memory.append({"model": name, "setting": setting, "peak_mb": peak})
            print(memory[-1])
    result["memory"] = memory
    out = Path(f"benchmarks/results/{args.name or 'overhead-' + args.device}.json")
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
