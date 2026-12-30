"""Write benchmarks/RESULTS.md from the saved result files. `--check` fails if it is out of date."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SIGNALS = ["loss rule", "loss checks", "gradient check", "layer checks", "ideal loss curve"]
NAMES = {
    "dead_units": "60% of one layer's units die", "lr_jump": "learning rate ×30",
    "frozen_layer": "one layer gets no gradient", "not_in_optimizer": "one layer is not updated",
    "weight_blowup": "one layer's weights ×10", "inf_input": "one infinite input value",
    "random_labels": "labels become random", "vanishing": "deep sigmoid network (from step 0)",
    "constant": "no fault", "lr_drop": "no fault, learning rate ÷10", "dropout": "no fault, dropout",
}  # fmt: skip
OVERHEAD = {
    "overhead-kaggle-cpu": "cloud machine", "overhead-kaggle-cuda": "cloud machine",
    "overhead-laptop-cpu": "laptop with other jobs running", "overhead-laptop-cuda": "laptop",
}  # fmt: skip
HEALTHY = ("constant", "lr_drop", "dropout")


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def overhead_table(data: dict) -> list[str]:
    lines = []
    for model in data["time"]:
        base = model["rows"][0]["ms_per_step"]
        load_range = f"{model['load_average_before'][0]:.1f} to {model['load_average_after'][0]:.1f}"
        lines += [
            f"**{model['model']}**: {model['parameters']:,} parameters, {model['layers']} layers, "
            f"{base:.2f} ms per step without logging; {model['rounds']} rounds of "
            f"{model['steps_per_block']} steps; load average {load_range}.",
            "",
            "| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |",
            "|---|---|---:|---:|---:|",
        ]
        for row in model["rows"][1:]:
            low, high = row["slowdown_95"]
            every = "every step" if row["every"] == 1 else f"every {row['every']}th step"
            lines.append(
                f"| {row['setting']} | {every} | {row['slowdown_percent']:+.1f}% "
                f"({low:+.1f} to {high:+.1f}) | {row['extra_ms_per_logged_step']:.2f} ms "
                f"| {row['bytes_per_logged_step'] / 1000:.1f} kB |"
            )
        lines.append("")
    return lines


def fault_tables(data: dict) -> list[str]:
    head = ["| Model | Case | " + " | ".join(SIGNALS) + " | Test accuracy (without fault) |"]
    head.append("|---|---|" + "---:|" * (len(SIGNALS) + 1))
    faults, healthy = list(head), []
    for cell in data["summary"]:
        if cell["case"] in HEALTHY:
            continue
        parts = []
        for signal in SIGNALS:
            value = cell["signals"][signal]
            delay = value["median_delay_steps"]
            parts.append(f"{value['raised']}/{cell['runs']}" + ("" if delay is None else f", {delay:g}"))
        faults.append(
            f"| {cell['model']} | {NAMES[cell['case']]} | " + " | ".join(parts)
            + f" | {cell['median_test_accuracy']:.2f} ({cell['median_twin_accuracy']:.2f}) |"
        )  # fmt: skip
    healthy = [
        "| Model | Case | " + " | ".join(SIGNALS[:4]) + " |", "|---|---|" + "---:|" * 4,
    ]  # fmt: skip
    for cell in data["summary"]:
        if cell["case"] in HEALTHY:
            values = [cell["signals"][s] for s in SIGNALS[:4]]
            healthy.append(
                f"| {cell['model']} | {NAMES[cell['case']]} | "
                + " | ".join(f"{v['raised']}/{cell['runs']} ({v['runs_ever_raised']})" for v in values)
                + " |"
            )
    return [*faults, "", "SPLIT", "", *healthy]


def report() -> str:
    lines = [
        "# Results", "",
        "Written by `benchmarks/make_report.py` from the files in `results/`. The method and every later change to it "
        "are in [PLAN.md](PLAN.md).", "", "## Cost of logging", "",
        "`layers+act` and `tensorboard` record the same values. Each setting is compared with training without logging "
        "in the same round.", "",
    ]  # fmt: skip
    for name, machine in OVERHEAD.items():
        if not (HERE / "results" / f"{name}.json").exists():
            continue
        data = load(name)
        where = data["gpu"] or f"{data['cpu_count']} logical CPUs, {data['threads']} threads used"
        lines += [f"### {'GPU' if data['gpu'] else 'CPU'}: {machine}, {where}, PyTorch {data['torch']}", ""]
        lines += overhead_table(data)
    memory = load("memory-laptop")["memory"]
    settings = list(dict.fromkeys(row["setting"] for row in memory))
    lines += ["### Peak memory", "", "Whole process, 200 logged steps, on a laptop CPU. Median of three. Loading PyTorch sets most of it, which "
              "can hide small differences.", ""]
    lines += ["| Model | " + " | ".join(settings) + " |", "|---|" + "---:|" * len(settings)]
    for model in dict.fromkeys(row["model"] for row in memory):
        peaks = [f"{row['peak_mb']} MB" for row in memory if row["model"] == model]
        lines.append(f"| {model} | " + " | ".join(peaks) + " |")
    tables = fault_tables(load("faults"))
    cut = tables.index("SPLIT")
    lines += [
        "", "## Planted faults", "",
        "Runs in which each signal newly fired, then the median number of steps after the fault began. Logged every "
        "5th step, 10 seeds. `ideal loss curve` compares with a twin run without the fault, which nobody has in "
        "practice.", "", *tables[:cut], "## Runs without a fault", "",
        "False alarms after step 200, the same window as for the faults. In brackets: runs with an alarm at any time, "
        "including the first steps.", "", *tables[cut + 2:],
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    target = HERE / "RESULTS.md"
    if "--check" in sys.argv:
        raise SystemExit(0 if target.read_text() == report() else "RESULTS.md is out of date")
    target.write_text(report())
