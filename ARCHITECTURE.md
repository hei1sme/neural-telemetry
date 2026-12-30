# Architecture — `neural-telemetry`

## Design Principles

1. **Zero-coupling universal contract:** Any ML/DL/RL project can emit telemetry without importing PyTorch or heavy dependencies into the visualizer.
2. **Read-only safety:** When watching a live training run or `$HOME/.local/state/hei-research`, the server NEVER modifies, locks, or interferes with training files (append-only tailing, Windows/WSL-safe file reading).
3. **Local-only security:** Binds to `127.0.0.1` only and serves only its own `static/` folder. Requests whose `Host` or `Origin` is not this computer are refused, so a website open in the same browser cannot read telemetry or control the demo. A content security policy blocks scripts from anywhere else, and text from run files is always inserted as text, never as HTML. There is no login: other users and programs on the same computer can read the page.

## Universal `telemetry.jsonl` Schema (v1)

Every line is a self-contained JSON object. Provide `step` and either `loss` or a `metrics` object with one or more numbers. A value that was NaN or infinite is written as `null`; `TelemetryLogger` does this, and the server does it for lines from other producers. `null` therefore means "reported, but not a finite number", and a missing field means "not reported". The original dense-network fields remain supported:

```json
{
  "schema": 1,
  "step": 42,
  "epoch": 4,
  "mode": "classification",
  "loss": 0.241,
  "metric_name": "Accuracy",
  "metric": 0.914,
  "grad_norm": 0.87,
  "lr": 0.001,
  "layers": [4, 8, 8, 2],
  "activations": [[0.2, -0.5, 0.9, 0.1], [0.8, -0.2, ...]],
  "weights_summary": [[0.4, -0.7, ...]],
  "probs": [{"label": "Class A", "value": 0.86}, {"label": "Class B", "value": 0.14}],
  "plot_2d": {
    "type": "decision_boundary",
    "grid_size": 24,
    "grid_values": [0.12, 0.15, ...],
    "points": [{"x": -0.6, "y": 0.4, "c": 0}, {"x": 0.7, "y": -0.3, "c": 1}]
  }
}
```

### Named operators and run metrics

Send an operator graph for architectures with branches, skip links, or recurrent links. Give each operator a stable string ID and use it in the edge endpoints and layer statistics. Each sample should include the graph it describes so inspection works when the browser connects mid-run or scrubs to a previous sample.

```json
{
  "schema": 1,
  "step": 120,
  "metrics": {"episode_return": 42.7, "policy_entropy": 0.81},
  "model_graph": {
    "nodes": [
      {"id": "encoder", "label": "Observation encoder", "kind": "Conv2D", "shape": [null, 32, 8, 8]},
      {"id": "policy", "label": "Policy head", "kind": "Linear", "shape": [null, 6]}
    ],
    "edges": [{"source": "encoder", "target": "policy"}]
  },
  "layer_stats": [
    {"id": "policy", "act_mean": 0.14, "grad_norm": 0.083, "weight_norm": 2.41}
  ]
}
```

- Shapes accept a dimension array or arrays for multiple outputs. Use `null` for an unknown dimension. Self-links and directed links are supported. Optional edge `activity` and `grad_norm` values drive forward and backward pulse markers.
- The same operator ID and buffered sample drive the inspector, topology, and trend charts. Missing measurements leave gaps. A layer absent at the selected step keeps its identity as the user moves through history.
- `layer_stats` can also include `act_std`, `dead_frac` (share of units that are zero for every example in the batch), `sat_frac`, `activations`, or `weight_hist` for a named layer. Do not round `weight_norm`: the check for a layer that is not being updated compares it between samples.
- Reported weight histograms use equally spaced signed bins over `[-2, 2]`, including values beyond the limits in the first and last bins.
- Layer statistics without topology appear as a layer inventory. Scalar-only runs are marked `PROXY`: the topology pane draws the training loop for the detected regime (see below) with the sample's own numbers, never an invented network. Measured layer diagnostics remain unavailable for proxy samples.
- For model-independent 2D data, set `plot_2d.type` to `"scatter"` with finite `points` containing `x` and `y`, plus optional `title`, `x_label`, and `y_label`. Classification decision boundaries and MORL simplex payloads are also supported.

### Training regime

The UI adapts its headline metrics, health checks, and loop figure to the training regime. Set `"task"` (top level or in `meta`) to one of `supervised`, `rl`, `morl`, or `llm` to state it. Otherwise the regime is inferred from metric names and the run or dataset name: `return`, `entropy`, `sps` or a gym-style environment suggest `rl`; `utility`, `hypervolume`, a `mo-` environment or `vertex=` suggest `morl`; `perplexity` or `tokens` suggest `llm`; `loss` with accuracy-style metrics suggest `supervised`. Report `meta.total_steps` to get progress and an ETA from the step rate.

### Real architecture from PyTorch in one call

```python
from neural_telemetry import TelemetryLogger, torch_layer_stats, torch_model_graph

graph = torch_model_graph(model)          # once; uses torch.fx dataflow when traceable
loss.backward()
logger.log(step=step, loss=loss.item(), model_graph=graph, layer_stats=torch_layer_stats(model))
```

`TorchLayerProbe(model).layer_stats()` returns the same rows plus `act_mean`, `act_std`, `dead_frac` for ReLU modules and `sat_frac` for tanh- and sigmoid-like modules. It registers forward hooks that only keep a reference to the latest output, and computes when `layer_stats()` is called. `close()` removes the hooks.

`neural_telemetry` does not need torch; the helpers import it only when you call them with a torch model. Untraceable models fall back to chaining leaf layers in registration order.

## Package Layout

```text
neural-telemetry/
├── pyproject.toml
├── src/
│   └── neural_telemetry/
│       ├── __init__.py
│       ├── cli.py              # `neural-telemetry` CLI (--watch, --hei-research, --demo, --port, --app)
│       ├── logger.py           # Zero-dependency TelemetryLogger SDK for any Python/PyTorch/RL project
│       ├── hei_adapter.py      # Optional read-only reader for $HOME/.local/state/hei-research
│       ├── demo_trainer.py     # Small network in plain Python for --demo, with an optional planted fault
│       ├── server.py           # Localhost HTTP + SSE tailing server (stdlib http.server)
│       └── static/
│           ├── index.html
│           ├── styles.css
│           ├── app.js          # Run view: canvas topology, charts, history
│           ├── health.js       # Health rules, free of page code so tests and benchmarks run them too
│           ├── model.js        # Reads the reported network structure
│           ├── regime.js       # Detects the kind of training run
│           └── board.js        # Optional Board, System and Project views
├── tests/
│   ├── test_*.py
│   └── health.test.mjs
├── benchmarks/                 # Measurement plan, scripts and saved results
├── examples/
│   └── pytorch_2class_demo.py  # Minimal example piping a real tiny neural net into telemetry.jsonl
└── START_NEURAL_TELEMETRY.bat  # Optional Windows frameless second-monitor launcher
```

## `hei-research` Integration (Optional, Zero Hard Dependency)

- `--hei-research` inspects `$HOME/.local/state/hei-research` (or `HEI_RESEARCH_STATE_DIR`) read-only to list recent/active `EXP-*` runs and tail any `telemetry.jsonl` or `result.json` inside their output directories.
- Runs without `telemetry.jsonl` are followed through their `run.log` progress lines (`[tag] step=N/T key=value ...`), read-only. A finished run's `result.json` metrics are attached to its last sample.
- `GET /api/hei/board` returns a read-only registry snapshot for the **Board** and **System** tabs, in any server mode. When verified SQLite Online Backup snapshots exist under `$HOME/.local/state/hei-research/snapshots/` (`snapshot_meta.json` with SHA-256 digests, TTL freshness window, and `PRAGMA quick_check`), it consumes them as `verified_snapshot`; otherwise it fails safely on active writers/corrupt/stale snapshots and only falls back to a read-only SQLite `backup()` into memory when the database is idle (`static_readonly_backup`). Board columns map registry states: Backlog = recipe TOMLs beside submitted ones whose `name` was never submitted, To do = `queued`, Doing = `running` or `unknown`, Done = `completed`, `failed`, `interrupted`.
- The snapshot also carries the agents' task board (`tasks.sqlite3`, written by `hei-research task ...`, read via verified snapshots or read-only `backup()` when idle) and a budget summary: 7-day GPU hours per backend using the harness's `budget` method, plus the last `quota-cache.json` provider snapshot. The dashboard never writes to either.
- `GET /api/hei/project` (enabled via `--project-dir` or `HEI_PROJECT_DIR`) serves a strictly read-only **Project** tab summarizing a project's `research/` state (`state.json`, `roadmap.json`, `claims.json`, `experiments/registry.json`, `literature/index.json`, `decisions.jsonl`, and `proposals.jsonl`).
- Agent attribution: runs show the `agent` the harness recorded in provenance (`hei-research --agent claude-code|codex|antigravity`), and cards show claims from `assignments.json` (`hei-research assign NAME --to AGENT`). Runs recorded before attribution existed appear as Unattributed; nothing is inferred after the fact.
- If `hei-research` is not installed on a machine, `neural-telemetry` still works 100% standalone.
