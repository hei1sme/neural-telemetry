# Kickoff Prompt — Build `neural-telemetry` v1

Open this repository in a **new chat** (or a new Orca workspace) and paste this prompt:

```text
Read README.md, DESIGN.md, ARCHITECTURE.md, and AGENTS.md in this repository.

Build v1 of `neural-telemetry` as a clean, installable Python package with zero heavy runtime dependencies (Python stdlib HTTP/SSE server + pure HTML5 Canvas/CSS/JS frontend):

1. Core Python package (`src/neural_telemetry/` + `pyproject.toml`):
   - `logger.py`: Zero-dependency `TelemetryLogger` class any PyTorch/TF/RL script can drop in (2 lines of code) to append schema-v1 JSON lines to `telemetry.jsonl`.
   - `hei_adapter.py`: Optional read-only adapter that discovers runs from `$HOME/.local/state/hei-research` (gracefully no-ops if absent).
   - `server.py`: Localhost-only (`127.0.0.1`) HTTP + SSE server that tails a watched `telemetry.jsonl` safely (read-only, no file locking) and serves the static UI.
   - `cli.py`: `neural-telemetry` entry point supporting `--demo` (built-in live ambient 2-class neural net training right in the browser/backend), `--watch <path>`, `--hei-research`, `--port 8787`, and `--app` (launches frameless Edge/Chrome window for a second monitor).

2. Second-Monitor Ambient POV UI (`src/neural_telemetry/static/`):
   - Follow `DESIGN.md` faithfully: dark obsidian aesthetic, 60 FPS layered neural network Canvas with red/blue nodes, weight-scaled connections, forward/backprop pulses, and toggleable Cinematic POV Auto-Pan.
   - Right sidebar: live `EPOCH / STEP`, `LOSS` (sparkline), `METRIC`, `GRAD NORM`, `LR`, adaptive `TELEMETRY` 2D plot (Decision Boundary for classification, Simplex/Pareto for MORL, or generic loss/grad), and live confidence/action bars.
   - Built-in ambient real-time 2-class MLP demo so `--demo` works immediately out of the box with zero external datasets.

3. Verification & Polish:
   - Add unit tests in `tests/` (`logger`, `server` SSE + security, `hei_adapter`) and `examples/pytorch_2class_demo.py`.
   - Add `START_NEURAL_TELEMETRY.bat` for one-click frameless second-monitor launch on Windows.
   - Verify all tests pass, check live rendering in browser, and commit cleanly on `main`.
```
