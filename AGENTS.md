# Agent Bootstrap — `neural-telemetry`

## Goal

Build and maintain `neural-telemetry`: a clean, zero-bloat, universal ambient neural-network training visualizer that works standalone for any ML/DL/RL project and optionally attaches read-only to `hei-research`.

## Before Coding

1. Read `README.md`, `DESIGN.md`, and `ARCHITECTURE.md`.
2. Keep the implementation minimal, fast, and dependency-light (Python stdlib server + pure HTML/CSS/JS Canvas frontend — no Node/React build chain required).
3. Never lock or mutate watched training files; always bind HTTP servers to `127.0.0.1`.

## Verification Gates

Before finishing any code change:
- Run `pytest -q` (logger, PyTorch helpers, HTTP/SSE server and its safety checks, `hei-research` read-only adapter) and `node --test tests/health.test.mjs` (health rules).
- Verify the UI visually in a real browser (60 FPS network animation, `TELEMETRY` 2D plot, live SSE updates, POV auto-pan toggle, zero console errors).
- Numbers in the documents come from `benchmarks/results/`. After changing a health rule, run `benchmarks/faults.py` and `benchmarks/check_faults.mjs` again.
- Run `ruff check .` and `git diff --check`.
