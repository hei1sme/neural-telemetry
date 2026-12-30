# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The author, an ML researcher, running their own training jobs (PyTorch, JAX, RL, custom scripts and `hei-research`). The page stays open, often on a second monitor, so they can see how a run is going: whether loss is falling, whether it is diverging or overfitting, and whether layers are healthy. When something looks wrong they scrub back through history and inspect a layer.

## Product Purpose

A local, read-only instrument that watches training telemetry (`telemetry.jsonl`, `hei-research` runs, or a built-in demo) and shows run trends next to model internals at the same step. Success means a glance tells you whether the run is healthy, and a minute of inspection tells you why it isn't.

## Positioning

Architecture-independent and zero-dependency. It reads plain JSONL from any producer, so there is no account, no cloud, no framework hook and no build step. It shows reported measurements, and it labels any illustrative motion (the PROXY network, signal pulses) as illustrative.

## Operating Context

- It runs on `127.0.0.1` beside a training process, often in a frameless app window on a second monitor, in both dim and daylight rooms.
- It is glanced at much more often than it is operated.
- Sessions last hours. A 240-sample history buffer drives scrubbing.

## Capabilities and Constraints

- The stack is a Python stdlib HTTP and SSE server plus plain HTML, CSS and JS Canvas. There is no Node, no framework and no webfonts fetched from the network.
- It never mutates or locks watched files.
- Telemetry contract: `ARCHITECTURE.md`. The visualizer may only show what the producer reports. Missing data shows as a gap or a stated absence, never an invented value.
- Model views: dense units with signed weights, named operator graphs, layer inventories, and a scalar-only PROXY.

## Evidence on Hand

The demo trainer (`src/neural_telemetry/demo_trainer.py`) emits the full field set: loss, val_loss, accuracy, grad/weight norms, update ratio, layer stats, decision boundary, probabilities and confusion counts. Measured results are in `benchmarks/RESULTS.md`. There are no users or testimonials, and none should be invented.

## Product Principles

1. Measured beats illustrative, and the difference is always visible.
2. A glance answers "is this run healthy?". Inspection answers "why?".
3. Every pane agrees on the selected step and the selected layer.
4. Calm at rest. Change and anomaly are what draw the eye.

## Accessibility & Inclusion

Both light and dark themes are first-class, and the default follows the OS. Signed encodings must stay distinguishable under colour-vision deficiency. There is a keyboard path to every inspection, and the UI respects reduced motion.
