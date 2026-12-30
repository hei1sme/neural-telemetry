# Research workbench design

A calm laboratory instrument. A glance answers "is this run healthy?". A minute of inspection answers "why?".

## Visual system

- **Surfaces.** Light theme is cool paper (`#eceef1` ground, `#fafbfc` panels, white figure canvases). Dark theme is neutral graphite (`#0e1012` / `#16191c`), deliberately not navy, so data hues read true. Both are first-class. The default follows the OS. Override with Settings or `?theme=light|dark|system`.
- **Ink is the interface accent.** Selection, primary buttons, cursors and the current-step marker use the text colour, so interface state never competes with data colour.
- **Data colour has one job each.** Blue `--pos` means positive and orange `--neg` means negative. The blue/orange pair is CVD-safe, and an optional blue/amber variant exists. Validation and single-series trends use ink. Status uses `--ok`, `--warn` and `--crit`, and only in run health and the connection LED.
- **Type.** The system UI stack is used for the interface. Tabular monospace (slashed zero) is used only for numbers, steps and measurements. Labels are sentence case, never tracked uppercase. The minimum size is 12px for UI text and 11px for axis ticks.
- **Elevation.** Elevation is a 1px border only. The settings dialog is the only shadowed surface.

## Layout

1. **Top bar.** Connection, step, epoch, elapsed, event rate, playback and settings.
2. **Run strip.** Run identity (source badge, PROXY badge, hei run picker), then one cell per headline metric, each with the value at the selected step, the change over the last 20 samples (green or amber only where a direction is unambiguous, e.g. loss), and a sparkline of the last 80 samples. Then the run-health summary.
3. **Workspace.** The inspector (left), topology with layer probe, history overview and event stream (centre), and diagnostics (right). On narrow screens the topology comes first.

## Diagnostics

- **Run health** applies labelled rules of thumb to the reported telemetry: loss trend (normalised least-squares slope), generalization gap or divergence, gradient spikes against the recent median, vanishing gradients, update ratio near 1e-3, peak unit saturation, and per-layer checks that name the layer: non-finite values, no gradient, weights that do not change, a gradient far weaker than the strongest layer's, and units that are inactive for the whole batch. Only checks whose fields are present appear. These are heuristics, never claims.
- **Run trend** uses debiased EMA smoothing with the raw series drawn faintly behind it, an optional log y-axis (falls back with a "log n/a" note when values are not positive), 1-2-5 ticks, and step ticks.
- **Shared crosshair.** Hovering any trend chart shows the same step on every trend chart with exact values. Clicking selects that step everywhere.
- **History** is an overview of the whole buffer that you scrub directly. The future beyond the selected step is dimmed. Keys: `[` / `]` step through history, `L` returns to live.
- **Decision boundary** is a bilinear-smoothed diverging field (class colour, then neutral at p = 0.5, then the other class colour) with a marching-squares p = 0.5 contour. Misclassified samples get an ink ring.

## Board and System

- **Board** columns are derived, never edited: Backlog (unsubmitted recipes, dashed cards), To do (`queued`), Doing (`running`, `unknown` in amber), Done (state chip in ok, crit, or warn). Cards carry backend, dataset, progress with ETA when the log reports `step=N/T`, the headline metric, and the run ID. In `--hei-research` mode, **Open in Run** loads that run.
- The Board toggles between **Tasks** (the agents' board: kind, priority chip, holder and lease, blockers, linked runs with progress, latest note, result) and **Runs** (registry-derived). Tasks is the default once any task exists.
- **Compute budget** on System shows Kaggle GPU hours used against the weekly total and Colab units from the last quota snapshot, plus 7-day GPU hours per backend from the registry. Meters turn amber above 60% and red above 85%.
- **Agents** appear as neutral monogram marks (CC, CX, AG), never vendor logos. A strip of agent tiles above the columns counts doing, claimed, and done per agent and filters the board. Cards say who launched a run and, when different, who it is assigned to.
- **System** lays out the harness's seven stages as one row (stacked on narrow screens), with stage text paraphrasing the harness README. Live jobs sit in the Execute lanes. Below are the registry lifecycle as an SVG state machine with counts, and per-backend totals (runs, outcomes, GPU hours, median steps/s).

## Topology

Dense networks show sampled units with signed activation fills and weight-scaled signed edges. Operator graphs show named cards and directed links. The selected layer keeps its stable ID across steps and shows an unavailable state when absent. Signal pulses are illustrative and drawn in ink (filled dot for forward, ring for backward), so they never read as weight sign. Scalar-only runs are labelled PROXY and show the detected regime's training loop (environment, policy, buffer, update; or data, model, loss, optimizer) annotated with the sample's own values, plus run progress when `meta.total_steps` is reported. Reported measurements and illustrative motion stay visually distinct.
