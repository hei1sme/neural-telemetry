![neural-telemetry: a network in which one layer is not learning](docs/cover.png)

# neural-telemetry

[![Tests](https://github.com/hei1sme/neural-telemetry/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hei1sme/neural-telemetry/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-214CE8)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-214CE8)](LICENSE)

**Your loss curve looks fine. Is every layer still learning?**

neural-telemetry shows a neural network while it trains: the loss next to every layer's gradient, weights and
activations at the same step, and checks that name the layer that stopped learning. Your script appends lines to a file;
a small local page reads that file. It has no runtime dependencies, needs no account and never writes to your run.

![The built-in demo with a planted fault: the loss falls normally while the page warns that Hidden 1 is not being updated](docs/demo-frozen-layer.png)

*The built-in demo with a planted fault. The loss keeps falling. "Layer update: Not changing" names the frozen layer.*

## Results in short

- **Silent faults: the layer checks found 60 of 60, a loss-curve rule found 3 of 60.** We killed units in one layer, cut
  its gradient, or left it out of the optimizer. The checks named the problem 0 to 20 steps later (at most four logged
  samples), and raised no false alarm in 120 runs without a fault. The loss rule raised 7 there, so its 3 finds are no
  better than chance.
- **Loud faults: no benefit.** For a learning rate ×30, an infinite input, random labels or weights ×10, the loss rule is
  as fast or faster, and the layer checks missed one case completely (see [below](#what-did-not-work)).
- **Cost: 6 to 7% more training time for a small CNN on two CPUs, 16% on a GPU,** logging every layer at every 10th step.
  TensorBoard with the same values cost 8 to 10% and 24%; on one of the two CPUs that difference is within the noise.
  Logging *every* step is expensive for small models: the CNN took 26 to 34% longer on a CPU and twice as long on a GPU.
  A 1.7-million-parameter transformer took 9% longer on the GPU with every 10th step. Peak memory rose by at most 20 MB.

These are two small networks on 8×8 digit images with faults that we planted ourselves. Two of the three silent faults
(no gradient, not in the optimizer) stop the same layer and give identical loss curves, so the 60 runs are 40 different ones. They show how the checks behave, **not
how often real training runs fail**. All tables: [RESULTS.md](benchmarks/RESULTS.md). The method was written down before
the runs, and later changes are listed: [PLAN.md](benchmarks/PLAN.md).

## Try it

Python 3.10 or later. No GPU, no PyTorch, no download beyond the repository.

```bash
git clone https://github.com/hei1sme/neural-telemetry.git
pip install ./neural-telemetry
neural-telemetry --demo --fault frozen
```

Open <http://127.0.0.1:8787>. A tiny network trains live. After step 100 its first hidden layer is frozen on purpose, and
the page notices a few steps later. Leave out `--fault frozen` for a healthy run. Press `[` and `]` to walk through the
history, `L` to go back to live.

## Use it with your training

```python
from neural_telemetry import TelemetryLogger, TorchLayerProbe, torch_model_graph

logger = TelemetryLogger("runs/exp1/telemetry.jsonl", run_name="exp1")
probe = TorchLayerProbe(model)       # activations; use torch_layer_stats(model) for norms only
graph = torch_model_graph(model)     # the real structure, once

for step, (x, y) in enumerate(loader):
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    if step % 10 == 0:               # after backward(), so gradients are included
        logger.log(step=step, loss=loss, model_graph=graph, layer_stats=probe.layer_stats())
    optimizer.step()
```

```bash
neural-telemetry --watch runs/exp1/telemetry.jsonl
```

Any other framework or language works too: write one JSON object per line with a `step` and a `loss` or named `metrics`.
The [telemetry format](ARCHITECTURE.md#universal-telemetryjsonl-schema-v1) describes layers, graphs and plots.

![A PyTorch CNN: 61% of the units in one layer are inactive, usually 6%](docs/pytorch-inactive-units.png)

*A recorded PyTorch run, scrubbed back to the moment 60% of one layer's units died.*

## What the checks look for

| Check | Warns when |
|---|---|
| Loss | it is NaN or infinite, or rises over the last 40 samples |
| Generalization | validation loss rises while training loss falls, or is 50% above it |
| Gradient norm | it is over 5 times its recent median, not finite, or almost zero |
| Layer values | one layer's gradient or weight is NaN or infinite |
| Layer gradient | one layer gets no gradient for five samples while others do |
| Layer update | one layer's weights stay identical for five samples while others change |
| Gradient flow | one layer's gradient is under 1/10,000 of the strongest layer's |
| Inactive units | a layer's share of silent ReLU units jumps, or passes 90% |

They are rules of thumb. A layer that you froze on purpose is flagged too.

## What did not work

- **Our first rule for inactive units cried wolf.** It warned above 40%, but healthy CNNs stay there: the warning was on in
  71% of their samples. The rule now compares a layer with its own past, and we measured it again on new seeds.
- **The older gradient check warned early in 112 of 120 healthy runs,** because gradients grow when learning takes off. It
  now waits for 25 samples.
- **The first logger stopped the training it was watching.** It raised an error on a NaN loss. NaN is now recorded and shown.
- **Multiplying one layer's weights by 10 in the CNN** was never seen by the layer checks (0 of 10). The loss rule saw 9 of 10.
- **The silent faults did little harm here.** Test accuracy stayed the same (0.97 and 0.98), because they began when the task
  was mostly learned. A warning means "look at this layer", not "this run is lost".

## How it compares

| Tool | What it offers | What is different here |
|---|---|---|
| [TensorBoard](https://github.com/tensorflow/tensorboard) | scalars, histograms, graphs, many plugins | ready checks that name a layer; structure and values of one step in one view |
| [Trackio](https://github.com/gradio-app/trackio) | local-first experiment tracking, histograms, alerts you write | checks are built in; no comparison of many runs here |
| [Weights & Biases](https://github.com/wandb/wandb) | team tracking; `watch()` logs gradients and parameters | no account or server; no team features here |
| [nnscope](https://github.com/Ashurali/nnscope) | the closest: live layer view with hints, for networks written in NumPy | reads a file from any framework and includes PyTorch helpers; its hints fire similarly, and we have not compared the two |
| [NaNsense](https://github.com/kongaskristjan/nansense), [GradGlass](https://pypi.org/project/gradglass/), [GradientHound](https://github.com/nenuadrian/GradientHound) | much deeper PyTorch inspection | a plain file between training and page, and no dependencies |

If you need to compare many runs, use one of the trackers. We read the published packages of these tools on 30 December 2026
but did not benchmark them, except TensorBoard for logging cost.

## Limits

- The page keeps the latest 240 samples. The file keeps everything.
- Every logged step stores the model graph again, so models with hundreds of layers make large files. Log less often.
- `F.relu` and other functional activations are invisible to the probe; then inactive units are not reported.
- Tested with single-process PyTorch training only. Not tested with `torch.compile`, distributed training or very large models.
- The server listens on this computer only and refuses requests from other websites, but it has no login. Other users of
  the same computer can open the page.
- The Board, System and Project tabs belong to the author's own experiment tool, `hei-research`. They stay hidden unless its
  data exists on your computer.

## Development

```bash
pip install -e ".[dev]"
pytest -q                              # PyTorch tests are skipped if torch is not installed
node --test tests/health.test.mjs      # health rules, Node 22 or later
```

To repeat the measurements, install `.[bench]` and see [PLAN.md](benchmarks/PLAN.md). [ARCHITECTURE.md](ARCHITECTURE.md)
and [DESIGN.md](DESIGN.md) explain the parts and the visual choices.

## Credits and licence

Made by [Le Nguyen Gia Hung](https://heiisme.me) with AI coding assistants. The digit images in the benchmarks come from
the UCI set that ships with scikit-learn. No third-party code, fonts or images are bundled. [MIT](LICENSE).
