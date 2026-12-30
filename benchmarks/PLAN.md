# Measurement plan

Written on 30 December 2026, before any result below was produced. Changes made after seeing data are listed at the end.
The public Git history starts after the runs, so it cannot show that order.

## Question 1: what does logging cost?

- **Models.** An MLP and a small CNN on 8×8 digit images, and a two-layer transformer on random tokens. All on the CPU
  with four threads; repeated on a GPU if the shared machine allows it.
- **Settings.** `none`; `scalars` (loss and learning rate); `layers` (weight and gradient norm for every layer and the
  model graph); `layers+act` (also activation statistics); `tensorboard` (exactly the values of `layers+act`, one
  `add_scalar` each). Each is logged at every step and at every 10th step.
- **Time.** All settings run in one process as short blocks. Every round runs each setting once in a new random order,
  so slow drift in machine load hits all settings. The result is the median over rounds of *block time ÷ the same
  round's `none` block*, with a 95% bootstrap interval over rounds. The load average is saved.
- **Memory.** Peak resident memory of a separate process per setting, after 200 steps. **Disk.** Bytes written per
  logged step.
- **Main number.** `layers+act` at every 10th step on the CNN. It is fixed here so that the best-looking one cannot be
  chosen later.

## Question 2: does it show a fault sooner than the loss curve?

- **Runs.** Two models (MLP with SGD, CNN with Adam), 400 steps, logged every 5th step. A fault starts at step 200:
  - `dead_units`: 60% of the units in one hidden layer get a bias of −100;
  - `lr_jump`: the learning rate is multiplied by 30;
  - `frozen_layer`: one hidden layer stops receiving gradients;
  - `not_in_optimizer`: one hidden layer gets gradients but is no longer updated;
  - `weight_blowup`: the weights of one hidden layer are multiplied by 10;
  - `inf_input`: one input value of one batch is infinite;
  - `random_labels`: labels are random from then on (a data fault: layer signals are not expected to help);
  - `vanishing`: a deep sigmoid version of the model; this one is wrong from step 0.
- **Runs with no fault:** constant learning rate, learning rate ÷10 at step 200, and dropout.
- **Seeds.** 0–9 for each fault, 0–19 for each healthy variant. Seeds 100–119 only set the loss rule below.
- **Signals.** Each is evaluated after every logged step, using only earlier samples.
  1. `loss rule`: the mean of the last three losses is above the median of the 40 samples before by *k* robust standard
     deviations, or the loss is not finite. *k* is set per model so that at most 5% of the calibration runs alarm. This
     is the fair stand-in for a person watching a loss curve.
  2. `loss checks`: the page's own loss checks. 3. `gradient check`: its existing global gradient check.
  4. `layer checks`: the new per-layer checks in `health.js`, with limits fixed before this experiment.
- **Detection:** the first logged step at or after the start of the fault where a check is in the state warning or
  critical and was not in that state just before. The same definition is applied at step 200 of healthy runs to count
  false alarms. The run is executed by the JavaScript that the page itself uses.
- **Ideal loss curve.** For each faulty run we also train its twin with the same seed and no fault. The first step where
  the three-sample mean loss is at least 20% and 0.05 above the twin is the earliest a loss curve could show anything.
- **Expectation.** Layer checks help for `dead_units`, `frozen_layer`, `not_in_optimizer` and `vanishing`; they add
  little for `lr_jump`, `inf_input` and `weight_blowup`, and nothing for `random_labels`.

## Limits known in advance

Small models, one small dataset, faults planted by hand and rules written by people who knew the list of faults. The
shares say how the checks behave on these faults, not how often real training runs fail.

## Changes after seeing data

1. **The inactive-units rule was wrong and was replaced.** With the first limits, healthy CNN runs carried a standing
   warning in 71% of their samples: 40% or more of one layer's ReLU units are often inactive without any fault. The first
   results are kept in `results/faults-first-rules.json`. The new rule (a rise of 0.25 over the layer's own usual share, or
   more than 0.9) was set on healthy calibration seeds 100–119, where the largest rise was 0.13. The final numbers use
   **new seeds** that no rule had seen: 10–19 for faults and 20–39 for healthy runs.
2. **Detection is now counted per named check**, because the page names each one. Before, a standing warning of one layer
   check hid a new warning of another.
3. **The existing gradient check was corrected.** It compared the first gradients with a very short past and warned early
   in 112 of 120 healthy runs, although never after step 200. It now waits for 25 samples and uses the last 40. The limits
   were set on seeds 100–119. We had already seen that count on the test seeds, but no other detail of them.
4. **Two faults turned out to be one for the loss curve.** `frozen_layer` and `not_in_optimizer` gave identical losses for
   all 20 pairs of seeds. They differ only in what the logger records, so they are not independent evidence.
5. **The first memory run was replaced.** The counter we read (`ru_maxrss`) starts from the peak of the parent process, so
   no setting could show less than about 816 MB. The benchmark now reads `VmHWM`. The MLP and CNN numbers moved by at most
   3 MB; the transformer without logging went from 816 to 793 MB. Most of the peak comes from loading PyTorch, which can
   still hide a small cost.
6. **Time was measured on two machines.** The laptop was not idle: other jobs kept the load average near 5 on 22 threads,
   and it is saved with the results. We therefore repeated the timing on a cloud machine (4 virtual CPUs and a Tesla T4).
   Settings were alternated in random order on both. The main number was 6.0% on the laptop and 6.6% in the cloud.
7. **One result has no explanation yet.** On the cloud CPU the transformer ran 6 to 7% *faster* with activation logging at
   every 10th step, for this tool and for TensorBoard. Both use the same hooks, which keep activations in memory a little
   longer. We did not find the cause and do not count it as a benefit.
