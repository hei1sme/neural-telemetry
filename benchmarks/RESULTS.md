# Results

Written by `benchmarks/make_report.py` from the files in `results/`. The method and every later change to it are in [PLAN.md](PLAN.md).

## Cost of logging

`layers+act` and `tensorboard` record the same values. Each setting is compared with training without logging in the same round.

### CPU: cloud machine, 4 logical CPUs, 4 threads used, PyTorch 2.11.0+cu130

**mlp**: 33,738 parameters, 4 layers, 1.15 ms per step without logging; 40 rounds of 100 steps; load average 1.0 to 3.0.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +17.5% (+14.5 to +20.5) | 0.20 ms | 0.1 kB |
| scalars | every 10th step | +2.4% (+0.2 to +3.8) | 0.27 ms | 0.1 kB |
| layers | every step | +76.1% (+73.5 to +80.4) | 0.87 ms | 0.8 kB |
| layers | every 10th step | +7.5% (+6.4 to +9.5) | 0.89 ms | 0.8 kB |
| layers+act | every step | +126.9% (+121.6 to +130.4) | 1.45 ms | 1.1 kB |
| layers+act | every 10th step | +21.1% (+19.9 to +22.3) | 2.42 ms | 1.1 kB |
| tensorboard | every step | +212.8% (+206.4 to +219.5) | 2.43 ms | 1.0 kB |
| tensorboard | every 10th step | +31.5% (+29.9 to +33.2) | 3.55 ms | 1.0 kB |

**cnn**: 188,234 parameters, 5 layers, 8.10 ms per step without logging; 40 rounds of 20 steps; load average 3.0 to 3.9.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +1.4% (+0.7 to +2.9) | 0.12 ms | 0.1 kB |
| scalars | every 10th step | +1.2% (+0.1 to +2.0) | 0.96 ms | 0.1 kB |
| layers | every step | +15.1% (+14.0 to +17.8) | 1.22 ms | 1.0 kB |
| layers | every 10th step | +0.9% (-0.6 to +2.5) | 0.78 ms | 1.0 kB |
| layers+act | every step | +33.5% (+30.8 to +35.4) | 2.70 ms | 1.4 kB |
| layers+act | every 10th step | +6.6% (+4.2 to +7.4) | 5.31 ms | 1.4 kB |
| tensorboard | every step | +48.6% (+47.9 to +51.0) | 3.99 ms | 1.3 kB |
| tensorboard | every 10th step | +7.8% (+5.4 to +8.4) | 6.26 ms | 1.3 kB |

**transformer**: 1,727,232 parameters, 13 layers, 85.39 ms per step without logging; 40 rounds of 10 steps; load average 3.9 to 4.0.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +0.4% (-2.2 to +1.7) | 0.31 ms | 0.1 kB |
| scalars | every 10th step | -0.3% (-1.0 to +1.2) | -2.83 ms | 0.1 kB |
| layers | every step | +4.0% (+3.1 to +5.2) | 3.37 ms | 2.7 kB |
| layers | every 10th step | +0.5% (-0.8 to +1.9) | 3.83 ms | 2.7 kB |
| layers+act | every step | +2.1% (+0.5 to +3.8) | 1.82 ms | 3.4 kB |
| layers+act | every 10th step | -6.8% (-8.3 to -5.6) | -57.79 ms | 3.4 kB |
| tensorboard | every step | +4.4% (+2.8 to +5.4) | 3.78 ms | 3.3 kB |
| tensorboard | every 10th step | -5.9% (-6.6 to -4.6) | -50.27 ms | 3.3 kB |

### GPU: cloud machine, Tesla T4, PyTorch 2.11.0+cu130

**mlp**: 33,738 parameters, 4 layers, 1.22 ms per step without logging; 40 rounds of 100 steps; load average 3.3 to 1.8.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +15.1% (+13.6 to +17.9) | 0.18 ms | 0.1 kB |
| scalars | every 10th step | +2.0% (-0.1 to +3.2) | 0.24 ms | 0.1 kB |
| layers | every step | +74.7% (+71.1 to +78.2) | 0.91 ms | 0.8 kB |
| layers | every 10th step | +8.8% (+7.7 to +10.2) | 1.08 ms | 0.8 kB |
| layers+act | every step | +119.8% (+115.4 to +125.4) | 1.46 ms | 1.1 kB |
| layers+act | every 10th step | +19.9% (+17.7 to +21.3) | 2.38 ms | 1.1 kB |
| tensorboard | every step | +199.4% (+187.2 to +205.5) | 2.40 ms | 1.0 kB |
| tensorboard | every 10th step | +27.7% (+25.8 to +28.7) | 3.31 ms | 1.0 kB |

**cnn**: 188,234 parameters, 5 layers, 1.81 ms per step without logging; 40 rounds of 20 steps; load average 1.8 to 1.6.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +8.2% (+7.2 to +10.2) | 0.15 ms | 0.1 kB |
| scalars | every 10th step | +0.8% (-0.9 to +2.5) | 0.14 ms | 0.1 kB |
| layers | every step | +60.3% (+59.0 to +62.1) | 1.10 ms | 1.0 kB |
| layers | every 10th step | +6.6% (+5.6 to +7.9) | 1.17 ms | 1.0 kB |
| layers+act | every step | +103.7% (+100.1 to +107.7) | 1.90 ms | 1.4 kB |
| layers+act | every 10th step | +16.4% (+14.9 to +17.8) | 2.95 ms | 1.4 kB |
| tensorboard | every step | +170.8% (+160.4 to +176.9) | 3.14 ms | 1.3 kB |
| tensorboard | every 10th step | +24.0% (+22.2 to +26.3) | 4.35 ms | 1.3 kB |

**transformer**: 1,727,232 parameters, 13 layers, 4.81 ms per step without logging; 40 rounds of 10 steps; load average 1.6 to 1.4.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +6.1% (+5.3 to +7.5) | 0.30 ms | 0.1 kB |
| scalars | every 10th step | +0.7% (-0.5 to +1.8) | 0.35 ms | 0.1 kB |
| layers | every step | +42.4% (+39.8 to +44.6) | 2.06 ms | 2.7 kB |
| layers | every 10th step | +4.2% (+3.4 to +5.6) | 2.01 ms | 2.7 kB |
| layers+act | every step | +58.8% (+56.6 to +60.0) | 2.79 ms | 3.4 kB |
| layers+act | every 10th step | +9.0% (+7.9 to +9.9) | 4.33 ms | 3.4 kB |
| tensorboard | every step | +101.7% (+98.1 to +104.1) | 4.88 ms | 3.3 kB |
| tensorboard | every 10th step | +14.1% (+12.5 to +14.8) | 6.84 ms | 3.3 kB |

### CPU: laptop with other jobs running, 22 logical CPUs, 4 threads used, PyTorch 2.16.0+cu132

**mlp**: 33,738 parameters, 4 layers, 0.42 ms per step without logging; 40 rounds of 100 steps; load average 4.4 to 4.9.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +22.4% (+19.2 to +25.7) | 0.10 ms | 0.1 kB |
| scalars | every 10th step | +3.9% (+0.8 to +7.5) | 0.17 ms | 0.1 kB |
| layers | every step | +77.6% (+72.9 to +81.9) | 0.32 ms | 0.8 kB |
| layers | every 10th step | +10.6% (+6.3 to +15.6) | 0.41 ms | 0.8 kB |
| layers+act | every step | +127.4% (+118.8 to +131.4) | 0.52 ms | 1.1 kB |
| layers+act | every 10th step | +22.3% (+19.6 to +26.1) | 0.91 ms | 1.1 kB |
| tensorboard | every step | +535.3% (+519.4 to +560.7) | 2.20 ms | 1.0 kB |
| tensorboard | every 10th step | +65.0% (+60.9 to +70.2) | 2.69 ms | 1.0 kB |

**cnn**: 188,234 parameters, 5 layers, 5.95 ms per step without logging; 40 rounds of 20 steps; load average 4.9 to 5.3.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | +5.0% (-0.8 to +9.2) | 0.29 ms | 0.1 kB |
| scalars | every 10th step | +1.0% (-3.4 to +3.7) | 0.64 ms | 0.1 kB |
| layers | every step | +12.4% (+9.1 to +17.1) | 0.71 ms | 1.0 kB |
| layers | every 10th step | +2.9% (-2.2 to +7.5) | 1.57 ms | 1.0 kB |
| layers+act | every step | +25.6% (+19.4 to +33.3) | 1.53 ms | 1.4 kB |
| layers+act | every 10th step | +6.0% (+2.4 to +7.9) | 3.34 ms | 1.4 kB |
| tensorboard | every step | +72.6% (+57.2 to +76.0) | 4.16 ms | 1.3 kB |
| tensorboard | every 10th step | +10.0% (+7.8 to +12.1) | 6.08 ms | 1.3 kB |

**transformer**: 1,727,232 parameters, 13 layers, 58.38 ms per step without logging; 40 rounds of 10 steps; load average 5.3 to 5.1.

| Setting | Logged | Slowdown (95% interval) | Extra time per logged step | Disk per logged step |
|---|---|---:|---:|---:|
| scalars | every step | -6.6% (-9.8 to +1.5) | -3.68 ms | 0.1 kB |
| scalars | every 10th step | -3.4% (-8.1 to +4.8) | -18.34 ms | 0.1 kB |
| layers | every step | -0.1% (-8.6 to +9.7) | -0.12 ms | 2.7 kB |
| layers | every 10th step | -3.4% (-12.3 to +7.0) | -16.02 ms | 2.7 kB |
| layers+act | every step | +1.7% (-4.7 to +12.9) | 0.92 ms | 3.4 kB |
| layers+act | every 10th step | -6.2% (-10.7 to +10.0) | -33.63 ms | 3.4 kB |
| tensorboard | every step | +8.0% (-0.4 to +11.4) | 4.45 ms | 3.3 kB |
| tensorboard | every 10th step | -3.9% (-11.2 to +3.3) | -22.00 ms | 3.3 kB |

### Peak memory

Whole process, 200 logged steps, on a laptop CPU. Median of three. Loading PyTorch sets most of it, which can hide small differences.

| Model | none | scalars | layers | layers+act | tensorboard |
|---|---:|---:|---:|---:|---:|
| mlp | 815 MB | 815 MB | 816 MB | 816 MB | 816 MB |
| cnn | 827 MB | 828 MB | 828 MB | 829 MB | 831 MB |
| transformer | 793 MB | 793 MB | 793 MB | 812 MB | 813 MB |

## Planted faults

Runs in which each signal newly fired, then the median number of steps after the fault began. Logged every 5th step, 10 seeds. `ideal loss curve` compares with a twin run without the fault, which nobody has in practice.

| Model | Case | loss rule | loss checks | gradient check | layer checks | ideal loss curve | Test accuracy (without fault) |
|---|---|---:|---:|---:|---:|---:|---:|
| mlp | 60% of one layer's units die | 0/10 | 0/10 | 0/10 | 10/10, 0 | 10/10, 0 | 0.97 (0.97) |
| mlp | learning rate ×30 | 10/10, 5 | 10/10, 5 | 10/10, 5 | 10/10, 5 | 10/10, 5 | 0.09 (0.97) |
| mlp | one layer gets no gradient | 1/10, 190 | 0/10 | 0/10 | 10/10, 20 | 1/10, 85 | 0.97 (0.97) |
| mlp | one layer is not updated | 1/10, 190 | 0/10 | 0/10 | 10/10, 20 | 1/10, 85 | 0.97 (0.97) |
| mlp | one layer's weights ×10 | 10/10, 5 | 10/10, 5 | 10/10, 0 | 10/10, 10 | 10/10, 2.5 | 0.10 (0.97) |
| mlp | one infinite input value | 10/10, 0 | 10/10, 0 | 10/10, 0 | 10/10, 0 | 10/10, 0 | 0.09 (0.97) |
| mlp | labels become random | 10/10, 0 | 10/10, 15 | 10/10, 0 | 10/10, 10 | 10/10, 0 | 0.10 (0.97) |
| mlp | deep sigmoid network (from step 0) | 2/10, 92.5 | 0/10 | 0/10 | 10/10, 20 | 10/10, 52.5 | 0.10 (0.97) |
| cnn | 60% of one layer's units die | 1/10, 10 | 0/10 | 0/10 | 10/10, 0 | 10/10, 0 | 0.98 (0.98) |
| cnn | learning rate ×30 | 10/10, 5 | 10/10, 15 | 3/10, 5 | 10/10, 5 | 10/10, 5 | 0.50 (0.98) |
| cnn | one layer gets no gradient | 0/10 | 0/10 | 0/10 | 10/10, 20 | 0/10 | 0.98 (0.98) |
| cnn | one layer is not updated | 0/10 | 0/10 | 0/10 | 10/10, 20 | 0/10 | 0.98 (0.98) |
| cnn | one layer's weights ×10 | 9/10, 5 | 3/10, 25 | 10/10, 5 | 0/10 | 10/10, 5 | 0.98 (0.98) |
| cnn | one infinite input value | 10/10, 0 | 10/10, 0 | 10/10, 0 | 10/10, 0 | 10/10, 0 | 0.09 (0.98) |
| cnn | labels become random | 10/10, 0 | 10/10, 0 | 10/10, 0 | 10/10, 10 | 10/10, 0 | 0.10 (0.98) |
| cnn | deep sigmoid network (from step 0) | 5/10, 330 | 0/10 | 0/10 | 10/10, 20 | 10/10, 22.5 | 0.09 (0.98) |

## Runs without a fault

False alarms after step 200, the same window as for the faults. In brackets: runs with an alarm at any time, including the first steps.

| Model | Case | loss rule | loss checks | gradient check | layer checks |
|---|---|---:|---:|---:|---:|
| mlp | no fault | 1/20 (1) | 1/20 (1) | 0/20 (0) | 0/20 (0) |
| mlp | no fault, learning rate ÷10 | 1/20 (1) | 0/20 (0) | 0/20 (0) | 0/20 (0) |
| mlp | no fault, dropout | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) |
| cnn | no fault | 0/20 (0) | 0/20 (0) | 1/20 (1) | 0/20 (0) |
| cnn | no fault, learning rate ÷10 | 4/20 (4) | 0/20 (0) | 0/20 (0) | 0/20 (0) |
| cnn | no fault, dropout | 1/20 (1) | 0/20 (0) | 0/20 (0) | 0/20 (0) |
