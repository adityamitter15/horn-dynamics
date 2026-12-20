# horn-dynamics

Recurrent networks built from damped harmonic oscillators (HORNs, Effenberger et al.
2025). The code trains many of them at once and then analyses the trained networks as
dynamical systems.

I wanted to know what happens when such a network learns to keep a beat. Does it turn
into an oscillator that runs by itself, or does it just ring for a while, like a bell?

## What I found so far

Zemlianova, Bose and Rinzel (2024) trained a rate network to keep tapping after a
metronome stops, and traced its beat to a self-sustained oscillation that appears and
disappears through bifurcations as the tempo cue changes. I trained HORNs on the same kind
of task: 1 s of pulses, then keep the beat with only a tempo cue. Three networks had to
continue for 1 s and three for 3 s.

All six learn the seven training tempos (2 to 8 Hz), with a mean error of 0.02 Hz or less.
What they do afterwards depends on how long they were trained to continue.

![The strongest rhythm in each network after the pulses stop](figures/tempo_kept.png)

**Trained to continue for 1 s, they ring.** The fixed point is stable at every cue I tried,
and the beat fades with a decay time between 1.3 and 2.5 s. The damping alone would give
0.49 s, so training made the ringing last longer.

**Trained to continue for 3 s, they oscillate by themselves, but the tempo drifts.** The
fixed point is unstable at every cue in the training range, and after 300 s they are all
still oscillating. But each network holds only one of its seven tempos that long. The others
last 12 to 82 s, and then the network falls into a rhythm of its own. In two of the three
networks that is 7 Hz, whatever the cue says. The size of the beat alone hides this: after
30 s even the weakest of them still has 0.3 of the size of the target beat.

The eigenvalues show where the beat comes from. The 3 s networks have a lightly damped or
slowly growing mode at each of the seven training tempos, at most 0.03 Hz away from it, with
a radius between 0.9998 and 1.0018. In the figure these are the points on the unit circle.
At new tempos the closest mode is damped about as strongly as an uncoupled oscillator, and
those are the tempos the networks get wrong.

![Eigenvalues at the fixed point](figures/eigenvalues.png)

**The pulses set the tempo, and the cue hardly matters.** When I give pulses at one trained
tempo and the cue for another, the 3 s networks follow the pulses in 122 of 126 trials and
the cue in 1. So I think of them as seven tuned bells: the pulses choose which one rings.
That differs from an oscillator whose tempo is set by its cue. A pair of eigenvalues does
cross the unit circle as the cue grows (a Neimark-Sacker bifurcation), but only at cues of
1.57 to 2.44, and training uses 0.2 to 0.8.

These are early results from three networks per condition, all of one size.

## Training them faster

A HORN is a loop over time: 784 steps for one MNIST image read pixel by pixel, each with a
few tiny matrix operations. On a GPU most of the time goes into launching those operations,
not into the arithmetic. I timed four ways around that on one Kaggle machine with two T4s,
with networks of 43 nodes and a batch of 128 unless it says otherwise.

- **Train many networks at once.** A training step takes 354 ms for one network and 397 ms
  for 32 of them in one ensemble, so 12 ms each.
- **Write the backward pass by hand.** I derived it for the whole time loop
  (`horndyn/scan.py`). It takes a step from 350 ms to 125 ms, 2.8 times faster than automatic
  differentiation, with the same gradients. With 32 networks at once it is 4.2 ms each.
- **Use a second GPU, but only for large networks.** With a batch of 1,024, two GPUs are
  slower than one at 43 nodes (0.75x), about equal at 256 (0.97x) and 1.88 times faster at
  512.
- **`torch.compile` and mixed precision** made it slower here.

A single HORN is still slow next to PyTorch's built-in GRU, which needs 7.3 ms for a network
with as many parameters.

![Two GPUs against one as the network grows](figures/two_gpus.png)

## Reading MNIST one pixel at a time

In sequential MNIST the network sees one pixel per step, 784 in all, and names the digit at
the end. With the settings from the authors' code and 10 epochs, my 43-node HORN gets 92.9%
on the test set and a GRU of the same size gets 95.6%. I wanted to see how much of that gap
was the model and how much was the settings.

I chose new settings in three stages: 32 of them with one seed, the best few again with three
seeds, then the winner with five new seeds. Every choice was made on 5,000 held-out training
images. Only the winner was scored on the test set.

**What helped most was giving each oscillator its own period.** In the original settings they
all have the same one, 28 steps, which is one row of the image. Drawing the periods between 7
and 112 steps instead took a 94-node network from 97.2% to 98.6% on the validation images. The
paper also finds that mixed networks do better. Letting training adjust each node's period,
damping and gain added a little more, 98.8%.

With those settings and 30 epochs, HORNs with 43 nodes get 97.8 ± 0.3% on the test set, and
with 94 nodes 98.6 ± 0.2%. The gain over 92.9% also includes longer training, gradient clipping
and a falling learning rate, which I did not test one by one.

**A GRU and an LSTM get there too.** They went through the same three stages with the same
recipe. On the test set, with about 10,000 parameters, a GRU gets 98.6 ± 0.1% and an LSTM
98.6 ± 0.1%, so the three are level. With about 2,500 they are level as well: 97.9 ± 0.5% for
the GRU and 97.5 ± 0.2% for the LSTM. So the gap I started with came from the settings. The LSTM
needs gates that start with a range of memory lengths, or it hardly learns. I tried 32 settings
for HORN and 7 each for the other two, so the search was not an even one.

**Learned periods can break the network.** One step of an oscillator is stable only while
`omega h < 2 sqrt(1 - h gamma)`, a period of a little over pi steps. In four of the five
94-node runs training pushed a node past that limit, and the loss was not a number for two to
seven epochs before the run recovered. With periods from 3.5 to 224 steps it never recovered,
which is the 0.0978 in the first study table. So I added `--min-period 4`, which stops a node
from getting faster than one period in 4 steps, and repeated the last stage with the same seeds.
None of the ten runs broke, and the test accuracy is the same within the spread.

![Validation error while the three models train](figures/study.png)

The figure shows HORN with that limit.

## The model

Each node is an oscillator with position x and velocity y, stepped with symplectic Euler:

```
y[t+1] = y[t] + h * (alpha * tanh(W_ih u[t] + b_ih + g * (W_hh y[t] + b_hh)) - omega^2 x[t] - 2 gamma y[t])
x[t+1] = x[t] + h * y[t+1]          g = 1 / sqrt(number of nodes)
```

The output is a linear readout of x. Two things follow from the coupling acting on y:

- With a constant input drive d there is exactly one fixed point, y = 0 and
  x = alpha * tanh(d + g * b_hh) / omega^2.
- Its stability comes from a 2n x 2n Jacobian that can be written down directly. A complex
  pair of eigenvalues leaving the unit circle is a Neimark-Sacker bifurcation, the
  discrete-time version of a Hopf bifurcation.

For training, the input drive is computed for all time steps at once, and K networks with
their own weights and settings run together in batched matrix products. They share no
parameters and Adam works element by element, so training on the summed loss is the same
as training K networks separately. The tests check this.

## What is here

| Path | Contents |
|---|---|
| `horndyn/model.py` | HORN ensembles, GRU and LSTM baselines at matched sizes |
| `horndyn/scan.py` | the time loop with a hand-derived backward pass |
| `horndyn/dynamics.py` | fixed point, Jacobian, spectrum, bifurcation search, decay fits |
| `horndyn/tasks.py` | sequential MNIST and the beat-keeping task |
| `scripts/train_smnist.py` | sequential MNIST training, on one process or several with DDP |
| `scripts/study_smnist.py` | the accuracy study: which settings, in which stages |
| `scripts/train_beat.py`, `scripts/analyse_beat.py` | the beat experiment and its analysis |
| `scripts/bench.py`, `scripts/check_reference.py` | speed, and agreement with the authors' code |
| `scripts/make_figures.py`, `scripts/make_tables.py` | every figure and table, from the saved results |
| `kaggle/` | notebook and scripts for the GPU runs (one node, two T4s) |
| `tests/` | run in CI on every push |

## Run it

```
pip install -r requirements.txt
python -m pytest -q

python scripts/train_beat.py --ensemble 3 --steps 2000
python scripts/train_beat.py --ensemble 3 --steps 2000 --continuation-ms 3000
python scripts/analyse_beat.py results/beat/horn64_k3_seed1_cont1000
python scripts/analyse_beat.py results/beat/horn64_k3_seed1_cont3000
python scripts/make_tables.py && python scripts/make_figures.py
```

The accuracy study is one command per stage (`screen`, `confirm`, `final`, and `bounded` for the
limited periods), here for HORN. `--model gru` and `--model lstm` do the same for the other two:

```
python scripts/study_smnist.py screen --jobs 8
```

The beat runs take tens of minutes on a laptop CPU, the study about 100 core hours for all three
models. The GPU runs are described in [kaggle/README.md](kaggle/README.md).

## Results

Written by `scripts/make_tables.py` from the files in `results/`.

<!-- results:start -->

### E1: largest absolute difference from the reference

| Device | Precision | Output | Gradients |
|---|---|---|---|
| cpu | float64 | 1.3e-15 | 3.2e-14 |
| cpu | float32 | 5.4e-07 | 1.6e-05 |
| cuda | float64 | 1.0e-15 | 2.1e-14 |
| cuda | float32 | 6.0e-07 | 1.5e-05 |

### E2: one forward and backward pass, 784 time steps, batch 128, Tesla T4

| Case | Precision | Step (ms) | Per model (ms) | Model sequences/s | Peak memory (MB) |
|---|---|---:|---:|---:|---:|
| reference | float32 | 485.1 | 485.1 | 264 | 51 |
| reference | float16 mixed | 573.0 | 573.0 | 223 | 35 |
| ours | float32 | 354.1 | 354.1 | 362 | 67 |
| ours | float16 mixed | 469.4 | 469.4 | 273 | 46 |
| ours compiled | float32 | 386.9 | 386.9 | 331 | 67 |
| ours compiled | float16 mixed | 483.1 | 483.1 | 265 | 46 |
| ours x8 | float32 | 378.3 | 47.3 | 2,706 | 414 |
| ours x8 | float16 mixed | 493.9 | 61.7 | 2,074 | 239 |
| ours x8 compiled | float32 | 427.9 | 53.5 | 2,393 | 414 |
| ours x8 compiled | float16 mixed | 521.3 | 65.2 | 1,964 | 238 |
| ours x32 | float32 | 397.3 | 12.4 | 10,310 | 1602 |
| ours x32 | float16 mixed | 498.8 | 15.6 | 8,211 | 902 |
| ours x32 compiled | float32 | 444.1 | 13.9 | 9,222 | 1601 |
| ours x32 compiled | float16 mixed | 532.0 | 16.6 | 7,700 | 900 |
| GRU | float32 | 7.3 | 7.3 | 17,546 | 144 |
| GRU | float16 mixed | 5.9 | 5.9 | 21,747 | 84 |

### E2: training sequences per second on one and two GPUs

| HORNs | Global batch | 1 GPU | 2 GPUs | Speed-up |
|---|---|---|---|---|
| 3 | 64 | 165 | 157 | 0.95x |
| 8 | 512 | 1,276 | 1,158 | 0.91x |

### E6: the same comparison for larger networks, one HORN

| Nodes | Global batch | 1 GPU | 2 GPUs | Speed-up |
|---|---|---|---|---|
| 43 | 1024 | 6,894 | 5,149 | 0.75x |
| 128 | 1024 | 5,897 | 5,008 | 0.85x |
| 256 | 1024 | 5,065 | 4,933 | 0.97x |
| 512 | 1024 | 1,808 | 3,400 | 1.88x |

### E6: hand-derived backward pass against automatic differentiation (plain loop), batch 128, Tesla T4

| Case | Precision | Step (ms) | Per model (ms) | Model sequences/s | Peak memory (MB) |
|---|---|---:|---:|---:|---:|
| ours | float32 | 124.8 | 124.8 | 1,025 | 83 |
| ours | float16 mixed | 468.6 | 468.6 | 273 | 45 |
| ours, plain loop | float32 | 350.2 | 350.2 | 366 | 66 |
| ours, plain loop | float16 mixed | 460.8 | 460.8 | 278 | 45 |
| ours x8 | float32 | 125.7 | 15.7 | 8,145 | 546 |
| ours x8 | float16 mixed | 464.9 | 58.1 | 2,203 | 238 |
| ours x8, plain loop | float32 | 356.2 | 44.5 | 2,875 | 413 |
| ours x8, plain loop | float16 mixed | 466.0 | 58.3 | 2,197 | 238 |
| ours x32 | float32 | 132.9 | 4.2 | 30,809 | 2130 |
| ours x32 | float16 mixed | 478.7 | 15.0 | 8,556 | 901 |
| ours x32, plain loop | float32 | 379.4 | 11.9 | 10,795 | 1601 |
| ours x32, plain loop | float16 mixed | 475.4 | 14.9 | 8,615 | 901 |
| GRU | float32 | 7.3 | 7.3 | 17,466 | 144 |
| GRU | float16 mixed | 6.0 | 6.0 | 21,421 | 84 |

### E3: sequential MNIST, mean ± sd over 3 seeds

| Model | Parameters | Validation, epoch 1 | Validation, epoch 2 | Validation, epoch 5 | Validation, epoch 10 | Test |
|---|---|---|---|---|---|---|
| HORN-43 | 2418 | 0.786 ± 0.016 | 0.860 ± 0.012 | 0.933 ± 0.008 | 0.948 ± 0.006 | 0.929 ± 0.010 |
| GRU-25 | 2360 | 0.751 ± 0.083 | 0.850 ± 0.030 | 0.951 ± 0.006 | 0.965 ± 0.003 | 0.956 ± 0.004 |
| LSTM-22 | 2430 | 0.104 ± 0.003 | 0.104 ± 0.003 | 0.102 ± 0.000 | 0.104 ± 0.003 | 0.103 ± 0.000 |

### Study, stage 1: best validation accuracy by kind of oscillator, 94 nodes, 8 epochs, one seed

| Periods at the start | Period, damping, gain | Settings tried | Best validation | Learning rate | Damping |
|---|---|---|---|---|---|
| all 28 steps | fixed | 6 | 0.9576 | 0.01 | 0.001 |
| all 28 steps | learned | 6 | 0.9704 | 0.01 | 0.01 |
| 7 to 112 steps | fixed | 8 | 0.9850 | 0.02 | 0.003 |
| 7 to 112 steps | learned | 8 | 0.9832 | 0.01 | 0.003 |
| 3.5 to 224 steps | fixed | 2 | 0.9826 | 0.02 | 0.003 |
| 3.5 to 224 steps | learned | 2 | 0.0978 | 0.02 | 0.003 |

### Study, stage 2: the best settings again, about 10k parameters

| Model | Settings | Epochs | Seeds | Best validation |
|---|---|---|---|---|
| HORN | spread 4, learned, damping 0.003, lr 0.01 | 20 | 3 | 0.9878 ± 0.0005 |
| HORN | spread 4, fixed, damping 0.003, lr 0.03 | 20 | 3 | 0.9859 ± 0.0004 |
| HORN | spread 4, fixed, damping 0.003, lr 0.02 | 20 | 3 | 0.9850 ± 0.0023 |
| HORN | spread 1, fixed, damping 0.001, lr 0.01 | 20 | 3 | 0.9715 ± 0.0002 |
| GRU | default start, lr 0.01 | 20 | 3 | 0.9873 ± 0.0014 |
| GRU | long-memory start, lr 0.03 | 20 | 3 | 0.9870 ± 0.0003 |
| GRU | long-memory start, lr 0.01 | 20 | 3 | 0.9854 ± 0.0003 |
| GRU | long-memory start, lr 0.06 | 20 | 3 | 0.9693 ± 0.0293 |
| LSTM | long-memory start, lr 0.01 | 20 | 3 | 0.9863 ± 0.0020 |
| LSTM | long-memory start, lr 0.03 | 20 | 3 | 0.9850 ± 0.0017 |
| LSTM | long-memory start, lr 0.003 | 20 | 3 | 0.9713 ± 0.0062 |
| LSTM | default start, lr 0.003 | 20 | 3 | 0.4923 ± 0.3028 |

### Study, stage 3: the chosen settings with new seeds, on the test set

| Model | Parameters | Epochs | Runs with a NaN loss on the way | Validation, epoch 1 | Best validation | Test |
|---|---|---|---|---|---|---|
| GRU-25 | 2360 | 30 | 0 of 5 | 0.6179 ± 0.1420 | 0.9820 ± 0.0036 | 0.9788 ± 0.0047 |
| LSTM-22 | 2430 | 30 | 0 of 5 | 0.3670 ± 0.0559 | 0.9804 ± 0.0013 | 0.9753 ± 0.0020 |
| HORN-43 | 2547 | 30 | 0 of 5 | 0.8242 ± 0.0358 | 0.9822 ± 0.0012 | 0.9780 ± 0.0034 |
| HORN-43, periods of at least 4 steps | 2547 | 30 | 0 of 5 | 0.8242 ± 0.0358 | 0.9822 ± 0.0012 | 0.9780 ± 0.0034 |
| GRU-54 | 9784 | 30 | 0 of 5 | 0.7908 ± 0.1249 | 0.9888 ± 0.0007 | 0.9864 ± 0.0012 |
| LSTM-47 | 9880 | 30 | 0 of 5 | 0.4695 ± 0.1153 | 0.9877 ± 0.0012 | 0.9856 ± 0.0010 |
| HORN-94 | 10350 | 30 | 4 of 5 | 0.8676 ± 0.0072 | 0.9880 ± 0.0018 | 0.9861 ± 0.0015 |
| HORN-94, periods of at least 4 steps | 10350 | 30 | 0 of 5 | 0.8676 ± 0.0072 | 0.9884 ± 0.0010 | 0.9864 ± 0.0012 |

### E5: tempo produced after the pulses stop, three networks per row

| Training | Tempos | Beat found | Mean error (Hz) | Largest error (Hz) |
|---|---|---|---|---|
| Trained to continue for 1 s | train | 21 of 21 | 0.02 | 0.13 |
| Trained to continue for 1 s | interpolation | 18 of 18 | 0.40 | 2.56 |
| Trained to continue for 1 s | extrapolation | 6 of 6 | 1.37 | 3.19 |
| Trained to continue for 3 s | train | 21 of 21 | 0.00 | 0.01 |
| Trained to continue for 3 s | interpolation | 18 of 18 | 0.60 | 3.14 |
| Trained to continue for 3 s | extrapolation | 6 of 6 | 1.92 | 3.00 |

### E5: what becomes of the seven trained tempos, followed for 300 s

| Training | Network | Largest spectral radius, training cues | Tempo kept for (s), median and range | Tempos still right after 300 s | Rhythms left at the end (Hz) | Cues up to 3 where the radius passes 1 |
|---|---|---|---|---|---|---|
| Trained to continue for 1 s | 1 | 0.9974 | 5.0 (2.0 to 6.0) | 0 of 7 | silent | none |
| Trained to continue for 1 s | 2 | 0.9983 | 1.5 (1.0 to 6.5) | 0 of 7 | silent | none |
| Trained to continue for 1 s | 3 | 0.9973 | 4.5 (2.5 to 6.0) | 0 of 7 | silent | none |
| Trained to continue for 3 s | 1 | 1.0018 | 18.5 (12.0 to 300.0) | 1 of 7 | 7 | 1.65 |
| Trained to continue for 3 s | 2 | 1.0012 | 30.5 (28.5 to 300.0) | 1 of 7 | 3, 5, 8 | 1.57 |
| Trained to continue for 3 s | 3 | 1.0016 | 18.0 (14.0 to 300.0) | 1 of 7 | 7 | 2.44 |

### E5: the least damped mode within 0.25 Hz of each tempo, medians over three networks

| Training | Tempos | Mode found | Distance from the tempo (Hz) | Radius |
|---|---|---|---|---|
| Trained to continue for 1 s | trained | 21 of 21 | 0.047 | 0.9951 |
| Trained to continue for 1 s | new | 22 of 24 | 0.157 | 0.9912 |
| Trained to continue for 3 s | trained | 21 of 21 | 0.003 | 1.0000 |
| Trained to continue for 3 s | new | 22 of 24 | 0.158 | 0.9908 |

### E5: pulses at one trained tempo, cue for another, rhythm in the first 2 s after the pulses

| Training | Trials | Follows the pulses | Follows the cue | Neither |
|---|---|---|---|---|
| Trained to continue for 1 s | 126 | 107 | 0 | 19 |
| Trained to continue for 3 s | 126 | 122 | 1 | 3 |

<!-- results:end -->

## Limitations

- Three networks per beat experiment, one size (64 nodes), one damping, 5 ms steps.
- The long runs after the pulses have no input noise. I have not tested whether noise makes
  the tempo drift sooner.
- The pulses already carry the tempo, so nothing in this task forces a network to use the
  cue. A task where only the cue gives the tempo could well end differently.
- A search from two starting points per cue can miss other attractors.
- New tempos are less reliable than trained ones, and tempos outside the training range
  mostly fail.
- E3 uses the settings of the authors' HORN code for every model, so the GRU and LSTM are not
  tuned there. The study tunes all three, but HORN got more settings to try.

## Next steps

- Local learning: contrastive Hebbian learning or equilibrium propagation on a HORN, with
  a free and a nudged phase and weight updates from the difference in correlations.
  Holomorphic equilibrium propagation uses an oscillating teaching signal, which suits a
  network of oscillators.
- Map the bifurcations with a larger range of dampings and coupling strengths.

## References

- F. Effenberger, P. Carvalho, I. Dubinin, W. Singer. The functional role of oscillatory
  dynamics in neocortical circuits: a computational perspective. PNAS 122(4), 2025.
  [doi](https://doi.org/10.1073/pnas.2412830122)
- K. Zemlianova, A. Bose, J. Rinzel. Dynamical mechanisms of how an RNN keeps a beat,
  uncovered with a low-dimensional reduced model. Scientific Reports 14, 26388, 2024.
  [doi](https://doi.org/10.1038/s41598-024-77849-x)
- B. Scellier, Y. Bengio. Equilibrium propagation: bridging the gap between energy-based
  models and backpropagation. Frontiers in Computational Neuroscience 11, 2017.
- A. Laborieux, F. Zenke. Holomorphic equilibrium propagation computes exact gradients
  through finite size oscillations. NeurIPS 2022.

## Licence

MIT, for the code in this repository. The authors' reference implementation
([exilef/horn](https://github.com/exilef/horn)) has its own licence and is not included;
`scripts/check_reference.py` only compares against a copy you clone yourself.
