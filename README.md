# horn-dynamics

Recurrent networks built from damped harmonic oscillators (HORNs, Effenberger et al.
2025). The code trains many of them at once and then analyses the trained networks as
dynamical systems.

I wanted to know what happens when such a network learns to keep a beat. Does it turn
into an oscillator that runs by itself, or does it just ring for a while, like a bell?

## What I found so far

Zemlianova, Bose and Rinzel (2024) trained a rate network to keep tapping after a
metronome stops, and traced its beat to a self-sustained oscillation that appears and
disappears through bifurcations as the tempo cue changes. I trained three HORNs on the
same kind of task: pulses for 1 s, then 1 s of keeping the beat with only a tempo cue.

- They learn the task. On the seven training tempos (2 to 8 Hz) the mean tempo error is 0.02 Hz.
- They ring. Followed for 30 s, the beat fades at every training tempo, with a decay time
  between 1.3 and 2.4 s.
- The fixed point is stable at every cue I tried (0.1 to 1.2; training uses 0.2 to 0.8).
  Starting next to the fixed point or from the state the pulses leave behind ends in the
  same place, so I found no second attractor.
- Training makes the ringing last longer. The damping alone gives a decay time of 0.49 s.

These are three networks of one size, and they only ever had to continue for 1 s, so
ringing was enough to solve the task. Networks trained to continue for 3 s are the next
check.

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
| `horndyn/dynamics.py` | fixed point, Jacobian, spectrum, bifurcation search, decay fits |
| `horndyn/tasks.py` | sequential MNIST and the beat-keeping task |
| `scripts/train_smnist.py` | sequential MNIST training, on one process or several with DDP |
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
python scripts/analyse_beat.py results/beat/horn64_k3_seed1_cont1000
python scripts/make_tables.py && python scripts/make_figures.py
```

The beat run takes minutes on a laptop CPU. The GPU runs are described in
[kaggle/README.md](kaggle/README.md).

## Results

Written by `scripts/make_tables.py` from the files in `results/`.

<!-- results:start -->

### E1: largest absolute difference from the reference

| Device | Precision | Output | Gradients |
|---|---|---|---|
| cpu | float64 | 8.9e-16 | 3.0e-14 |
| cpu | float32 | 7.2e-07 | 1.7e-05 |

### E5: tempo produced after the pulses stop, three networks per row

| Training | Tempos | Beat found | Mean error (Hz) | Largest error (Hz) |
|---|---|---|---|---|
| Trained to continue for 1 s | train | 21 of 21 | 0.02 | 0.13 |
| Trained to continue for 1 s | interpolation | 18 of 18 | 0.40 | 2.56 |
| Trained to continue for 1 s | extrapolation | 6 of 6 | 1.37 | 3.19 |

### E5: how the beat is kept, followed for 30 s

| Training | Network | Largest spectral radius, training cues | Training tempos that persist | Fitted decay time (s) | Cues where the radius passes 1 | Cues where the start decides |
|---|---|---|---|---|---|---|
| Trained to continue for 1 s | 1 | 0.9974 | 0 of 7 | 1.35 to 1.87 | none | 0 |
| Trained to continue for 1 s | 2 | 0.9983 | 0 of 7 | 1.52 to 2.43 | none | 0 |
| Trained to continue for 1 s | 3 | 0.9973 | 0 of 7 | 1.33 to 1.79 | none | 0 |

<!-- results:end -->

## Limitations

- Three networks per beat experiment, one size (64 nodes), one damping, 5 ms steps.
- A search from two starting points per cue can miss other attractors.
- New tempos are less reliable than trained ones, and tempos outside the training range
  mostly fail.
- The sequential MNIST runs use the settings of the authors' HORN code for every model, so
  the GRU and LSTM are not tuned.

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
