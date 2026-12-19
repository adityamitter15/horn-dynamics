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
