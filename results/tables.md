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
