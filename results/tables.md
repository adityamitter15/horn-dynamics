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
