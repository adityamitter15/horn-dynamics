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
