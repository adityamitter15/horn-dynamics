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
