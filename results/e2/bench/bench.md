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
