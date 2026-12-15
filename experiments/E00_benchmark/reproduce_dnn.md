# Stage 0: saved s7 DNNs on the benchmark grid (seed 123) vs the target table's DNN row

| Weights | SNR | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC |
|---|---|---|---|---|---|---|---|
| **table DNN** | 10 | 4.1092 | 3.2233 | 0.9895 | 0.3583 | 0.2333 | 0.861 |
| exp g-h: CBF_G + ATT_G | 10 | 4.2676 | 3.2983 | 0.9871 | 0.3026 | 0.2105 | 0.9046 |
| exp g-h: CBF_I_robust + ATT_I_robust | 10 | 4.2676 | 3.2983 | 0.9871 | 0.3026 | 0.2105 | 0.9046 |
| version 3: CBF_best + ATT_best (y stats assumed = exp g-h) | 10 | 16.3704 | 13.5506 | 0.8622 | 0.3601 | 0.2598 | 0.8913 |
| **table DNN** | 15 | 3.2821 | 2.4624 | 0.9936 | 0.309 | 0.2028 | 0.8987 |
| exp g-h: CBF_G + ATT_G | 15 | 3.5560 | 2.7040 | 0.9911 | 0.2625 | 0.1802 | 0.9293 |
| exp g-h: CBF_I_robust + ATT_I_robust | 15 | 3.5560 | 2.7040 | 0.9911 | 0.2625 | 0.1802 | 0.9293 |
| version 3: CBF_best + ATT_best (y stats assumed = exp g-h) | 15 | 16.0707 | 13.3344 | 0.8693 | 0.3112 | 0.2313 | 0.9194 |