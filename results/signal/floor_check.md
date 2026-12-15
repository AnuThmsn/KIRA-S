# Median sigma_hat floor — validation check (no retraining)

Floor: sigma_hat >= 0.1 x the signal's median sigma_hat over its PLDs (in addition to 1e-4 ||y||).
Val set: 200,000 signals, N = 4, SNR log-uniform 2-60.

| Model | Floor | CBF MAE | CBF RMSE | CBF CCC | max CBF pred | ATT MAE (s) | ATT RMSE (s) | ATT CCC |
|---|---|---|---|---|---|---|---|---|
| KIRA-S3 | 1e-4 ||y|| only | 3.0180 | 5.3970 | 0.96068 | 240.4 | 0.18816 | 0.28474 | 0.83751 |
| KIRA-S3 | + 0.1 x median | 3.0180 | 5.3971 | 0.96068 | 240.4 | 0.18816 | 0.28474 | 0.83751 |
| KIRA-S6 | 1e-4 ||y|| only | 2.4071 | 4.4508 | 0.97294 | 212.8 | 0.08845 | 0.17654 | 0.94244 |
| KIRA-S6 | + 0.1 x median | 2.4068 | 4.4497 | 0.97295 | 212.8 | 0.08844 | 0.17653 | 0.94244 |

Decision: apply the floor (apply only if val MAE (CBF and ATT, KIRA-S3 and KIRA-S6) with the floor <= without).