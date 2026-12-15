# Secondary metrics — test_main

## Calibrated 90 % intervals (conformal on calib)

| Model | stratum | ATT coverage | ATT mean width (s) | CBF coverage | CBF mean width |
|---|---|---|---|---|---|
| KIRA-6 | all | 0.901 | 0.131 | 0.903 | 8.18 |
| KIRA-6 | reg3_0 | 0.903 | 0.101 | 0.908 | 6.34 |
| KIRA-6 | reg3_1 | 0.900 | 0.147 | 0.900 | 9.17 |
| KIRA-6 | bandA | 0.903 | 0.101 | 0.908 | 6.34 |
| KIRA-6 | bandB | 0.900 | 0.118 | 0.900 | 7.88 |
| KIRA-6 | bandC | 0.901 | 0.374 | 0.905 | 19.52 |
| KIRA-6 | gm | 0.900 | 0.100 | 0.903 | 7.96 |
| KIRA-6 | wm | 0.903 | 0.157 | 0.903 | 8.38 |

## Identifiability flag: AUC for detecting |ATT error| > 0.2 s

- KIRA-3: AUC 0.800 (positives 1,605,182, negatives 18,767,086)
- KIRA-6: AUC 0.947 (positives 300,049, negatives 20,072,219)

## Unseen-PLD reconstruction (M6) RMSE vs distance to the nearest acquired PLD (% of M0)

| Model | distance bin (s) | RMSE (% M0) | n PLD-patches |
|---|---|---|---|
| KIRA-3 | 0.00-0.10 | 0.0336 | 900 |
| KIRA-3 | 0.10-0.20 | 0.0344 | 600 |
| KIRA-3 | 0.30-0.50 | 0.0404 | 900 |
| KIRA-3 | 0.50-0.75 | 0.0815 | 300 |
| KIRA-3 | 0.75-1.00 | 0.1009 | 300 |
| KIRA-3 | 1.00-1.50 | 0.1141 | 600 |
| KIRA-6 | 0.00-0.10 | 0.0243 | 1800 |
| KIRA-6 | 0.10-0.20 | 0.0253 | 1500 |
| KIRA-6 | 0.30-0.50 | 0.0222 | 300 |

## Lesion contrast recovery (lesions >= 3 voxels; median [IQR] over patches)

| Method | infarct CBF | hyperperfusion CBF | stenosis CBF | stenosis ATT delay |
|---|---|---|---|---|
| KIRA-3 | 0.90 [0.76, 0.95] (n=44) | 0.94 [0.87, 0.97] (n=22) | 1.00 [0.99, 1.04] (n=75) | 0.97 [0.90, 1.00] (n=75) |
| KIRA-6 | 0.88 [0.76, 0.94] (n=44) | 0.95 [0.90, 0.98] (n=22) | 1.00 [0.99, 1.03] (n=75) | 0.98 [0.95, 1.00] (n=75) |
| NLLS-3 | 0.89 [0.76, 0.96] (n=44) | 0.99 [0.97, 1.00] (n=22) | 0.97 [0.89, 0.99] (n=75) | 0.98 [0.91, 1.01] (n=75) |
| NLLS-6 | 0.89 [0.72, 0.96] (n=44) | 0.99 [0.97, 0.99] (n=22) | 0.96 [0.81, 0.99] (n=75) | 0.99 [0.95, 1.00] (n=75) |

## Cost (one 24 x 64 x 64 patch)

| Method | params | MACs/voxel | GPU s/patch | CPU s/patch | peak VRAM (GB) |
|---|---|---|---|---|---|
| KIRA-3 | 129,487 | 150,275 | 0.201 | 1.34 | 0.43 |
| KIRA-6 | 129,487 | 199,427 | 0.301 | 1.86 | 0.70 |
| NLLS-3 | 0 | nan | 1.257 | nan | 0.24 |
| NLLS-6 | 0 | nan | 1.494 | nan | 0.29 |