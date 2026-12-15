# Secondary metrics — test_main

## Calibrated 90 % intervals (conformal on calib)

| Model | stratum | ATT coverage | ATT mean width (s) | CBF coverage | CBF mean width |
|---|---|---|---|---|---|
| KIRA-3 | all | 0.898 | 0.356 | 0.901 | 11.41 |
| KIRA-3 | reg3_0 | 0.880 | 0.490 | 0.905 | 9.52 |
| KIRA-3 | reg3_1 | 0.908 | 0.285 | 0.899 | 12.42 |
| KIRA-3 | bandA | 0.880 | 0.490 | 0.905 | 9.52 |
| KIRA-3 | bandB | 0.906 | 0.243 | 0.899 | 10.82 |
| KIRA-3 | bandC | 0.918 | 0.618 | 0.903 | 25.20 |
| KIRA-3 | gm | 0.897 | 0.337 | 0.903 | 11.02 |
| KIRA-3 | wm | 0.898 | 0.373 | 0.899 | 11.74 |
| KIRA-6 | all | 0.901 | 0.131 | 0.903 | 8.18 |
| KIRA-6 | reg3_0 | 0.903 | 0.101 | 0.908 | 6.34 |
| KIRA-6 | reg3_1 | 0.900 | 0.147 | 0.900 | 9.17 |
| KIRA-6 | bandA | 0.903 | 0.101 | 0.908 | 6.34 |
| KIRA-6 | bandB | 0.900 | 0.118 | 0.900 | 7.88 |
| KIRA-6 | bandC | 0.901 | 0.374 | 0.905 | 19.52 |
| KIRA-6 | gm | 0.900 | 0.100 | 0.903 | 7.96 |
| KIRA-6 | wm | 0.903 | 0.157 | 0.903 | 8.38 |

## Identifiability flag: AUC for detecting |ATT error| > 0.2 s

- KIRA-3: AUC 0.729 (positives 2,042,252, negatives 18,330,016)
- KIRA-6: AUC 0.947 (positives 300,049, negatives 20,072,219)
- KIRA-6-2D: AUC 0.934 (positives 345,908, negatives 20,026,360)

## Unseen-PLD reconstruction (M6) RMSE vs distance to the nearest acquired PLD (% of M0)

| Model | distance bin (s) | RMSE (% M0) | n PLD-patches |
|---|---|---|---|
| KIRA-3 | 0.00-0.10 | 0.0355 | 900 |
| KIRA-3 | 0.10-0.20 | 0.0363 | 600 |
| KIRA-3 | 0.30-0.50 | 0.0402 | 900 |
| KIRA-3 | 0.50-0.75 | 0.0742 | 300 |
| KIRA-3 | 0.75-1.00 | 0.0879 | 300 |
| KIRA-3 | 1.00-1.50 | 0.0976 | 600 |
| KIRA-6 | 0.00-0.10 | 0.0243 | 1800 |
| KIRA-6 | 0.10-0.20 | 0.0253 | 1500 |
| KIRA-6 | 0.30-0.50 | 0.0222 | 300 |
| KIRA-6-2D | 0.00-0.10 | 0.0246 | 1800 |
| KIRA-6-2D | 0.10-0.20 | 0.0256 | 1500 |
| KIRA-6-2D | 0.30-0.50 | 0.0228 | 300 |

## Lesion contrast recovery (lesions >= 3 voxels; median [IQR] over patches)

| Method | infarct CBF | hyperperfusion CBF | stenosis CBF | stenosis ATT delay |
|---|---|---|---|---|
| KIRA-3 | 0.87 [0.74, 0.93] (n=44) | 0.95 [0.90, 0.97] (n=22) | 1.01 [0.98, 1.05] (n=75) | 0.97 [0.89, 1.00] (n=75) |
| KIRA-6 | 0.88 [0.76, 0.94] (n=44) | 0.95 [0.90, 0.98] (n=22) | 1.00 [0.99, 1.03] (n=75) | 0.98 [0.95, 1.00] (n=75) |
| KIRA-6-2D | 0.89 [0.76, 0.96] (n=44) | 0.96 [0.89, 0.98] (n=22) | 1.00 [0.99, 1.02] (n=75) | 0.98 [0.95, 0.99] (n=75) |
| NLLS-3 | 0.89 [0.76, 0.96] (n=44) | 0.99 [0.97, 1.00] (n=22) | 0.97 [0.89, 0.99] (n=75) | 0.98 [0.91, 1.01] (n=75) |
| NLLS-6 | 0.89 [0.72, 0.96] (n=44) | 0.99 [0.97, 0.99] (n=22) | 0.96 [0.81, 0.99] (n=75) | 0.99 [0.95, 1.00] (n=75) |

## Cost (one 24 x 64 x 64 patch)

| Method | params | MACs/voxel | GPU s/patch | CPU s/patch | peak VRAM (GB) |
|---|---|---|---|---|---|
| KIRA-3 | 129,487 | 150,275 | 0.205 | 1.28 | 0.46 |
| KIRA-6 | 129,487 | 199,427 | 0.301 | 1.88 | 0.73 |
| KIRA-6-2D | 107,791 | 177,731 | 0.278 | 1.82 | 0.73 |
| NLLS-3 | 0 | nan | 1.107 | nan | 0.26 |
| NLLS-6 | 0 | nan | 1.324 | nan | 0.31 |