# Secondary metrics — test_main

## Calibrated 90 % intervals (conformal on calib)

| Model | stratum | ATT coverage | ATT mean width (s) | CBF coverage | CBF mean width |
|---|---|---|---|---|---|

## Identifiability flag: AUC for detecting |ATT error| > 0.2 s

- KIRA-3: AUC 0.709 (positives 2,582,397, negatives 17,789,871)
- KIRA-6: AUC 0.916 (positives 434,062, negatives 19,938,206)

## Unseen-PLD reconstruction (M6) RMSE vs distance to the nearest acquired PLD (% of M0)

| Model | distance bin (s) | RMSE (% M0) | n PLD-patches |
|---|---|---|---|
| KIRA-3 | 0.00-0.10 | 0.0386 | 900 |
| KIRA-3 | 0.10-0.20 | 0.0392 | 600 |
| KIRA-3 | 0.30-0.50 | 0.0438 | 900 |
| KIRA-3 | 0.50-0.75 | 0.0790 | 300 |
| KIRA-3 | 0.75-1.00 | 0.0940 | 300 |
| KIRA-3 | 1.00-1.50 | 0.1038 | 600 |
| KIRA-6 | 0.00-0.10 | 0.0262 | 1800 |
| KIRA-6 | 0.10-0.20 | 0.0272 | 1500 |
| KIRA-6 | 0.30-0.50 | 0.0254 | 300 |

## Lesion contrast recovery (lesions >= 3 voxels; median [IQR] over patches)

| Method | infarct CBF | hyperperfusion CBF | stenosis CBF | stenosis ATT delay |
|---|---|---|---|---|
| KIRA-3 | 0.92 [0.79, 0.95] (n=44) | 0.95 [0.93, 0.97] (n=22) | 1.04 [1.01, 1.09] (n=75) | 0.95 [0.88, 0.98] (n=75) |
| KIRA-6 | 0.89 [0.77, 0.95] (n=44) | 0.96 [0.94, 0.98] (n=22) | 1.01 [0.98, 1.04] (n=75) | 0.97 [0.93, 0.99] (n=75) |
| NLLS-3 | 0.89 [0.76, 0.96] (n=44) | 0.99 [0.97, 1.00] (n=22) | 0.97 [0.89, 0.99] (n=75) | 0.98 [0.91, 1.01] (n=75) |
| NLLS-6 | 0.89 [0.72, 0.96] (n=44) | 0.99 [0.97, 0.99] (n=22) | 0.96 [0.81, 0.99] (n=75) | 0.99 [0.95, 1.00] (n=75) |

## Cost (one 24 x 64 x 64 patch)

| Method | params | MACs/voxel | GPU s/patch | CPU s/patch | peak VRAM (GB) |
|---|---|---|---|---|---|
| KIRA-3 | 129,487 | 150,275 | 0.201 | 1.19 | 0.43 |
| KIRA-6 | 129,487 | 199,427 | 0.298 | 2.05 | 0.70 |
| NLLS-3 | 0 | nan | 1.033 | nan | 0.24 |
| NLLS-6 | 0 | nan | 1.808 | nan | 0.28 |