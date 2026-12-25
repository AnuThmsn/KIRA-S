# Kim H-CNN vs LK2D-NB: 8-epoch development comparison (tables)

All test sets here (test_main, test_snr_slab, Bench-H subset) are DEVELOPMENT sets: they were used earlier in the project. Headline claims are reserved for the final sets of PREREG.md. NB = LK2D-NB (lite2d_nb_3, 3 seeds); Kim = kim_paper3_scaled (3 seeds, chosen on validation); Kim-raw = kim_paper3_s1 (seed 1234 only, sensitivity). Δ = RMSE(NB or lite2d_3) − RMSE(Kim), 95 % CI from the shared patch bootstrap (2,000, seed 0). Equivalence margin ±5 % of Kim RMSE.

## 1. Main table (test_main, all base voxels, 3-seed mean ± SD)

| Model | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE (s) | ATT MAE (s) | ATT CCC | Params | min/epoch | ms/volume | Uncertainty |
|---|---|---|---|---|---|---|---|---|---|---|
| LK2D-NB | 4.909 ± 0.034 | 2.739 ± 0.005 | 0.9623 ± 0.0005 | 0.1543 ± 0.0003 | 0.0862 ± 0.0013 | 0.9518 ± 0.0005 | 36,044 | 5.70 | 74.4 | yes |
| Kim H-CNN (scaled) | 5.486 ± 0.130 | 2.685 ± 0.025 | 0.9506 ± 0.0023 | 0.2119 ± 0.0030 | 0.1290 ± 0.0019 | 0.8988 ± 0.0043 | 14,132 | 3.41 | 5.3 | no |
| Kim H-CNN (raw, 1 seed) | 7.140 ± 0.000 | 3.494 ± 0.000 | 0.9145 ± 0.0000 | 0.2602 ± 0.0000 | 0.1678 ± 0.0000 | 0.8331 ± 0.0000 | 14,132 | 3.15 | 5.3 | no |
| lite2d_3 (uses σ̂) | 4.385 ± 0.029 | 2.478 ± 0.007 | 0.9696 ± 0.0004 | 0.1499 ± 0.0021 | 0.0851 ± 0.0007 | 0.9546 ± 0.0015 | 36,116 | 5.84 | 76.5 | yes |
| DNN-H (from BENCH_H_SUMMARY, subset) | 6.005 | 3.422 | 0.9403 | 0.2725 | 0.1957 | 0.8246 | — | — | — | — |
| NLLS-3 (from BENCH_H_SUMMARY, subset) | 9.489 | 4.370 | 0.8722 | 0.5129 | 0.3299 | 0.6364 | — | — | — | — |
| Bayes (from BENCH_H_SUMMARY, subset) | 5.273 | 3.089 | 0.9546 | 0.2544 | 0.1765 | 0.8486 | — | — | — | — |

Bench-H rows are point estimates [bootstrap CI not shown] on the Bench-H subset, not test_main; listed for context only. Timing: shared session 2026-12-26 01:13, 20 volumes 24×64×64, AMP.

## 2. Verdicts (test_main overall RMSE)

| Comparison | Target | Δ RMSE [95 % CI] | Verdict |
|---|---|---|---|
| NB vs Kim (main, 3 seeds) | CBF | -0.576 [-0.913, -0.231] | NB better |
| NB vs Kim (main, 3 seeds) | ATT | -0.0577 [-0.0642, -0.0514] | NB better |
| NB s1 vs Kim-raw s1 (sensitivity) | CBF | -2.192 [-2.806, -1.550] | NB better |
| NB s1 vs Kim-raw s1 (sensitivity) | ATT | -0.1056 [-0.1163, -0.0953] | NB better |
| lite2d_3 vs Kim (secondary, 3 seeds) | CBF | -1.100 [-1.410, -0.786] | lite2d_3 better |
| lite2d_3 vs Kim (secondary, 3 seeds) | ATT | -0.0621 [-0.0682, -0.0560] | lite2d_3 better |

Secondary metrics (main, NB − Kim): CBF MAE +0.0538 [-0.0482, +0.1540], CCC +0.0117 [+0.0060, +0.0171]; ATT MAE -0.0428 [-0.0465, -0.0393], CCC +0.0530 [+0.0464, +0.0607]

## 3. By SNR (NB vs Kim, 3 seeds)

| Set | SNR | NB CBF RMSE | Kim CBF RMSE | Δ CBF [CI] | verdict | NB ATT RMSE | Kim ATT RMSE | Δ ATT [CI] | verdict |
|---|---|---|---|---|---|---|---|---|---|
| test_main | 3 | 9.238 ± 0.043 | 8.498 ± 0.105 | +0.740 [+0.309, +1.173] | NB worse | 0.2180 ± 0.0011 | 0.2789 ± 0.0025 | -0.0609 [-0.0728, -0.0506] | NB better |
| test_main | 5 | 5.885 ± 0.034 | 6.104 ± 0.124 | -0.219 [-0.767, +0.393] | inconclusive | 0.1797 ± 0.0007 | 0.2337 ± 0.0019 | -0.0540 [-0.0648, -0.0448] | NB better |
| test_main | 10 | 3.505 ± 0.023 | 4.644 ± 0.140 | -1.139 [-1.924, -0.245] | NB better | 0.1403 ± 0.0007 | 0.2011 ± 0.0035 | -0.0608 [-0.0762, -0.0458] | NB better |
| test_main | 15 | 2.294 ± 0.027 | 3.442 ± 0.115 | -1.148 [-1.998, +0.008] | inconclusive | 0.1194 ± 0.0002 | 0.1681 ± 0.0028 | -0.0486 [-0.0622, -0.0347] | NB better |
| test_main | 20 | 1.961 ± 0.052 | 3.806 ± 0.161 | -1.845 [-2.786, -0.670] | NB better | 0.1118 ± 0.0011 | 0.1729 ± 0.0034 | -0.0611 [-0.0754, -0.0449] | NB better |
| test_main | 30 | 2.044 ± 0.097 | 4.877 ± 0.200 | -2.833 [-3.673, -1.787] | NB better | 0.1306 ± 0.0017 | 0.1982 ± 0.0060 | -0.0676 [-0.0834, -0.0493] | NB better |
| test_snr_slab | noise-free | 0.724 ± 0.087 | 2.314 ± 0.074 | -1.590 [-2.375, -0.727] | NB better | 0.0845 ± 0.0006 | 0.1360 ± 0.0019 | -0.0515 [-0.0706, -0.0355] | NB better |
| test_snr_slab | 10 | 3.060 ± 0.016 | 3.308 ± 0.041 | -0.248 [-0.906, +0.297] | inconclusive | 0.1152 ± 0.0015 | 0.1589 ± 0.0017 | -0.0437 [-0.0585, -0.0323] | NB better |
| test_snr_slab | 20 | 1.735 ± 0.025 | 2.635 ± 0.062 | -0.900 [-1.680, -0.132] | NB better | 0.0975 ± 0.0019 | 0.1437 ± 0.0019 | -0.0462 [-0.0638, -0.0322] | NB better |
| test_snr_slab | 30 | 1.299 ± 0.039 | 2.469 ± 0.068 | -1.171 [-1.974, -0.325] | NB better | 0.0919 ± 0.0016 | 0.1399 ± 0.0019 | -0.0480 [-0.0664, -0.0334] | NB better |
| test_snr_slab | 40 | 1.096 ± 0.051 | 2.405 ± 0.071 | -1.310 [-2.111, -0.437] | NB better | 0.0893 ± 0.0013 | 0.1383 ± 0.0019 | -0.0491 [-0.0680, -0.0338] | NB better |
| test_snr_slab | 50 | 0.984 ± 0.059 | 2.374 ± 0.072 | -1.390 [-2.190, -0.503] | NB better | 0.0878 ± 0.0010 | 0.1376 ± 0.0019 | -0.0497 [-0.0687, -0.0344] | NB better |

test_snr_slab inputs are floored like the other methods' evaluation; 'noise-free' = no added noise.

## 4. Strata (test_main, NB vs Kim, 3 seeds)

| Stratum | NB CBF | Kim CBF | Δ CBF [CI] | verdict | NB ATT | Kim ATT | Δ ATT [CI] | verdict |
|---|---|---|---|---|---|---|---|---|
| gm | 4.679 | 5.406 | -0.727 [-1.053, -0.390] | NB better | 0.1504 | 0.2086 | -0.0582 [-0.0645, -0.0524] | NB better |
| wm | 5.100 | 5.554 | -0.454 [-0.802, -0.088] | NB better | 0.1575 | 0.2148 | -0.0572 [-0.0647, -0.0501] | NB better |
| edge | 5.341 | 5.841 | -0.500 [-0.820, -0.167] | NB better | 0.1642 | 0.2248 | -0.0606 [-0.0669, -0.0547] | NB better |
| interior | 4.717 | 5.330 | -0.613 [-0.953, -0.255] | NB better | 0.1499 | 0.2063 | -0.0564 [-0.0630, -0.0500] | NB better |
| bandA | 3.667 | 3.296 | +0.371 [+0.255, +0.473] | NB worse | 0.2109 | 0.2390 | -0.0281 [-0.0355, -0.0205] | NB better |
| bandB | 4.403 | 3.903 | +0.500 [+0.396, +0.608] | NB worse | 0.0880 | 0.1245 | -0.0365 [-0.0407, -0.0326] | NB better |
| bandC | 10.649 | 15.564 | -4.915 [-6.495, -3.494] | NB better | 0.2291 | 0.4710 | -0.2419 [-0.2788, -0.2083] | NB better |
| les_stenosis | 6.030 | 6.728 | -0.698 [-1.564, +0.211] | inconclusive | 0.1823 | 0.2947 | -0.1124 [-0.1359, -0.0887] | NB better |
| les_infarct | 7.709 | 7.066 | +0.643 [-0.059, +1.306] | inconclusive | 0.5277 | 0.3194 | +0.2082 [+0.1206, +0.3024] | NB worse |
| les_hyper | 5.538 | 7.803 | -2.265 [-3.096, -1.266] | NB better | 0.1611 | 0.2255 | -0.0644 [-0.0871, -0.0395] | NB better |
| les_independent | 14.729 | 22.729 | -7.999 [-9.464, -6.702] | NB better | 0.5481 | 0.7195 | -0.1714 [-0.2015, -0.1409] | NB better |
| les_none | 4.056 | 3.522 | +0.534 [+0.441, +0.626] | NB worse | 0.1156 | 0.1570 | -0.0414 [-0.0444, -0.0383] | NB better |

Bands (project definition, compare_fix.py): A = true ATT < 1.525 s, B = 1.525–2.525 s, C > 2.525 s. edge = brain-edge voxels.

## 5. Training and timing

| Run | Epochs | Best epoch | Stop | min/epoch | Total min | Peak VRAM (GB) | ms/volume |
|---|---|---|---|---|---|---|---|
| kim_paper3_scaled_s1 | 8 | 8 | budget (8 whole epochs) | 3.46 | 27.7 | 0.27 | 5.3 |
| kim_paper3_scaled_s2 | 8 | 8 | budget (8 whole epochs) | 3.65 | 29.2 | 0.27 | 5.3 |
| kim_paper3_scaled_s3 | 8 | 7 | budget (8 whole epochs) | 3.13 | 25.0 | 0.27 | 5.3 |
| kim_paper3_s1 | 8 | 7 | budget (8 whole epochs) | 3.15 | 25.2 | 0.27 | 5.3 |
| lite2d_nb_3 | 8 | 8 | budget (8 whole epochs) | 5.55 | 44.4 | 0.91 | 74.4 |
| lite2d_nb_3_s2 | 8 | 8 | budget (8 whole epochs) | 5.72 | 45.8 | 0.91 | 74.4 |
| lite2d_nb_3_s3 | 8 | 8 | budget (8 whole epochs) | 5.83 | 46.7 | 0.91 | 74.4 |
| lite2d_3 | 8 | 8 | budget (8 whole epochs) | 5.68 | 45.4 | 0.91 | 76.7 |
| lite2d_3_s2 | 8 | 8 | budget (8 whole epochs) | 6.07 | 48.6 | 0.92 | 76.6 |
| lite2d_3_s3 | 8 | 8 | budget (8 whole epochs) | 5.78 | 46.3 | 0.91 | 76.4 |

## 6. Exactly-zero outputs on test_main (Kim, brain voxels)

| Run | CBF = 0 share | ATT = 0 share | n brain voxels |
|---|---|---|---|
| kim_paper3_scaled_s1 | 9.92e-05 | 0.00e+00 | 23,462,413 |
| kim_paper3_scaled_s2 | 1.74e-04 | 0.00e+00 | 23,462,413 |
| kim_paper3_scaled_s3 | 4.10e-05 | 0.00e+00 | 23,462,413 |
| kim_paper3_s1 | 3.84e-07 | 0.00e+00 | 23,462,413 |

Dead-ReLU / stall checks: all runs 'ok', no restarts (none).

## 7. Real data (sub-15/16/17, seg2)

brain_x = brain & extracted brain; GM / WM = brain_x & pv > 0.7; tissue = brain_x & pv_CSF <= 0.5; CSF = brain_x & pv_CSF > 0.7. Held-out 2.525 s: RMSE of the Buxton re-synthesis from each method's CBF / ATT, in units of sigma_2525 (NLLS-4 used that PLD). NB and Kim: 3-seed mean maps (seed SD in brackets).

| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | CBF > 100 (tissue) | CSF CBF median | held-out brain | GM | WM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-15 | LK2D-NB (3-seed mean) | 30.4 (0.0) | 20.3 (0.0) | 1.50 (0.00) | 1.39 (0.02) | 1.54 (0.02) | 0.0000 | 27.5 | 2.09 (0.01) | 2.10 | 2.00 |
| sub-15 | Kim H-CNN (3-seed mean) | 30.5 (0.0) | 20.4 (0.1) | 1.49 (0.01) | 1.47 (0.00) | 1.56 (0.01) | 0.0000 | 29.1 | 2.06 (0.01) | 2.08 | 1.96 |
| sub-15 | NLLS-4 (uses 2.525 s) | 30.6 | 20.5 | 1.49 | 1.33 | 1.46 | 0.0000 | 29.4 | 1.58 | 1.62 | 1.46 |
| sub-15 | NLLS-3 | 30.7 | 20.6 | 1.49 | 1.30 | 1.39 | 0.0000 | 29.1 | 2.15 | 2.17 | 2.07 |
| sub-16 | LK2D-NB (3-seed mean) | 26.6 (0.4) | 22.0 (0.1) | 1.21 (0.01) | 1.82 (0.04) | 1.78 (0.01) | 0.0000 | 18.5 | 3.06 (0.06) | 3.20 | 2.88 |
| sub-16 | Kim H-CNN (3-seed mean) | 27.0 (0.2) | 22.2 (0.2) | 1.21 (0.01) | 1.89 (0.00) | 1.76 (0.01) | 0.0000 | 21.2 | 3.05 (0.09) | 3.12 | 2.90 |
| sub-16 | NLLS-4 (uses 2.525 s) | 26.0 | 21.8 | 1.19 | 1.78 | 1.61 | 0.0000 | 20.9 | 1.85 | 1.85 | 1.86 |
| sub-16 | NLLS-3 | 27.6 | 22.4 | 1.24 | 1.78 | 1.56 | 0.0001 | 21.4 | 3.32 | 3.45 | 3.11 |
| sub-17 | LK2D-NB (3-seed mean) | 22.3 (0.1) | 18.0 (0.1) | 1.24 (0.01) | 1.71 (0.02) | 1.94 (0.01) | 0.0000 | 17.6 | 2.17 (0.02) | 2.16 | 2.08 |
| sub-17 | Kim H-CNN (3-seed mean) | 22.8 (0.2) | 18.5 (0.3) | 1.23 (0.01) | 1.73 (0.01) | 1.90 (0.02) | 0.0000 | 19.8 | 2.17 (0.07) | 2.15 | 2.16 |
| sub-17 | NLLS-4 (uses 2.525 s) | 22.8 | 17.8 | 1.28 | 1.67 | 1.80 | 0.0000 | 19.5 | 1.41 | 1.43 | 1.33 |
| sub-17 | NLLS-3 | 22.9 | 18.3 | 1.25 | 1.62 | 1.79 | 0.0000 | 19.8 | 2.41 | 2.38 | 2.37 |
