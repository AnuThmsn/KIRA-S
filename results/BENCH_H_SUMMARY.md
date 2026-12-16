# Bench-H summary: KIRA-Lite-2D (lite2d_3) vs DNN-H, NLLS-3 and Bayes, PLD3

Protocol, references, voxel subset and decision rule: results/bench_h/README.md (written before any result).
Data: LK2D's own test data (test_main 300 patches; test_snr_slab 30 patches × noise-free, SNR 10–50), PLD3. SA-Bayes made
scoring every voxel 2.06 h (> 2 h), so every method is scored on a fixed voxel subset (300,000 test_main voxels, 100,000
per slab level; seed 20261216, chosen from the masks before scoring). LK2D and NLLS-3 were re-run only to score that subset;
their full-set statistics reproduce the saved ones exactly (max relative difference 0.0).
Figure: results/bench_h/snr_rmse.png. JSON with every CI: results/BENCH_H_SUMMARY.json.

## Conclusion
- **LK2D vs DNN-H** (the s7 Experiment-H DNN, retrained on our 3-PLD simulator with LK2D's training distribution): LK2D is
  better on CBF RMSE, CBF MAE, ATT RMSE and ATT MAE on test_main and at every SNR from 10 to 50 (all CIs below 0). It is
  **worse at noise-free** on all four.
- **LK2D vs NLLS-3**: better on all four on test_main and at SNR 10 and 20. At SNR 30, 40 and 50 the CBF RMSE difference is
  inconclusive (CIs include 0), while CBF MAE and both ATT metrics remain better. Worse at noise-free on all four.
- **LK2D vs Bayes** (E06's single-voxel posterior; posterior mean for RMSE, median for MAE): LK2D beats this single-voxel
  optimum on all four metrics on test_main and at SNR 10 and 20; at SNR 30–50 it beats it on CBF MAE and both ATT metrics,
  and the CBF RMSE difference is inconclusive. The ATT gain is the largest (ATT RMSE 0.116 vs 0.231 s at SNR 10; 0.092 vs
  0.127 s at SNR 50), as expected from a model that uses neighbouring voxels. **At noise-free LK2D is worse than Bayes** on
  all four (e.g. CBF RMSE 4.03 vs 0.41): LK2D was trained on SNR 3–30 only and its spatial estimate keeps a smoothing bias
  (noise-free CBF bias −1.77) that a per-voxel method does not have when there is no noise.
  Caveat: Bayes is optimal under its own model and prior (one σ shared by the PLDs, σ log-U over SNR 2–60, the signal-set
  prior); the test data contain effects that model omits (tissue M0, coil gain, partial-volume ATT mixing), so "beats the
  Bayes optimum" means beats E06's posterior on these data, not a proven bound.
- Small negative CBF bias for LK2D at every noisy level (−0.12 to −0.25; CI excludes 0) — smaller than DNN-H's (−0.65 to −0.94).
- **Speed** (one 24 × 64 × 64 volume, every brain voxel, GTX 1650, same procedure for all): DNN-H 0.039 s, LK2D 0.213 s,
  NLLS-3 1.62 s, Bayes 42.3 s. DNN-H training 11.5 min.
  Notes: LK2D's 0.213 s includes input preparation per volume (eval_lite2d.py's 0.076 s did not). Bayes ran at 0.55 ms per
  voxel here and in the scoring (577 s for 900k voxels), vs 0.23 ms in the cold-GPU `--time` check (sab_timing.json); the
  cause of the 2.4× difference was not established (possibly clocks under sustained load). Either way the subset rule applied.


All on the fixed voxel subset (test_main 300,000 voxels = 1,000 per patch; 100,000 per test_snr_slab level), 95 % patch-
bootstrap CIs. Bayes: posterior mean (RMSE, CCC, bias), posterior median (MAE). CBF in ml/100 g/min, ATT in s.

## 1. test_main overall

| Method | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias | Params | s / volume | s / 1M brain voxels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LK2D | 4.42 [3.96, 4.88] | 2.48 [2.28, 2.68] | 0.9687 [0.9626, 0.9744] | -0.25 [-0.30, -0.18] | 0.153 [0.139, 0.166] | 0.086 [0.081, 0.092] | 0.9520 [0.9430, 0.9602] | -0.002 [-0.006, 0.002] | 36,116 | 0.213 | 2.66 |
| DNN-H | 6.00 [5.52, 6.49] | 3.42 [3.17, 3.68] | 0.9403 [0.9318, 0.9485] | -0.65 [-0.83, -0.48] | 0.272 [0.260, 0.285] | 0.196 [0.187, 0.204] | 0.8246 [0.8043, 0.8427] | -0.031 [-0.042, -0.020] | 79,490 | 0.039 | 0.48 |
| NLLS-3 | 9.49 [8.43, 10.51] | 4.37 [3.92, 4.83] | 0.8722 [0.8443, 0.8971] | 1.53 [1.28, 1.80] | 0.513 [0.491, 0.534] | 0.330 [0.311, 0.349] | 0.6364 [0.6045, 0.6660] | -0.053 [-0.059, -0.047] | 0 | 1.619 | 20.11 |
| Bayes | 5.27 [4.81, 5.74] | 3.09 [2.85, 3.34] | 0.9546 [0.9465, 0.9621] | -0.34 [-0.50, -0.19] | 0.254 [0.243, 0.266] | 0.176 [0.168, 0.186] | 0.8486 [0.8296, 0.8648] | 0.001 [-0.010, 0.012] | 0 | 42.280 | 555.56 |

DNN-H training: 11.5 min (ATT net 18 epochs, best 8; CBF net 29 epochs, best 19), GTX 1650; data generation separate (results/bench_h/dnnh/data_info.json). Timing: results/bench_h/timing.json (README "Timing").

## 2. SNR table (test_snr_slab, subset)

| SNR | Method | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE | ATT MAE | ATT CCC | ATT bias |
|---|---|---|---|---|---|---|---|---|---|
| noise-free | LK2D | 4.029 | 2.430 | 0.9684 | -1.773 | 0.2286 | 0.1601 | 0.8559 | +0.0972 |
| noise-free | DNN-H | 2.100 | 1.086 | 0.9910 | -0.950 | 0.1478 | 0.1133 | 0.9521 | -0.0535 |
| noise-free | NLLS-3 | 0.378 | 0.128 | 0.9997 | -0.119 | 0.2049 | 0.1008 | 0.9147 | +0.0317 |
| noise-free | Bayes | 0.413 | 0.315 | 0.9997 | -0.180 | 0.1104 | 0.0612 | 0.9741 | +0.0092 |
| 10 | LK2D | 2.930 | 2.080 | 0.9830 | -0.121 | 0.1164 | 0.0723 | 0.9729 | -0.0120 |
| 10 | DNN-H | 4.329 | 2.926 | 0.9616 | -0.735 | 0.2432 | 0.1849 | 0.8618 | -0.0461 |
| 10 | NLLS-3 | 5.012 | 3.198 | 0.9519 | +0.690 | 0.4619 | 0.2985 | 0.6971 | -0.0710 |
| 10 | Bayes | 3.951 | 2.788 | 0.9682 | -0.361 | 0.2313 | 0.1680 | 0.8766 | -0.0139 |
| 20 | LK2D | 1.733 | 1.164 | 0.9940 | -0.135 | 0.1000 | 0.0589 | 0.9799 | -0.0070 |
| 20 | DNN-H | 2.972 | 1.837 | 0.9820 | -0.899 | 0.1869 | 0.1426 | 0.9213 | -0.0501 |
| 20 | NLLS-3 | 2.428 | 1.594 | 0.9884 | +0.141 | 0.3520 | 0.2053 | 0.7997 | -0.0366 |
| 20 | Bayes | 2.220 | 1.550 | 0.9901 | -0.268 | 0.1714 | 0.1180 | 0.9360 | -0.0055 |
| 30 | LK2D | 1.342 | 0.846 | 0.9964 | -0.145 | 0.0947 | 0.0540 | 0.9819 | -0.0032 |
| 30 | DNN-H | 2.548 | 1.484 | 0.9868 | -0.928 | 0.1680 | 0.1285 | 0.9371 | -0.0514 |
| 30 | NLLS-3 | 1.599 | 1.079 | 0.9949 | +0.021 | 0.3054 | 0.1697 | 0.8392 | -0.0182 |
| 30 | Bayes | 1.542 | 1.085 | 0.9953 | -0.223 | 0.1472 | 0.0972 | 0.9536 | -0.0001 |
| 40 | LK2D | 1.166 | 0.691 | 0.9973 | -0.150 | 0.0925 | 0.0516 | 0.9826 | +0.0008 |
| 40 | DNN-H | 2.368 | 1.327 | 0.9886 | -0.938 | 0.1599 | 0.1223 | 0.9433 | -0.0520 |
| 40 | NLLS-3 | 1.220 | 0.827 | 0.9971 | -0.027 | 0.2806 | 0.1515 | 0.8595 | -0.0084 |
| 40 | Bayes | 1.192 | 0.849 | 0.9972 | -0.199 | 0.1346 | 0.0860 | 0.9613 | +0.0035 |
| 50 | LK2D | 1.076 | 0.603 | 0.9977 | -0.157 | 0.0919 | 0.0503 | 0.9827 | +0.0047 |
| 50 | DNN-H | 2.276 | 1.246 | 0.9895 | -0.942 | 0.1558 | 0.1192 | 0.9464 | -0.0524 |
| 50 | NLLS-3 | 0.999 | 0.678 | 0.9980 | -0.052 | 0.2659 | 0.1408 | 0.8711 | -0.0024 |
| 50 | Bayes | 0.985 | 0.709 | 0.9981 | -0.186 | 0.1272 | 0.0793 | 0.9655 | +0.0059 |

CIs for every entry: results/BENCH_H_SUMMARY.json ("subset").

## 3. Paired differences LK2D − R (95 % CI) and verdicts (README decision rule)

### LK2D − DNN-H

| Set | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| test_main | -1.58 [-1.74, -1.42] **LK2D better** | -0.94 [-1.02, -0.87] **LK2D better** | -0.120 [-0.131, -0.110] **LK2D better** | -0.109 [-0.115, -0.104] **LK2D better** |
| SNR noise-free | +1.93 [+1.58, +2.28] **LK2D worse** | +1.34 [+1.05, +1.67] **LK2D worse** | +0.081 [+0.062, +0.098] **LK2D worse** | +0.047 [+0.031, +0.063] **LK2D worse** |
| SNR 10 | -1.40 [-1.76, -1.04] **LK2D better** | -0.85 [-1.04, -0.67] **LK2D better** | -0.127 [-0.146, -0.107] **LK2D better** | -0.113 [-0.122, -0.104] **LK2D better** |
| SNR 20 | -1.24 [-1.62, -0.83] **LK2D better** | -0.67 [-0.87, -0.49] **LK2D better** | -0.087 [-0.103, -0.070] **LK2D better** | -0.084 [-0.092, -0.077] **LK2D better** |
| SNR 30 | -1.21 [-1.59, -0.80] **LK2D better** | -0.64 [-0.83, -0.46] **LK2D better** | -0.073 [-0.089, -0.058] **LK2D better** | -0.074 [-0.082, -0.068] **LK2D better** |
| SNR 40 | -1.20 [-1.57, -0.80] **LK2D better** | -0.64 [-0.83, -0.46] **LK2D better** | -0.067 [-0.082, -0.053] **LK2D better** | -0.071 [-0.078, -0.065] **LK2D better** |
| SNR 50 | -1.20 [-1.57, -0.81] **LK2D better** | -0.64 [-0.84, -0.46] **LK2D better** | -0.064 [-0.078, -0.050] **LK2D better** | -0.069 [-0.076, -0.063] **LK2D better** |

### LK2D − NLLS-3

| Set | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| test_main | -5.06 [-5.93, -4.22] **LK2D better** | -1.89 [-2.18, -1.62] **LK2D better** | -0.360 [-0.381, -0.341] **LK2D better** | -0.244 [-0.260, -0.228] **LK2D better** |
| SNR noise-free | +3.65 [+2.69, +4.58] **LK2D worse** | +2.30 [+1.80, +2.83] **LK2D worse** | +0.024 [+0.012, +0.039] **LK2D worse** | +0.059 [+0.049, +0.072] **LK2D worse** |
| SNR 10 | -2.08 [-2.49, -1.63] **LK2D better** | -1.12 [-1.29, -0.95] **LK2D better** | -0.346 [-0.377, -0.312] **LK2D better** | -0.226 [-0.251, -0.203] **LK2D better** |
| SNR 20 | -0.70 [-0.91, -0.43] **LK2D better** | -0.43 [-0.50, -0.36] **LK2D better** | -0.252 [-0.284, -0.217] **LK2D better** | -0.146 [-0.170, -0.124] **LK2D better** |
| SNR 30 | -0.26 [-0.46, +0.02] **inconclusive** | -0.23 [-0.28, -0.17] **LK2D better** | -0.211 [-0.242, -0.177] **LK2D better** | -0.116 [-0.138, -0.094] **LK2D better** |
| SNR 40 | -0.05 [-0.30, +0.25] **inconclusive** | -0.14 [-0.18, -0.08] **LK2D better** | -0.188 [-0.218, -0.155] **LK2D better** | -0.100 [-0.121, -0.080] **LK2D better** |
| SNR 50 | +0.08 [-0.20, +0.41] **inconclusive** | -0.07 [-0.12, -0.01] **LK2D better** | -0.174 [-0.203, -0.142] **LK2D better** | -0.090 [-0.110, -0.071] **LK2D better** |

### LK2D − Bayes

| Set | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| test_main | -0.85 [-1.04, -0.67] **LK2D better** | -0.61 [-0.69, -0.54] **LK2D better** | -0.102 [-0.113, -0.092] **LK2D better** | -0.090 [-0.097, -0.084] **LK2D better** |
| SNR noise-free | +3.62 [+2.68, +4.53] **LK2D worse** | +2.11 [+1.63, +2.63] **LK2D worse** | +0.118 [+0.103, +0.133] **LK2D worse** | +0.099 [+0.086, +0.112] **LK2D worse** |
| SNR 10 | -1.02 [-1.34, -0.71] **LK2D better** | -0.71 [-0.88, -0.56] **LK2D better** | -0.115 [-0.134, -0.093] **LK2D better** | -0.096 [-0.106, -0.086] **LK2D better** |
| SNR 20 | -0.49 [-0.68, -0.24] **LK2D better** | -0.39 [-0.47, -0.31] **LK2D better** | -0.071 [-0.087, -0.053] **LK2D better** | -0.059 [-0.068, -0.051] **LK2D better** |
| SNR 30 | -0.20 [-0.39, +0.07] **inconclusive** | -0.24 [-0.29, -0.18] **LK2D better** | -0.052 [-0.067, -0.035] **LK2D better** | -0.043 [-0.051, -0.036] **LK2D better** |
| SNR 40 | -0.03 [-0.26, +0.28] **inconclusive** | -0.16 [-0.21, -0.10] **LK2D better** | -0.042 [-0.056, -0.025] **LK2D better** | -0.034 [-0.042, -0.028] **LK2D better** |
| SNR 50 | +0.09 [-0.18, +0.42] **inconclusive** | -0.11 [-0.15, -0.04] **LK2D better** | -0.035 [-0.048, -0.019] **LK2D better** | -0.029 [-0.036, -0.023] **LK2D better** |

## Supplement: full set (every base voxel; no Bayes). LK2D and NLLS-3 = saved statistics

| Set | Method | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|---|
| test_main | LK2D | 4.41 [3.96, 4.86] | 2.48 [2.27, 2.70] | 0.152 [0.139, 0.165] | 0.086 [0.080, 0.092] |
| test_main | DNN-H | 6.00 [5.49, 6.49] | 3.44 [3.16, 3.70] | 0.274 [0.261, 0.286] | 0.196 [0.188, 0.205] |
| test_main | NLLS-3 | 9.61 [8.45, 10.72] | 4.41 [3.93, 4.90] | 0.513 [0.490, 0.535] | 0.329 [0.309, 0.348] |
| SNR noise-free | LK2D | 4.01 [3.03, 4.97] | 2.44 [1.88, 3.04] | 0.231 [0.194, 0.266] | 0.163 [0.137, 0.190] |
| SNR noise-free | DNN-H | 2.05 [1.35, 2.76] | 1.08 [0.82, 1.38] | 0.149 [0.130, 0.171] | 0.114 [0.103, 0.127] |
| SNR noise-free | NLLS-3 | 0.38 [0.30, 0.45] | 0.13 [0.09, 0.16] | 0.206 [0.169, 0.239] | 0.101 [0.075, 0.128] |
| SNR 10 | LK2D | 2.88 [2.51, 3.30] | 2.06 [1.87, 2.26] | 0.114 [0.095, 0.135] | 0.072 [0.062, 0.083] |
| SNR 10 | DNN-H | 4.26 [3.58, 4.99] | 2.90 [2.56, 3.30] | 0.245 [0.224, 0.268] | 0.186 [0.173, 0.201] |
| SNR 10 | NLLS-3 | 4.96 [4.33, 5.60] | 3.18 [2.85, 3.53] | 0.464 [0.431, 0.495] | 0.301 [0.268, 0.333] |
| SNR 20 | LK2D | 1.71 [1.41, 2.05] | 1.15 [1.04, 1.29] | 0.098 [0.079, 0.117] | 0.059 [0.050, 0.069] |
| SNR 20 | DNN-H | 2.92 [2.27, 3.59] | 1.82 [1.54, 2.16] | 0.188 [0.169, 0.209] | 0.144 [0.132, 0.157] |
| SNR 20 | NLLS-3 | 2.38 [2.08, 2.71] | 1.58 [1.43, 1.76] | 0.352 [0.313, 0.387] | 0.206 [0.174, 0.239] |
| SNR 30 | LK2D | 1.32 [1.02, 1.65] | 0.84 [0.74, 0.95] | 0.092 [0.074, 0.111] | 0.054 [0.045, 0.064] |
| SNR 30 | DNN-H | 2.50 [1.84, 3.19] | 1.48 [1.21, 1.79] | 0.169 [0.150, 0.190] | 0.129 [0.118, 0.142] |
| SNR 30 | NLLS-3 | 1.59 [1.39, 1.82] | 1.07 [0.97, 1.19] | 0.306 [0.266, 0.342] | 0.171 [0.139, 0.202] |
| SNR 40 | LK2D | 1.13 [0.82, 1.47] | 0.68 [0.60, 0.78] | 0.090 [0.072, 0.109] | 0.052 [0.042, 0.061] |
| SNR 40 | DNN-H | 2.32 [1.66, 3.01] | 1.32 [1.06, 1.63] | 0.161 [0.142, 0.182] | 0.123 [0.112, 0.136] |
| SNR 40 | NLLS-3 | 1.22 [1.06, 1.39] | 0.82 [0.74, 0.91] | 0.282 [0.242, 0.317] | 0.152 [0.122, 0.183] |
| SNR 50 | LK2D | 1.04 [0.72, 1.39] | 0.60 [0.52, 0.69] | 0.090 [0.070, 0.108] | 0.050 [0.041, 0.060] |
| SNR 50 | DNN-H | 2.23 [1.56, 2.92] | 1.24 [0.98, 1.54] | 0.157 [0.138, 0.178] | 0.120 [0.109, 0.133] |
| SNR 50 | NLLS-3 | 1.00 [0.87, 1.14] | 0.67 [0.61, 0.75] | 0.267 [0.227, 0.302] | 0.142 [0.112, 0.171] |
