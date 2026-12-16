# LK2D-NB (KIRA-Lite-2D without a noise input), 3 seeds: thesis summary

LK2D-NB = lite2d_nb_3 (seed 1234), lite2d_nb_3_s2 (4321), lite2d_nb_3_s3 (5678); identical apart from the seed, each tested once. lite2d_3 = its 3 seeds (results/LITE2D_3SEED_SUMMARY.md). Rules written before results: results/lite2d_nb_3seed/README.md. Paired differences: 3-seed mean − reference, one shared patch bootstrap (2,000 resamples), 95 % CI.

## 1. Main table (test_main, 300 patches; 3-seed mean ± SD where available)

| Model | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE (s) | ATT MAE (s) | ATT CCC | parameters | training min / epoch | inference s / volume | needs σ̂? |
|---|---|---|---|---|---|---|---|---|---|---|
| LK2D-NB (3 seeds) | 4.91 ± 0.03 | 2.74 ± 0.00 | 0.9623 ± 0.0005 | 0.154 ± 0.000 | 0.086 ± 0.001 | 0.9518 ± 0.0005 | 36,044 | 5.70 | 0.085 | **no** |
| lite2d_3 (3 seeds) | 4.39 ± 0.03 | 2.48 ± 0.01 | 0.9696 ± 0.0004 | 0.150 ± 0.002 | 0.085 ± 0.001 | 0.9546 ± 0.0015 | 36,116 | 5.84 | 0.216 | yes |
| kira3_fix (1 run) | 4.41 | 2.46 | 0.9693 | 0.141 | 0.075 | 0.9603 | 129,487 | 22.6 | 0.188 | yes |
| DNN-H | 6.00 | 3.44 | 0.9410 | 0.274 | 0.196 | 0.8250 | 79,490 | 11.5 total | 0.040 | no |
| NLLS-3 | 9.61 | 4.41 | 0.8704 | 0.513 | 0.329 | 0.6392 | 0 | – | 1.749 | no (point fit; σ only for its CR SDs) |
| Bayes (SA-Bayes) | 5.27 | 3.09 | 0.9546 | 0.254 | 0.176 | 0.8486 | 0 | – | 17.337 | yes (likelihood) |

Accuracy: every base voxel (stratum `all`) except Bayes, which exists only on the Bench-H voxel subset (300,000 voxels; MAE from the posterior median). On that subset NB is 4.89 ± 0.03 / 0.155 ± 0.000 and lite2d_3 4.40 ± 0.03 / 0.150 ± 0.002 (CBF / ATT RMSE). Inference: Bench-H protocol (one 24 × 64 × 64 test volume, every brain voxel, GTX 1650; NB and kira3_fix timed with the same code, results/lite2d_nb_3seed/bh_timing_nb.json, 2026-12-17; lite2d_3, DNN-H, NLLS-3 and Bayes from results/bench_h/timing.json, 2026-12-16). The NB vs lite2d_3 inference gap comes from two separate timing runs and is not a measured model difference: timed in the same run on the real volumes the two take the same time (GPU 0.47–0.49 vs 0.48–0.50 s per volume; results/realdata/seg2/nb_tables.md). DNN-H training: total for its two networks (47 epochs).

## 2. SNR table (Bench-H voxel subset, test_snr_slab; RMSE)

| SNR | CBF NB | CBF lite2d_3 | DNN-H | NLLS-3 | Bayes | ATT NB | ATT lite2d_3 | DNN-H | NLLS-3 | Bayes |
|---|---|---|---|---|---|---|---|---|---|---|
| test_main | 4.89 ± 0.03 | 4.40 ± 0.03 | 6.00 | 9.49 | 5.27 | 0.155 ± 0.000 | 0.150 ± 0.002 | 0.272 | 0.513 | 0.254 |
| noise-free | 0.80 ± 0.08 | 5.12 ± 0.96 | 2.10 | 0.38 | 0.41 | 0.086 ± 0.000 | 0.275 ± 0.050 | 0.148 | 0.205 | 0.110 |
| 10 | 3.10 ± 0.02 | 2.92 ± 0.01 | 4.33 | 5.01 | 3.95 | 0.117 ± 0.002 | 0.116 ± 0.001 | 0.243 | 0.462 | 0.231 |
| 20 | 1.77 ± 0.03 | 1.71 ± 0.02 | 2.97 | 2.43 | 2.22 | 0.100 ± 0.002 | 0.099 ± 0.001 | 0.187 | 0.352 | 0.171 |
| 30 | 1.34 ± 0.04 | 1.30 ± 0.04 | 2.55 | 1.60 | 1.54 | 0.094 ± 0.001 | 0.094 ± 0.001 | 0.168 | 0.305 | 0.147 |
| 40 | 1.14 ± 0.05 | 1.11 ± 0.06 | 2.37 | 1.22 | 1.19 | 0.092 ± 0.001 | 0.092 ± 0.001 | 0.160 | 0.281 | 0.135 |
| 50 | 1.04 ± 0.06 | 1.01 ± 0.07 | 2.28 | 1.00 | 0.98 | 0.090 ± 0.001 | 0.092 ± 0.000 | 0.156 | 0.266 | 0.127 |

## 3. Verdicts

### 3a. NB − DNN-H / NLLS-3 / Bayes (Bench-H subset; Bench-H rule: better if hi < 0, worse if lo > 0, else inconclusive)

| Set | Reference | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|---|
| test_main | DNN-H | -1.12 [-1.24, -1.00] NB better | -0.70 [-0.76, -0.65] NB better | -0.118 [-0.129, -0.108] NB better | -0.109 [-0.115, -0.104] NB better |
| test_main | NLLS-3 | -4.60 [-5.39, -3.82] NB better | -1.65 [-1.90, -1.42] NB better | -0.358 [-0.379, -0.340] NB better | -0.243 [-0.259, -0.228] NB better |
| test_main | Bayes | -0.38 [-0.52, -0.26] NB better | -0.37 [-0.43, -0.31] NB better | -0.100 [-0.111, -0.089] NB better | -0.090 [-0.096, -0.084] NB better |
| SNR noise-free | DNN-H | -1.30 [-1.74, -0.90] NB better | -0.78 [-1.00, -0.58] NB better | -0.062 [-0.075, -0.050] NB better | -0.068 [-0.075, -0.061] NB better |
| SNR noise-free | NLLS-3 | +0.42 [+0.00, +0.87] NB worse | +0.18 [+0.13, +0.25] NB worse | -0.119 [-0.142, -0.093] NB better | -0.055 [-0.072, -0.039] NB better |
| SNR noise-free | Bayes | +0.39 [-0.02, +0.82] inconclusive | -0.01 [-0.05, +0.06] inconclusive | -0.024 [-0.036, -0.011] NB better | -0.015 [-0.023, -0.009] NB better |
| SNR 10 | DNN-H | -1.23 [-1.58, -0.89] NB better | -0.75 [-0.93, -0.58] NB better | -0.126 [-0.145, -0.106] NB better | -0.113 [-0.122, -0.104] NB better |
| SNR 10 | NLLS-3 | -1.91 [-2.28, -1.50] NB better | -1.02 [-1.17, -0.88] NB better | -0.345 [-0.376, -0.311] NB better | -0.226 [-0.251, -0.203] NB better |
| SNR 10 | Bayes | -0.85 [-1.15, -0.55] NB better | -0.61 [-0.78, -0.48] NB better | -0.114 [-0.133, -0.092] NB better | -0.096 [-0.106, -0.086] NB better |
| SNR 20 | DNN-H | -1.20 [-1.58, -0.81] NB better | -0.66 [-0.86, -0.49] NB better | -0.087 [-0.103, -0.072] NB better | -0.084 [-0.091, -0.077] NB better |
| SNR 20 | NLLS-3 | -0.66 [-0.89, -0.37] NB better | -0.42 [-0.49, -0.35] NB better | -0.252 [-0.283, -0.218] NB better | -0.146 [-0.170, -0.124] NB better |
| SNR 20 | Bayes | -0.45 [-0.68, -0.17] NB better | -0.38 [-0.46, -0.30] NB better | -0.072 [-0.086, -0.054] NB better | -0.059 [-0.068, -0.051] NB better |
| SNR 30 | DNN-H | -1.21 [-1.61, -0.80] NB better | -0.65 [-0.85, -0.47] NB better | -0.074 [-0.089, -0.060] NB better | -0.074 [-0.082, -0.068] NB better |
| SNR 30 | NLLS-3 | -0.26 [-0.47, +0.05] inconclusive | -0.24 [-0.29, -0.19] NB better | -0.211 [-0.241, -0.178] NB better | -0.116 [-0.137, -0.094] NB better |
| SNR 30 | Bayes | -0.20 [-0.43, +0.11] inconclusive | -0.25 [-0.31, -0.19] NB better | -0.053 [-0.067, -0.036] NB better | -0.043 [-0.051, -0.036] NB better |
| SNR 40 | DNN-H | -1.23 [-1.63, -0.81] NB better | -0.66 [-0.87, -0.47] NB better | -0.068 [-0.083, -0.055] NB better | -0.071 [-0.078, -0.065] NB better |
| SNR 40 | NLLS-3 | -0.08 [-0.31, +0.26] inconclusive | -0.16 [-0.20, -0.10] NB better | -0.189 [-0.218, -0.158] NB better | -0.100 [-0.120, -0.080] NB better |
| SNR 40 | Bayes | -0.05 [-0.28, +0.29] inconclusive | -0.18 [-0.23, -0.12] NB better | -0.043 [-0.057, -0.027] NB better | -0.034 [-0.042, -0.027] NB better |
| SNR 50 | DNN-H | -1.24 [-1.66, -0.83] NB better | -0.67 [-0.89, -0.48] NB better | -0.066 [-0.080, -0.053] NB better | -0.069 [-0.076, -0.063] NB better |
| SNR 50 | NLLS-3 | +0.04 [-0.23, +0.39] inconclusive | -0.10 [-0.14, -0.05] NB better | -0.176 [-0.204, -0.146] NB better | -0.091 [-0.111, -0.071] NB better |
| SNR 50 | Bayes | +0.05 [-0.21, +0.41] inconclusive | -0.14 [-0.18, -0.08] NB better | -0.037 [-0.051, -0.022] NB better | -0.029 [-0.037, -0.022] NB better |

### 3b. NB − lite2d_3 (3 seeds vs 3 seeds)

NB's rule (usable without σ̂ if CBF RMSE upper CI ≤ +5 % and ATT RMSE upper CI ≤ +10 % of lite2d_3): CBF upper +0.621 (= +14.2 %): **NOT met**; ATT upper +0.0057 (= +3.8 %): **met** → **NB is NOT usable without σ̂ by its rule.**

| Set | CBF NB | CBF lite2d_3 | Δ CBF RMSE | ATT NB | ATT lite2d_3 | Δ ATT RMSE |
|---|---|---|---|---|---|---|
| test_main (all) | 4.91 ± 0.03 | 4.39 ± 0.03 | +0.52 [+0.44, +0.62] | 0.154 ± 0.000 | 0.150 ± 0.002 | +0.0044 [+0.0030, +0.0057] |
| test_main SNR 3 (50 patches) | 9.24 ± 0.04 | 7.93 ± 0.06 | +1.31 [+1.12, +1.51] | 0.218 ± 0.001 | 0.207 ± 0.002 | +0.0110 [+0.0073, +0.0145] |
| test_main SNR 5 (50 patches) | 5.88 ± 0.03 | 5.42 ± 0.06 | +0.47 [+0.40, +0.55] | 0.180 ± 0.001 | 0.173 ± 0.002 | +0.0071 [+0.0034, +0.0104] |
| test_main SNR 10 (50 patches) | 3.50 ± 0.02 | 3.42 ± 0.03 | +0.09 [+0.04, +0.15] | 0.140 ± 0.001 | 0.139 ± 0.002 | +0.0016 [+0.0001, +0.0031] |
| test_main SNR 15 (50 patches) | 2.29 ± 0.03 | 2.23 ± 0.02 | +0.06 [+0.04, +0.08] | 0.119 ± 0.000 | 0.119 ± 0.002 | +0.0004 [-0.0005, +0.0015] |
| test_main SNR 20 (50 patches) | 1.96 ± 0.05 | 1.88 ± 0.07 | +0.08 [+0.03, +0.13] | 0.112 ± 0.001 | 0.111 ± 0.003 | +0.0008 [-0.0003, +0.0017] |
| test_main SNR 30 (50 patches) | 2.04 ± 0.10 | 1.92 ± 0.13 | +0.12 [+0.06, +0.17] | 0.131 ± 0.002 | 0.130 ± 0.003 | +0.0008 [-0.0003, +0.0018] |
| test_snr_slab noise-free | 0.72 ± 0.09 | 5.06 ± 0.92 | -4.33 [-5.35, -3.25] | 0.085 ± 0.001 | 0.281 ± 0.052 | -0.1963 [-0.2253, -0.1664] |
| test_snr_slab 10 | 3.06 ± 0.02 | 2.87 ± 0.01 | +0.19 [+0.13, +0.26] | 0.115 ± 0.002 | 0.113 ± 0.001 | +0.0019 [+0.0001, +0.0037] |
| test_snr_slab 20 | 1.74 ± 0.02 | 1.69 ± 0.02 | +0.05 [+0.02, +0.08] | 0.097 ± 0.002 | 0.097 ± 0.001 | +0.0007 [-0.0003, +0.0017] |
| test_snr_slab 30 | 1.30 ± 0.04 | 1.27 ± 0.04 | +0.03 [-0.01, +0.08] | 0.092 ± 0.002 | 0.092 ± 0.001 | +0.0002 [-0.0010, +0.0013] |
| test_snr_slab 40 | 1.10 ± 0.05 | 1.08 ± 0.06 | +0.02 [-0.02, +0.08] | 0.089 ± 0.001 | 0.090 ± 0.000 | -0.0007 [-0.0026, +0.0010] |
| test_snr_slab 50 | 0.98 ± 0.06 | 0.97 ± 0.07 | +0.01 [-0.03, +0.07] | 0.088 ± 0.001 | 0.090 ± 0.000 | -0.0019 [-0.0047, +0.0008] |

### 3c. NB − kira3_fix (lite2d_3's original pass rule: CBF upper CI ≤ +0.22, ATT upper CI ≤ +0.007 s)

CBF upper +0.610: **NOT met**; ATT upper +0.0151: **NOT met** → **NB FAILS lite2d_3's rule against kira3_fix.**

| Set | CBF NB | CBF kira3_fix | Δ CBF RMSE | ATT NB | ATT kira3_fix | Δ ATT RMSE |
|---|---|---|---|---|---|---|
| test_main all | 4.91 ± 0.03 | 4.41 | +0.503 [+0.410, +0.610] | 0.154 ± 0.000 | 0.141 | +0.0133 [+0.0116, +0.0151] |
| test_main gm | 4.68 ± 0.04 | 4.30 | +0.380 [+0.305, +0.463] | 0.150 ± 0.001 | 0.139 | +0.0110 [+0.0094, +0.0127] |
| test_main wm | 5.10 ± 0.03 | 4.50 | +0.603 [+0.483, +0.746] | 0.158 ± 0.000 | 0.142 | +0.0153 [+0.0132, +0.0173] |
| test_snr_slab noise-free | 0.72 ± 0.09 | 4.10 | -3.375 [-4.167, -2.547] | 0.085 ± 0.001 | 0.222 | -0.1372 [-0.1589, -0.1148] |
| test_snr_slab 10 | 3.06 ± 0.02 | 2.83 | +0.225 [+0.148, +0.302] | 0.115 ± 0.002 | 0.102 | +0.0128 [+0.0101, +0.0156] |
| test_snr_slab 20 | 1.74 ± 0.02 | 1.65 | +0.086 [+0.047, +0.131] | 0.097 ± 0.002 | 0.093 | +0.0050 [+0.0028, +0.0071] |
| test_snr_slab 30 | 1.30 ± 0.04 | 1.24 | +0.062 [+0.010, +0.134] | 0.092 ± 0.002 | 0.089 | +0.0030 [+0.0014, +0.0045] |
| test_snr_slab 40 | 1.10 ± 0.05 | 1.04 | +0.053 [-0.009, +0.138] | 0.089 ± 0.001 | 0.087 | +0.0021 [+0.0004, +0.0041] |
| test_snr_slab 50 | 0.98 ± 0.06 | 0.94 | +0.047 [-0.023, +0.133] | 0.088 ± 0.001 | 0.087 | +0.0010 [-0.0020, +0.0043] |

## 4. Real data (sub-15/16/17; seg2 Method A tissue fractions; GM / WM = pv > 0.7 inside the extracted brain)

NB and lite2d_3: 3-seed mean maps (NB per-seed SD in brackets). Held-out: RMSE/σ of the predicted 2.525 s signal (not used by NB, lite2d_3 or NLLS-3) over the extracted brain; NLLS-4 used 2.525 s, so its value is not a held-out check.

| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | held-out RMSE/σ |
|---|---|---|---|---|---|---|---|
| sub-15 | LK2D-NB | 30.4 (0.03) | 20.3 (0.05) | 1.50 (0.002) | 1.39 (0.016) | 1.54 (0.018) | 2.09 (0.011) |
| sub-15 | lite2d_3 | 30.5 | 20.3 | 1.50 | 1.40 | 1.54 | 2.09 |
| sub-15 | NLLS-3 | 30.7 | 20.6 | 1.49 | 1.30 | 1.39 | 2.15 |
| sub-15 | NLLS-4 | 30.6 | 20.5 | 1.49 | 1.33 | 1.46 | 1.58 (used) |
| sub-16 | LK2D-NB | 26.6 (0.37) | 22.0 (0.12) | 1.21 (0.011) | 1.82 (0.036) | 1.78 (0.014) | 3.06 (0.058) |
| sub-16 | lite2d_3 | 27.5 | 22.1 | 1.25 | 1.84 | 1.75 | 3.21 |
| sub-16 | NLLS-3 | 27.6 | 22.4 | 1.24 | 1.78 | 1.56 | 3.32 |
| sub-16 | NLLS-4 | 26.0 | 21.8 | 1.19 | 1.78 | 1.61 | 1.85 (used) |
| sub-17 | LK2D-NB | 22.3 (0.13) | 18.0 (0.06) | 1.24 (0.005) | 1.71 (0.021) | 1.94 (0.007) | 2.17 (0.023) |
| sub-17 | lite2d_3 | 22.8 | 18.0 | 1.27 | 1.72 | 1.91 | 2.21 |
| sub-17 | NLLS-3 | 22.9 | 18.3 | 1.25 | 1.62 | 1.79 | 2.41 |
| sub-17 | NLLS-4 | 22.8 | 17.8 | 1.28 | 1.67 | 1.80 | 1.41 (used) |

Full real-data tables (agreement with NLLS-4, held-out by tissue, seed variability, timing, SNR (b)): results/realdata/seg2/nb_tables.md.

## 5. Limitations

- **Absolute CBF is low for every method** (GM about 22–31 ml/100 g/min, NLLS included): the scan's background suppression, M0 scaling and labelling efficiency are not known, so the fixed model constants (α 0.85, λ 0.9, T1b 1.65 s, ΔM = Perfusion / 100) may not match the acquisition.
- **GM/WM CBF ratio below the expected 2–3** (about 1.2–1.5 with the seg2 segmentation, every method): partial volume in 1.72 × 1.72 × 4 mm voxels and the point-spread of the readout mix GM and WM even at pv > 0.7; no partial-volume correction is applied.
- **No ground truth on real data**: agreement with NLLS-4 and the held-out 2.525 s residual are consistency checks, not accuracy.
- **Noise-free performance depends on the seed for lite2d_3** (CBF RMSE 5.12 ± 0.96, ATT 0.275 ± 0.050 on the Bench-H subset; worse than DNN-H, NLLS-3 and Bayes there). NB is stable at noise-free (0.80 ± 0.08 / 0.086 ± 0.000) and better than lite2d_3 and DNN-H, but its CBF is worse than NLLS-3 (CI lower end +0.00) and not distinguishable from Bayes. Both models are trained on noisy data only.
- Real-data noise (σ) for the held-out residual and SNR (b) comes from background statistics (option A); NB itself does not use it.
