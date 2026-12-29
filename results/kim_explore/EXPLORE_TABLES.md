# EXPLORE_TABLES (EXPLORATORY, post-hoc)

Decided after the final kim-compare results were known (PREREG_EXPLORE.md). Nothing here changes a pre-registered verdict. KIRA rows are KIRA-NB-min only. Learned families: 3-seed mean ± SD across seeds. Settings: ALL = 1.525 / 2.025 / 2.525 / 3.025 s; P3 = 1.525 / 2.025 / 3.025 s; same patches in both. DNN-H = voxel-wise two-MLP baseline (own implementation, s7 Experiment H) following the separate CBF/ATT network design of Ishida et al. (JMRI 2023; NMR Biomed 2024); standardised targets after Mastropietro et al. (2022).
Published H-CNN = Kim et al.'s released 6-PLD + timing network fed our signals (PT-A zero slots, PT-B interpolated slots, PT-C = PT-A + constant timing channel; -cal = linear recalibration on validation, given extra help).


## Setting ALL

### A. Overall, final_main (stratum all)

| Model | n runs | CBF RMSE | CBF MAE | CBF CCC | CBF bias | CBF slope | ATT RMSE | ATT MAE | ATT CCC | ATT bias | ATT slope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 3 | 4.18 ± 0.01 | 2.43 ± 0.00 | 0.97 ± 0.00 | -0.16 ± 0.02 | 0.98 ± 0.00 | 0.1343 ± 0.0004 | 0.0766 ± 0.0006 | 0.9613 ± 0.0002 | -0.0044 ± 0.0013 | 0.9344 ± 0.0018 |
| H-CNN | 3 | 4.64 ± 0.07 | 2.34 ± 0.03 | 0.96 ± 0.00 | -0.45 ± 0.05 | 0.93 ± 0.00 | 0.1893 ± 0.0034 | 0.1177 ± 0.0026 | 0.9164 ± 0.0035 | -0.0125 ± 0.0089 | 0.8207 ± 0.0129 |
| DNN-H | 3 | 5.05 ± 0.08 | 2.97 ± 0.08 | 0.96 ± 0.00 | -0.09 ± 0.14 | 0.92 ± 0.02 | 0.2559 ± 0.0011 | 0.1799 ± 0.0015 | 0.8400 ± 0.0037 | -0.0013 ± 0.0025 | 0.7181 ± 0.0181 |
| NLLS-ALL | 1 | 9.06 | 3.81 | 0.88 | 1.33 | 0.98 | 0.4827 | 0.3089 | 0.6515 | -0.0347 | 0.9097 |
| Published H-CNN PT-A | 1 | 75.91 | 70.00 | 0.09 | 65.85 | 0.94 | 0.9432 | 0.8801 | 0.1662 | 0.8726 | 0.3702 |
| Published H-CNN PT-B | 1 | 20.27 | 14.84 | 0.59 | 12.11 | 0.96 | 0.4416 | 0.3388 | 0.6647 | -0.1345 | 0.8071 |
| Published H-CNN PT-C | 1 | 35.35 | 32.62 | 0.11 | -32.62 | 0.24 | 0.5358 | 0.4378 | 0.3251 | 0.3715 | 0.2887 |
| Published H-CNN PT-A-cal | 1 | 16.23 | 10.77 | 0.25 | -1.62 | 0.14 | 0.3478 | 0.2520 | 0.6770 | -0.0040 | 0.5293 |
| Published H-CNN PT-B-cal | 1 | 12.30 | 8.77 | 0.69 | -1.62 | 0.55 | 0.3540 | 0.2719 | 0.6694 | -0.0008 | 0.5299 |
| Published H-CNN PT-C-cal | 1 | 8.65 | 5.93 | 0.87 | -0.38 | 0.83 | 0.3765 | 0.2675 | 0.6149 | 0.0178 | 0.4726 |

Development (test_main), same columns:

| Model | n runs | CBF RMSE | CBF MAE | CBF CCC | CBF bias | CBF slope | ATT RMSE | ATT MAE | ATT CCC | ATT bias | ATT slope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 3 | 4.21 ± 0.01 | 2.36 ± 0.00 | 0.97 ± 0.00 | -0.18 ± 0.02 | 0.97 ± 0.00 | 0.1432 ± 0.0006 | 0.0783 ± 0.0007 | 0.9588 ± 0.0003 | -0.0035 ± 0.0014 | 0.9316 ± 0.0023 |
| H-CNN | 3 | 4.88 ± 0.07 | 2.32 ± 0.03 | 0.96 ± 0.00 | -0.52 ± 0.05 | 0.93 ± 0.00 | 0.1957 ± 0.0031 | 0.1185 ± 0.0025 | 0.9163 ± 0.0032 | -0.0163 ± 0.0086 | 0.8172 ± 0.0125 |
| DNN-H | 3 | 5.14 ± 0.04 | 2.92 ± 0.09 | 0.96 ± 0.00 | -0.17 ± 0.15 | 0.91 ± 0.02 | 0.2611 ± 0.0012 | 0.1810 ± 0.0016 | 0.8432 ± 0.0041 | -0.0111 ± 0.0022 | 0.7151 ± 0.0181 |
| NLLS-ALL | 1 | 8.76 | 3.67 | 0.89 | 1.21 | 0.98 | 0.4735 | 0.2993 | 0.6750 | -0.0355 | 0.9079 |
| Published H-CNN PT-A | 1 | 76.59 | 70.59 | 0.09 | 66.08 | 0.91 | 0.9325 | 0.8687 | 0.1838 | 0.8593 | 0.3818 |
| Published H-CNN PT-B | 1 | 22.28 | 15.76 | 0.55 | 13.44 | 0.97 | 0.4429 | 0.3396 | 0.6861 | -0.1408 | 0.8357 |
| Published H-CNN PT-C | 1 | 34.94 | 32.10 | 0.11 | -32.10 | 0.24 | 0.5282 | 0.4307 | 0.3519 | 0.3525 | 0.2953 |
| Published H-CNN PT-A-cal | 1 | 16.48 | 11.05 | 0.24 | -1.00 | 0.14 | 0.3476 | 0.2488 | 0.6986 | -0.0133 | 0.5459 |
| Published H-CNN PT-B-cal | 1 | 12.91 | 9.27 | 0.68 | -0.57 | 0.55 | 0.3541 | 0.2706 | 0.6917 | -0.0128 | 0.5486 |
| Published H-CNN PT-C-cal | 1 | 8.57 | 5.83 | 0.88 | -0.28 | 0.82 | 0.3767 | 0.2657 | 0.6360 | 0.0013 | 0.4834 |

Fixed voxel subset (PREREG 4.4; the only voxels on which Bayes is compared), final_main:

| Model | CBF RMSE (all) | CBF RMSE (GM) | CBF RMSE (WM) | ATT RMSE (all) | ATT RMSE (GM) | ATT RMSE (WM) |
|---|---|---|---|---|---|---|
| KIRA-NB-min | 4.10 ± 0.00 | 4.04 ± 0.01 | 4.16 ± 0.01 | 0.1323 ± 0.0004 | 0.1322 ± 0.0004 | 0.1324 ± 0.0005 |
| H-CNN | 4.58 ± 0.08 | 4.70 ± 0.07 | 4.46 ± 0.08 | 0.1869 ± 0.0035 | 0.1862 ± 0.0038 | 0.1875 ± 0.0033 |
| DNN-H | 5.01 ± 0.08 | 4.92 ± 0.04 | 5.09 ± 0.16 | 0.2551 ± 0.0010 | 0.2396 ± 0.0012 | 0.2680 ± 0.0010 |
| NLLS-ALL | 8.96 | 6.32 | 10.76 | 0.4821 | 0.4435 | 0.5137 |
| Published H-CNN PT-A | 75.95 | 89.62 | 61.43 | 0.9428 | 0.9823 | 0.9065 |
| Published H-CNN PT-B | 20.26 | 24.64 | 15.39 | 0.4411 | 0.3758 | 0.4915 |
| Published H-CNN PT-C | 35.25 | 41.95 | 28.06 | 0.5342 | 0.5899 | 0.4797 |
| Published H-CNN PT-A-cal | 16.11 | 19.04 | 13.00 | 0.3458 | 0.3107 | 0.3740 |
| Published H-CNN PT-B-cal | 12.25 | 14.26 | 10.16 | 0.3529 | 0.3358 | 0.3674 |
| Published H-CNN PT-C-cal | 8.60 | 7.65 | 9.36 | 0.3741 | 0.3445 | 0.3983 |
| Bayes (posterior mean) | 4.61 | 4.58 | 4.64 | 0.2448 | 0.2311 | 0.2562 |

### B. Per SNR and noise-free


**CBF RMSE (mL/100 g/min)**

| Model | final_main SNR 3 | 5 | 10 | 15 | 20 | 30 | final_snr noise-free | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 7.65 | 5.21 | 2.69 | 2.28 | 1.72 | 1.56 | 0.74 | 3.09 | 1.76 | 1.32 | 1.12 | 1.00 |
| H-CNN | 6.69 | 5.29 | 3.06 | 3.91 | 3.53 | 4.26 | 2.73 | 3.83 | 3.09 | 2.91 | 2.84 | 2.80 |
| DNN-H | 8.87 | 6.26 | 3.42 | 3.09 | 2.55 | 2.44 | 1.60 | 4.15 | 2.61 | 2.12 | 1.92 | 1.81 |
| NLLS-ALL | 18.45 | 10.41 | 4.17 | 2.91 | 2.22 | 1.47 | 0.36 | 5.02 | 2.47 | 1.66 | 1.27 | 1.03 |
| Published H-CNN PT-A | 76.60 | 75.81 | 74.46 | 76.19 | 77.61 | 74.64 | 72.75 | 73.14 | 72.87 | 72.80 | 72.78 | 72.77 |
| Published H-CNN PT-B | 23.45 | 20.24 | 17.84 | 20.51 | 19.92 | 19.03 | 18.13 | 19.00 | 18.34 | 18.22 | 18.18 | 18.16 |
| Published H-CNN PT-C | 35.25 | 35.47 | 35.68 | 35.30 | 33.92 | 36.44 | 37.36 | 37.37 | 37.36 | 37.36 | 37.36 | 37.36 |
| Published H-CNN PT-A-cal | 15.93 | 16.45 | 14.45 | 16.48 | 15.67 | 18.13 | 17.13 | 17.34 | 17.19 | 17.16 | 17.15 | 17.14 |
| Published H-CNN PT-B-cal | 13.78 | 11.95 | 11.63 | 12.72 | 10.93 | 12.53 | 12.11 | 12.51 | 12.22 | 12.16 | 12.14 | 12.13 |
| Published H-CNN PT-C-cal | 13.04 | 9.52 | 6.60 | 7.08 | 6.63 | 6.87 | 6.27 | 7.46 | 6.60 | 6.41 | 6.35 | 6.32 |

**ATT RMSE (s)**

| Model | final_main SNR 3 | 5 | 10 | 15 | 20 | 30 | final_snr noise-free | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 0.1768 | 0.1484 | 0.1064 | 0.1266 | 0.1085 | 0.1242 | 0.0835 | 0.1189 | 0.1008 | 0.0941 | 0.0907 | 0.0888 |
| H-CNN | 0.2407 | 0.2050 | 0.1503 | 0.1820 | 0.1595 | 0.1822 | 0.1376 | 0.1669 | 0.1481 | 0.1430 | 0.1409 | 0.1399 |
| DNN-H | 0.3673 | 0.3151 | 0.2242 | 0.2141 | 0.1765 | 0.1773 | 0.1288 | 0.2446 | 0.1789 | 0.1557 | 0.1452 | 0.1398 |
| NLLS-ALL | 0.7455 | 0.5887 | 0.4099 | 0.3630 | 0.3106 | 0.3081 | 0.1832 | 0.4074 | 0.3055 | 0.2681 | 0.2476 | 0.2349 |
| Published H-CNN PT-A | 1.0066 | 0.9442 | 0.9217 | 0.9397 | 0.8999 | 0.9414 | 0.8580 | 0.8639 | 0.8594 | 0.8585 | 0.8582 | 0.8581 |
| Published H-CNN PT-B | 0.5855 | 0.4883 | 0.4020 | 0.3890 | 0.3754 | 0.3633 | 0.3510 | 0.4222 | 0.3763 | 0.3633 | 0.3580 | 0.3554 |
| Published H-CNN PT-C | 0.6088 | 0.5419 | 0.5030 | 0.5313 | 0.4868 | 0.5318 | 0.4658 | 0.4805 | 0.4697 | 0.4675 | 0.4668 | 0.4664 |
| Published H-CNN PT-A-cal | 0.4998 | 0.3962 | 0.2854 | 0.2894 | 0.2641 | 0.2840 | 0.2472 | 0.3149 | 0.2685 | 0.2569 | 0.2526 | 0.2505 |
| Published H-CNN PT-B-cal | 0.4542 | 0.3810 | 0.3147 | 0.3226 | 0.3037 | 0.3208 | 0.2840 | 0.3322 | 0.3007 | 0.2920 | 0.2885 | 0.2868 |
| Published H-CNN PT-C-cal | 0.5257 | 0.4189 | 0.3115 | 0.3320 | 0.2965 | 0.3161 | 0.2888 | 0.3423 | 0.3043 | 0.2960 | 0.2929 | 0.2915 |

### C. Strata (final_main)


**CBF RMSE (mL/100 g/min), final_main**

| Model | GM | WM | edge | interior | ATT band A | ATT band B | ATT band C | lesion-free | stenosis | infarct | hyperperfusion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 4.11 | 4.23 | 4.53 | 4.02 | 3.70 | 3.83 | 7.95 | 3.78 | 4.28 | 6.36 | 3.96 |
| H-CNN | 4.70 | 4.57 | 4.95 | 4.50 | 3.22 | 3.32 | 13.37 | 3.23 | 5.17 | 7.24 | 6.54 |
| DNN-H | 4.95 | 5.14 | 5.47 | 4.86 | 4.19 | 4.66 | 10.22 | 4.48 | 5.55 | 8.80 | 6.14 |
| NLLS-ALL | 6.54 | 10.81 | 10.46 | 8.39 | 7.03 | 8.81 | 17.45 | 8.28 | 14.03 | 18.19 | 9.81 |
| Published H-CNN PT-A | 89.43 | 61.43 | 75.55 | 76.06 | 78.86 | 75.54 | 60.78 | 76.63 | 66.56 | 24.63 | 87.30 |
| Published H-CNN PT-B | 24.56 | 15.48 | 20.75 | 20.06 | 21.84 | 18.30 | 26.86 | 19.34 | 26.03 | 10.34 | 30.69 |
| Published H-CNN PT-C | 41.92 | 28.24 | 35.15 | 35.43 | 38.83 | 33.39 | 31.75 | 35.10 | 22.92 | 14.71 | 58.78 |
| Published H-CNN PT-A-cal | 19.04 | 13.24 | 16.24 | 16.23 | 17.34 | 14.21 | 24.68 | 13.32 | 16.41 | 24.38 | 50.18 |
| Published H-CNN PT-B-cal | 14.23 | 10.29 | 12.58 | 12.18 | 12.77 | 11.14 | 18.20 | 10.99 | 14.66 | 12.31 | 22.05 |
| Published H-CNN PT-C-cal | 7.72 | 9.41 | 9.18 | 8.42 | 7.35 | 7.81 | 17.81 | 7.52 | 13.82 | 14.59 | 8.99 |

**ATT RMSE (s), final_main**

| Model | GM | WM | edge | interior | ATT band A | ATT band B | ATT band C | lesion-free | stenosis | infarct | hyperperfusion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 0.1347 | 0.1339 | 0.1424 | 0.1307 | 0.1877 | 0.0762 | 0.1774 | 0.1094 | 0.1389 | 0.5449 | 0.1077 |
| H-CNN | 0.1891 | 0.1895 | 0.2024 | 0.1835 | 0.2279 | 0.1133 | 0.3901 | 0.1543 | 0.2415 | 0.3423 | 0.1830 |
| DNN-H | 0.2407 | 0.2687 | 0.2705 | 0.2494 | 0.3030 | 0.1978 | 0.3930 | 0.2390 | 0.3246 | 0.6688 | 0.2363 |
| NLLS-ALL | 0.4449 | 0.5140 | 0.4988 | 0.4757 | 0.5743 | 0.4071 | 0.5419 | 0.4790 | 0.4873 | 1.1277 | 0.4014 |
| Published H-CNN PT-A | 0.9838 | 0.9055 | 0.9298 | 0.9489 | 1.2259 | 0.7638 | 0.4406 | 0.9692 | 0.5399 | 1.1304 | 0.8407 |
| Published H-CNN PT-B | 0.3759 | 0.4927 | 0.4631 | 0.4322 | 0.3408 | 0.4846 | 0.5302 | 0.4324 | 0.5058 | 0.9932 | 0.3721 |
| Published H-CNN PT-C | 0.5918 | 0.4804 | 0.5325 | 0.5372 | 0.7663 | 0.3169 | 0.5274 | 0.5340 | 0.4429 | 0.6369 | 0.5168 |
| Published H-CNN PT-A-cal | 0.3122 | 0.3766 | 0.3698 | 0.3380 | 0.3884 | 0.2812 | 0.5747 | 0.3202 | 0.4966 | 0.8806 | 0.3145 |
| Published H-CNN PT-B-cal | 0.3370 | 0.3685 | 0.3692 | 0.3474 | 0.4047 | 0.3013 | 0.4691 | 0.3389 | 0.4210 | 0.7334 | 0.3095 |
| Published H-CNN PT-C-cal | 0.3475 | 0.4006 | 0.3978 | 0.3671 | 0.4239 | 0.2897 | 0.6705 | 0.3405 | 0.5718 | 0.7024 | 0.3378 |

### D. Shift / OOD (final_shift, final_ood; learned models and NLLS)


final_shift:

| Model | n runs | CBF RMSE | CBF MAE | CBF CCC | CBF bias | CBF slope | ATT RMSE | ATT MAE | ATT CCC | ATT bias | ATT slope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 3 | 30.01 ± 0.16 | 21.51 ± 0.15 | 0.44 ± 0.00 | 20.31 ± 0.18 | 1.20 ± 0.00 | 0.6581 ± 0.0089 | 0.5391 ± 0.0075 | 0.3008 ± 0.0081 | 0.2388 ± 0.0077 | 0.4273 ± 0.0054 |
| H-CNN | 3 | 25.44 ± 0.56 | 18.64 ± 0.52 | 0.48 ± 0.01 | 17.31 ± 0.59 | 1.02 ± 0.03 | 0.6335 ± 0.0099 | 0.5148 ± 0.0063 | 0.2872 ± 0.0110 | 0.2035 ± 0.0192 | 0.3708 ± 0.0107 |
| DNN-H | 3 | 24.41 ± 0.69 | 17.23 ± 0.30 | 0.51 ± 0.01 | 15.34 ± 0.33 | 1.03 ± 0.02 | 0.5362 ± 0.0030 | 0.4251 ± 0.0023 | 0.3577 ± 0.0048 | 0.1179 ± 0.0052 | 0.3672 ± 0.0116 |
| NLLS-ALL | 1 | 33.30 | 24.13 | 0.39 | 22.88 | 1.21 | 0.8516 | 0.6962 | 0.1922 | 0.1570 | 0.3959 |

final_ood:

| Model | n runs | CBF RMSE | CBF MAE | CBF CCC | CBF bias | CBF slope | ATT RMSE | ATT MAE | ATT CCC | ATT bias | ATT slope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 3 | 7.04 ± 0.01 | 3.91 ± 0.00 | 0.93 ± 0.00 | -0.56 ± 0.02 | 0.94 ± 0.00 | 0.2075 ± 0.0004 | 0.1113 ± 0.0012 | 0.9272 ± 0.0004 | 0.0103 ± 0.0021 | 0.8466 ± 0.0033 |
| H-CNN | 3 | 6.82 ± 0.02 | 3.57 ± 0.03 | 0.93 ± 0.00 | -0.80 ± 0.01 | 0.89 ± 0.00 | 0.2722 ± 0.0019 | 0.1615 ± 0.0020 | 0.8623 ± 0.0022 | -0.0006 ± 0.0070 | 0.7159 ± 0.0055 |
| DNN-H | 3 | 8.33 ± 0.15 | 4.77 ± 0.12 | 0.90 ± 0.01 | 0.02 ± 0.34 | 0.85 ± 0.02 | 0.3575 ± 0.0016 | 0.2488 ± 0.0011 | 0.7488 ± 0.0060 | 0.0204 ± 0.0048 | 0.5880 ± 0.0151 |
| NLLS-ALL | 1 | 19.30 | 7.84 | 0.65 | 3.96 | 0.98 | 0.6265 | 0.4157 | 0.5671 | -0.0103 | 0.7934 |

### E. Verdicts (final_main RMSE; Bayes rows on the voxel subset; exploratory, unadjusted)

| A | B | Target | A RMSE | B RMSE | Δ (A − B) [95 % CI] | Verdict | Set |
|---|---|---|---|---|---|---|---|
| KIRA-NB-min | H-CNN | CBF | 4.176 | 4.636 | -0.460 [-0.789, -0.126] | better | final_main |
| KIRA-NB-min | H-CNN | ATT | 0.1343 | 0.1893 | -0.0550 [-0.0592, -0.0508] | better | final_main |
| KIRA-NB-min | DNN-H | CBF | 4.176 | 5.050 | -0.874 [-0.952, -0.797] | better | final_main |
| KIRA-NB-min | DNN-H | ATT | 0.1343 | 0.2559 | -0.1216 [-0.1323, -0.1109] | better | final_main |
| H-CNN | DNN-H | CBF | 4.636 | 5.050 | -0.414 [-0.731, -0.098] | better | final_main |
| H-CNN | DNN-H | ATT | 0.1893 | 0.2559 | -0.0666 [-0.0772, -0.0558] | better | final_main |
| KIRA-NB-min | NLLS-ALL | CBF | 4.176 | 9.056 | -4.880 [-5.643, -4.098] | better | final_main |
| KIRA-NB-min | NLLS-ALL | ATT | 0.1343 | 0.4827 | -0.3484 [-0.3719, -0.3258] | better | final_main |
| H-CNN | NLLS-ALL | CBF | 4.636 | 9.056 | -4.420 [-5.373, -3.432] | better | final_main |
| H-CNN | NLLS-ALL | ATT | 0.1893 | 0.4827 | -0.2934 [-0.3163, -0.2711] | better | final_main |
| DNN-H | NLLS-ALL | CBF | 5.050 | 9.056 | -4.006 [-4.727, -3.247] | better | final_main |
| DNN-H | NLLS-ALL | ATT | 0.2559 | 0.4827 | -0.2268 [-0.2422, -0.2119] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-A | CBF | 4.176 | 75.908 | -71.732 [-72.993, -70.455] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-A | ATT | 0.1343 | 0.9432 | -0.8089 [-0.8275, -0.7910] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-B | CBF | 4.176 | 20.268 | -16.092 [-17.323, -14.893] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-B | ATT | 0.1343 | 0.4416 | -0.3073 [-0.3218, -0.2926] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-C | CBF | 4.176 | 35.346 | -31.170 [-31.973, -30.344] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-C | ATT | 0.1343 | 0.5358 | -0.4015 [-0.4176, -0.3870] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-A-cal | CBF | 4.176 | 16.231 | -12.054 [-13.069, -11.021] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-A-cal | ATT | 0.1343 | 0.3478 | -0.2135 [-0.2283, -0.1987] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-B-cal | CBF | 4.176 | 12.301 | -8.125 [-8.820, -7.427] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-B-cal | ATT | 0.1343 | 0.3540 | -0.2197 [-0.2302, -0.2090] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-C-cal | CBF | 4.176 | 8.653 | -4.477 [-4.732, -4.192] | better | final_main |
| KIRA-NB-min | Published H-CNN PT-C-cal | ATT | 0.1343 | 0.3765 | -0.2422 [-0.2577, -0.2268] | better | final_main |
| H-CNN | Published H-CNN PT-A | CBF | 4.636 | 75.908 | -71.272 [-72.558, -69.934] | better | final_main |
| H-CNN | Published H-CNN PT-A | ATT | 0.1893 | 0.9432 | -0.7539 [-0.7730, -0.7356] | better | final_main |
| H-CNN | Published H-CNN PT-B | CBF | 4.636 | 20.268 | -15.632 [-16.915, -14.414] | better | final_main |
| H-CNN | Published H-CNN PT-B | ATT | 0.1893 | 0.4416 | -0.2523 [-0.2677, -0.2367] | better | final_main |
| H-CNN | Published H-CNN PT-C | CBF | 4.636 | 35.346 | -30.710 [-31.413, -29.979] | better | final_main |
| H-CNN | Published H-CNN PT-C | ATT | 0.1893 | 0.5358 | -0.3465 [-0.3618, -0.3323] | better | final_main |
| H-CNN | Published H-CNN PT-A-cal | CBF | 4.636 | 16.231 | -11.595 [-12.315, -10.817] | better | final_main |
| H-CNN | Published H-CNN PT-A-cal | ATT | 0.1893 | 0.3478 | -0.1585 [-0.1723, -0.1451] | better | final_main |
| H-CNN | Published H-CNN PT-B-cal | CBF | 4.636 | 12.301 | -7.665 [-8.298, -7.059] | better | final_main |
| H-CNN | Published H-CNN PT-B-cal | ATT | 0.1893 | 0.3540 | -0.1647 [-0.1751, -0.1537] | better | final_main |
| H-CNN | Published H-CNN PT-C-cal | CBF | 4.636 | 8.653 | -4.017 [-4.412, -3.604] | better | final_main |
| H-CNN | Published H-CNN PT-C-cal | ATT | 0.1893 | 0.3765 | -0.1872 [-0.2008, -0.1735] | better | final_main |
| DNN-H | Published H-CNN PT-A | CBF | 5.050 | 75.908 | -70.859 [-72.158, -69.550] | better | final_main |
| DNN-H | Published H-CNN PT-A | ATT | 0.2559 | 0.9432 | -0.6873 [-0.7041, -0.6718] | better | final_main |
| DNN-H | Published H-CNN PT-B | CBF | 5.050 | 20.268 | -15.218 [-16.457, -14.013] | better | final_main |
| DNN-H | Published H-CNN PT-B | ATT | 0.2559 | 0.4416 | -0.1857 [-0.1943, -0.1770] | better | final_main |
| DNN-H | Published H-CNN PT-C | CBF | 5.050 | 35.346 | -30.296 [-31.072, -29.492] | better | final_main |
| DNN-H | Published H-CNN PT-C | ATT | 0.2559 | 0.5358 | -0.2799 [-0.2929, -0.2679] | better | final_main |
| DNN-H | Published H-CNN PT-A-cal | CBF | 5.050 | 16.231 | -11.181 [-12.155, -10.179] | better | final_main |
| DNN-H | Published H-CNN PT-A-cal | ATT | 0.2559 | 0.3478 | -0.0919 [-0.0993, -0.0848] | better | final_main |
| DNN-H | Published H-CNN PT-B-cal | CBF | 5.050 | 12.301 | -7.251 [-7.933, -6.558] | better | final_main |
| DNN-H | Published H-CNN PT-B-cal | ATT | 0.2559 | 0.3540 | -0.0981 [-0.1030, -0.0934] | better | final_main |
| DNN-H | Published H-CNN PT-C-cal | CBF | 5.050 | 8.653 | -3.603 [-3.847, -3.335] | better | final_main |
| DNN-H | Published H-CNN PT-C-cal | ATT | 0.2559 | 0.3765 | -0.1206 [-0.1299, -0.1116] | better | final_main |
| KIRA-NB-min | Bayes | CBF | 4.103 | 4.612 | -0.510 [-0.661, -0.383] | better | final_main_sub |
| KIRA-NB-min | Bayes | ATT | 0.1323 | 0.2448 | -0.1124 [-0.1225, -0.1027] | better | final_main_sub |
| H-CNN | Bayes | CBF | 4.575 | 4.612 | -0.037 [-0.446, +0.364] | inconclusive | final_main_sub |
| H-CNN | Bayes | ATT | 0.1869 | 0.2448 | -0.0578 [-0.0681, -0.0472] | better | final_main_sub |
| DNN-H | Bayes | CBF | 5.012 | 4.612 | +0.399 [+0.276, +0.522] | worse | final_main_sub |
| DNN-H | Bayes | ATT | 0.2551 | 0.2448 | +0.0104 [+0.0086, +0.0121] | worse | final_main_sub |

Figure: figures/rmse_vs_snr_ALL.png

