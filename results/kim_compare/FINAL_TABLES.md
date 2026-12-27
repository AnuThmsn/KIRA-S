# Final test (single evaluation of the frozen final models)

Families: KIRA-NB-min = kira_nbmin_f20_s1, kira_nbmin_f20_s2, kira_nbmin_f20_s3; KIRA-NB = kira_nb_f20_s1, kira_nb_f20_s2, kira_nb_f20_s3; Kim = kim_f20_s1, kim_f20_s2, kim_f20_s3; Kim-long = kim_long_s1. Primary comparator: Kim.
H-CNN (Kim et al. 2023), unmodified architecture re-implemented from the official code; KIRA additionally uses tissue-fraction maps as input.
Fixed, equal training budget (20 epochs, 89,920 slabs, early stopping allowed after 56,250).

Set aside (not compared, not claimed): KIRA-σ (PREREG Amendment 6).

Labels: Kim = H-CNN (Kim et al. 2023), unmodified architecture re-implemented from the official code; Kim-long = H-CNN, 40-epoch budget (sensitivity row, 1 seed); KIRA-NB-pvU = KIRA-NB with uniform tissue fractions (1/3 each; lower bound without segmentation); KIRA-NB-min = KIRA-NB-min: KIRA-NB without the separate CBF stream (33,772 parameters; primary model, Amendment 7); KIRA-NB = KIRA-NB (full model, 36,044 parameters; secondary row); KIRA-NB-min-pvU = KIRA-NB-min with uniform tissue fractions (1/3 each; lower bound without segmentation).

## Table 1. final_main (300 patches), 3-seed mean ± SD

| Model | CBF RMSE | CBF MAE | CBF CCC | CBF bias | ATT RMSE (s) | ATT MAE | ATT CCC | ATT bias | params | train min/epoch | ms/volume fp32 / AMP | uncertainty |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 4.693 ± 0.017 | 2.749 ± 0.006 | 0.9650 ± 0.0003 | -0.21 ± 0.03 | 0.1379 ± 0.0017 | 0.0787 ± 0.0011 | 0.9589 ± 0.0008 | -0.002 ± 0.002 | 33772 | 5.99 | 50.1 / 72.0 | yes |
| KIRA-NB | 4.698 ± 0.014 | 2.751 ± 0.002 | 0.9649 ± 0.0002 | -0.23 ± 0.02 | 0.1383 ± 0.0010 | 0.0793 ± 0.0013 | 0.9587 ± 0.0004 | -0.003 ± 0.006 | 36044 | 5.79 | 51.7 / 74.5 | yes |
| Kim | 5.012 ± 0.047 | 2.593 ± 0.021 | 0.9580 ± 0.0009 | -0.26 ± 0.33 | 0.1964 ± 0.0026 | 0.1220 ± 0.0018 | 0.9091 ± 0.0025 | -0.007 ± 0.008 | 14132 | 3.13 | 5.3 / 5.3 | no |
| Kim-long | 4.966 ± 0.000 | 2.537 ± 0.000 | 0.9586 ± 0.0000 | -0.38 ± 0.00 | 0.1927 ± 0.0000 | 0.1201 ± 0.0000 | 0.9128 ± 0.0000 | -0.011 ± 0.000 | 14132 | 3.29 | 5.3 / 5.4 | no |

## Table 2. Verdicts (primary family of 2, Holm-corrected)

| Comparison | Target | Δ RMSE [95 % CI] | p (raw) | p (Holm) | Verdict | 'Improves on H-CNN' allowed |
|---|---|---|---|---|---|---|
| KIRA-NB-min vs Kim | CBF | -0.319 [-0.665, +0.030] | 0.0910 | 0.0910 | inconclusive | no |
| KIRA-NB-min vs Kim | ATT | -0.0585 [-0.0634, -0.0534] | 0.0010 | 0.0020 | better | yes |

Secondary comparisons (not in the Holm family):

| Comparison | Target | Δ RMSE [95 % CI] | p (raw) | Verdict |
|---|---|---|---|---|
| KIRA-NB vs Kim | CBF | -0.313 [-0.658, +0.035] | 0.0950 | inconclusive |
| KIRA-NB vs Kim | ATT | -0.0581 [-0.0631, -0.0530] | 0.0010 | better |
| Kim-long vs Kim | CBF | -0.045 [-0.073, -0.014] | 0.0060 | better |
| Kim-long vs Kim | ATT | -0.0037 [-0.0056, -0.0015] | 0.0010 | better |
| KIRA-NB-min-pvU vs Kim | CBF | -0.183 [-0.539, +0.170] | 0.3588 | inconclusive |
| KIRA-NB-min-pvU vs Kim | ATT | -0.0420 [-0.0477, -0.0360] | 0.0010 | better |

## Table 3a. Per SNR

| Comparison | Row | Target | KIRA | Kim | Δ [95 % CI] | Verdict |
|---|---|---|---|---|---|---|
| KIRA-NB-min vs Kim | final_main SNR 3 | CBF | 8.578 | 7.258 | +1.320 [+0.802, +1.881] | worse |
| KIRA-NB-min vs Kim | final_main SNR 3 | ATT | 0.1820 | 0.2472 | -0.0652 [-0.0734, -0.0566] | better |
| KIRA-NB-min vs Kim | final_main SNR 5 | CBF | 5.889 | 5.773 | +0.117 [-0.488, +0.740] | inconclusive |
| KIRA-NB-min vs Kim | final_main SNR 5 | ATT | 0.1542 | 0.2109 | -0.0567 [-0.0657, -0.0488] | better |
| KIRA-NB-min vs Kim | final_main SNR 10 | CBF | 3.063 | 3.370 | -0.307 [-0.955, +0.235] | inconclusive |
| KIRA-NB-min vs Kim | final_main SNR 10 | ATT | 0.1097 | 0.1541 | -0.0444 [-0.0542, -0.0359] | better |
| KIRA-NB-min vs Kim | final_main SNR 15 | CBF | 2.550 | 4.203 | -1.652 [-2.433, -0.745] | better |
| KIRA-NB-min vs Kim | final_main SNR 15 | ATT | 0.1302 | 0.1895 | -0.0593 [-0.0716, -0.0467] | better |
| KIRA-NB-min vs Kim | final_main SNR 20 | CBF | 1.910 | 3.708 | -1.798 [-2.665, -0.741] | better |
| KIRA-NB-min vs Kim | final_main SNR 20 | ATT | 0.1103 | 0.1674 | -0.0572 [-0.0714, -0.0419] | better |
| KIRA-NB-min vs Kim | final_main SNR 30 | CBF | 1.713 | 4.580 | -2.867 [-3.848, -1.752] | better |
| KIRA-NB-min vs Kim | final_main SNR 30 | ATT | 0.1257 | 0.1931 | -0.0674 [-0.0829, -0.0521] | better |
| KIRA-NB-min vs Kim | final_snr noise_free | CBF | 0.785 | 2.920 | -2.135 [-3.291, -0.746] | better |
| KIRA-NB-min vs Kim | final_snr noise_free | ATT | 0.0832 | 0.1441 | -0.0609 [-0.0784, -0.0407] | better |
| KIRA-NB-min vs Kim | final_snr 10 | CBF | 3.515 | 4.141 | -0.626 [-1.501, +0.238] | inconclusive |
| KIRA-NB-min vs Kim | final_snr 10 | ATT | 0.1220 | 0.1711 | -0.0491 [-0.0615, -0.0385] | better |
| KIRA-NB-min vs Kim | final_snr 20 | CBF | 1.989 | 3.314 | -1.326 [-2.419, -0.156] | better |
| KIRA-NB-min vs Kim | final_snr 20 | ATT | 0.1027 | 0.1535 | -0.0509 [-0.0630, -0.0377] | better |
| KIRA-NB-min vs Kim | final_snr 30 | CBF | 1.479 | 3.110 | -1.631 [-2.789, -0.333] | better |
| KIRA-NB-min vs Kim | final_snr 30 | ATT | 0.0953 | 0.1489 | -0.0536 [-0.0670, -0.0385] | better |
| KIRA-NB-min vs Kim | final_snr 40 | CBF | 1.238 | 3.031 | -1.793 [-2.963, -0.436] | better |
| KIRA-NB-min vs Kim | final_snr 40 | ATT | 0.0915 | 0.1470 | -0.0555 [-0.0694, -0.0395] | better |
| KIRA-NB-min vs Kim | final_snr 50 | CBF | 1.103 | 2.993 | -1.889 [-3.055, -0.508] | better |
| KIRA-NB-min vs Kim | final_snr 50 | ATT | 0.0892 | 0.1460 | -0.0568 [-0.0715, -0.0401] | better |

## Table 3b. Strata (final_main)

| Comparison | Row | Target | KIRA | Kim | Δ [95 % CI] | Verdict |
|---|---|---|---|---|---|---|
| KIRA-NB-min vs Kim | gm | CBF | 4.596 | 5.030 | -0.434 [-0.790, -0.081] | better |
| KIRA-NB-min vs Kim | gm | ATT | 0.1376 | 0.1956 | -0.0580 [-0.0628, -0.0530] | better |
| KIRA-NB-min vs Kim | wm | CBF | 4.777 | 4.995 | -0.218 [-0.574, +0.143] | inconclusive |
| KIRA-NB-min vs Kim | wm | ATT | 0.1382 | 0.1971 | -0.0589 [-0.0649, -0.0527] | better |
| KIRA-NB-min vs Kim | edge | CBF | 5.106 | 5.369 | -0.263 [-0.597, +0.070] | inconclusive |
| KIRA-NB-min vs Kim | edge | ATT | 0.1464 | 0.2096 | -0.0632 [-0.0682, -0.0580] | better |
| KIRA-NB-min vs Kim | interior | CBF | 4.505 | 4.852 | -0.347 [-0.706, +0.015] | inconclusive |
| KIRA-NB-min vs Kim | interior | ATT | 0.1342 | 0.1905 | -0.0563 [-0.0614, -0.0511] | better |
| KIRA-NB-min vs Kim | bandA | CBF | 4.087 | 3.497 | +0.590 [+0.447, +0.730] | worse |
| KIRA-NB-min vs Kim | bandA | ATT | 0.1915 | 0.2337 | -0.0422 [-0.0489, -0.0348] | better |
| KIRA-NB-min vs Kim | bandB | CBF | 4.411 | 3.765 | +0.646 [+0.514, +0.780] | worse |
| KIRA-NB-min vs Kim | bandB | ATT | 0.0792 | 0.1186 | -0.0394 [-0.0435, -0.0353] | better |
| KIRA-NB-min vs Kim | bandC | CBF | 8.667 | 14.018 | -5.351 [-6.818, -3.854] | better |
| KIRA-NB-min vs Kim | bandC | ATT | 0.1860 | 0.4111 | -0.2252 [-0.2576, -0.1932] | better |
| KIRA-NB-min vs Kim | les_stenosis | CBF | 4.969 | 5.605 | -0.636 [-1.499, +0.278] | inconclusive |
| KIRA-NB-min vs Kim | les_stenosis | ATT | 0.1473 | 0.2491 | -0.1018 [-0.1252, -0.0806] | better |
| KIRA-NB-min vs Kim | les_infarct | CBF | 7.521 | 8.097 | -0.576 [-1.685, +0.606] | inconclusive |
| KIRA-NB-min vs Kim | les_infarct | ATT | 0.5997 | 0.3750 | +0.2247 [+0.1727, +0.2801] | worse |
| KIRA-NB-min vs Kim | les_hyper | CBF | 4.519 | 7.162 | -2.643 [-5.193, -0.505] | better |
| KIRA-NB-min vs Kim | les_hyper | ATT | 0.1086 | 0.1858 | -0.0772 [-0.1004, -0.0587] | better |
| KIRA-NB-min vs Kim | les_independent | CBF | 12.299 | 21.317 | -9.019 [-11.222, -7.329] | better |
| KIRA-NB-min vs Kim | les_independent | ATT | 0.4919 | 0.6623 | -0.1703 [-0.1908, -0.1473] | better |
| KIRA-NB-min vs Kim | les_none | CBF | 4.258 | 3.563 | +0.695 [+0.577, +0.821] | worse |
| KIRA-NB-min vs Kim | les_none | ATT | 0.1114 | 0.1584 | -0.0470 [-0.0501, -0.0436] | better |

## Table 3c. final_shift / final_ood

| Comparison | Row | Target | KIRA | Kim | Δ [95 % CI] | Verdict |
|---|---|---|---|---|---|---|
| KIRA-NB-min vs Kim | final_shift | CBF | 31.830 | 25.426 | +6.404 [+4.458, +8.491] | worse |
| KIRA-NB-min vs Kim | final_shift | ATT | 0.6601 | 0.6076 | +0.0526 [+0.0385, +0.0658] | worse |
| KIRA-NB-min vs Kim | final_ood | CBF | 7.772 | 7.277 | +0.495 [-0.061, +1.031] | inconclusive |
| KIRA-NB-min vs Kim | final_ood | ATT | 0.2133 | 0.2785 | -0.0651 [-0.0791, -0.0538] | better |

## Degradation ratios (RMSE_set / RMSE_final_main, family mean) and secondary metrics

| Model | shift CBF | shift ATT | ood CBF | ood ATT | CBF slope / SD ratio | ATT slope / SD ratio | calibration CBF cov68/95, z SD | calibration ATT cov68/95, z SD |
|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min | 6.78 | 4.79 | 1.66 | 1.55 | 0.980 / 1.015 | 0.927 / 0.966 | 0.71/0.95, 0.99 | 0.74/0.96, 0.96 |
| KIRA-NB | 6.74 | 4.75 | 1.66 | 1.55 | 0.979 / 1.015 | 0.927 / 0.966 | 0.71/0.95, 0.99 | 0.74/0.96, 0.96 |
| Kim | 5.07 | 3.09 | 1.45 | 1.42 | 0.924 / 0.963 | 0.806 / 0.879 | — | — |
| Kim-long | 5.28 | 3.19 | 1.46 | 1.45 | 0.921 / 0.960 | 0.811 / 0.882 | — | — |
