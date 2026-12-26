# S2 screening (validation only; PREREG Amendment 2)

> **KIRA-σ (lite2d_3 family, C1b sigma floor): set aside (Amendment 6).** Its entries below are kept on record unchanged; KIRA-σ is not compared or claimed in the final study (PREREG Amendment 6).

## C1b sigma floor (KIRA-σ, inference only): **KEPT**

| Seed | noise-free ATT SD ratio on / off | physics recovery max |rel err| on / off | noise-free CBF RMSE on / off | noise-free ATT RMSE on / off |
|---|---|---|---|---|
| lite2d_3 | 0.970 / 0.301 | 0.79 % / 7.87 % | 1.103 / 17.947 | 0.0885 / 0.3765 |
| lite2d_3_s2 | 0.977 / 0.339 | 0.65 % / 11.00 % | 0.832 / 8.437 | 0.0857 / 0.4792 |
| lite2d_3_s3 | 0.972 / 0.204 | 1.17 % / 8.34 % | 1.078 / 8.337 | 0.0896 / 0.7005 |
| lite2d_3_e20 (reported) | 0.990 | 0.59 % | 0.561 | 0.0844 |

3-seed mean RMSE off → on (rule iii: each ≤ +1 %): val|cbf 4.58 → 4.581 (+0.02 %); val|att 0.1735 → 0.1734 (-0.05 %); 3|cbf 8.047 → 8.047 (+0.00 %); 3|att 0.1874 → 0.1874 (-0.00 %); 5|cbf 5.756 → 5.756 (+0.00 %); 5|att 0.1531 → 0.1531 (-0.00 %); 10|cbf 3.407 → 3.407 (+0.00 %); 10|att 0.1216 → 0.1216 (-0.02 %); 15|cbf 2.474 → 2.474 (+0.02 %); 15|att 0.1095 → 0.1094 (-0.04 %); 20|cbf 1.988 → 1.989 (+0.04 %); 20|att 0.1031 → 0.1031 (-0.07 %); 30|cbf 1.513 → 1.515 (+0.10 %); 30|att 0.09696 → 0.09671 (-0.26 %)

Conditions: (i) True, (ii) True, (iii) True.

## C2 (kira_nb_c2_s1): **not kept**

Targeted val_shift CBF RMSE: 37.5492 vs baseline 40.9180 (improvement +3.3688; needed > 0.2302). Guard: val CBF RMSE 5.0621 (≤ 5.0206), val ATT RMSE 0.18771 (≤ 0.18085).

## C3 (kira_nb_c3_s1): **KEPT**

Targeted val_snr SNR 3 CBF RMSE: 9.3156 vs baseline 9.4195 (improvement +0.1040; needed > 0.0098). Guard: val CBF RMSE 4.9900 (≤ 5.0206), val ATT RMSE 0.17882 (≤ 0.18085).

## Per-SNR and per-band validation RMSE (Amendment 1 D)

| Run | SNR noise_free CBF | SNR 3 CBF | SNR 5 CBF | SNR 10 CBF | SNR 15 CBF | SNR 20 CBF | SNR 30 CBF | SNR noise_free ATT | SNR 3 ATT | SNR 5 ATT | SNR 10 ATT | SNR 15 ATT | SNR 20 ATT | SNR 30 ATT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lite2d_nb_3 | 1.036 | 9.420 | 6.331 | 3.536 | 2.542 | 2.051 | 1.587 | 0.0884 | 0.1967 | 0.1596 | 0.1237 | 0.1110 | 0.1049 | 0.0983 |
| kira_nb_c2_s1 | 1.228 | 9.455 | 6.375 | 3.617 | 2.632 | 2.151 | 1.710 | 0.0928 | 0.2025 | 0.1644 | 0.1294 | 0.1152 | 0.1079 | 0.1009 |
| kira_nb_c3_s1 | 1.150 | 9.316 | 6.295 | 3.550 | 2.574 | 2.097 | 1.655 | 0.0896 | 0.1929 | 0.1576 | 0.1244 | 0.1123 | 0.1062 | 0.0998 |

| Run | val CBF | val ATT | band A CBF / ATT | band B CBF / ATT | band C CBF / ATT | val_shift CBF / ATT | val_ood CBF / ATT |
|---|---|---|---|---|---|---|---|
| lite2d_nb_3 | 4.971 | 0.1791 | 3.018 / 0.2343 | 4.179 / 0.1009 | 11.353 / 0.2575 | 40.92 / 0.714 | 9.18 / 0.266 |
| kira_nb_c2_s1 | 5.062 | 0.1877 | 2.989 / 0.2426 | 4.239 / 0.1081 | 11.686 / 0.2756 | 37.55 / 0.663 | 9.31 / 0.277 |
| kira_nb_c3_s1 | 4.990 | 0.1788 | 3.019 / 0.2363 | 4.181 / 0.1016 | 11.438 / 0.2465 | 40.75 / 0.715 | 9.07 / 0.263 |
