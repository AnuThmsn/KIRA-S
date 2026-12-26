# S2 screening (validation only; PREREG Amendment 2)

## C1b sigma floor (KIRA-σ, inference only): **KEPT**

| Seed | noise-free ATT SD ratio on / off | physics recovery max |rel err| on / off | noise-free CBF RMSE on / off | noise-free ATT RMSE on / off |
|---|---|---|---|---|
| lite2d_3 | 0.970 / 0.301 | 0.79 % / 7.87 % | 1.103 / 17.947 | 0.0885 / 0.3765 |
| lite2d_3_s2 | 0.977 / 0.339 | 0.65 % / 11.00 % | 0.832 / 8.437 | 0.0857 / 0.4792 |
| lite2d_3_s3 | 0.972 / 0.204 | 1.17 % / 8.34 % | 1.078 / 8.337 | 0.0896 / 0.7005 |
| lite2d_3_e20 (reported) | 0.990 | 0.59 % | 0.561 | 0.0844 |

3-seed mean RMSE off → on (rule iii: each ≤ +1 %): val|cbf 4.58 → 4.581 (+0.02 %); val|att 0.1735 → 0.1734 (-0.05 %); 3|cbf 8.047 → 8.047 (+0.00 %); 3|att 0.1874 → 0.1874 (-0.00 %); 5|cbf 5.756 → 5.756 (+0.00 %); 5|att 0.1531 → 0.1531 (-0.00 %); 10|cbf 3.407 → 3.407 (+0.00 %); 10|att 0.1216 → 0.1216 (-0.02 %); 15|cbf 2.474 → 2.474 (+0.02 %); 15|att 0.1095 → 0.1094 (-0.04 %); 20|cbf 1.988 → 1.989 (+0.04 %); 20|att 0.1031 → 0.1031 (-0.07 %); 30|cbf 1.513 → 1.515 (+0.10 %); 30|att 0.09696 → 0.09671 (-0.26 %)

Conditions: (i) True, (ii) True, (iii) True.

## C2: not yet evaluated

## C3: not yet evaluated

## Per-SNR and per-band validation RMSE (Amendment 1 D)

| Run | SNR noise_free CBF | SNR 3 CBF | SNR 5 CBF | SNR 10 CBF | SNR 15 CBF | SNR 20 CBF | SNR 30 CBF | SNR noise_free ATT | SNR 3 ATT | SNR 5 ATT | SNR 10 ATT | SNR 15 ATT | SNR 20 ATT | SNR 30 ATT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lite2d_nb_3 | 1.036 | 9.420 | 6.331 | 3.536 | 2.542 | 2.051 | 1.587 | 0.0884 | 0.1967 | 0.1596 | 0.1237 | 0.1110 | 0.1049 | 0.0983 |

| Run | val CBF | val ATT | band A CBF / ATT | band B CBF / ATT | band C CBF / ATT | val_shift CBF / ATT | val_ood CBF / ATT |
|---|---|---|---|---|---|---|---|
| lite2d_nb_3 | 4.971 | 0.1791 | 3.018 / 0.2343 | 4.179 / 0.1009 | 11.353 / 0.2575 | 40.92 / 0.714 | 9.18 / 0.266 |
