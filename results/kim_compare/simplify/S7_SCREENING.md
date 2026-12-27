# Amendment 7 simplification screening (validation only; single seed 1234, 8 epochs, SNR 2–30)

Baseline kira_nb_c3_s1 (params 36044): val CBF RMSE 4.9900, ATT 0.17882 s; 64 val patches.

## Single changes

Margins: CBF ±0.0769 (2 × seed SD 0.0769, 1 % 0.0499); ATT ±0.00179 s (2 × seed SD 0.00078, 1 % 0.00179).

| Candidate | params | val CBF RMSE | Δ CBF [95 % CI] | val ATT RMSE | Δ ATT [95 % CI] | Decision |
|---|---|---|---|---|---|---|
| S3 | 28972 | 5.130 | +0.140 [+0.081, +0.195] | 0.18528 | +0.00646 [+0.00490, +0.00819] | rejected |
| S1 | 32540 | 4.931 | -0.059 [-0.097, -0.022] (significant gain) | 0.17966 | +0.00083 [+0.00009, +0.00165] (significant loss inside the margin) | rejected |
| S7 | 33596 | 4.945 | -0.045 [-0.086, -0.005] (significant gain) | 0.18079 | +0.00197 [+0.00078, +0.00333] | rejected |
| S4 | 33772 | 4.954 | -0.036 [-0.061, -0.010] (significant gain) | 0.17844 | -0.00038 [-0.00120, +0.00045] | **ACCEPTED** |
| S2 | 35669 | 4.927 | -0.063 [-0.101, -0.027] (significant gain) | 0.18160 | +0.00278 [+0.00056, +0.00539] | rejected |
| S5 | 35228 | 4.929 | -0.061 [-0.108, -0.014] (significant gain) | 0.18178 | +0.00295 [+0.00128, +0.00490] | rejected |
| S6 | 36044 | 4.992 | +0.002 [-0.015, +0.018] | 0.17902 | +0.00020 [-0.00047, +0.00080] | **ACCEPTED** |
| S8 | 36044 | 5.028 | +0.038 [+0.009, +0.064] (significant loss inside the margin) | 0.18278 | +0.00395 [+0.00251, +0.00555] | rejected |

Supporting rows (Δ RMSE vs baseline; not deciding), CBF / ATT:

| Candidate | val_snr noise_free | val_snr 3 | val_snr 5 | val_snr 10 | val_snr 15 | val_snr 20 | val_snr 30 | val bandA | val bandB | val bandC | val_shift | val_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S3 | +0.060 / -0.0012 | +0.075 / +0.0101 | +0.105 / +0.0080 | +0.064 / +0.0052 | +0.048 / +0.0032 | +0.045 / +0.0015 | +0.047 / -0.0001 | +0.032 / +0.0075 | +0.048 / +0.0032 | +0.518 / +0.0140 | -0.059 / +0.0005 | +0.084 / +0.0079 |
| S1 | -0.005 / +0.0006 | +0.019 / +0.0019 | -0.002 / +0.0005 | -0.020 / -0.0012 | -0.014 / -0.0018 | -0.011 / -0.0020 | -0.009 / -0.0018 | -0.012 / +0.0004 | -0.015 / +0.0004 | -0.234 / +0.0040 | +0.163 / +0.0012 | -0.002 / +0.0006 |
| S7 | -0.001 / +0.0016 | -0.011 / +0.0010 | -0.010 / +0.0007 | -0.008 / -0.0003 | -0.006 / -0.0014 | -0.006 / -0.0015 | -0.007 / -0.0008 | +0.006 / -0.0004 | +0.007 / +0.0024 | -0.236 / +0.0109 | +0.015 / +0.0039 | -0.052 / +0.0020 |
| S4 | -0.137 / -0.0021 | -0.003 / -0.0012 | +0.011 / -0.0003 | -0.016 / +0.0003 | -0.044 / -0.0005 | -0.064 / -0.0014 | -0.089 / -0.0023 | -0.007 / -0.0012 | +0.036 / +0.0018 | -0.238 / -0.0026 | +0.168 / -0.0039 | -0.060 / -0.0025 |
| S2 | -0.103 / -0.0031 | -0.021 / -0.0023 | -0.005 / -0.0007 | -0.010 / -0.0004 | -0.038 / -0.0013 | -0.058 / -0.0019 | -0.083 / -0.0023 | -0.032 / +0.0029 | +0.030 / +0.0053 | -0.330 / -0.0022 | +0.050 / +0.0002 | -0.079 / -0.0012 |
| S5 | -0.018 / +0.0008 | +0.051 / +0.0008 | +0.016 / +0.0021 | -0.013 / +0.0012 | -0.016 / -0.0004 | -0.018 / -0.0013 | -0.021 / -0.0015 | -0.000 / +0.0026 | +0.023 / +0.0036 | -0.336 / +0.0043 | -0.083 / -0.0060 | +0.024 / +0.0020 |
| S6 | -0.019 / -0.0008 | -0.025 / +0.0010 | -0.002 / +0.0008 | +0.001 / -0.0001 | -0.006 / -0.0006 | -0.009 / -0.0009 | -0.013 / -0.0009 | -0.010 / +0.0009 | -0.018 / +0.0002 | +0.059 / -0.0022 | -0.096 / -0.0015 | -0.004 / -0.0008 |
| S8 | +0.105 / -0.0000 | +0.033 / +0.0022 | +0.048 / +0.0011 | +0.038 / +0.0016 | +0.044 / +0.0013 | +0.055 / +0.0006 | +0.071 / -0.0003 | -0.002 / +0.0046 | +0.049 / +0.0025 | +0.079 / +0.0074 | -0.154 / -0.0011 | -0.015 / +0.0025 |

Accepted (greedy order): S4, S6

## Notes

- Baseline re-evaluation (health.py with the Amendment 7 additions) vs the pre-Amendment-7 record of kira_nb_c3_s1: overall val
  RMSE identical to 8 significant figures; largest relative change in any group RMSE 6.4e-5 (les_hyper, n = 478; GPU
  non-determinism). regress.py check before screening: 32/32 identical, strict load.
- S2 flag (item 5; not deciding): baseline flag π0 + π2 > 0.5 flags 39.25 % of val brain voxels; the matched ATT-SD threshold
  is 0.1591 s (39.25 %); agreement 75.9 %, Cohen's κ = 0.495 (results/kim_compare/simplify/flag_nbs_S2_s1.json).
- The rule of item 4 is two-sided (CI inside ±margin). S1, S2, S5 and S7 have CBF CIs whose lower bound lies beyond −0.0769
  (possible CBF gain larger than the margin); S1 is rejected only for that reason (its ATT CI +0.00009…+0.00165 s is inside the
  margin, a significant loss inside the margin). S2, S5, S7 also fail on ATT (upper bound beyond +0.00179 s). The rule is
  applied as pre-registered.
- Greedy (item 6) over the accepted candidates in the fixed order: step 1 = S4 (nbs_S4_s1), step 2 = S4 + S6 (nbs_G2_s1).
