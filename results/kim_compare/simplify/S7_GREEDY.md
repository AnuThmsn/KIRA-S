# Amendment 7 greedy combination (validation only; each step vs the baseline kira_nb_c3_s1)

Accepted single changes in greedy order: S4, S6

## Greedy steps

Margins: CBF ±0.0769 (2 × seed SD 0.0769, 1 % 0.0499); ATT ±0.00179 s (2 × seed SD 0.00078, 1 % 0.00179).

| Candidate | params | val CBF RMSE | Δ CBF [95 % CI] | val ATT RMSE | Δ ATT [95 % CI] | Decision |
|---|---|---|---|---|---|---|
| nbs_S4_s1 (S4) | 33772 | 4.954 | -0.036 [-0.061, -0.010] (significant gain) | 0.17844 | -0.00038 [-0.00120, +0.00045] | **ACCEPTED** |
| nbs_G2_s1 (S4+S6) | 33772 | 4.993 | +0.003 [-0.020, +0.025] | 0.17947 | +0.00064 [-0.00063, +0.00210] | rejected |

Supporting rows (Δ RMSE vs baseline; not deciding), CBF / ATT:

| Candidate | val_snr noise_free | val_snr 3 | val_snr 5 | val_snr 10 | val_snr 15 | val_snr 20 | val_snr 30 | val bandA | val bandB | val bandC | val_shift | val_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nbs_S4_s1 (S4) | -0.137 / -0.0021 | -0.003 / -0.0012 | +0.011 / -0.0003 | -0.016 / +0.0003 | -0.044 / -0.0005 | -0.064 / -0.0014 | -0.089 / -0.0023 | -0.007 / -0.0012 | +0.036 / +0.0018 | -0.238 / -0.0026 | +0.168 / -0.0039 | -0.060 / -0.0025 |
| nbs_G2_s1 (S4+S6) | -0.002 / -0.0008 | -0.018 / -0.0015 | +0.002 / -0.0007 | +0.020 / +0.0003 | +0.011 / -0.0005 | +0.004 / -0.0017 | -0.004 / -0.0027 | -0.021 / +0.0021 | +0.026 / -0.0005 | -0.017 / -0.0022 | +0.251 / -0.0026 | -0.005 / -0.0017 |
