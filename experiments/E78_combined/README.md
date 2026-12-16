# E78 — combined (E70b_ref + every kept Stage-B change)
Status: finished, test-evaluated once — success criterion **not met** (CBF RMSE 5.021 vs ≤ 5.02; ATT RMSE +0.0012)     Date: 2026-12-16

## Question
Do the changes kept in the Stage-B val screen add up, and does the combination close the CBF gap to the E06 Bayes
optimum (test_signal CBF RMSE ≤ 5.02, MAE ≤ 2.84) without making ATT worse?

## What was changed vs E70b_ref
`abl: {cbf_mix: true, pool_feat: true}` (E73 + E71c), `sigma_pool: true` (E71a2), `lin_cbf_lambda: 0.02` (E72b).
Not included: E71b (conflicts with E71a2, which is better on val; with pooled σ̂ the M2 weights are equal anyway), E72a,
E74, E75 (not kept). Same data (2M truths), seed 4321, schedule, band selection and rule v3 as E70b_ref.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E78_combined` (queue e7_stageC); val check
`e7_screen.py E70b_ref E73_cbf_mix E78_combined --out STAGE_C_val_check`; test once
`python experiments/e7code/e7_eval.py E78_combined --ref E70b_ref` (results.md / results.json).

## Results
60 epochs (early stop), best epoch 39, 27.6 min; 82,613 params (+2,726); inference 1.75 s per 1M signals (ref 1.66).
The first ~10 min shared the GPU with the E70b_ref test evaluation.

**Val (STAGE_C_val_check.md, paired vs E70b_ref):** CBF RMSE −0.223 [−0.249, −0.196] (E73 alone −0.171), MAE −0.115;
SNR 2–5 CBF RMSE −0.382; closure of the val gap 43 % / 42 %. ATT RMSE +0.0012 [+0.0008, +0.0015] (SNR 2–5 +0.0041).

**Test (once):**
| Set | CBF RMSE (ref) | CBF MAE (ref) | Δ CBF RMSE vs ref | ATT RMSE (ref) | Δ ATT RMSE / MAE vs ref |
|---|---|---|---|---|---|
| test_signal | **5.021** (5.223) | **2.804** (2.905) | −0.201 [−0.236, −0.166] | 0.2728 (0.2716) | +0.0012 [+0.0008, +0.0017] / +0.0003 [+0.0001, +0.0006] |
| snr10 | 3.615 (3.743) | 2.378 (2.440) | −0.128 [−0.194, −0.070] | 0.2561 (0.2576) | −0.0015 / −0.0016 |
| snr20 | 1.934 (1.977) | 1.242 (1.257) | | 0.2034 (0.2041) | |
| snr40 / snr50 | 0.999 / 0.825 (0.958 / 0.778) | 0.628 / 0.508 | worse | 0.1733 / 0.1682 | ≈ |
| noise_free | 0.307 (0.114) | 0.064 (0.050) | +0.193 [+0.135, +0.244] | 0.1477 (0.1484) | −0.0007 / +0.0012 |
| test_voxels | 5.595 (5.940) | 3.252 (3.422) | −0.345 [−0.428, −0.261] | 0.2780 (0.2770) | +0.0011 / +0.0000 |

Gap to Bayes on test_signal (closure vs E70b_ref = vs old KIRA-S3): CBF RMSE +0.203 (**50 %** closed), CBF MAE +0.119
(**46 %**); ATT RMSE +0.0138 (−10 %, i.e. 10 % wider), ATT MAE +0.0103 (−3 %).
Per SNR bin (test_signal, Δ CBF RMSE / Δ ATT RMSE vs ref): 2–5 −0.362 / **+0.0040**; 5–10 −0.123 / +0.0000; 10–20 −0.132 /
−0.0017; 20–40 −0.028 / −0.0006; 40–60 **+0.024** / +0.0002. test_voxels at SNR 3: CBF RMSE −0.857, ATT RMSE +0.0037.

## Conclusion
The kept changes add up: half the CBF gap to the Bayes optimum closes on test (RMSE and MAE), with the largest gain at
SNR 2–5, and the gain carries to test_voxels (CBF RMSE −0.35). The pre-registered criterion is still not met: CBF RMSE is
5.021 against the ≤ 5.02 threshold (MAE 2.804 meets ≤ 2.84), and ATT is worse beyond its CI half-width, by +0.0012 RMSE
(0.4 %), concentrated at SNR 2–5 (+0.004). There are also small regressions where the reference was already near optimal:
CBF at SNR 40–60 (+0.02) and noise-free (0.31 vs 0.11; mixture head; still far below every noisy level).

## Notes
Test evaluated once; no choices were made from test results. Seeds 2 and 3 (E78_s2, E78_s3) and the PLD6 run (E78_pld6) follow in the same queue.
