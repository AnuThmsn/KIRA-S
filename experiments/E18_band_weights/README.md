# E18 — band_weights
Status: finished, screened on val — **kept** (with an ATT-RMSE cost, see below)     Date: 2026-12-15

## Question
Does weighting the ATT/CBF NLL by inverse ATT-band frequency (capped at 3) reduce error at SNR 10/15?

## What was changed
`band_weights: true` vs E01v3_ref (rule v3, RMSE-z selection). Weights from the training ATT distribution: [1.00, 1.03, 2.16] for the three ATT bands of `bmlib.ATT_BANDS` (late-arrival band up-weighted).

## Run
88 epochs (early stop), best epoch 68, 17.7 min.

## Results (val, paired vs E01v3; STAGE1_val_screen_v3.md)
| | SNR 10 | SNR 15 |
|---|---|---|
| CBF MAE | −0.040 [−0.052, −0.028] | −0.032 [−0.048, −0.015] |
| CBF RMSE | −0.056 [−0.071, −0.041] | −0.036 [−0.063, −0.011] |
| ATT MAE | −0.0008 [−0.0024, +0.0008] | −0.0009 [−0.0020, +0.0002] |
| ATT RMSE | **+0.0042 [+0.0006, +0.0076]** | **+0.0044 [+0.0024, +0.0064]** |

Gap to the Bayes optimum on val CBF RMSE: +0.027 / +0.002 (reference +0.083 / +0.038). ATT RMSE gap widens to +0.010 / +0.008 (reference +0.006 / +0.004).

## Conclusion
Largest CBF gain of the Stage-1 candidates so far. ATT RMSE is worse by 1.2–1.3 % (CIs exclude 0), inside the pre-registered 2 % tolerance, so the rule says keep. This is a real trade-off, not a free gain: CBF improves, ATT RMSE gets slightly worse. Carried into E19.
