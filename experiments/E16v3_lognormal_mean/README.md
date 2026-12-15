# E16v3 — lognormal_mean (evaluation-only variant of E01v3)
Status: screened on val — kept     Date: 2026-12-15

## Question
Does the log-normal mean CBF, exp(μ + σ²/2) − 1 with μ, σ² the predicted log(CBF+1) moments, beat the exp(log CBF) point estimate?

## What was changed
Point estimate only (`point_cbf: mean_log1p`, `ckpt_from: E01v3_ref`); no training.

## Results (val, paired vs E01v3; STAGE1_val_screen_v3.md)
CBF MAE SNR 15 −0.024 [−0.040, −0.008], CBF RMSE SNR 15 −0.039 [−0.053, −0.023]; SNR 10 CBF MAE +0.015 [−0.004, +0.032], RMSE +0.018 [−0.013, +0.046] (within 2 %). ATT unchanged. Passes the pre-registered rule → kept for E19.

## Conclusion
Small CBF gain at SNR 15 (the median-type estimate is biased low); no clear effect at SNR 10. Test evaluated with E19.
