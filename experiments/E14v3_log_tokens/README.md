# E14v3 — log_tokens (re-run of E14 under rule v3; E14 failed record kept)
Status: finished, screened on val — **kept** (small ATT-MAE cost)     Date: 2026-12-15

## Question
Does adding log(normalised signal) as an extra per-token input feature (`log_tokens: true`, TokenEncoder n_extra = 1) help?

## What was changed
`log_tokens: true` vs E01v3_ref (rule v3, RMSE-z selection).

## Run
80 epochs (early stop), best epoch 60, 16.2 min. (E14 had stopped at epoch 25 under rule v2; that folder is kept unchanged.)

## Results (val, paired vs E01v3; STAGE1_val_screen_v3.md)
| | SNR 10 | SNR 15 |
|---|---|---|
| CBF MAE | −0.018 [−0.028, −0.005] | −0.017 [−0.029, −0.004] |
| CBF RMSE | −0.023 [−0.038, −0.007] | −0.011 [−0.031, +0.011] |
| ATT MAE | **+0.0012 [+0.0002, +0.0022]** | **+0.0012 [+0.0004, +0.0020]** |
| ATT RMSE | −0.0006 [−0.0023, +0.0010] | +0.0002 [−0.0013, +0.0019] |

Gap to the Bayes optimum on val CBF RMSE: +0.060 / +0.027 (reference +0.083 / +0.038).

## Conclusion
Small CBF gain; ATT MAE worse by 0.5 % (CIs exclude 0, inside the 2 % tolerance) → kept by the pre-registered rule, carried into E19. Trade-off, not a free gain.
