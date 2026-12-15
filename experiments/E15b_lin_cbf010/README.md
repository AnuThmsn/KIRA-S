# E15b — lin_cbf010 (λ = 0.10)
Status: finished, screened on val — **not kept**     Date: 2026-12-15

## Question
Does a larger linear-scale CBF loss weight (λ = 0.10) help more than λ = 0.05?

## What was changed
Only `lin_cbf_lambda: 0.10` vs E01v3_ref (rule v3, RMSE-z selection).

## Run
60 epochs (early stop), best epoch 30, 35.6 min (inflated by concurrent GPU jobs).

## Results (val, paired vs E01v3; STAGE1_val_screen_v3.md)
CBF MAE +0.035 [+0.018, +0.049] / +0.039 [+0.028, +0.047] (SNR 10 / 15); CBF RMSE +0.037 / +0.039; ATT MAE +0.0017 / +0.0023 — all worse, CIs exclude 0. Only ATT RMSE at SNR 10 improved (−0.0019).

## Conclusion
λ = 0.10 hurts; the best epoch came early (30) and the run did not recover. Not kept. Test not evaluated (not a selected configuration).
