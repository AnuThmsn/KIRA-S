# E15av3 — lin_cbf005 (re-run of E15a under rule v3)
Status: finished, screened on val — **kept**     Date: 2026-12-15

## Question
Does a small linear-scale CBF loss term (λ = 0.05 × (CBF_pred − CBF)² / SD²) on top of the log-CBF NLL reduce CBF error at SNR 10/15?

## What was changed
Only `lin_cbf_lambda: 0.05` vs E01v3_ref (same data, seed, schedule; divergence rule v3; best checkpoint by val RMSE-z).

## Run
76 epochs (early stop), best epoch 56, 43.9 min (epoch times inflated by concurrent E05/E06 GPU jobs).

## Results (val, paired vs E01v3; STAGE1_val_screen_v3.md)
CBF MAE −0.018 [−0.029, −0.008] / −0.015 [−0.023, −0.008] (SNR 10 / 15); CBF RMSE −0.026 [−0.039, −0.015] / −0.016 [−0.030, −0.002]; ATT MAE −0.0006 / −0.0009 (CIs exclude 0); ATT RMSE +0.0001 (n.s.).
Gap to the Bayes optimum on val CBF RMSE: +0.057 / +0.022 (reference +0.083 / +0.038).

## Conclusion
Small but consistent gain on every CBF metric; passes the pre-registered rule → kept for E19. Test evaluated with E19 (not separately, to keep the single test look for the combined configuration).
