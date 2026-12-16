# E71a — sigma_pool (whole-val selection; record, superseded by E71a2)
Status: finished, screened on val vs E70_ref — not kept under the whole-val selection; **re-run as E71a2_sigma_pool**     Date: 2026-12-16

## Question
Does a pooled σ̂ (σ̂_k ← √(mean_k σ̂_k²) for every PLD: equal M2 weights, ρ from the pooled σ̂), in training and evaluation, reduce the CBF error at low SNR?

## What was changed vs E70_ref
`sigma_pool: true` (training draws, validation and test inputs).

## Run
60 epochs (early stop at the minimum), best epoch 11 (!), 25.7 min.

## Results (val, paired vs E70_ref; STAGE_B_val_screen_selall.md)
CBF RMSE all −0.023 [−0.044, −0.003] (6 % of the val gap to Bayes), SNR 2–5 −0.065 [−0.115, −0.020]; ATT RMSE all −0.0006; but SNR 20–40 CBF RMSE +3.3 %, ATT MAE +2.3 to +3.7 % at SNR 10–60 → not kept by the rule.

## Conclusion
Not interpretable as an effect of pooling alone: the best checkpoint was epoch 11, under-trained at high SNR, which is why the selection was changed (E70_ref README). Re-run as E71a2_sigma_pool with mid-SNR band selection.
