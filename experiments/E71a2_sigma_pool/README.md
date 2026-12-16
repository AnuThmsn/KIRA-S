# E71a2 — sigma_pool (re-run of E71a with mid-SNR band selection)
Status: finished, screened on val — **kept** (small effect)     Date: 2026-12-16

## Question
Does a pooled noise estimate, σ̂_k ← √(mean_k σ̂_k²) for every PLD (equal M2 weights; ρ from the pooled σ̂, K(N−1) = 9
degrees of freedom instead of 3), in training and evaluation, reduce the CBF error at low SNR (E70_diag A2: the exact σ
closes a third of the gap without retraining)?

## What was changed vs E70b_ref
`sigma_pool: true` (training draws, validation and test inputs); everything else as E70b_ref.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E71a2_sigma_pool`; screen `python experiments/e7code/e7_screen.py E70b_ref E71a2_sigma_pool`.

## Results (val, 200,000 signals, paired vs E70b_ref; STAGE_B_val_screen.md)
73 epochs (early stop), best epoch 53, 31.3 min.
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | **−0.029 [−0.039, −0.020]** | **−0.011 [−0.014, −0.008]** | +0.0003 [−0.0000, +0.0007] | +0.0000 |
| SNR 2–5 | **−0.060 [−0.080, −0.040]** | **−0.036 [−0.047, −0.027]** | −0.0003 | +0.0000 |
| SNR 5–10 | −0.000 | +0.006 [+0.002, +0.010] | +0.0009 [+0.0003, +0.0015] | +0.0001 |
| SNR 10–60 | −0.008 to −0.011 (n.s.) | −0.003 to −0.006 | +0.0005 to +0.0009 | ±0.0001 |

No metric worse by > 2 % (largest: ATT RMSE SNR 5–10 +0.3 %). Closure of the val gap to Bayes (first 30,000 val
signals; reference gap CBF RMSE +0.643, MAE +0.317): +2 % / +3 %.

## Conclusion
Kept by the pre-registered rule: a consistent CBF gain concentrated at SNR 2–5, where the gap is, with no ATT cost.
But the effect is small (−0.06 CBF RMSE at SNR 2–5 vs −0.32 for the oracle σ in E70_diag): pooling the noise estimate
recovers only a small part of what an exact SNR would give. Test evaluation after the Stage-B screen (if it enters E78).

## Notes
The whole-val-selection run of the same change (E71a) is kept as a record; it is not comparable (best epoch 11).

## Test results (evaluated once; results.md)
test_signal CBF RMSE 5.201 (old KIRA-S3 5.223), MAE 2.895 (2.905); ATT RMSE 0.2716 (0.2716), MAE 0.1798 (0.1801).
Paired vs E70b_ref: CBF RMSE −0.021 [−0.034, −0.009], MAE −0.010 [−0.014, −0.006]; ATT unchanged. Gap closure on
test_signal: CBF RMSE 5 %, MAE 5 %. Success criterion: not met (CBF).
