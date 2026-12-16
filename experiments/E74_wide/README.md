# E74 — wide (trunk width 128)
Status: finished, screened on val — **not kept**     Date: 2026-12-16

## Question
Is the CBF gap a capacity limit? Doubling the trunk width (64 → 128, 4 blocks) gives 202,191 parameters vs 79,887.

## What was changed vs E70b_ref
`width: 128`. Everything else as E70b_ref (band selection, rule v3, same data, seed and schedule).

## Setup + command
`python experiments/kscode/ks_train.py experiments/E74_wide` (queue e7_stageB2); screen vs E70b_ref (`e7_screen.py`).

## Results (val, paired vs E70b_ref; STAGE_B_val_screen.md)
73 epochs (early stop), best epoch 53, 38.2 min (25.3 s/epoch vs 25.7 s for E70b_ref's 31.3 min / 73 epochs; the 04:42–05:02
window shared the GPU with the E7x test evaluations, so the time is slightly inflated).
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | +0.005 [−0.001, +0.010] | +0.001 [−0.001, +0.003] | **+0.0007 [+0.0005, +0.0010]** | +0.0000 |
| SNR 2–5 | +0.010 [−0.005, +0.023] | +0.007 [+0.001, +0.013] | −0.0005 | −0.0003 |
| SNR 5–10 | +0.005 | +0.005 [+0.001, +0.008] | +0.0014 [+0.0010, +0.0019] | +0.0006 |
| SNR 10–20 | −0.005 | −0.004 [−0.007, −0.002] | +0.0020 [+0.0015, +0.0025] | +0.0002 |
| SNR 20–60 | +0.002 / +0.002 | −0.003 / −0.003 | +0.0015 / +0.0011 | −0.0002 / −0.0002 |

No drop beyond the CI half-width in {all, SNR 2–5, 5–10} → not kept. Closure of the val gap (all): CBF RMSE −2 %, MAE −0 %.

## Conclusion
Not a capacity problem: 2.5× the parameters changes CBF by nothing measurable and makes ATT RMSE slightly worse
(+0.0007). Consistent with E70_diag — the gap is excess variance from the noise descriptor / output statistic at low SNR,
not from an under-sized trunk. Not kept; E78 stays at width 64.

## Notes
No test evaluation (not kept). Params from the train.log header.
