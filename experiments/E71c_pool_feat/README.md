# E71c — pool_feat (pooled-noise scalar into the CBF head g and the router)
Status: finished, screened on val — **kept by the rule** (gain at SNR 5–20, not at SNR 2–5)     Date: 2026-12-16

## Question
Does an explicit SNR estimate, log(σ̂_pool / ‖y‖_W) with σ̂_pool² = mean_k σ̂_k², as an extra input to the CBF head g and to the
router, help the CBF path (E70_diag A2: the oracle gain comes from SNR information)?

## What was changed vs E70b_ref
`abl: {pool_feat: true}` (+99 parameters: one extra input column in g's first layer and in the router).

## Setup + command
`python experiments/kscode/ks_train.py experiments/E71c_pool_feat`; screen vs E70b_ref (`e7_screen.py`).

## Results (val, paired vs E70b_ref; STAGE_B_val_screen.md)
78 epochs (early stop), best epoch 58, 33.3 min.
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | −0.008 [−0.022, +0.006] | −0.002 [−0.007, +0.002] | +0.0006 [+0.0002, +0.0011] | **−0.0004 [−0.0007, −0.0001]** |
| SNR 2–5 | +0.006 [−0.022, +0.035] | +0.012 [−0.003, +0.025] | +0.0011 | +0.0008 |
| SNR 5–10 | **−0.038 [−0.061, −0.018]** | **−0.013** | +0.0002 | **−0.0008** |
| SNR 10–20 | **−0.026 [−0.040, −0.013]** | −0.009 | +0.0004 | −0.0011 |
| SNR 20–60 | −0.009 / +0.002 | −0.004 / −0.002 | +0.0005 | −0.0008 / −0.0005 |

No metric worse by > 2 % (largest ATT RMSE SNR 2–5 +0.4 %). Closure of the val gap (all): CBF RMSE −2 %, MAE 0 %.

## Conclusion
An explicit pooled-noise input helps CBF at SNR 5–20 and ATT MAE slightly, but not at SNR 2–5, where 82 % of the gap
is: with 9 degrees of freedom the pooled estimate is still too noisy there to act like the oracle σ. Kept by the rule;
compatible with E71a2 (adds an input, does not change the M2 weights), so it can enter E78 with it.

## Test results (evaluated once; results.md)
test_signal CBF RMSE 5.218 (old 5.223), MAE 2.906 (2.905); ATT RMSE 0.2722 (0.2716), MAE 0.1794 (0.1801). Paired vs
E70b_ref: CBF RMSE −0.004 [−0.021, +0.013], MAE +0.001 (n.s.); ATT RMSE +0.0006 [+0.0001, +0.0011], ATT MAE −0.0007
[−0.0010, −0.0003]. As on val: no overall CBF effect (gains at SNR 5–20 are offset at SNR 2–5), ATT MAE slightly better,
ATT RMSE slightly worse. Success criterion: not met.
