# E71b — m2_equal_w (M2 weights from a pooled σ̂ = equal weights; per-PLD ρ kept)
Status: finished, screened on val — **kept by the rule** (conflicts with E71a2; E71a2 is better where the gap is)     Date: 2026-12-16

## Question
Do equal PLD weights in the M2 norm (what a pooled σ̂ gives) remove the weighting noise from s = log‖y‖_W while the per-PLD
ρ tokens keep the per-PLD noise information for ATT?

## What was changed vs E70b_ref
`abl: {m2_w: equal}`: w_k = 1 in the M2 norm; ρ_k = log(σ̂_k / ‖y‖) per PLD as before.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E71b_m2_equal_w`; screen vs E70b_ref (`e7_screen.py`). (A first attempt under
the whole-val selection was aborted at epoch 3: E71b_selall_aborted.)

## Results (val, paired vs E70b_ref; STAGE_B_val_screen.md)
73 epochs (early stop), best epoch 53, 31.1 min.
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | −0.004 [−0.013, +0.003] | −0.002 [−0.005, −0.000] | +0.0002 | −0.0001 |
| SNR 2–5 | +0.004 [−0.013, +0.022] | +0.009 [+0.002, +0.016] | +0.0006 | +0.0005 [+0.0001, +0.0010] |
| SNR 5–10 | **−0.018 [−0.029, −0.006]** | **−0.005** | −0.0004 | **−0.0005** |
| SNR 10–20 | −0.020 [−0.030, −0.010] | −0.008 | +0.0000 | −0.0002 |
| SNR 20–60 | −0.010 / −0.012 | −0.006 | +0.0003 / +0.0004 | −0.0002 / −0.0003 |

No metric worse by > 2 % (largest +0.15 %, CBF MAE SNR 2–5). Closure of the val gap (all): CBF RMSE −1 %, MAE +1 %.

## Conclusion
Equal M2 weights help at SNR ≥ 5 (consistent with E70_diag: per-PLD 1/σ̂² weights add noise to s that matters most at
high SNR) but not at SNR 2–5, where the gap is; overall CBF change n.s. Kept by the rule, but it conflicts with E71a2
(both set the M2 weights): per the brief the better one on val enters E78 — E71a2 (CBF RMSE all −0.029 vs −0.004,
SNR 2–5 −0.060 vs +0.004).

## Test results (evaluated once; results.md)
test_signal CBF RMSE 5.223 (old 5.223), MAE 2.905 (2.905); ATT RMSE 0.2719 (0.2716), MAE 0.1799 (0.1801). Paired vs
E70b_ref: CBF RMSE +0.000 [−0.011, +0.011], MAE +0.000; ATT RMSE +0.0003 [−0.0000, +0.0007]. No effect overall on test
(as on val, where the overall change was n.s.). Success criterion: not met.
