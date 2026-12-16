# E72b — lin_cbf002 (linear-scale CBF loss term, λ = 0.02)
Status: finished, screened on val — **kept by the rule** (weak; not consistent with E72a)     Date: 2026-12-16

## Question
Gentler version of E72a: does λ = 0.02 on the linear-scale CBF term help where λ = 0.05 hurt?

## What was changed vs E70b_ref
`lin_cbf_lambda: 0.02`.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E72b_lin_cbf002`; screen vs E70b_ref (`e7_screen.py`).

## Results (val, paired vs E70b_ref; STAGE_B_val_screen.md)
73 epochs (early stop), best epoch 53, 31.3 min.
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | **−0.011 [−0.020, −0.003]** | **−0.004 [−0.006, −0.003]** | −0.0000 | +0.0003 [+0.0002, +0.0004] |
| SNR 2–5 | **−0.038 [−0.056, −0.021]** | **−0.020 [−0.026, −0.015]** | −0.0004 [−0.0006, −0.0002] | −0.0001 |
| SNR 5–10 | +0.017 [+0.002, +0.033] | +0.000 | +0.0000 | +0.0003 |
| SNR 10–60 | +0.013 to +0.016 (CIs exclude 0) | +0.002 to +0.003 | +0.0003 to +0.0005 | +0.0005 to +0.0006 |

No metric worse by > 2 % (largest CBF RMSE SNR 40–60 ≈ +1.4 %). Closure of the val gap (all): CBF RMSE +1 %, MAE +1 %.

## Conclusion
Passes the rule, with a small low-SNR gain bought with a small loss above SNR 5. The two λ values disagree in sign at
SNR 2–5 (λ 0.02: −0.038; λ 0.05: +0.102), which is not a dose–response; part of either effect is probably checkpoint
selection noise (best epochs 53 vs 48). Treated as weak evidence: it enters E78 only as a kept change per the rule, and
its contribution there is checked by the E78 screen against E70b_ref.

## Test results (evaluated once; results.md)
test_signal CBF RMSE 5.209 (old 5.223), MAE 2.901 (2.905); ATT RMSE 0.2717 (0.2716), MAE 0.1805 (0.1801). Paired vs
E70b_ref: CBF RMSE −0.014 [−0.022, −0.004], MAE −0.004 [−0.006, −0.002]; ATT MAE +0.0004 [+0.0003, +0.0005] (worse
beyond its half-width). Small, consistent with val. Success criterion: not met.
