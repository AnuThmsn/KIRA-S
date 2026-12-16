# E72a — lin_cbf005 (linear-scale CBF loss term, λ = 0.05)
Status: finished, screened on val — **not kept**     Date: 2026-12-16

## Question
Does a linear-scale CBF loss term λ·((CBF_pred − CBF) / 50)² on top of the NLL (as E15av3, kept on the s7 benchmark) pull the
output towards the posterior mean and shrink the CBF gap?

## What was changed vs E70b_ref
`lin_cbf_lambda: 0.05`.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E72a_lin_cbf005`; screen vs E70b_ref (`e7_screen.py`).

## Results (val, paired vs E70b_ref; STAGE_B_val_screen.md)
68 epochs (early stop), best epoch 48, 29.2 min.
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | **+0.043 [+0.029, +0.055]** | **+0.021 [+0.017, +0.024]** | +0.0007 [+0.0005, +0.0010] | +0.0000 |
| SNR 2–5 | **+0.102 [+0.074, +0.131]** | **+0.065 [+0.057, +0.074]** | +0.0006 | +0.0006 |
| SNR 5–10 | −0.005 (n.s.) | +0.011 | +0.0013 | +0.0007 |
| SNR 10–20 | −0.020 [−0.037, −0.002] | −0.003 | +0.0007 | −0.0003 |
| SNR 20–60 | −0.004 / +0.016 | +0.002 / +0.010 | +0.0006 / +0.0009 | −0.0007 / −0.0005 |

No drop beyond the CI half-width in {all, SNR 2–5, 5–10} → not kept. Closure of the val gap (all): CBF RMSE −8 %, MAE −5 %.

## Conclusion
The opposite of the s7 result (E15av3): on KIRA's benchmark, where SNR reaches 2, the linear term makes CBF worse at
SNR 2–5 (+0.10 RMSE) — it adds variance there instead of removing bias, consistent with E70_diag (the gap is variance,
KIRA-S is already less biased than the posterior mean). Not kept; λ = 0.02 (E72b) is still queued as the gentler version.
