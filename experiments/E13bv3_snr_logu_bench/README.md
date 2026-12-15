# E13bv3 — snr_logu_bench (re-run of E13b under rule v3; E13b failed record kept)
Status: finished, screened on val — **kept (marginal)**     Date: 2026-12-15

## Question
Does training on fresh noise with SNR log-uniform 5-500 (+ 1/12 noise-free), instead of the DNN's 12 fixed SNR levels, help?

## What was changed
Training-SNR distribution only (same 1M truths), vs E01v3_ref (rule v3, RMSE-z selection).

## Run
60 epochs (early stop at the minimum epoch count), best epoch 40, 12.5 min.

## Results (val, paired vs E01v3; STAGE1_val_screen_v3.md)
| | SNR 10 | SNR 15 |
|---|---|---|
| CBF MAE | −0.008 [−0.019, +0.003] | **−0.017 [−0.031, −0.002]** |
| CBF RMSE | −0.007 [−0.025, +0.011] | −0.004 [−0.029, +0.020] |
| ATT MAE | +0.0003 (n.s.) | +0.0001 (n.s.) |
| ATT RMSE | +0.0017 [+0.0005, +0.0028] | +0.0028 [+0.0019, +0.0034] |

## Conclusion
Passes the pre-registered rule only through CBF MAE at SNR 15 (drop 0.017 > CI half-width 0.014); ATT RMSE worse by 0.5–0.8 % (inside the 2 % tolerance). A marginal keep with a small ATT cost; flagged for E19 (the Stage-1 combination, deferred until the CBF-gap job is done).
