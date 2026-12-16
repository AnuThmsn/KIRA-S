# E73m — cbf_mix_median (evaluation-only variant of E73: mixture median instead of mixture mean)
Status: screened on val vs E73 — **not kept** (E78 uses the mixture mean)     Date: 2026-12-16

## Question
Is the mixture median a better CBF point estimate than the mixture mean for the E73 head? Decided on val only.

## What was changed
`point_cbf: mix_median` on E73's checkpoint (`ckpt_from: E73_cbf_mix`); no training.

## Results (val, paired vs E73 = mixture mean; STAGE_B_val_screen_E73_point.md)
CBF MAE all −0.023 [−0.035, −0.011], SNR 2–5 RMSE −0.107 / MAE −0.129; but CBF RMSE SNR 5–10 +0.105 (+2.2 %), SNR 10–20
+0.064 (+2.3 %), SNR 20–40 +0.024; overall CBF RMSE −0.020 (n.s.). ATT identical.

## Conclusion
Fails the "no metric worse by > 2 %" part of the rule → not kept; E78 keeps the mixture mean. (E73's one test
evaluation reported both statistics: median 5.047 / 2.810 vs mean 5.089 / 2.845 on test_signal — not used for the choice.)
