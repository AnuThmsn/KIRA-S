# E125 — KIRA-Lite: CBF point loss (E123) + gated Bayes distillation (E122) (L2, conditional)

## Question
Once the CBF point estimate is trained directly (E123), does gated distillation add accuracy on top?

## What was changed
E123 (λ 0.2, κ 3101.66, δ 1) + E122's gate (distillation weight 1 below SNR 8, linear to 0 at SNR 15, 0 above / noise-free / where the
Bayes CBF posterior SD < 2 grid steps; 512 distillation + 512 fresh-noise signals per batch); seed 4321. **Trained only if E123 is kept
over L0** (amended Step 2 rule, user, 2026-12-16 12:21; docs/KIRA-Lite_L2_Prompt.md addendum), whether or not E122 is kept.

## Decision rule (written 2026-12-16 12:21, before any L2 validation result)
Kept over **E123** (reference) if, on validation (`python experiments/litecode/l2_val_rule.py E125_point_gated --ref E123_point_loss`):
1. CBF RMSE at SNR 2–5 is better, paired 95 % CI entirely below 0; and
2. no val SNR bin above 5 is worse with the CI entirely above 0; and
3. ATT RMSE overall is not worse beyond the CI.
Tested once (E78 protocol) whether kept or not.

## Setup + command
- Train `python experiments/litecode/lite2_train.py experiments/E125_point_gated`; val checks `lite2_val_stats.py` / `l2_val_rule.py --ref E123_point_loss`;
  test once `python experiments/litecode/lite2_eval.py E125_point_gated`. 24,861 params (+ 49 aux).

## Results
Pending (only if E123 is kept).

## Conclusion
Pending.

## Notes
