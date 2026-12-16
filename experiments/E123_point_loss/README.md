# E123 — KIRA-Lite + CBF point loss (L2)

## Question
Does training the reported linear-space CBF point estimate directly remove L0's low-SNR CBF bias (+2.37 at val SNR 2–5; Step 0)?

## What was changed
L0 + λ · Huber_δ((ĉ − c) / (κ · exp(s))), λ = 0.2 (one value, fixed before training), δ = 1, κ = 3101.66 = training CBF SD 18.12 / median noise-free ‖y‖ 0.005842 of the training truths (so a median-norm signal's error is in CBF-SD units); ĉ = the reported mixture mean, c = true CBF, s = M2 scale. Applied to every truth-target sample. Scale-equivariant (lite2_tests 4).

## Decision rule (written 2026-12-16 before any validation result of this run)
Kept over L0 (E120_lite, seed 4321) if, on validation (val 200k, best checkpoint, inputs as the test evaluation, reported
mixture-mean CBF; `python experiments/litecode/l2_val_rule.py E123_point_loss`):
1. CBF RMSE at SNR 2–5 is better, paired 95 % CI entirely below 0; and
2. no val SNR bin above 5 (5–10, 10–20, 20–40, 40–60) is worse with the CI entirely above 0; and
3. ATT RMSE overall is not worse beyond the CI (CI not entirely above 0).
Tested once (E78 protocol) whether kept or not. Mean vs median val check as lite_val_stats.py
(`python experiments/litecode/lite2_val_stats.py E123_point_loss`).

### Step 2 rule amended (2026-12-16 12:21, user; before any L2 validation result)
If E123 is kept over L0, E125 = E123 + E122's gated distillation (same gate; λ 0.2, κ 3101.66, δ 1; seed 4321) is trained whether or
not E122 is kept; E125 is kept over E123 under the same three-part rule with E123 as the reference, and tested once either way. If E124
is also kept, only E125 is trained (the summary says whether an E124 combination would be worth a run). Seeds 2 / 3 go to the single
best kept model. Reason: distillation made the variances more accurate, which through exp(m + v/2) raised the low-SNR CBF bias, so it
can only help once E123 fixes the point estimate. Full text: docs/KIRA-Lite_L2_Prompt.md (addendum).

## Setup + command
- KIRA-Lite (24,861 params + 49 training-only aux; unchanged), lite2_model.KiraLite2. L0 recipe: KIRA-S data / schedule, beta-NLL 1,
  0.2 regime CE, 0.1 aux log sigma, 0.1 re-synthesis; selection on the mid-SNR val bands; rule v3; seed 4321.
- Train: `python experiments/litecode/lite2_train.py experiments/E123_point_loss`; test once: `python experiments/litecode/lite2_eval.py E123_point_loss`.
- Unit tests `experiments/litecode/lite2_tests.py` ALL PASS; gates PASS (check_kiras_val, sig_tests, ks_tests, ks_loss_tests, lite_tests).

## Results
Trained 2026-12-16 13:09–13:32 (60 epochs, early stop, best epoch 13, 22.4 min). The L2a queue supervisor was
stopped at ~13:30 for the KIRA-Lite-2D job (docs/KIRA-Lite-2D_Prompt.md); training finished on its own and the val
statistics, the val rule and the single test ran as a manual chain (logs/E123_finish_manual.log), the same scripts as the queue.
- **Val rule vs L0 (val_rule.md): NOT KEPT.** SNR 2–5 CBF RMSE +0.177 [+0.141, +0.219] (worse); worse in every bin above
  SNR 5; ATT overall +0.0009 [+0.0006, +0.0012] (worse).
- **Test (once; results.md):** test_signal CBF RMSE **5.448** (bias +0.547); vs E78 (seed-matched E78_combined)
  +0.427 [+0.328, +0.531]; vs old KIRA-S3 +0.225 [+0.151, +0.300]. SNR 2–5: 9.321 (bias +2.36; L0 seed 1 9.13 at the
  3-seed mean, E78 8.49). ATT RMSE 0.2722 (vs old +0.0005 [-0.0006, +0.0016]). Noise-free CBF RMSE
  0.293. Parameters 24,861. (L0 seed 1, E120_lite: CBF 5.366.)

## Conclusion
The scale-equivariant CBF point loss (λ 0.2, κ 3101.66, δ 1) does not reduce the low-SNR bias: SNR 2–5 bias is +2.27 on val
(L0 +2.19) and CBF is worse at every SNR. Not kept; by the amended Step 2, **E125 is not trained** (it required E123 to be kept).

## Notes
- Order (user): E123 first, then E122, then E124; starts only after the KIRA-Lite seeds queue, KIRA_LITE_SUMMARY.md and the push.
