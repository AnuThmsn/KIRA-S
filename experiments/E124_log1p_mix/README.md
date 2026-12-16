# E124 — KIRA-Lite with a log(CBF + 1) mixture (L2)

## Question
Does moving the CBF mixture to log(CBF + 1), as E73 / E78, remove the lognormal mean inflation at low SNR (Step 0: mean / median ×1.05–1.17)?

## What was changed
L0 with cbf_space = log1p: location keeps log CBF_1 = s − g + r + log C; component 1 mean softplus(log CBF_1), variance delta-method (as E73); component 2 mean + offset; NLL on log(CBF + 1) (no floor); reported CBF = Σ w (exp(m + v/2) − 1).

## Decision rule (written 2026-12-16 before any validation result of this run)
Kept over L0 (E120_lite, seed 4321) if, on validation (val 200k, best checkpoint, inputs as the test evaluation, reported
mixture-mean CBF; `python experiments/litecode/l2_val_rule.py E124_log1p_mix`):
1. CBF RMSE at SNR 2–5 is better, paired 95 % CI entirely below 0; and
2. no val SNR bin above 5 (5–10, 10–20, 20–40, 40–60) is worse with the CI entirely above 0; and
3. ATT RMSE overall is not worse beyond the CI (CI not entirely above 0).
Tested once (E78 protocol) whether kept or not. Mean vs median val check as lite_val_stats.py
(`python experiments/litecode/lite2_val_stats.py E124_log1p_mix`).

### Step 2 rule amended (2026-12-16 12:21, user; before any L2 validation result)
If E123 is kept over L0, E125 = E123 + E122's gated distillation (same gate; λ 0.2, κ 3101.66, δ 1; seed 4321) is trained whether or
not E122 is kept; E125 is kept over E123 under the same three-part rule with E123 as the reference, and tested once either way. If E124
is also kept, only E125 is trained (the summary says whether an E124 combination would be worth a run). Seeds 2 / 3 go to the single
best kept model. Reason: distillation made the variances more accurate, which through exp(m + v/2) raised the low-SNR CBF bias, so it
can only help once E123 fixes the point estimate. Full text: docs/KIRA-Lite_L2_Prompt.md (addendum).

## Setup + command
- KIRA-Lite (24,861 params + 49 training-only aux; unchanged), lite2_model.KiraLite2. L0 recipe: KIRA-S data / schedule, beta-NLL 1,
  0.2 regime CE, 0.1 aux log sigma, 0.1 re-synthesis; selection on the mid-SNR val bands; rule v3; seed 4321.
- Train: `python experiments/litecode/lite2_train.py experiments/E124_log1p_mix`; test once: `python experiments/litecode/lite2_eval.py E124_log1p_mix`.
- Unit tests `experiments/litecode/lite2_tests.py` ALL PASS; CBF scale equivariance approximate by design: relative error median 5.8e-4 / 2.0e-3 / 7.9e-4, max 3.2e-3 / 2.8e-2 / 5.7e-3 for c = 3.7 / 0.21 / 40 (lite2_tests_report.json); ATT invariance exact (7.8e-9); gates PASS (check_kiras_val, sig_tests, ks_tests, ks_loss_tests, lite_tests).

## Results
Pending.

## Conclusion
Pending.

## Notes
- Order (user): E123 first, then E122, then E124; starts only after the KIRA-Lite seeds queue, KIRA_LITE_SUMMARY.md and the push.
