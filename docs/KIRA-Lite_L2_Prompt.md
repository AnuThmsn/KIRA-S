# KIRA-Lite L2: fix the low-SNR CBF bias and gate the distillation (user brief, 2026-12-16 ~11:25, verbatim)

Queue this to start only after the running kira_lite_seeds queue is finished, KIRA_LITE_SUMMARY.md is written and signal-experiments is pushed. Do not stop, slow down or change the seeds queue. The one exception is Step 0: it may run alongside the seeds only if it slows them by less than 20%; otherwise it waits too.

All other paused jobs stay paused. When this is done, stop and ask me what to do next.

Rules (same as the KIRA-Lite job)
All files stay on D: under s8 work. Put new code in experiments/litecode/, and give each run its own experiments/E12x_* folder with a README.md.
Don't edit or overwrite any existing file or result. E120/E121 numbers stay as reported.
Pick checkpoints on validation (mid-SNR val RMSE, as before). Test each run once with the E78 protocol (e7_eval, the E06 test subsets).
Write the decision rules into each README before you look at any validation result.
Push signal-experiments after each part. Never merge into main. No 2D work.

Why
Seed-1 results: the whole CBF gap to E78 is at SNR 2–5. There, L0 has CBF RMSE 9.17 against E78's 8.44, and overestimates CBF by +2.28. Distillation (L1) made CBF worse: +0.053 overall, +0.111 at SNR 2–5. It also raised the noise-free CBF RMSE from 0.25 to 1.15 and pushed the bias above SNR 30 to about −0.15. It did bring CBF calibration to SD z ≈ 1 and gave a small ATT gain.

Two hypotheses to test:
H1. The Bayes targets are worse than the truth at high SNR, limited by the grid step. So distillation should be used only where the posterior is wide.
H2. The +2.3 low-SNR bias comes from the log-CBF mixture: with wide posteriors near CBF ≈ 0, the mean exp(m + v/2) inflates. E78 used log(CBF+1), and the val check showed the median removes half of the bias.

Step 0: diagnostics (validation only, no training)
Use the E120 and E121 best checkpoints, E78 seed 1, and the E06 posterior on the 20k val subset. Write the output to experiments/E122_diag/README.md.
1. CBF bias in each SNR bin (2–5, 5–10, 10–20, 20–40, 40–60) for Bayes posterior mean, E78, L0 and L1. If Bayes also shows a large positive bias at SNR 2–5, say so. The real target is then the gap to E78, not zero bias.
2. CBF bias and RMSE at SNR 2–5, split by true-CBF bin (0–10, 10–20, 20–40, 40–60, >60) for the same four models. This shows whether the inflation is concentrated at low CBF, as H2 predicts.
3. Quality of the distillation targets. Give the grid step for CBF and ATT. For the distillation set, give Bayes-target-minus-truth RMSE and bias per SNR bin, the noise-free part included. Find the SNR above which the Bayes target is no closer to the truth than the posterior SD would suggest, or above which it is worse than half a grid step.
4. Ratio exp(m + v/2) / exp(median) for L0 at SNR 2–5, against true CBF.
Post a short summary of Step 0 in chat before training anything.

Step 1: three single-seed variants (seed 4321)
Train each from scratch on the L0 recipe, changing only what is listed. Keep 24,861 parameters, or under 25k with any additions stated.
E122 (gated distillation). L1, but each Bayes target is used only where the posterior is informative: distillation weight w = 1 for SNR < 8, falling linearly to 0 at SNR 15, and 0 above. Additionally, w = 0 wherever the posterior CBF SD is less than 2 grid steps. Truth targets are always on. Gated-out distillation samples simply contribute nothing. Report what fraction of distillation samples remain active. If Step 0 point 3 gives a clearly different SNR cutoff, use that one instead, and note it in the README before training.
E123 (CBF point loss). L0, plus a scale-equivariant loss on the linear-space CBF point estimate: the loss is λ · Huber((ĉ − c) / exp(s)), with δ = 1 on the standardised scale. ĉ is the mixture mean that is reported at test time; c is the true CBF; s is the M2 scale. λ = 0.2. Fix one λ only, before training. Equivariance must still pass the unit test exactly.
E124 (log(CBF+1) mixture). L0, but the CBF mixture is on log(CBF+1), as in E73/E78. Equivariance becomes approximate. Report the equivariance error from the unit test, not a pass/fail. Keep the CBF = s − g + r structure for the location if possible; otherwise describe what changed.
For each variant: run the gates and the unit tests (all must pass, except the expected equivariance change in E124). Train, then do the val check of mean vs median exactly as lite_val_stats.py.

Decision rule (write into each README before training)
A variant is kept over L0 if, on validation: CBF RMSE at SNR 2–5 is better, with the paired 95% CI entirely below 0; and no bin above SNR 5 is worse with the CI entirely above 0; and ATT RMSE is not worse overall beyond the CI.
Then test every variant once, whether kept or not, and report all of them.

Step 2: combination and seeds
If two or more variants are kept, train E125 = the kept changes combined (seed 4321). Apply the same rule against the best single variant.
Run seeds 1234 and 5678 of the single best kept model, E125 included. Test each once.
If no variant is kept, run no seeds. Report that, and stop.

Report
Write experiments/KIRA_LITE_L2_SUMMARY.md (and .json), in the same format as KIRA_LITE_SUMMARY.md: per-SNR tables with Bayes, old KIRA-S3, E78, L0, L1 and each L2 run; bias per bin; noise-free and test_voxels; paired CIs against L0 and against E78; calibration (SD z, 90% coverage); parameters, training time and inference time.
In chat, post: the Step 0 summary; one table per test of CBF RMSE (overall, SNR 2–5, noise-free), ATT RMSE, bias at SNR 2–5 and parameters; whether the target is met (CBF ≤ 5.05, ATT not worse than old KIRA-S3, ≤ 25k parameters).
Commit and push signal-experiments, then stop and ask.

Time estimate: Step 0 about 15 min; three variants about 30 min each including test; E125 about 30 min; two seeds about 1 h. About 3 h in total

## Addendum (2026-12-16 12:21, user; recorded before any L2 validation result exists) — amended Step 2 rule
If E123 is kept over L0 under its validation rule, train E125 = E123 + E122's gated distillation (same gate: weight 1 below SNR 8,
falling linearly to 0 at SNR 15, off where the posterior CBF SD is under 2 grid steps; λ 0.2, κ 3101.66, δ 1; seed 4321). Do this
whether or not E122 itself is kept.
Reason: in seeds 1 and 2, distillation made the variances more accurate, and through exp(m + v/2) that raised the low-SNR CBF bias.
So distillation can only help once E123 fixes the CBF point estimate.
E125 is kept over E123 under the same three-part validation rule, with E123 as the reference instead of L0. Test E125 once, whether
kept or not.
If E124 is also kept, still train only E125 as defined above. Report in the summary whether combining it with E124 would be worth a
run, but don't train that combination.
Seeds 2 and 3 go to the single best kept model, as before.
No other changes: same queue order (E123, E122, E124), same start condition (after the seeds, the summary and the push), and stop and
ask at the end.
