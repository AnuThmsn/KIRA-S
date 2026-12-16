# E120 (L0) — KIRA-Lite, no distillation

## Question
Can a <= 25k-parameter model (KIRA-Lite) match E78 (82,613 params) on KIRA's own PLD3 signal benchmark: test_signal CBF RMSE <= 5.05 (stretch <= 4.95) with ATT not worse than old KIRA-S3 beyond the CI?

## What was changed
New model (KIRA-Lite, below) instead of KiraSX; loss as below. No distillation. Seed 4321 (seed 1).

## Setup + command
- Model `experiments/litecode/lite_model.py` (KiraLite): equal-weight M2 split with one pooled sigma_hat; token encoder d 24,
  1 attention layer (2 heads, FFN 48, 4 Fourier pairs); FiLM(nu) 1->16->2x2x48 (identity init); trunk 25->48 + 2 FiLM'd
  residual blocks; 3-component ATT mixture head (hidden 32; pi = regime probabilities); CBF g head (hidden 32) on
  [h, ATT, pi, nu, protocol] giving log CBF = s - g + r + log C and a 2-component mixture on log CBF; r = linear on sorted u;
  training-only aux head (log sigma of ybar). Params: encoder 6,504, FiLM 3,296, trunk 10,848, ATT head 1,865, CBF g 2,341,
  r 7 = **24,861** (+ 49 training-only aux = 24,910). KIRA-S3 79,887; E78 82,613.
- Unit tests `experiments/litecode/lite_tests.py` ALL PASS (permutation 9e-13, CBF scale equivariance 2e-7, ATT invariance
  6e-9, K=3 vs masked K=6 7e-13, finite forward/backward incl. sigma_hat -> 0 and y -> 0, mixture NLLs = scipy, gradchecks).
- Training `experiments/litecode/lite_train.py` (KIRA-S data and schedule: 2M truths, noise redrawn per epoch, SNR 90 %
  log-U 2-60 / 5 % 60-200 / 5 % noise-free, N 1-8; AdamW 3e-4, warm-up 5, cosine 200, batch 1024, CUDA-graph step;
  patience 20, min 60 epochs; selection on val RMSE-z in the SNR ~10 / ~20 bands; divergence rule v3).
- Loss (`litecode/lite_losses.py`): beta-NLL (beta 1) on the ATT mixture and the log-CBF mixture (target log max(CBF, 1)),
  0.2 regime CE, 0.1 aux log sigma, 0.1 re-synthesis at acquired + dense PLDs >= 1.525 s (clip 10 sigma).
- Command: `python experiments/litecode/lite_train.py experiments/E120_lite` (queue configs/queues/kira_lite_L0.json);
  test once: `python experiments/litecode/lite_eval.py E120_lite` (E06 subsets of test_signal / test_snr_signal, noise-free,
  test_voxels; paired vs the E78 run with the same seed and vs old KIRA-S3; Bayes gap / closure; calibration).

## Results
Tested once (E78_combined = seed-matched E78). test_signal CBF RMSE **5.366** (MAE 2.966, bias +0.491); vs E78 +0.345 [+0.255, +0.439], vs old KIRA-S3 +0.143 [+0.077, +0.213]. SNR 2–5: 9.171 (bias +2.28; E78 8.441). ATT RMSE 0.2711 (vs old -0.0005 [-0.0014, +0.0003]). Noise-free CBF RMSE 0.253; test_voxels 6.197. 60 epochs (best 27), 21.8 min; inference 1.15 s / 1M. Full tables: results.md; 3-seed comparison: ../KIRA_LITE_SUMMARY.md.

## Conclusion
CBF target (≤ 5.05) not met; ATT not worse than old KIRA-S3; ≤ 25k parameters. The gap to E78 is at SNR 2–5 (positive bias).

## Notes
- The CBF mixture is on log CBF (not log(CBF + 1) as E73) so the scale equivariance is exact; the NLL target is floored at
  CBF 1 (0.15 % of the training truths are < 1, some exactly 0). The point CBF is the mixture mean.
- sigma_hat floor 1e-4 ||y|| in training / val (as E78), test inputs with the 0.1 x median floor (as E78's test).
- **Val-only check of the CBF point statistic (2026-12-16, user request; test numbers unchanged).** Script
  `experiments/litecode/lite_val_stats.py E120_lite` (best checkpoint, val 200k, inputs as the test evaluation; output
  val_point_stats.json / .md). Decision rule fixed before looking: (b) or (c) replaces (a) only if its SNR 2–5 RMSE
  difference has a CI entirely < 0 and no bin above SNR 5 has a CI entirely > 0.

  Val-only check (E120_lite best checkpoint; val 200k, inputs as the test evaluation). CBF point statistic: (a) mixture mean (current), (b) mixture median, (c) exp(sum w m). Paired differences vs (a) with 95 % block-bootstrap CIs.

  | Val SNR bin | n | RMSE a | RMSE b (b − a) | RMSE c (c − a) | MAE a | MAE b (b − a) | MAE c (c − a) | bias a | bias b | bias c |
  |---|---|---|---|---|---|---|---|---|---|---|
  | all | 200000 | 5.518 | 5.358 (-0.160 [-0.200, -0.123]) | 5.337 (-0.181 [-0.231, -0.134]) | 3.067 | 3.003 (-0.064 [-0.077, -0.051]) | 2.999 (-0.068 [-0.083, -0.052]) | +0.383 | -0.046 | -0.145 |
  | snr2-5 | 53815 | 9.348 | 8.916 (-0.432 [-0.524, -0.339]) | 8.845 (-0.503 [-0.609, -0.390]) | 6.521 | 6.202 (-0.319 [-0.364, -0.266]) | 6.170 (-0.350 [-0.402, -0.291]) | +2.185 | +0.965 | +0.751 |
  | snr5-10 | 40785 | 4.815 | 4.947 (+0.132 [+0.095, +0.173]) | 4.970 (+0.155 [+0.106, +0.207]) | 3.302 | 3.363 (+0.062 [+0.044, +0.082]) | 3.367 (+0.065 [+0.045, +0.088]) | -0.456 | -0.801 | -0.893 |
  | snr10-20 | 40939 | 2.831 | 2.911 (+0.080 [+0.056, +0.109]) | 2.948 (+0.116 [+0.082, +0.155]) | 1.850 | 1.883 (+0.033 [+0.024, +0.044]) | 1.896 (+0.046 [+0.033, +0.060]) | -0.404 | -0.512 | -0.576 |
  | snr20-40 | 40625 | 1.526 | 1.557 (+0.031 [+0.015, +0.048]) | 1.587 (+0.061 [+0.035, +0.089]) | 0.958 | 0.967 (+0.009 [+0.006, +0.014]) | 0.975 (+0.017 [+0.010, +0.025]) | -0.142 | -0.174 | -0.209 |
  | snr40-60 | 23836 | 0.886 | 0.900 (+0.013 [+0.006, +0.023]) | 0.914 (+0.027 [+0.013, +0.044]) | 0.550 | 0.554 (+0.004 [+0.003, +0.007]) | 0.555 (+0.005 [+0.002, +0.009]) | -0.006 | -0.016 | -0.038 |

  Rule (fixed before looking): a statistic is chosen if its SNR 2–5 RMSE difference vs (a) has a CI entirely < 0 and no bin above SNR 5 has a CI entirely > 0. (b): better at 2–5 True, worse above 5 in ['snr5-10', 'snr10-20', 'snr20-40', 'snr40-60']; (c): better at 2–5 True, worse above 5 in ['snr5-10', 'snr10-20', 'snr20-40', 'snr40-60'] → **chosen: (a) mixture mean (current)**.

  Reading: the median and exp(Σ w m) remove part of the large positive bias at SNR 2–5 (+2.19 → +0.97 / +0.75; RMSE
  −0.43 / −0.50) but are worse beyond the CI in every bin above SNR 5, where the mean is already biased low (−0.46 at
  SNR 5–10). No single statistic fixes both, so the mixture mean stays; E121 and the seeds are evaluated with it only.
