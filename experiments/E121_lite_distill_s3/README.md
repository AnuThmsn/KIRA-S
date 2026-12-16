# E121s3 — KIRA-Lite + Bayes distillation, seed 3

## Question
Can a <= 25k-parameter model (KIRA-Lite) match E78 (82,613 params) on KIRA's own PLD3 signal benchmark: test_signal CBF RMSE <= 5.05 (stretch <= 4.95) with ATT not worse than old KIRA-S3 beyond the CI? Does distilling the exact Bayes posterior (E06 method, training prior) help it get there?

## What was changed
As E120 plus distillation: every batch = 512 distillation-set signals (data/distill_pld3: 300k fixed-noise training signals with exact Bayes posterior targets; loss 1.0 x [0.5 z-MSE of log(CBF+1) / ATT point estimates to the posterior means + 0.5 Gaussian KL(Bayes || model)]) + 512 fresh-noise signals (truth-target loss). Steps per epoch unchanged. Seed 5678 (seed 3).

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
- Command: `python experiments/litecode/lite_train.py experiments/E121_lite_distill_s3` (queue configs/queues/kira_lite_seeds.json);
  test once: `python experiments/litecode/lite_eval.py E121_lite_distill_s3` (E06 subsets of test_signal / test_snr_signal, noise-free,
  test_voxels; paired vs the E78 run with the same seed and vs old KIRA-S3; Bayes gap / closure; calibration).

## Results
Tested once (E78_s3 = seed-matched E78). test_signal CBF RMSE **5.388** (MAE 2.961, bias +0.477); vs E78 +0.397 [+0.285, +0.506], vs old KIRA-S3 +0.166 [+0.096, +0.235]. SNR 2–5: 9.205 (bias +2.06; E78 8.378). ATT RMSE 0.2707 (vs old -0.0009 [-0.0023, +0.0004]). Noise-free CBF RMSE 0.161; test_voxels 6.212. 60 epochs (best 35), 23.4 min; inference 1.10 s / 1M. Full tables: results.md; 3-seed comparison: ../KIRA_LITE_SUMMARY.md.

## Conclusion
CBF target (≤ 5.05) not met; ATT not worse than old KIRA-S3; ≤ 25k parameters. The gap to E78 is at SNR 2–5 (positive bias). Distillation does not help CBF (see the 3-seed L1 − L0 difference in KIRA_LITE_SUMMARY.md).

## Notes
- The CBF mixture is on log CBF (not log(CBF + 1) as E73) so the scale equivariance is exact; the NLL target is floored at
  CBF 1 (0.15 % of the training truths are < 1, some exactly 0). The point CBF is the mixture mean.
- sigma_hat floor 1e-4 ||y|| in training / val (as E78), test inputs with the 0.1 x median floor (as E78's test).
