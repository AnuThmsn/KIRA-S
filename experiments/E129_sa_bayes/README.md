# E129_sa_bayes — KIRA-Lite L3 Step D1: semi-analytic Bayes (SA-Bayes), no training

## Question
Can the E06 Bayes posterior be computed as a 1-D ATT grid with the CBF integral done in closed form, reproducing E06's
numbers at a speed that makes it a deployable classical baseline? (Brief: docs/KIRA-Lite_L3_Prompt.md, Step D1.) This is
a fast version of the same estimator as E06, not a new estimator.

## What is computed (exactly E06's model and prior)
E06 (experiments/E06_bayes_kira/bayes_kira.py): ybar_k ~ N(S_k, σ²/N) with ONE σ shared by all PLDs of a signal,
(N − 1) N σ̂_k² / σ² ~ χ²_{N−1}, N = 4, σ log-uniform over SNR 2–60 (σ = snr_ref / SNR) and integrated out analytically:
p(data | θ) ∝ A^{−a} [P(a, A/s_min²) − P(a, A/s_max²)], a = N K / 2 = 6, A = (N/2)[Σ_k (ybar_k − S_k)² + (N − 1) Σ_k σ̂_k²];
prior = the 601 × 281 histogram of the 2,000,000 training truths (CBF 0–150 step 0.25 × ATT 0.3–3.8 step 0.0125), raw σ̂.
- **Reduction to a 1-D ATT grid.** Buxton is linear in CBF: S = c · k(ATT) (physics.buxton). For each ATT node j,
  ĉ_j = ⟨y, k_j⟩ / ‖k_j‖², R_j = ‖y‖² − ⟨y, k_j⟩² / ‖k_j‖² (float64), and Σ_k (y_k − c k_jk)² = ‖k_j‖² (c − ĉ_j)² + R_j.
  Conditional on σ the CBF likelihood at node j is Gaussian, mean ĉ_j, variance σ² / (N ‖k_j‖²) (the brief's form). Because
  E06 has one σ for all PLDs, Σ = (σ²/N) I and the weights in ⟨·,·⟩_Σ cancel; the brief's Σ = diag(σ̂²) would be a
  different (plug-in) likelihood and would not reproduce E06, so it is not used.
- **σ integrated analytically** as in E06. g(A) = A^{−a}[P(a, A/s_min²) − P(a, A/s_max²)] depends on the signal only
  through A, so log g is tabulated once (float64, scipy; 16,384 points in ln A over [−46, 2], linear interpolation; the
  upper-tail form Q(a, A/s_max²) − Q(a, A/s_min²) where P is close to 1; floor 1e-300 as E06). No incomplete gamma at run time.
- **CBF integral per ATT node.** The prior is E06's histogram, i.e. point masses at the 601 CBF nodes, so the CBF
  integral at node j is the closed-form quadratic above summed against the 601 prior masses (same nodes as E06).
  ATT grid = E06's (281 nodes, step 0.0125).
- Outputs: posterior mean, median (E06's interpolated CDF) and SD of CBF and ATT.

## Setup
`python experiments/litecode/l3_sa_bayes.py --check-val` (first 20,000 val signals vs the cached E06 posterior on val,
E70_diag/bayes_val_pld3.npz), then `--test` (once; test_signal first 100,000 and test_snr_signal levels 10–50, first
50,000 each, against E06's cached predictions preds_*_pld3.npz). Speed: GPU seconds per 1M signals on the 100k
test_signal subset, measured when no training is running (stated with the number).

## Check rule (written before any run)
SA-Bayes **matches E06** if, on the first 20,000 val signals, the posterior-mean RMSE (against the truth) agrees with E06's
within 0.5 % (relative) for CBF and for ATT. Reported also: the largest |SA − E06| difference of the posterior mean on any
single signal (CBF, ATT) and the same for the medians. Only if it matches: test once as "semi-analytic Bayes (SA-Bayes)".

## Results
**Val check (check_val.json), first 20,000 val signals: SA-Bayes matches E06.**
- Posterior-mean RMSE: CBF 4.748528 vs E06 4.748528 (relative difference 1.8e-8); ATT 0.2709596 vs 0.2709596 (−1.7e-8).
  Both well within 0.5 %.
- Largest difference on any single signal: posterior mean CBF 5.3e-5, ATT 2.9e-6; median CBF 1.3e-3, ATT 2.8e-5.
- Posterior SD (RMS over signals): CBF 4.71, ATT 0.253.

**Not yet done:** the speed measurement (GPU s per 1M signals, `--time`, measured with no training running) and the
single test evaluation (`--test`). L3 was parked on 2026-12-16 (~13:30) for the KIRA-Lite-2D job before these ran.

## Conclusion
Pending (val agreement shown; timing and the test run are outstanding).
