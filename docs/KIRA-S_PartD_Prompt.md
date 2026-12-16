# Part D brief (user, received 2026-12-16 ~09:10) — signal-level methods for the remaining CBF gap

Queue order (update the queue now, do not interrupt the running job): lite/loss job (Parts A–C, running) → E07 (docs/E07_SNR_Input_Prompt.md) → Part D (this brief) → remaining s7 Stage-1 (E12b, E19, E17, bm_eval, STAGE1_SUMMARY) → Stage 2/3 ablations. Run back to back without waiting for me, keep every STOP point below, and push signal-experiments after each part (no merge into main). Reply first with the updated queue and the estimated finish time of each item.

Before changing anything, read experiments/INDEX.md, experiments/LITE_LOSS_SUMMARY.md (if finished), experiments/STAGE_BC_SUMMARY.md, experiments/E06_bayes_kira/ (README, results.md, bayes_kira.py), experiments/E70_diag/, experiments/E73_cbf_mix/, experiments/E78_combined/, experiments/kscode/, experiments/e7code/, experiments/e8code/, code/signal/ and code/physics.py.

## Scope and why
KIRA's own signal benchmark only (PLD3 first, PLD6 to confirm). No spatial, slab or 2D work. On PLD3 test_signal the best model so far (E78, 3-seed mean CBF RMSE 5.045 ± 0.068) is still ~5 % above the Bayes optimum (4.818); E70_diag places the gap at low SNR (2–5) as excess variance, and the biggest win came from a better output distribution (E73 mixture). Part D tests three signal-level methods aimed at that gap:
- D1 Bayes-teacher distillation: train on the Bayes posterior (the optimal answer) instead of only the noisy truth, removing target noise.
- D2 grid-posterior head: output a full discretised posterior (histogram) per parameter, able to represent skewed or two-peaked low-SNR posteriors.
- D3 unrolled physics refinement: after the network's estimate, a few differentiable Buxton-model Gauss–Newton/LM steps that combine the network's estimate (as a prior) with the measured signal (hybrid model-based learning); aimed at high-SNR precision, where E78 lost ground (noise-free CBF RMSE 0.31 vs 0.11).
No signal-level method can beat the Bayes optimum; report every result as gap to it.

## Reference and rules
- D_REF = the model that LITE_LOSS_SUMMARY.md recommends (LOSS_BEST or E98_lite; if the lite/loss job has not finished, use E78). Use its 3 seeds as the reference distribution.
- Screen each candidate with 1 seed (D_REF's first seed), confirm the best with 3 seeds, paired by seed; only 3-seed results are conclusions.
- Everything else as before: all on D: (stop if < 20 GB free); never overwrite; new code behind flags with defaults unchanged (check_kiras_val.py, sig_tests, ks_tests, ks_loss_tests must pass); one folder per experiment experiments/E10x_<name>/ with README.md (Question, What was changed vs D_REF, Setup + command, Results, Conclusion, Notes), config.yaml, train.log, history.csv, results.md/json, ckpt/; INDEX.md updated; divergence rule v3; checkpoint selection on mid-SNR-band val RMSE as E70b_ref; selection on val only; test once per confirmed model; metrics as before (CBF/ATT RMSE, MAE, bias, CCC overall, per SNR bin 2–5 / 5–10 / 10–20 / 20–40 / 40–60, per ATT band, noise-free; gap to Bayes and closure %; calibration SD of standardised errors per SNR bin; interval coverage at 90 %; parameters; training time; inference time per 1M signals). Log in docs/progress.md.
- Leakage rule: Bayes targets are computed only on training (and validation) signals, never on test signals. The Bayes prior must be the 2-D histogram of the training truths and its SNR marginalisation must match the training SNR distribution (as E06).

## D1 — Bayes-teacher distillation
Distillation set. Create a fixed set of noisy PLD3 training signals (same generator, truths and noise model as KIRA-S training; σ̂ from the N averages). Time bayes_kira.py on 10,000 signals first and choose the size: 1,000,000 if the estimated time is ≤ 3 h on the GTX 1650, otherwise 500,000. For each signal store: posterior mean and variance of log(CBF + 1), CBF and ATT; posterior median; and the marginal posterior histograms of log(CBF + 1) and ATT on the D2 grids below (float16). Save to data/distill_pld3/ with a manifest and SHA-256. Check on 20,000 val signals that the posterior-mean RMSE vs truth matches E06's optimum for the same SNR mix.
Training. Each batch mixes distillation-set signals (fixed noise, Bayes targets) with fresh-noise signals (truth targets) in proportion p. Distillation loss = MSE of the predicted point estimates to the posterior means (z-scored) + a moment-matching term (predicted mean and variance vs the posterior's, as a Gaussian KL) for CBF and ATT. Truth loss = D_REF's loss.
| ID | Variant |
|---|---|
| E101 | p = 0.5, distillation weight 1.0 |
| E102 | p = 1.0 (only distillation targets; truth loss off) |
| E103 | p = 0.5, distillation weight 0.3 |

## D2 — Grid-posterior head
Replace the CBF mixture head and the ATT expert mixture output (router and experts may stay as feature extractors; document the choice) with categorical heads:
- CBF: bins over the offset δ = log CBF − s − log(6000λ/2α) (i.e. over the M5 correction term), not over CBF itself, so that exact scale equivariance is kept. 128 bins covering the range of δ observed in training (report it), with a small margin.
- ATT: 100 bins over 0.1–4.1 s.
- Loss: cross-entropy against a Gaussian-smoothed one-hot target at the true value (bin-width smoothing), or, in E106, KL to the Bayes marginal histograms from D1.
- Outputs: posterior mean (used for RMSE), median (for MAE), 5 %/95 % quantiles (intervals; report coverage). Keep the scale-equivariance and PLD-permutation unit tests passing.
| ID | Variant |
|---|---|
| E104 | grid heads, smoothed-one-hot cross-entropy |
| E105 | E104 with 64 CBF / 50 ATT bins (resolution check) |
| E106 | E104 trained with KL to the D1 Bayes marginals on the distillation-set part of each batch (p = 0.5) — only after D1's set exists |

## D3 — Unrolled physics refinement (hybrid model-based)
After D_REF's estimate θ₀ = (log CBF, ATT) with predicted covariance Σ (from its variance heads), apply T differentiable steps of damped Gauss–Newton on the MAP objective
J(θ) = Σ_k w_k (ȳ_k − f_Buxton(θ; w_k))² / σ̂²_pool + (θ − θ₀)ᵀ Σ⁻¹ (θ − θ₀),
with f the plain single-T₁ Buxton model of physics.py, σ̂_pool the pooled noise estimate, a learned damping λ_t per step (softplus, initialised so the first run starts close to θ₀), and θ clamped to the training ranges. The max(0, ·) kinks of the Buxton model need a smooth version for the Jacobian (softplus with a small temperature; check that f is unchanged to < 1e-4 relative). Train end to end with D_REF's loss on the refined output; the network still receives the same inputs.
| ID | Variant |
|---|---|
| E107 | T = 2 steps |
| E108 | T = 4 steps |
| E109 | T = 2, prior term off (pure likelihood refinement from θ₀; tests whether the network prior matters) |
Report especially the high-SNR and noise-free results, the low-SNR results (the prior should prevent the refinement from making SNR 2–5 worse), inference time and any non-finite steps.

## Combine, confirm, test
- Val screen every candidate vs D_REF (same seed) with the Stage-B rule; write experiments/PART_D_val_screen.md.
- 3 seeds of the best candidate of each of D1, D2 and D3 that passed, and of compatible combinations (e.g. D2 + D1 = E106-style, D1 + D3, D2 + D3). Pick D_BEST by the 3-seed mean of val CBF RMSE with ATT not worse beyond its CI.
- Test once (3 seeds each): D_REF, the best of D1, D2, D3, and D_BEST on test_signal, test_snr_signal (10–50 and noise-free) and test_voxels; gap to Bayes and closure for CBF and ATT; coverage of the 90 % intervals.
- PLD6: train D_BEST at PLD6 (1 seed; D1 needs its own PLD6 distillation set only if D1 is part of D_BEST — then use 500,000 signals). Report its gap to the PLD6 Bayes optimum.
- If E07_SUMMARY.md exists: port D_BEST to the s7 benchmark with the SNR input (as the best E07 KIRA-S model, 3 seeds; D1 there needs Bayes targets under the s7 prior with SNR known) and add it to the E07 target table next to H-DELM and E07a.

Write experiments/PART_D_SUMMARY.md: one table (Bayes, old KIRA-S3, E78, D_REF, D1/D2/D3 bests, D_BEST; 3-seed mean ± SD) overall and per SNR bin; what each method changed, with CIs; parameters and run times; and the recommended final signal model. Push, then continue with the queue (remaining s7 Stage-1, then Stage 2/3 ablations with the recommended final model as the reference). STOP before any spatial or 2D work and ask me.

Update (user, 2026-12-16 ~09:35): E07 is dropped, so Part D's s7 port is not run. After Part D: Stage 2/3 ablations on Part D's
recommended final model, then one final s7 check (final model + SNR input as E07 defines it: ℓ = log(σ/σ_ref) + noise-free
flag, known σ fed as ρ, scalar into g and the router; 3 seeds on the DNN's s7 data; E07_0 bound; E07f robustness σ × 0.7–1.3;
reported next to H-DELM, DNN-G and the bound at SNR 10 and 15, comparison with H-DELM stated as unpaired; ~3 h). Then stop.
