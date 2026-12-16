# Claude Code prompt — KIRA-S: better loss functions and fewer trainable parameters (signal-level)

Paste everything below the line into Claude Code, opened in `D:\fiinal year project\s8 work\kira_net\`, on branch `signal-experiments`. Queue it **after** the running Stage C (E78_s3, E79, E78_pld6, STAGE_BC_SUMMARY) and E07.

---

Read `experiments/INDEX.md`, `experiments/STAGE_BC_SUMMARY.md`, `experiments/E06_bayes_kira/`, `experiments/E70_diag/`, `experiments/E73_cbf_mix/`, `experiments/E74_wide/`, `experiments/E78_combined/`, `experiments/e7code/`, `experiments/kscode/`, `code/signal/` and, if finished, `experiments/E07_SUMMARY.md`, before changing anything.

**Scope:** KIRA's own signal benchmark, PLD3 first, PLD6 to confirm (val, test_signal, test_snr_signal, test_voxels). No spatial, slab or 2D training. Part C ports the winners to the s7 benchmark only if E07 is finished.

## Why

- **Loss:** KIRA-S3's remaining CBF gap to the Bayes optimum is a low-SNR variance problem (E70_diag: 82 % at SNR 2–5). The biggest win so far came from fixing a mis-specified output distribution (E73 mixture head, a third of the gap). Standard Gaussian NLL down-weights high-variance (low-SNR) samples, and the λ-weighted linear CBF loss gave opposite signs on the two benchmarks (E15av3 helped on s7, E72a hurt here). Better-founded losses may close more of the gap.
- **Parameters:** E74 (202k params) was no better than 80k, so capacity is not the bottleneck. A smaller model should keep accuracy and train and run faster.

## Reference and comparison rules

- **Reference = E78 configuration** (E73 mixture CBF head + pooled σ̂ + pooled-noise scalar + λ_lin 0.02), 82,613 parameters. Use the 3 seeds already trained (E78, E78_s2, E78_s3) as the reference distribution.
- **Seed noise is large** (E78 vs E78_s2: 50 % vs 25 % gap closure), so: screen every candidate with **one seed (seed of E78)**, then confirm the best candidates of each part with **3 seeds**, and compare 3-seed means (paired by seed) to E78's 3 seeds. Only 3-seed results count as conclusions.
- Everything else as before: all on D:; never overwrite; new code behind flags with defaults unchanged (`check_kiras_val.py` and sig_tests must pass); one folder per experiment `experiments/E8x_<name>/` with README.md (Question, What was changed vs reference, Setup + command, Results, Conclusion, Notes), config.yaml, train.log, history.csv, results.md/json, ckpt/; INDEX.md updated; divergence rule v3; checkpoint selection on mid-SNR-band val RMSE as E70b_ref; selection on val only, test once per confirmed model; report CBF/ATT RMSE, MAE, bias, CCC overall and per SNR bin (2–5, 5–10, 10–20, 20–40, 40–60) and ATT band, gap to Bayes with closure %, calibration (standardised error SD per SNR bin), parameters, training time, inference time per 1M signals. Log in `docs/progress.md`; commit after each part; no push/merge without asking.

## Part A — Loss functions (≈1 h per single-seed run)

Implement each as a flag; unit-test each loss on toy inputs (gradient check, and that it reduces to the old loss where stated).

| ID | Loss change (everything else = E78) | Notes |
|---|---|---|
| E80 | **β-NLL** (Seitzer et al. 2022) on both CBF and ATT heads, β = 0.5: per-sample NLL multiplied by stop-gradient(σ²)^β | for mixtures use the mixture variance; β = 0 must reproduce E78 exactly |
| E81 | β-NLL, β = 1.0 | |
| E82 | **Split mean / uncertainty**: point-estimate path trained with MSE on z-scored linear CBF and z-scored ATT; variance (and mixture weights/spreads) trained with NLL with the point estimate detached | targets the posterior mean (RMSE-optimal) directly; replaces λ_lin |
| E83 | **CRPS** instead of NLL for the CBF mixture (in log CBF) and the ATT mixture; closed form for Gaussian mixtures: CRPS = Σᵢ wᵢ A(y − μᵢ, σᵢ²) − ½ Σᵢⱼ wᵢwⱼ A(μᵢ − μⱼ, σᵢ² + σⱼ²), with A(m, s²) = 2s φ(m/s) + m(2Φ(m/s) − 1) | check the formula against Monte-Carlo CRPS on random mixtures |
| E84 | **SNR-balanced weighting**: weight each sample's loss so every SNR decade contributes equally (weights from the training SNR distribution, normalised to mean 1) | tests whether high-SNR samples dominate the gradient |
| E85 | E78 with λ_lin removed (pure NLL + mixture) | isolates the λ_lin 0.02 contribution |

Val screen each against E78 (same seed) with the pre-registered Stage-B rule. Then run **3 seeds** of the best one or two (prefer different mechanisms, e.g. one β-NLL and one split/CRPS) and of any combination that is compatible (e.g. E82 + E80), paired against E78's 3 seeds. Pick **LOSS_BEST** by the 3-seed mean of val CBF RMSE with ATT not worse beyond CI. Write `experiments/PART_A_LOSS_SUMMARY.md`.

## Part B — Fewer trainable parameters (≈1 h per single-seed run)

Start from E78 with LOSS_BEST (call it B_REF). Print a per-module parameter count first (token encoder, trunk, router, experts, CBF head g, r, variance heads) and put it in the summary. One reduction per experiment:

| ID | Change | Expected saving |
|---|---|---|
| E90 | trunk width 64 → 48 | ~40 % of the trunk |
| E91 | trunk width 64 → 32 | ~75 % of the trunk |
| E92 | trunk blocks 4 → 2 | ~50 % of the trunk |
| E93 | token encoder: 2 transformer layers → 1 | ~8k |
| E94 | token width d 32 → 24 (and pool) | ~40 % of M1 |
| E95 | expert hidden 64 → 32 (each of the 3 experts) | ~50 % of M4 |
| E96 | CBF head g hidden width halved | ~50 % of g |
| E97 | Fourier time features 8 → 4 pairs | small; tests whether 8 are needed |

Single seed each; record Δ accuracy vs Δ parameters. Then build **E98_lite**: combine every reduction whose val CBF RMSE and ATT RMSE are within the CI half-width of B_REF (no significant loss), applying the largest savings first and re-checking on val after each addition; stop adding when a step costs accuracy. Target ≤ 40k parameters. Run **3 seeds** of E98_lite. Also run 3 seeds of an "aggressive" variant (≤ 20k parameters) to map the accuracy-vs-size curve.

Write `experiments/PART_B_LITE_SUMMARY.md` with:
- a table and a plot of accuracy (val CBF RMSE, ATT RMSE, 3-seed mean ± SD) vs parameters for B_REF, every single reduction, E98_lite and the aggressive variant (Pareto front);
- training time per epoch, total training time, inference time per 1M signals, and TorchScript/ONNX export inference time for B_REF vs E98_lite.

## Part C — Test, confirm and port

1. Test once (3 seeds each) on test_signal, test_snr_signal (10–50, noise-free) and test_voxels: old KIRA-S3, E78, LOSS_BEST model, E98_lite. One table with gap-to-Bayes closure for CBF and ATT.
2. PLD6: train LOSS_BEST and E98_lite at PLD6 (1 seed each); report their gap to the PLD6 Bayes optimum.
3. **Only if `E07_SUMMARY.md` exists:** port LOSS_BEST and E98_lite to the s7 benchmark with the SNR input (same setup as the best E07 KIRA-S model), 3 seeds each, and add them to the E07 target table (H-DELM, E07a DNN + SNR, SNR-known bound) at SNR 10 and 15.

Write `experiments/LITE_LOSS_SUMMARY.md` (final tables, what helped, by how much with CIs, the recommended final signal model with its parameter count) and **STOP**. Do not start Stage 2/3 ablations or any spatial/2D work without asking. If the spatial work is approved later, the same lite/loss changes should be applied to spatial KIRA, together with the KIRA-3 backward-pass slowdown found in `results/kira6_2d/benchmark.md` (backward 2.4× slower than KIRA-6).
Update (user, 2026-12-16 ~08:45): push after each part without asking. After this job: E07 (docs/E07_SNR_Input_Prompt.md),
then the remaining s7 Stage-1, then the Stage 2/3 ablations (approved) with the model LITE_LOSS_SUMMARY.md recommends as
the reference. E84 is a control and stays as specified; no further SNR-weighting runs if beta-NLL or the split loss wins.
Update (user, 2026-12-16 ~09:35): C.3 (s7 port) is dropped; replaced by the final s7 check after Part D and the ablations.
