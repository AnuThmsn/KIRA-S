# Accuracy track (user, 2026-12-16 ~09:45) — supersedes earlier queue instructions

Priority change: accuracy track only. Focus on three things: (1) losses, (2) noise handling, (3) output heads. Defer everything else (don't delete it; mark it "deferred" in INDEX.md): Part B (lite), Part C.2 (PLD6), Part D3 (unrolled refinement, E107–E109), Stage 2/3 ablations, E07, the remaining s7 Stage-1 runs. If anything deferred is running now, let the current epoch finish and save, then stop it.

New queue (run back to back, push after each step):
1. Losses: finish Part A. E82–E85 screens, then E86 (β-NLL β = 0.75), the combination screen, 3-seed confirmations, and PART_A_LOSS_SUMMARY.md. Pick LOSS_BEST by the 3-seed mean of val CBF RMSE with ATT not worse beyond its CI. LOSS_BEST is the reference for steps 2–3.
2. Noise handling: two new screens (1 seed each vs LOSS_BEST, same rules and folder/README format; E70_diag showed the true σ closes a third of the gap, so a better SNR estimate is the lever):
   - E110, auxiliary SNR loss: a small head on the trunk predicts log σ (true value from the simulator), with loss weight 0.1. It forces the features to carry the SNR.
   - E111, average-set input: feed all N averages per PLD to the token encoder (a permutation-invariant set encoder over averages, then pooled into the token) instead of only the mean and σ̂, so the network can learn its own noise estimate. Keep scale equivariance and the unit tests passing.
3. Output heads and targets (from Part D, docs/KIRA-S_PartD_Prompt.md): D2 grid-posterior head (E104, E105) and D1 Bayes-teacher distillation (the distillation-set timing run first, then E101–E103 and E106). Use LOSS_BEST (plus any kept step-2 change) as D_REF.
4. Combine and confirm: 3 seeds of the best candidates from steps 2–3 and their compatible combinations. Test once (3 seeds each) on test_signal, test_snr_signal and test_voxels against the Bayes optimum, the old KIRA-S3, E78 and LOSS_BEST.
5. Write ACCURACY_TRACK_SUMMARY.md with one table (3-seed mean ± SD, gap to Bayes and closure %, overall and per SNR bin), what each change did with CIs, the parameter count of each model, and the recommended model. Push and STOP. Ask me before resuming the deferred items.

Note (Claude, 2026-12-16): the frozen val / test sets store only ȳ and σ̂, not the individual averages. E111 is evaluated on
per-average versions regenerated from each set's stored seed into new files, accepted only if they reproduce the stored
ȳ and σ̂ exactly (to the float16 storage precision); the frozen sets are not modified.
