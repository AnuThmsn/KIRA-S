# KIRA-Net v2 — progress log

## 2026-12-13 — Setup and startup report
- Created kira_net\ folder tree and s8 work\cache\{torch,xdg,hf,cuda,mpl,pip}.
- envguard.py (process-local temp/cache redirection) and diskguard.py (C: < 3 GB / D: < 10 GB guard + restricted cleanup) written.
- Startup report: C: 22.55 GB free, D: 78.38 GB free. Temp-file test landed on D:. CUDA OK (GTX 1650). C: change during run: -0.1 MB.
- **Finding:** none of the existing code named in the brief is present on D: or in the user profile:
  code\asl_sim_v2.py, asl_datasets.py, ia_sap_v2.py, iasap_inference.py, IL-NPE, nap_asl\, env_setup\activate_asl.ps1, envs\asl.
  Project root holds only papers\ and .github\.
- System Python 3.10.11 (C:\Users\...\Python310) already has torch 2.5.1+cu121, numpy 2.2.5, scipy 1.15.3, psutil 7.2.1, PyYAML, matplotlib 3.10.8 — no install needed.

## 2026-12-13 — Brief replaced by v2 (KIRA-3 vs KIRA-6); Step 0 and Step 1 physics done
- Brief v1 work superseded. Kept: envguard.py, diskguard.py, config.py, startup report.
- User decision stands: existing code absent, so build from the brief; system Python 3.10.11 is used.
- configs/physics.yaml holds the section 1 constants.
- physics.py rewritten for the single-T1 (R1a) model, plus dispersion (closed form + 10 ms conv1d reference) and the macrovascular term.
- Physics tests (all pass):

  | Test | Result |
  |---|---|
  | Closed form vs NumPy | 2.9e-16 |
  | Case formulas vs single expression | 3.2e-16 |
  | dM/dATT after arrival | 1.4e-17 |
  | gradcheck | pass |
  | θ → 0 limit | 9e-6 (conv1d), 2.6e-6 (closed form) |
  | Closed form vs conv1d | 7e-5 |

- Two bugs fixed in the numerical dispersion reference: (a) a grid cell straddling TI; (b) the gamma kernel was renormalised after truncation at 5 s.
- **PLD3 = [1.525, 2.025, 3.025] s (frozen).**
  - Selected by mean Bayesian CRLB. The prior's information is added, because the plain CRLB is infinite for every subset when ATT ≤ w₁.
  - The same subset wins at every SNR from 3 to 30.
  - Details in docs/pld_choice.md.
- inventory.md rewritten for v2.

## 2026-12-13 — Simulator, model, losses, baselines and evaluation code written
- **Vessel trees.**
  - Space colonisation on the GPU takes about 2.3 s per tree plus 0.5 s to rasterise, well over the 0.2 s rule, so a bank of 2,000 trees is being built.
  - Trees have about 30k nodes, so node lists would exceed 500 MB. The bank stores rasterised fields instead: transit time as uint8 (per-tree scale) plus the inlet ID as uint8, about 393 MB in total.
  - Sampling applies flips, an in-plane 90° rotation and spatial rescaling (0.9–1.1).
- phantoms.py and kira_sim.py written. Paired 3/6-PLD acquisitions come from one PLD6 acquisition: PLD3 is a subset of PLD6, so shared PLDs reuse the same noise draws.
- **Residual basis.**
  - 200,000 dispersed + macrovascular curves; J = 4 components explain 81.6 % of the variance (8 explain 97.0 %).
  - The cubic spline beat 8 RBFs on a fine 0.05 s grid (RMSE 0.0052 vs 0.0138), so the spline is used.
- **Model.** 129,487 parameters:

  | Module | Parameters |
  |---|---|
  | M1 | 20.3k |
  | FiLM | 14.7k |
  | M3 | 68.7k |
  | M4 | 9.9k |
  | M5 | 13.6k |
  | M6 | 2.2k |

  This is within the 120–220k range; the layer sizes are exactly as the brief specifies, so the total is below the ≈160k target.
- **Model tests (all pass):**
  - permutation invariance: 1e-6 relative on CBF;
  - scale equivariance: CBF exact to 1e-6, invariants unchanged to 4e-5;
  - K = 3, K = 6 and mixed batches: mixed matches K = 3 alone exactly;
  - all-zero patch: no NaNs.
- LM solver: the analytic Jacobian matches autograd to 7e-18; noiseless 6-PLD recovery is better than 1e-6.
- Metrics: Lin's CCC matches a hand-computed example (0.785714); TOST sanity checks pass.
- **Baselines.**

  | Baseline | Parameters | Loss |
  |---|---|---|
  | Kim H-CNN | 14.6k (3 PLDs) / 19.7k (6 PLDs) | RMSE |
  | Luciw U-Net | 85k / 86k | L1; MC dropout with 50 passes |
  | QTMnet-style + CBAM | 194k | L1 |

- **Eval-set storage.** Storing all 4 averages would take about 5.4 GB for 564 patches, so the sets store per-PLD mean + σ̂ in float16 (about 2.7 GB raw), as the brief allows. Dense clean signals are recomputed from the stored truth.
- **Calibration set.** calib (like val and test_main) uses the main model with no robustness extras, so conformal intervals match test_main's distribution. calib cycles through the same SNR levels.
- Bug fixed: the attention mask is now boolean, so it works under fp16 autocast.

## 2026-12-13 — Budgets revised by the user (replaces §8a)

| Item | New setting |
|---|---|
| Training patch | 16×48×48. Bank trees (24×64×64) are randomly cropped, keeping the physical voxel scale. Evaluation uses the frozen 24×64×64 sets. |
| KIRA-6 and KIRA-3 | 100,000 fresh patches each, identical schedules. Early stopping only after 60,000, patience 5 epochs (≥0.5 % val improvement). Cosine LR and curriculum shares run over the 100k budget. |
| KIRA-3-D | 20,000 |
| Kim H-CNN ×2 | 25,000 each (warm-up 150 steps) |
| Ablations | priority 1 only: abl_full re-run + M4-single, no-M2, no-M3; 15,000 each (warm-up 150) |
| Luciw and QTMnet | optional queue only (25,000 each) |
| NLLS-3/6 | run inside evaluate.py |

- cudnn.benchmark is enabled.
- **Training noise shortcut for N > 4.** The per-PLD mean is drawn as N(ΔM, 2σₙ²/N), the high-SNR Gaussian limit of |C+n₁| − |L+n₂|. σ̂² is drawn as (2σₙ²/N)·χ²_{N−1}/(N−1), using the Wilson–Hilferty approximation. N ≤ 4 still simulates every complex average.
- The simulator now returns ybar and σ̂ instead of every average. Eval sets (N = 4) are unaffected.
- Runs record fresh voxel curves (brain voxels) as well as fresh patches.
- Run order: main queue (configs/queues/main.json), then the optional queue:
  1. KIRA-6
  2. KIRA-3
  3. KIRA-3-D
  4. Kim-3, Kim-6
  5. ablations
  6. calibrate
  7. evaluate (NLLS included)
  8. tables

## 2026-12-13 01:30–02:10 — Fast plan (user priority: first KIRA-3 vs KIRA-6 result within ~3 h)
- **Tree bank** stopped at 1,000 trees, as the user instructed; 197 MB.
- **ATT band shares** (24×64×64, plain model, 40 patches): A/B/C = 35/58/7 %. The target is roughly 40/40/20.
  - Retuning the GM range (low end 0.5–1.1 s, high end 2.2–2.5 s) only reached 30/60/10, so it was reverted.
  - Band C is capped because healthy GM ATT is limited to ≤ 2.5 s; only WM (+0.2–0.5 s) and stenosis exceed 2.525 s.
  - Reported as is; band C CIs will be wider.
- **Frozen sets** val (64) and test_main (300 patches; generation took about 5 min, so it was not cut to 150), about 1 GB. Manifests verified. calib and test_shift are postponed.
- **Fast-run configuration.**
  - Training on 6×48×48 2.5D slabs (user), with M3 kernels (3,7,7) and replicate padding in z.
  - Plain single-T1 simulator only (robust share 0); residual term off and M6 residual basis off; M6 Buxton re-synthesis on.
- **Overfit test** (4 fixed patches, 240 steps, still in LR warm-up): loss fell from 175 to 30; final MAE CBF 4–13, ATT 0.10–0.42 s.
- **Speed fix.** Fused attention failed at B = 8 (more voxel tokens than the CUDA launch grid allows) and was slow. It was replaced by explicit einsum attention over K ≤ 6, which halved the step time; model tests still pass.
- **Benchmark** (6×48×48):

  | Component | Time per patch |
  |---|---|
  | Forward + backward (B = 8, 2.67 GB VRAM) | 0.137 s |
  | Simulation | 0.035 s |
  | Preprocessing | 0.006 s |
  | Full validation (64 patches, 24×64×64), per epoch | 25 s in total |
  | NLLS on one test patch | 1.2 s |

- **Smoke test:** epoch, validation, checkpoint, resume and disk guard all OK; C: change 0 MB.
- **Budget N = 18,000 patches** for KIRA-6 and for KIRA-3, in epochs of 4,500 (≈ 55 min each). Early stopping allowed after 10,800 (60 %), patience 3. Batch 8 with no accumulation; warm-up 250 steps.
- **Estimate:** about 2.2 h in total (55 + 55 min training, about 20 min evaluation). Launched 01:55 via configs/queues/fast.json.
- A dry run of evaluate.py and report_tables.py (smoke weights, 3 patches) completed end to end. The CPU cost timing was trimmed to 1 run.
- **Later queue** (configs/queues/later.json; not started): distillation, Kim ×2, ablations, Luciw, QTMnet.

## 2026-12-13 04:10 — Final retrain queued (user request)
- Fresh retrain (no warm start) for KIRA-6 then KIRA-3, identical schedule: 6x48x48 slabs, epochs of 4,500 (4,496 after batch rounding),
  budget 40,000 -> 8 whole epochs = 35,968 slabs; cosine LR over the 40k budget (5,000 steps), warm-up 5 % (250 steps);
  early stopping allowed after 25,000 slabs, patience 3 epochs (improvement >= 0.5 %), keep best.pt.
- Queue configs/queues/final.json, supervisor PID 23916 waiting on the fast queue (`jobs.py final.json --after fast`).
  Steps: archive fast results to results/preliminary_fast -> train kira6_final -> train kira3_final -> evaluate test_main (KIRA_RUNSET=final) -> tables.
- Estimate: KIRA-6 done ~06:15, KIRA-3 ~08:05, tables ~08:30 (target 09:00).
- Fix (before final runs): the 0.5 % improvement test is now relative to |best| (val loss is negative; the old form was too lax). The fast runs used the old test. KIRA-6 fast improved every epoch, so its best.pt is unaffected. KIRA-3 fast still to be checked when it finishes.
- 04:2x User request: after everything, test KIRA-6 vs KIRA-3 on unseen data (MAE, Lin's CCC, RMSE).
  Appended to final queue: generate test_unseen (new, 100 patches, seed 9005, test_main distribution) and test_shift
  (100 patches, seed 9003, dispersion/macrovascular shift), evaluate both with final checkpoints, compare_unseen.py ->
  results/unseen_comparison.md (+ KIRA-3 − KIRA-6 paired differences with CIs). Est. +25 min (~09:00).

## 2026-12-13 05:00 — Fast (preliminary) results; final queue running
- Fast queue complete 04:59 (KIRA-3 fast 4 epochs / 17,984 slabs; epochs took ~23 min vs ~13.6 min for KIRA-6 fast; a short profile
  shows no KIRA-3-specific cost, cause not identified). Preliminary tables archived to results/preliminary_fast/.
- Preliminary test_main (300 patches): CBF MAE KIRA-6 2.10, KIRA-3 2.95, NLLS-6 3.29, NLLS-3 4.41; ATT MAE 0.039 / 0.099 / 0.111 / 0.329 s.
- TOST (KIRA-3 vs KIRA-6, GM per-patch MAE): CBF equivalent overall, band A, band B; not shown for band C (diff 2.91, CI 2.45-3.38).
  ATT equivalent band B; not shown band C (0.074 [0.060, 0.088]); band A fails as expected.
- Final queue started 05:00 (KIRA-6 final). Revised estimate: KIRA-6 ~07:00; KIRA-3 ~08:50 at KIRA-6 speed or ~10:00 at the fast-run
  speed; final tables ~09:10-10:20; unseen comparison ~25 min later. The 09:00 target will probably be missed.

## 2026-12-13 10:31 — Final queue complete
- KIRA-6 final 06:53, KIRA-3 final 09:57 (both 8 epochs, no early stop), tables 10:16, unseen comparison 10:31. Report: results/report.md.

## 2026-12-13 10:35-11:00 — Signal (voxel-wise) experiment set up and launched
- Code in code/signal/ (sig_common, sig_data, sig_model, sig_tests, sig_train, sig_eval, sig_report); config configs/signal/signal.yaml;
  data in data/signal/ (0.58 GB incl. test_snr_slab 0.54 GB; all manifests verified); results -> results/signal/.
- SNR reference for signal sets: mean GM dM/M0 at 1.525 s over training voxels = 0.005904.
- Noise check: robust residual SD matches theory (0.49 vs 0.50); the plain SD is inflated by label inversion where dM > control
  (control = 1 - bs, bs up to 0.98) — inherited from the slab simulator's magnitude model, kept for consistency.
- N = 1 sigma_hat: sigma_pwi * sqrt(chi2_26/26), mimicking the slab pipeline's 26-neighbour residual estimate.
- MLP target uses log(CBF + 1) (CBF = 0 infarct voxels), not log CBF.
- KIRA-S: 79,887 params (M1 20,288; trunk 36,096; M4 13,068; M5 10,435; M6 re-synthesis only). MLP-6 50,818, MLP-3 50,434.
  Invariance tests pass (permutation, joint scale, K3 vs K6-masked: <= 1.5e-6).
- Speed: eager KIRA-S step 75 ms (CPU launch-bound). Training step captured as a CUDA graph (pure PyTorch);
  verified against the eager step over 20 steps (rel. param diff <= 1.4e-4); 10 ms/step. Fused AdamW.
- Queues: sig_a (tests, KIRA-S6, MLP-6) and sig_b (KIRA-S3, MLP-3) in parallel from 10:51; sig_eval (eval + report) after both.
- 11:45 KIRA-S3/S6 (first runs) diverged to NaN at epochs 7 / 14 (graph step had no non-finite guard; NaN epochs ran until
  patience fired). Evaluation stopped. Runs archived to checkpoints/signal/_diverged_*. Fix: in-graph guard — a non-finite
  loss or grad norm skips the step exactly (LR 0, grads 0, optimiser state restored; verified against eager to 7e-5) and is
  counted per epoch; non-finite val loss stops the run (exit 3). KIRA-S3/S6 retrained from scratch (queues sig_k6, sig_k3),
  eval + report in sig_eval2. MLP-6/3 kept: no NaN; early-stopped at epochs 35/44 (best 15/24).
- 11:53-12:15 Diagnosis (results/signal/diagnosis/diagnosis.md): re-synthesis term explodes via log CBF (M5_r largest grads);
  gradients overflow; spikes from epoch 3 at LR 3e-4. 12:17 retrain of all four signal models with the requested stabilisers
  (queues sig3_a, sig3_b, sig3_eval). Old runs archived (_diverged_*, _stopped_guard_only_*, _v1_mlp*).
- 14:18 Signal experiment complete: results/signal/signal_table.md, snr_sweep_table.md, snr_sweep_{signal,slab}.png,
  snr_3v6_comparison.md, signal_learning_curves.png. Training: KIRA-S6 68 ep (best 48), KIRA-S3 73 (best 53), MLP-6/3 61 (best 41),
  all early-stopped; skipped steps 15 / 36 / 0 / 0. NLLS on test_voxels reproduces the slab main table exactly (identical voxels).
- Outlier: KIRA-S6 on test_snr_slab, one voxel (~1 in 1 M; true CBF 56, ATT 2.96 s, pGM 0.39) has a chance near-zero sigma_hat at
  PLD 1.025 s (120x below its other PLDs) -> 1/sigma^2 weighting puts all weight on a ~0 signal -> predicted CBF ~4e5 at every
  noisy level (same noise draws scaled across levels). Dominates CBF RMSE/CCC (e.g. SNR 20: RMSE 291 / CCC 0.006; without it
  1.89 / 0.993). Reported as is; not corrected post hoc. Candidate fix (needs user decision, set on validation): floor sigma_hat
  relative to the voxel's median sigma_hat over PLDs (the slab pipeline floors at 0.1 x median).
- 14:41 Committed and pushed everything (code, configs, results, logs, best checkpoints, manifests; data excluded) to github.com/AnuThmsn/KIRA-S, branch main, commit f81d5c8.

## 2026-12-14 — follow-ups (user request: calib + conformal, sigma median floor, kira3_fix)
### 1. Conformal calibration
- calib set generated 00:11-00:12 (eval_sets calib, n 100, seed 9004; manifest verified; 10 x 32 MB).
- calibrate.py now uses the active run set (methods.KIRA_RUNS; KIRA_RUNSET=final -> kira3_final, kira6_final).
- Queue configs/queues/calib.json: gen_calib_set -> calibrate_final -> evaluate test_main (coverage is computed in
  evaluate.py from conformal.json; predictions are deterministic, so the point metrics are unchanged) -> report_tables.
- 00:13 calibrate.py (KIRA-3, KIRA-6 final) -> checkpoints/kira{3,6}_final/conformal.json. Raw Gaussian 90 % coverage before
  conformal: ATT 0.945 / 0.926, CBF 0.895 / 0.889 (KIRA-3 / KIRA-6). 00:33 evaluate test_main + report_tables done;
  main_table.md and equivalence.md byte-identical to before. Conformal 90 % coverage on test_main (results/eval/secondary_test_main.md):
  KIRA-3 ATT 0.898 (band A 0.880, B 0.906, C 0.918), CBF 0.901; mean widths ATT 0.356 s, CBF 11.4.
  KIRA-6 ATT 0.901 (A 0.903, B 0.900, C 0.901), CBF 0.903; widths ATT 0.131 s, CBF 8.2.
### 2. Signal models: median sigma_hat floor

### 2026-12-14 — Task 2: median σ̂ floor (val check → applied)
- `sig_common.floor_sig(..., med_frac)`: σ̂ ← max(σ̂, 1e-4·‖ȳ‖, med_frac·median_PLD(σ̂)); enabled by env `KIRA_SIG_MED_FLOOR` (default 0 = old behaviour). Spatial KIRA inputs in sig_eval keep the 1e-4 floor only.
- Val check (`sig_floor_check.py`, results/signal/floor_check.md), no retraining:
  - KIRA-S3: CBF MAE 3.0180 → 3.0180 (Δ −3.6e-6), ATT MAE 0.18816 → 0.18816 (Δ −3.5e-7); RMSE 5.3970 → 5.3971.
  - KIRA-S6: CBF MAE 2.4071 → 2.4068 (Δ −3.0e-4), ATT MAE 0.08845 → 0.08844; RMSE 4.4508 → 4.4497.
  - Rule "val MAE not worse" met for both → floor 0.1 applied. Effect on val is negligible (it targets rare near-zero σ̂ outliers).
- Old outputs kept: results/signal/*_nofloor.{md,csv,png,npz,json}.
- Queue `configs/queues/followup.json`: sig_eval + sig_report with KIRA_SIG_MED_FLOOR=0.1, then Task 3 (train kira3_fix, evaluate test_main/test_unseen into results/kira3_fix/, report_tables, compare_unseen, compare_fix.py).

### 2026-12-14 — Pure-2D spatial KIRA (kira6_2d): code, tests, queues
- `model.py`: `arch.m3_kernel` (default [3,7,7]) and `arch.cbf_kernel` (default [3,3,3]) set the M3 depthwise and CBF-stream kernels; replicate padding unchanged (a kernel of 1 along z gives zero z-padding).
- `losses.cbf_grad_l1(..., axes)` + `train.edge_axes` (default [1,2,3]); passed through `losses.total(edge_axes=...)` from train.forward_loss.
- Backward compatibility: kira6_final and kira3_final checkpoints loaded into the committed (HEAD) model and the new model give bit-identical outputs (max diff 0.0); the gradient loss with default axes is identical (diff 0.0).
- New tests (tests/test_model.py): `test_2d_slice_permutation`: a (1,7,7)/(1,3,3) model gives identical outputs (max diff 0.0) when the 6 slices of a slab are permuted; the default 3-D model is the control (diff 0.197). `test_kernel_defaults`. All model tests pass.
- `configs/kira6_2d.yaml`: kira6_final.yaml + m3_kernel [1,7,7], cbf_kernel [1,3,3], edge_axes [2,3] (verified the only differences besides the name). Same seeds, slabs, budget and schedule.
- `train.py`: epoch records now also log `train_time_s` and `val_time_s` (no effect on training).
- `bench_train.py`: N phase-B steps built exactly as in train.py; per-component times (simulation, input prep, forward+loss, backward, optimiser; synced), unsynced throughput, one full validation pass, peak VRAM for training and validation; optional torch.profiler op table.
- `twod_report.py bench|train|repro`: benchmark report, per-epoch wall time + time-to-target (first epoch with val MAE ≤ 1.05 × kira6_final's final val MAE: CBF 2.058 → 2.161, ATT 0.03887 → 0.04081 s), reproducibility check of existing rows after re-evaluation.
- Evaluation wiring: `KIRA-6-2D` added to methods (final run set, used once its checkpoint exists), report_tables ORDER, PAIRS (KIRA-6-2D − KIRA-6 paired differences) and compare_unseen (KIRA-6-2D − KIRA-6 block). Lesion contrast is computed for every KIRA method automatically.
- Queues (GPU kept exclusive for clean timings): `twod_bench` runs after `followup` (signal floor eval + kira3_fix): 200 steps kira6_final, 200 steps kira6_2d, one full KIRA-3 epoch (562 steps + val) with profiler, report. `twod_train` runs after it: archive current results to results/pre_kira6_2d/, train kira6_2d, training report, evaluate test_main + test_unseen (final run set, now incl. KIRA-6-2D), report_tables, compare_unseen, reproducibility check.

### 2026-12-14 01:09 — Task 2 done: signal eval + report rerun with median σ̂ floor 0.1
- sig_eval (00:35–01:08) and sig_report (01:09) ran with KIRA_SIG_MED_FLOOR=0.1; old outputs in results/signal/*_nofloor.*.
- test_signal: every KIRA-S row unchanged at reported precision (e.g. CBF MAE S6 2.35, S3 2.95; ATT MAE S6 0.083, S3 0.178).
- test_voxels: 6 of 88 KIRA-S rows changed at reported precision; MAE unchanged except KIRA-S3 ATT at SNR 10 (0.189 → 0.188). KIRA-S6 CBF RMSE overall 4.90 → 4.83, CCC 0.963 → 0.964; SNR 5 RMSE 6.06 → 5.70.
- test_snr_slab, KIRA-S6 CBF (the outlier voxel is gone): RMSE at SNR 10/20/30/40/50 = 32.31/291.24/241.37/189.57/131.84 → 3.41/1.89/1.32/1.02/0.85; CCC 0.320/0.006/0.008/0.013/0.027 → 0.977/0.993/0.996/0.998/0.999; MAE 2.33/1.43/1.02/0.80/0.65 → 2.30/1.22/0.85/0.66/0.55.
- test_snr_slab, KIRA-S3 CBF at SNR 30: RMSE 2.76 → 1.65, CCC 0.985 → 0.994 (another rare low-σ̂ voxel); other levels unchanged.
- No retraining.

### 2026-12-14 03:30 — kira3_fix crash (my bug), fixed; queues re-ordered
- train_kira3_fix crashed 6× (01:09–03:26, each at the first validation after ~22 min of epoch 1, before any checkpoint): `KeyError: 'plds'` in forward_loss. The restricted re-synthesis branch read `batch["plds"]`/`batch["y_clean"]`, which training batches have but validation batches do not. My earlier smoke test only exercised a training step. ~2 h 15 min GPU time lost; no results affected.
- Fix: acquired PLDs taken from the model inputs (`x["plds"]`); `eval_sets.dense_clean(d, plds)` now accepts a PLD list, and validate() adds the noiseless signal at the acquired PLDs when `resynth_plds` is not "dense" (same formula and units as the simulator's y_clean). Default ("dense") runs unchanged.
- New queue `fix2` (after twod_bench): `train.py kira3_fix.yaml --smoke` as a gate (runs train + validation), then the kira3_fix training/evaluation steps from `followup`. `twod_train` now waits for `fix2`. Order: benchmark (running since 03:26) → kira3_fix → kira6_2d.

### 2026-12-14 — KIRA-6-2D benchmark (auto, twod_report.py bench)
- Full report: results/kira6_2d/benchmark.md.
- 200 phase-B steps, fwd+bwd s/step: kira6_final 1.093, kira6_2d 0.943; sim 0.265 / 0.264; val pass 24 / 22 s; peak VRAM 2.61 / 2.59 GB.
- KIRA-3 epoch profile (s total): simulation 148, input prep 15, forward + loss 117, backward 1054, optimiser 4, validation 17.

### 2026-12-14 04:07 — KIRA-6-2D benchmark + KIRA-3 epoch profile (results/kira6_2d/benchmark.md)
- 200 phase-B steps, batch 8 × 6×48×48, GPU idle. kira6_final vs kira6_2d (s/step): simulation 0.265 / 0.264; forward+loss 0.320 / 0.300; backward 0.773 / 0.642; forward+backward 1.093 / 0.943 (×0.863); full step 1.398 / 1.258 (×0.900); val pass 23.8 / 22.5 s; peak VRAM 2.61 / 2.59 GB. Params 129,487 / 107,791. Est. epoch 13.5 / 12.2 min.
- KIRA-3 epoch (562 steps + val) = 1,355 s (logged 1,370 s): simulation 148 s, prep 15 s, forward+loss 117 s, **backward 1,054 s** (1.875 s/step vs 0.773 for KIRA-6, ×2.43), val 17 s. Forward is *faster* than KIRA-6 (fewer tokens).
- Cause (torch.profiler): `aten::bmm` 1.39 s/step for KIRA-3 vs 0.12 s for KIRA-6, same 14 calls/step. These are the M1 token-attention einsums over K tokens; with K = 3 the per-voxel 3×3 attention (batched over B·V·heads ≈ 221k) hits a very slow fp16 batched-GEMM path in backward, while K = 6 does not. Everything else in KIRA-3 is cheaper than in KIRA-6.
- Not changed (not asked): a likely remedy is padding the K = 3 tokens to KMAX = 6 with kmask (outputs identical by the existing mixed-K test) or computing the 3×3 attention with elementwise ops instead of bmm; would need its own check before use.

- 04:07 smoke gate passed (`train.py kira3_fix.yaml --smoke`: training step + validation with the restricted re-synthesis run, finite losses, val_time 4 s); full kira3_fix training started 04:07:42. Smoke run files: checkpoints/kira3_fix_smoke/.

### 2026-12-14 07:37 — Task 3 done: kira3_fix trained and evaluated (results/kira3_fix/)
- Training 04:07–07:10, 8 epochs (no early stop), ~1,380 s/epoch (as kira3_final). Final val MAE CBF 2.580 / ATT 0.0884 s (kira3_final 2.776 / 0.0962).
- test_main (300 patches), kira3_fix vs kira3_final, paired (fix − final), 95 % CI: CBF MAE 2.46 vs 2.64 (−0.185 [−0.214, −0.159]), RMSE 4.41 vs 4.85, CCC 0.969 vs 0.962; ATT MAE 0.075 vs 0.085 (−0.0100 [−0.0115, −0.0084]), RMSE 0.141 vs 0.147.
  - Band B ATT MAE 0.042 vs 0.056; band C ATT 0.098 vs 0.142, CBF 5.05 vs 6.06.
  - Band A ATT is worse: MAE 0.127 vs 0.123 (+0.0043 [+0.0022, +0.0065]), RMSE 0.201 vs 0.184, CCC 0.488 vs 0.575 (ATT not identifiable there; the dense PLDs < 1.525 s are no longer supervised).
- test_unseen (100 patches): same pattern. CBF MAE 2.68 vs 2.85 (−0.172 [−0.215, −0.128]); ATT MAE 0.082 vs 0.091 (−0.0082 [−0.0108, −0.0057]); band A ATT worse (+0.0061 [+0.0024, +0.0099]).
- TOST (same frozen margins, kira3_fix vs kira6_final; secondary/post hoc — the pre-registered result remains kira3_final's): CBF GM band C and ATT GM band C now equivalent (mean diff 0.83 [0.66, 1.01], 0.015 [0.011, 0.020] s; final: 1.81 [1.55, 2.07], 0.048 [0.040, 0.055] → not shown). ATT band A / all GM still not equivalent, as expected.
- kira3_final results untouched (results/eval, results/main_table.md). Full tables: results/kira3_fix/fix_vs_final.md, results/kira3_fix/main_table.md, results/kira3_fix/eval/, results/kira3_fix/unseen_comparison.md.

### 2026-12-14 — KIRA-6-2D training summary (auto, twod_report.py train)
- Epochs: 8; mean wall/epoch 757 s (kira6_final 844 s).
- Time-to-target (val MAE within 5 % of kira6_final final): CBF epoch 6 (75 min) vs kira6_final epoch 5 (71 min); ATT not reached vs epoch 8 (113 min).
- Final val MAE: CBF 2.0670 (kira6_final 2.0580), ATT 0.04213 (0.03887).
- Details: results/kira6_2d/training.md.

### 2026-12-14 — KIRA-6-2D re-evaluation: reproducibility of existing rows (auto)
- test_main: max |new − archived| of the per-patch sufficient statistics: KIRA-3 0 (rel 0.0e+00), KIRA-6 0 (rel 0.0e+00), NLLS-3 0 (rel 0.0e+00), NLLS-6 0 (rel 0.0e+00); new rows: ['KIRA-6-2D']
- test_unseen: max |new − archived| of the per-patch sufficient statistics: KIRA-3 0 (rel 0.0e+00), KIRA-6 0 (rel 0.0e+00), NLLS-3 0 (rel 0.0e+00), NLLS-6 0 (rel 0.0e+00); new rows: ['KIRA-6-2D']

### 2026-12-14 10:43 — KIRA-6-2D done: trained, evaluated, tables updated
- Training 07:37–10:15. One crash at 09:41 in epoch 8 (`RuntimeError: CUDA error: unknown error` inside the simulator; GPU/driver fault, epoch 8 had stalled since ~09:05); the supervisor resumed from epoch_0007.pt (same data stream, optimizer state restored) and epoch 8 completed (767 s). Wall times in training.md exclude the stalled attempt.
- Per-epoch wall 726–794 s (mean 757 s vs kira6_final 844 s). Time-to-target: CBF epoch 6 (74.9 min; kira6_final epoch 5, 70.7 min); ATT not reached (final 0.04213 vs target 0.04081; kira6_final reached it at epoch 8). Final val MAE CBF 2.067 / ATT 0.04213 (kira6_final 2.058 / 0.03887).
- test_main overall (KIRA-6-2D vs KIRA-6): CBF MAE 1.96 vs 1.94 (paired +0.024 [0.018, 0.032]), RMSE 3.67 vs 3.66 (+0.017 [−0.004, 0.041]), CCC 0.979 vs 0.979; ATT MAE 0.035 vs 0.031 (+0.004 [0.003, 0.004]), RMSE 0.080 vs 0.075, CCC 0.987 vs 0.989. Band C CBF: −0.016 [−0.062, 0.031] (no difference shown); band C ATT +0.007 [0.005, 0.009].
- test_unseen overall: CBF MAE 2.11 vs 2.09 (+0.019 [0.004, 0.035]), RMSE 4.11 vs 4.12; ATT MAE 0.037 vs 0.033 (+0.004 [0.003, 0.005]).
- Lesion contrast (test_main, median): infarct 0.89 vs 0.88, hyper 0.96 vs 0.95, stenosis CBF 1.00 vs 1.00, stenosis ATT delay 0.98 vs 0.98 — no visible difference.
- Cost per 24×64×64 patch: GPU 0.278 vs 0.301 s, MACs/voxel 177,731 vs 199,427, params 107,791 vs 129,487, peak VRAM 0.73 GB both.
- Reproducibility: existing rows (KIRA-3, KIRA-6, NLLS-3, NLLS-6) identical to the archived results (max diff 0) on test_main and test_unseen. Archive: results/pre_kira6_2d/.
- KIRA-6-2D added to results/main_table.md, results/eval/{stratified_tables,paired_differences,secondary_test_main}.md, results/unseen_comparison.md. test_shift was not re-evaluated (no KIRA-6-2D row there).

### 2026-12-15 — Diagnostics on kira3_final / kira6_final, test_main (no retraining)
- Code: `model.KiraNet.forward(x, oracle=None)` (oracle = dict(att, pi) replaces the predicted ATT/regime probabilities fed to the M5 head g and its ATT derivative; default path unchanged, model tests pass). `diag_eval.py val|test_main`, `diag_report.py`. Report: results/diagnostics/diagnostics.md (+ .json, *_diag_stats.npz).
- Consistency: the normal CBF/ATT statistics equal results/eval/test_main_stats.npz exactly (rel. diff 0.0); val equals the last training-log validation (KIRA-3 2.776/0.0962, KIRA-6 2.058/0.0389).
- (1) Maps: data/maps/test_main/maps_000–029.npz (2.1 GB, git-ignored; fields in README.txt): truth, masks, PV, lesion; per model reported/oracle/log-normal CBF, ATT, ATT variance, log-CBF variance, log(CBF+1) mean/variance, flag, regime probabilities; SNR.
- (2) Oracle ATT + true regime into M5 (test, overall, oracle − normal): KIRA-3 MAE 2.64 → 2.63 (−0.011 [−0.015, −0.006]), RMSE 4.85 → 4.88; KIRA-6 MAE 1.94 → 1.95 (+0.015 [0.007, 0.024]), RMSE 3.66 → 3.84. Band B small gain (KIRA-3 −0.028, KIRA-6 −0.013 MAE); band C worse (KIRA-3 +0.065, KIRA-6 +0.361 MAE; bias −2.68 → −3.20, −1.73 → −2.72). Reading: CBF error is not driven by ATT error through g; g was trained on predicted ATT/regime, so true inputs are off-distribution where prediction and truth differ most (band C). Val shows the same pattern.
- (3) Log-normal mean CBF = exp(μ+σ²/2) − 1. Val overall: KIRA-3 MAE −0.018 [−0.036, −0.001] (not worse), RMSE −0.22, bias −0.64 → −0.26; KIRA-6 MAE +0.020 [0.011, 0.031] (worse), bias −0.24 → −0.01. Test overall: KIRA-3 MAE −0.006 [−0.013, 0.001], RMSE 4.85 → 4.72, bias −0.54 → −0.24; KIRA-6 MAE +0.015 [0.009, 0.022], RMSE unchanged, bias −0.15 → +0.01. Bands A/B slightly worse for both; band C better (KIRA-3 MAE 6.06 → 5.80, RMSE 12.00 → 11.06). Not applied to the reported tables.
- (4) Relative MAE (test, pooled %): CBF KIRA-3 6.53 / KIRA-6 4.78 overall; band A 4.87/3.32, B 6.42/4.85, C 18.98/14.09. ATT KIRA-3 4.91 / KIRA-6 1.79 overall; band A 9.75/2.00, B 2.97/1.43, C 4.83/3.15. Pearson r(relative CBF error, ATT error) over voxels with CBF >= 5: KIRA-3 0.227 [0.191, 0.258] overall (A 0.186, B 0.200, C 0.375); KIRA-6 0.375 [0.337, 0.405] (A 0.512, B 0.304, C 0.384). Spearman 0.07–0.46. Positive: ATT overestimated ↔ CBF overestimated.

### 2026-12-15 — Signal-experiments job, Stage 0 (reproduce the H-DELM benchmark): STOPPED, source not found
- The brief's benchmark source was a `<FILL IN>` placeholder. Searched all of D:\fiinal year project\ (code, notebooks, CSV/JSON/MD, text of 63 PDFs) for "H-DELM"/"DELM" and the table's exact numbers: not present anywhere.
- Closest candidate: s7 work\notebooks\dnn-elm-noise (7).ipynb / dnn-ishida-paper-2-trial.ipynb (4 PLDs 1.525–3.025 s, Rician Mc+Ml noise, 1M training signals, 2,392-point grid; DNN-G / ELM / DNN+ELM). Their SNR 10 CBF RMSE 4.20–4.27 and ATT RMSE ~0.30 do not match the table (H-DELM 4.0357 / 0.3579, DNN 4.1092 / 0.3583).
- Per the brief, Stages 1–5 not started; no code, model or result changed. Documented in experiments/E00_benchmark/README.md and experiments/INDEX.md. Waiting for the user to supply the benchmark's notebook/data (and ideally saved test signals and DNN/H-DELM weights or predictions).

### 2026-12-15 — Signal-experiments Stage 0 redone: benchmark reproduced (E00 done)
- User: the source is in `s7 work`; "just compare the DNN only, get better results than the DNN". Benchmark = s7 `dnn-elm-noise (7).ipynb` (Experiment H); read-only copies + SHA-256 in data/benchmark/.
- Ported verbatim (experiments/E00_benchmark/bench.py). Checks: forward signals and SIG_REF_SC equal the notebook; regenerated 1M train set gives X_mean/X_std and target mean/std identical to the saved exp g-h files (diff 0.0); saved DNN-G on the seed-123 grid gives the notebook's printed SNR table exactly (SNR 10: CBF RMSE 4.2676, ATT 0.3026; SNR 15: 3.5560, 0.2625).
- The table's DNN row (SNR 10 CBF 4.1092 / ATT 0.3583) is not reproducible from any saved weights. Target: beat DNN-G paired on the same test signals and the table row unpaired.
- Code (new, no existing path changed): `sig_model.KiraS(r_bound=None)` flag (default off = unchanged; sig_tests pass; experiments/check_kiras_val.py: kiras3/kiras6 best checkpoints reproduce their logged val numbers — PASS). New experiments/bmcode/{bmlib,bm_train,bm_eval}.py.
- E01 (KIRA-S, fix flags, constant σ̂) and E02 (MLP 4×128) queued (configs/queues/bm_stage1a.json), trained on the DNN's exact 1M/100k sets.

### 2026-12-15 20:30 — Signal experiments Stage 1: E01/E01r, E02, E05 (Bayes floor), candidates queued
- E01 (KIRA-S, fix flags, DNN's exact data, constant σ̂) stopped at epoch 25 by the literal divergence rule (val NLL +2 %, +2 %, +1.4 % while RMSE improved, 0 skipped steps); kept as failed. E01r = continuation from its epoch-25 checkpoint with rule v2 (3 rises AND > 0.1 × max(|best|,1) above best; flag `divergence_margin`, default unset = literal rule). 137 epochs, best 117, 31.9 min.
- Test (seed-123 grid, table protocol), SNR 10 / 15: E01r CBF RMSE 4.316 / 3.606, MAE 3.338 / 2.738, ATT RMSE 0.304 / 0.261, MAE 0.2075 / 0.1749. DNN-G 4.268 / 3.556, 3.298 / 2.704, 0.303 / 0.263, 0.2105 / 0.1802. Paired (20 realisations): CBF RMSE +0.055 [+0.026, +0.084] / +0.039 [+0.009, +0.068] (worse); ATT MAE −0.0024 / −0.0045 (better, CIs exclude 0); ATT RMSE +0.003 / +0.001 (worse).
- E02 MLP 4×128: CBF RMSE 4.538 / 3.864 (worse than DNN-G by +0.27), ATT RMSE 0.302 / 0.262 (tie).
- E05 Bayes MMSE reference (exact posterior mean, SNR marginalised = DNN's information): CBF RMSE 4.238 / 3.560, ATT 0.302 / 0.262. DNN-G is within 0.029 / 0.019 CBF RMSE and 0.001 ATT RMSE of this floor. The table's DNN CBF row (4.109 / 3.282) is below the floor and below all 20 realisations of the optimum (min 4.189 / 3.459) while its ATT is far above (0.358 vs 0.302): it cannot come from this benchmark protocol. So "better than the table's CBF" is unattainable on these test signals by any estimator; "better than DNN-G" is possible only by ≤ 0.03 CBF RMSE.
- Candidates: E16 (log-normal mean, eval-only on E01r) passes the val rule (CBF MAE 15 −0.027 [−0.043, −0.012]). E11 (width 128, 6 blocks) failed under rule v2 (val NLL spike, +0.40 above best at epoch 25). Queue bm_stage1c running: E12a, E13a, E13b, E14, E15a, E15b, E18, E12b.
- Code: model.TokenEncoder(n_extra=0) + KiraS(log_tokens=False) flags (defaults unchanged; model tests 7/7, sig_tests pass, check_kiras_val PASS); bmcode/bm_valcmp.py (selection rule), bm_eval ensemble/ckpt_from support.

### 2026-12-15 21:45 — User decisions; divergence rule v3; E05 corrected (protocol-aware bound)
- User: switch to the narrower divergence rule for the reference and all remaining / re-run candidates; select checkpoints (and early-stop) on val RMSE (CBF and ATT at SNR 10/15, z-units); re-run E11, E13b, E14 in new folders, keep failed records; report every result as gap to the Bayes optimum and difference from DNN-G; no more candidates after E17/E19; add E06 (Bayes optimum on KIRA's signal benchmark); run Stages 2–3 on KIRA's own signal benchmark at PLD3; E07 (SNR input) only after asking; no 2D.
- Rule v3 as implemented (`divergence_rule: v3`): NaN val loss, > 1 % skipped steps, val loss above its epoch-1 value, or (5-epoch mean val loss rose 3 epochs in a row after warm-up AND val RMSE-z > 1.05 × its best). The accuracy condition was added after simulating the plain moving-average rule on all logged histories: it fired on healthy runs (E01r epoch 66, E12a 46, E13a 22); the combined rule fires on none (largest RMSE-z dip 1.055). `select: rmse_z`. Defaults unchanged.
- Stopped queue bm_stage1c (E15a aborted at epoch 26 — record kept). New queue bm_stage1d: E01v3_ref, E15av3, E15b, E18, E14v3, E13bv3, E11v3, E12b. E16v3 = log-normal mean on E01v3 (eval-only).
- E05 extended with the posterior median; it has lower RMSE than the posterior mean on the grid, so E05 is the optimum for the training distribution, not a strict test floor. E05b (strict, SNR known, prior CBF 10–100): CBF RMSE 4.058 / 3.293, ATT 0.292 / 0.243 at SNR 10 / 15. Correction: the table's DNN CBF row (4.109 / 3.282) is reachable with SNR information (it lies at the E05b bound); it is not reachable without it (E05: 4.238 / 3.560). bm_eval now reports the gap to E05 (results of E01r / E02 re-rendered, originals kept as results_v1.*).

### 2026-12-15 23:15 — E06 done; Stage 2/3 tooling ready; Stage-1 v3 queue running
- E06 (Bayes optimum on KIRA's signal benchmark, information = ybar + σ̂, N = 4, SNR marginalised over log-U 2–60; prior = training-truth histogram): KIRA-S3 vs optimum on test_signal: CBF RMSE 5.223 vs 4.818 (+8 %), ATT RMSE 0.2716 vs 0.2591 (+5 %); KIRA-S6 4.297 vs 4.072 (+6 %), 0.1643 vs 0.1576 (+4 %). Per level (PLD3): +4 to +8 % CBF RMSE, +2 to +3 % ATT RMSE. The Gaussian noise form was verified against sig_common.noisy. 82 min (shared GPU). experiments/E06_bayes_kira/README.md.
- Stage 2/3 tooling (new, no existing path changed): experiments/kscode/ks_model.py (KiraSX = KiraS + 14 switches for E21–E25, E31–E42; no switch = KiraS bit-exact on kiras3/kiras6 weights, all switches forward/backward finite: ks_tests.py PASS), ks_train.py (kiras3 data/schedule + fix flags, rule v3, RMSE-z selection on val SNR bands ~10 and ~20, optional fixed epoch budget), ks_eval.py (E06 signals, gap to E06, paired vs REF, --oracle). ks_eval on the existing kiras3 checkpoint reproduces E06's KIRA-S3 numbers exactly. check_kiras_val PASS.
- Stage 1 (v3): E15av3 (linear CBF loss λ 0.05) kept on val (CBF MAE −0.018 / −0.015, CBF RMSE −0.026 / −0.016 at SNR 10 / 15, ATT MAE −0.0006 / −0.0009; all CIs exclude 0). Training times of E01v3, E15av3 and E15b are inflated (GPU shared with E05/E06: 33–41 s/epoch instead of 12 s).

### 2026-12-16 00:30 — CBF-gap job (KIRA signal benchmark): Stage A done, Stage B queue running
- User (2026-12-15 23:50): run the CBF-gap job now (E70–E79, KIRA's own signal benchmark only), then resume the paused work. s7 queue bm_stage1d stopped after E13bv3 (supervisor only; E13bv3 finished: marginal keep, CBF MAE 15 −0.017, ATT RMSE +0.8 %); E11v3, E12b, E19, E17 and STAGE1_SUMMARY deferred.
- Code (flags, defaults unchanged; ks_tests PASS incl. new switches, check_kiras_val PASS): ks_model `m2_w: equal` [E71b], `pool_feat` [E71c], `cbf_mix` [E73]; ks_train `sel_strata: all`, `sigma_pool` [E71a], `extra_train` + `epoch_size` [E75], mixture NLL, `lin_cbf_lambda`; ks_eval `eval_med_floor`, sigma_pool. New: experiments/e7code/{e7lib, e7_screen, e7_eval}.py (e7_eval reproduces E06's KIRA-S3 row and the signal table's test_voxels row exactly; vectorised bootstrap identical to bm_eval.boot; test_voxels CIs use patch blocks like the signal table). experiments/E75_data2x/make_train_b.py → data/signal/train_b (2M truths, 1,000 new phantoms, seeds from 7,050,000, disjoint from all sets).
- E70_diag (Stage A, no training): 82 % of KIRA-S3's CBF MSE gap to Bayes is at SNR 2–5 (PLD6: 71 %); it is excess variance (KIRA-S shrinks less than the posterior mean: Δbias² −2.6, Δvar +6.8). Oracle σ input without retraining: CBF RMSE −0.132 [−0.177, −0.088] (one third of the gap; SNR 2–5 −0.315), ATT −0.0034; pooled σ̂ without retraining: −0.015 (n.s.). Same s for pooled and oracle → the gain is SNR information (ρ), not the M2 weights. Log-normal mean worse overall (+0.215, from SNR 2–5), better above SNR 5. Calibration near nominal (SD z 1.02 / 0.97). README: experiments/E70_diag/README.md.
- E70_ref = kiras3 retrained with rule v3 + val-RMSE-z selection (whole val set): epochs 1–6 reproduce kiras3's logged train/val losses exactly. Queue configs/queues/e7_stageB.json: E70_ref, E71a, E71b, E71c, E72a, E72b, E73, E74, E75 (≈ 26 s/epoch).

### 2026-12-16 01:00 — CBF-gap job: Stage-B selection changed to mid-SNR bands; Stage B restarted
- E70_ref (whole-val RMSE-z selection) stopped at epoch 60 with best epoch 27; E71a (pooled σ̂) best epoch 11. The pooled val RMSE-z is dominated by SNR 2–5, which is best early in training, so selection picked under-trained checkpoints (val CBF RMSE SNR 40–60: kiras3 0.901, E70_ref 0.982, E71a 0.958; SNR 2–5: 8.985 / 8.888 / 8.822). E71a vs E70_ref on val: CBF RMSE all −0.023 [−0.044, −0.003] but > 2 % worse at SNR 10–60 → not kept, not interpretable (STAGE_B_val_screen_selall.md).
- 'Whole val' was my reading of "as in E01v3"; changed to ks_train's pre-existing default (val SNR bands ~10 and ~20, the KIRA analogue of E01v3's SNR 10/15). No test set had been evaluated. Stopped queue e7_stageB (own processes); E71b aborted at epoch 3 (kept as E71b_selall_aborted). New queue e7_stageB2: E70b_ref, E71a2, E71b, E71c, E72a, E72b, E73, E74, E75. Records E70_ref / E71a kept unchanged.

### 2026-12-16 05:25 — CBF-gap Stage B: E74_wide screened (not kept)
- E74 (trunk width 128, 202k params): 73 epochs, best 53, 38.2 min. Val vs E70b_ref: CBF RMSE +0.005 [−0.001, +0.010], MAE +0.001 (n.s.); ATT RMSE +0.0007 [+0.0005, +0.0010]. No drop beyond the CI half-width → not kept. The gap is not a capacity limit.
- E78_combined config drafted (cbf_mix + pool_feat + sigma_pool + lin_cbf 0.02); combined smoke test OK (82,613 params). E75 (4M truths) running; its verdict decides E78's training data.

### 2026-12-16 06:00 — CBF-gap Stage B complete; Stage C started
- E75 (4M truths, same steps): 60 epochs, best 33, 25.7 min. Val vs E70b_ref: CBF RMSE +0.057 [+0.045, +0.068], SNR 2–5 +0.111, SNR 40–60 +5.0 % → not kept (equal in the selection bands; earlier checkpoint).
- Stage-B verdicts (STAGE_B_val_screen.md): kept E73 cbf_mix (val CBF RMSE −0.171, 33 % closure), E71a2 sigma_pool (−0.029), E71c pool_feat (SNR 5–20), E72b lin_cbf 0.02 (weak), E71b (conflicts with E71a2 → dropped); not kept E72a, E74, E75, E73m.
- Stage C queue e7_stageC: E78_combined (cbf_mix + pool_feat + sigma_pool + lin_cbf 0.02), E78_s2 (seed 1234), E78_s3 (seed 5678), E78_pld6 (k 6). E79_ensemble = mean of E78 + s2 + s3 (no training).

### 2026-12-16 08:00 — CBF-gap Stage C complete (job STOPPED here as the brief requires)
- E78_combined (E73 + E71a2 + E71c + E72b): test_signal CBF RMSE 5.021 / MAE 2.804 (50 % / 46 % closure); ATT RMSE +0.0012 [+0.0008, +0.0017] → not met.
- E78_s2 / E78_s3 (seeds 1234 / 5678): 5.122 / 2.864 and 4.991 / 2.794; single-seed mean ± SD 5.045 ± 0.068 / 2.821 ± 0.038.
- E79 ensemble (3 seeds): 5.026 / 2.812 (49 % / 42 %), ATT not worse → criterion missed by 0.006 on CBF RMSE.
- E78_pld6: CBF RMSE 4.332 vs old KIRA-S6 4.297 (closure −15 %); better at SNR 5–20, worse at 2–5 → not confirmed (1 seed).
- Most important change: E73 mixture CBF head. Training GPU 464 min, test evals 42 min. STAGE_BC_SUMMARY.md written.
- Next (needs the user's go-ahead): Stage 2/3 ablations with E78 as reference, or resume the paused s7 Stage-1 work.

### 2026-12-16 08:01 — s7 Stage-1 queue bm_stage1d resumed (as asked: "do the resume rest after this")
- E13bv3 skipped (already finished); E11v3_wide_deep running, then E12b_data4x. Then E19 combination, E17 ensemble, bm_eval tests, STAGE1_SUMMARY.md.

### 2026-12-16 08:05–08:40 — Lite/loss job started (priority; brief docs/KIRA-S_Lite_Loss_Prompt.md)
- s7 queue bm_stage1d supervisor stopped at 08:05 (own pid 10984) so E12b does not start; E11v3_wide_deep finished alone at 08:15 (60 epochs, best 23, 13.6 min); E12b, E19, E17, bm_eval, STAGE1_SUMMARY wait until after this job.
- onnx 1.23.2 + onnxruntime 1.23.2 installed (user approved) with pip --target into s8 work\cache\pylib on D: (pip temp / cache on D:); shadowed duplicates (numpy, sympy, mpmath) removed; 67 MB. Used only via sys.path.append in the Part-B timing script.
- Part A code (flags, defaults = original path): kscode/ks_losses.py (per-sample NLLs, beta-NLL weights, closed-form mixture CRPS, SNR-decade weights), ks_train flags beta_nll / split_mv / crps / snr_balance, model switch abl.split_mv (means detached inside the variances, outputs unchanged). Tests kscode/ks_loss_tests.py PASS: CRPS = closed form for one Gaussian and = Monte-Carlo for random mixtures (max rel diff 1.1e-3), gradchecks, neutral Part-A path == original loss and gradients exactly, split gradient isolation, SNR weights E[w] = 1.
- SNR-decade weights (E84, from the training SNR distribution): decade masses 0.426 / 0.495 / 0.079 for SNR [1,10) / [10,100) / [100,inf] incl. noise-free → weights 0.78 / 0.67 / 4.23 (balancing by count up-weights the rare high-SNR samples).
- Part B size switches (tok_d, tok_layers, tok_nf, exp_hidden, g_hidden; defaults = current sizes) and e8code/param_count.py (per-module counts; all variants forward/backward OK). E78: M1 20,288, trunk 36,096, router 201, experts 12,870, g 8,161, r 257, CBF variance head 2,113, mixture head 2,627 = 82,613.
- Gates after the changes: ks_tests PASS (KiraSX no switch = KiraS, diff 0), check_kiras_val PASS, sig_tests pass, ks_loss_tests PASS.
- Tools: e8code/e8lib.py (predictive moments, calibration, multi-model bootstrap), e8code/e8_seeds.py (3-seed paired comparison; self-test diff 0; E78 val CBF RMSE 5.196 ± 0.064, calibration SD z CBF 0.95 / ATT 1.05).
- Queue lite_A1 (E80 beta-NLL 0.5, E81 beta-NLL 1.0, E82 split, E83 CRPS, E84 SNR-balanced, E85 no lambda_lin) started 08:15 right after E11v3.
- 08:45 user: push 388fb32 (done) and push after each lite/loss part without asking; after the job: E07 (brief docs/E07_SNR_Input_Prompt.md), then the remaining s7 Stage-1 (E12b, E19, E17, bm_eval, STAGE1_SUMMARY), then the Stage 2/3 ablations with the model LITE_LOSS_SUMMARY.md recommends as reference; E84 kept as specified (control).
- 09:10 user: Part D brief (docs/KIRA-S_PartD_Prompt.md). Queue: lite/loss (A–C, running) → E07 → lite/loss C.3 s7 port (after E07, as asked earlier) → Part D (E101–E109) → remaining s7 Stage-1 → Stage 2/3 ablations with Part D's recommended final model as reference. Push after each part; STOP before any spatial/2D work.
- 09:25 user: added E86 (beta-NLL 0.75, same rule) as queue lite_A2 (jobs.py --after lite_A1, runs right after E85). Stage 2/3 ablations: 1 seed for screening, 3 seeds only for blocks whose removal changes results beyond the CI. E07 brief read (docs/E07_SNR_Input_Prompt.md); its "STOP / no push" lines are superseded by the user's later queue instructions (run back to back, push after each part).
- 09:35 user, priority change: goal = best and lightest KIRA-S signal architecture; s7 baselines secondary. E07 dropped (no E07 code), lite/loss C.3 dropped, remaining s7 Stage-1 (E12b, E19, E17, bm_eval, STAGE1_SUMMARY) dropped and marked "cancelled (priority change)" in INDEX.md (E11v3 had already finished training; left as is, unscreened). New queue: Part A (+E86) → Part B → Part C.1 + C.2 → Part D (D_REF = LITE_LOSS_SUMMARY's recommended model; no s7 port since E07 is dropped) → Stage 2/3 ablations on Part D's final model (1 seed; 3 seeds only where the effect exceeds the CI) → one final s7 check (final model + SNR input as E07 defines it, 3 seeds on the DNN's s7 data, E07_0 bound, E07f robustness; unpaired vs H-DELM) → stop. Push after each part; stop before spatial/2D.
- 09:45 user, priority change: accuracy track only (docs/Accuracy_Track_Prompt.md): (1) finish Part A → LOSS_BEST; (2) noise handling E110 (aux log σ head, weight 0.1), E111 (average-set input); (3) D2 grid head E104/E105 and D1 distillation (timing run, set, E101–E103, E106) with D_REF = LOSS_BEST (+ kept step-2 change); (4) 3-seed confirmations + test once; (5) ACCURACY_TRACK_SUMMARY.md, push, STOP. Deferred (marked in INDEX.md, nothing deleted): Part B, C.2, D3, Stage 2/3, E07, s7 Stage-1 leftovers, final s7 check. Nothing deferred was running (GPU: Part A E82 only).

## Paused for KIRA-Lite (urgent) — 2026-12-16 09:44
- Stopped queue supervisors (own pids): lite_A1 (pid 22996, configs/queues/lite_A1.json) and lite_A2 (pid 2816, configs/queues/lite_A2.json, was waiting with --after lite_A1).
- Stopped run: E82_split_mv (pid 18796) right after epoch 53 was logged and saved (ckpt/epoch_0053.pt + epoch_0053_opt.pt + best.pt at 09:43:04; best epoch 53, sel 0.31787). ks_train resumes from epoch_0053 on relaunch.
- Finished before the pause: E80_beta_nll05, E81_beta_nll10 (both screened vs E78 in PART_A_val_screen.md).
- Pending, unchanged: lite_A1 steps E82 (resume), E83_crps, E84_snr_balance, E85_no_lin; lite_A2 step E86_beta_nll075; then the rest of Part A (combination screen, 3-seed confirmations, PART_A_LOSS_SUMMARY.md) and accuracy-track steps 2–5 (docs/Accuracy_Track_Prompt.md). Deferred items stay as marked in INDEX.md.
- Resume later with: cd code; python jobs.py ../configs/queues/lite_A1.json (finished steps skip; E82 restarts and resumes), then python jobs.py ../configs/queues/lite_A2.json.

### 2026-12-16 09:50–10:15 — KIRA-Lite (urgent; docs/KIRA-Lite_Urgent_Prompt.md)
- New code only (experiments/litecode/): lite_model.py (KiraLite), lite_losses.py, lite_tests.py, lite_train.py, build_distill.py, lite_eval.py. No existing file changed.
- KiraLite params: encoder 6,504, FiLM 3,296, trunk 10,848, ATT head 1,865, CBF g 2,341, r 7 = 24,861 (+ 49 training-only aux = 24,910).
- Unit tests ALL PASS (permutation 9e-13, CBF scale equivariance 2e-7 / ATT invariance 6e-9, K=3 vs masked K=6 7e-13, finite incl. sigma_hat -> 0, NLLs = scipy, gradchecks). Gates PASS: check_kiras_val, sig_tests, ks_tests, ks_loss_tests.
- CBF mixture on log CBF (exact equivariance; E73 used log(CBF + 1)); NLL target floored at CBF 1 (0.15 % of truths < 1).
- E120 (L0, seed 4321) started 09:54 (queue kira_lite_L0), ~20 s/epoch (CUDA graph works).
- Bayes distillation set (build_distill.py): E06 grid + training-truth prior; likelihood generalised to N 1-8 (N = 1: chi2_26 sigma_hat) and the training SNR mixture (0.90 log-U 2-60, 0.05 log-U 60-200); noise-free -> truth targets. Timing on 10k: 6.8 ms/signal (shared GPU) -> 300k (~35 min). Interleaving slowed L0 by ~70 % (20 -> 35 s/epoch) -> built after L0, as the brief says.
- Bug found and fixed before use: posterior variances from a float32 softmax were swamped by the weight-normalisation error (log(CBF+1) SD z 6.2); now float64 softmax + centred variance (SD z 0.985 CBF-log1p / 0.986 CBF / 0.98 ATT on 2k training signals). The first 10k part was deleted and is rebuilt.
- lite_eval.py checked on a random-init model in a temporary folder (deleted): E78 / old KIRA-S3 / Bayes test_signal CBF RMSE reproduce 5.021 / 5.223 / 4.818. Per-voxel predictions not saved (20M voxels).
- Queues: kira_lite_L1 (after L0: E120 test eval, distillation set 300k, 20k val check, E121 train, E121 eval), kira_lite_seeds (after L1: E120/E121 seeds 1234 and 5678, each trained then tested once).

### 2026-12-16 10:16–11:20 — KIRA-Lite seed 1 of L0 and L1 (interim: experiments/KIRA_LITE_INTERIM.md / .json)
- E120 (L0): 60 epochs (best 27), 21.8 min. Test once: test_signal CBF RMSE 5.366 (E78 seed 1 5.021, old KIRA-S3 5.223, Bayes 4.818), MAE 2.966; ATT RMSE 0.2711 (old 0.2716; not worse). Gap concentrated at SNR 2–5 (9.171 vs E78 8.441; bias +2.28). Inference 1.15 s / 1M (E78 1.75).
- Val-only point-statistic check on E120 (user request; lite_val_stats.py): median / exp(Σ w m) better at SNR 2–5 (−0.43 / −0.50) but worse beyond the CI in every bin above SNR 5 → mixture mean kept (E120_lite/README.md Notes).
- Distillation set data/distill_pld3: 300k, 25 min (5.0 ms/signal), 24 MB, sha256_all 0e4c85da97e4…; 20k val check: posterior-mean CBF RMSE 4.7486 vs E06 4.7485, ATT 0.2710 vs 0.2710.
- E121 (L1): 67 epochs (best 47), 27.6 min. Test once: CBF RMSE 5.418, MAE 2.981; ATT RMSE 0.2702. L1 − L0: CBF RMSE +0.053 [+0.042, +0.064] (SNR 2–5 +0.111; noise-free 1.153 vs 0.253), ATT RMSE −0.0009 [−0.0014, −0.0004]; calibration closer to 1 (SD z CBF 0.99 vs 0.89).
- Neither meets the CBF target (≤ 5.05) on seed 1; ATT target met by both. Seeds 1234 / 5678 of both started 11:20 (queue kira_lite_seeds).

### 2026-12-16 11:25–11:55 — KIRA-Lite L2 brief received (docs/KIRA-Lite_L2_Prompt.md); Step 0 done, Step 1 prepared (not started)
- L2 queued behind the seeds queue + KIRA_LITE_SUMMARY.md + push (user). User: train E123 first, then E122, then E124.
- Step 0 (E122_diag/README.md; l2_diag.py; val 20k with the cached E06 val posterior; ran alongside the seeds: 11 s, epoch times unchanged): val SNR 2–5 CBF bias Bayes +0.12, E78 +0.68, L0 +2.37, L1 +2.51; L0's excess over Bayes grows with true CBF (+0.5 at 0–20 → +3.8 above 60); L0 mean / median ×1.17 (CBF 0–10) → ×1.01 (> 60), about half the excess; Bayes distillation targets calibrated at every SNR (no grid limit); noise-free samples carry 42 % of E121's distillation loss (KL to near-zero target variances). Gate unchanged (8 → 15, CBF SD ≥ 2 steps): 53.3 % of distillation samples active, mean weight 0.459.
- New code (no existing file changed): lite2_model.py (KiraLite2, cbf_space log | log1p), lite2_train.py (lite_train + point loss / gate / log1p NLL, installed at run time), lite2_eval.py, lite2_val_stats.py, l2_val_rule.py, lite2_summary.py, lite2_tests.py (ALL PASS: log mode == KiraLite exactly; lite2 loss without options == lite_train exactly; E123 point loss equivariant 2e-6; E124 CBF equivariance error median 6e-4–2e-3, max 2.8e-2 (by design); gate weights as specified).
- E123 kappa fixed before training: 3101.66 = training CBF SD 18.12 / median noise-free ||y|| 0.005842; lambda 0.2, delta 1.
- Folders + configs + READMEs (decision rule written before any val result): E123_point_loss, E122_gated_distill, E124_log1p_mix; smoke tests OK. Queue configs/queues/kira_lite_L2a.json (per run: train, val point-stat check, val rule vs E120, test once) — not started.

## 2026-12-16 12:21 — KIRA-Lite L2 Step 2 amended (before any L2 val result)
- If E123 is kept over L0, train E125 = E123 + E122's gate (λ 0.2, κ 3101.66, δ 1, seed 4321), whether or not E122 is kept; E125 is kept over E123 by the same 3-part rule (ref E123) and tested once either way. If E124 is also kept, still only E125. Seeds 1234/5678 go to the single best kept model; none kept → no seeds. Recorded in docs/KIRA-Lite_L2_Prompt.md and the E122–E125 READMEs.

## 2026-12-16 13:05 — KIRA-Lite seeds done; 3-seed summary written
- kira_lite_seeds queue complete 13:04 (E120_lite_s2/s3, E121_lite_distill_s2/s3: train + one test each).
- experiments/KIRA_LITE_SUMMARY.md/.json (lite_summary.py), with a plain conclusion appended.
- test_signal CBF RMSE: L0 5.352 ± 0.028, L1 5.395 ± 0.021 (E78 5.045 ± 0.068, old KIRA-S3 5.223, Bayes 4.818). Target ≤ 5.05 NOT met; ATT not worse than old KIRA-S3 (met); 24,861 params (met); stretch not met.
- Deficit is at SNR 2–5 (L0 9.132, bias +2.07 vs E78 8.494, +1.01). Distillation: L1 − L0 CBF +0.043 [+0.033, +0.054], ATT −0.0006 [−0.0009, −0.0003].
- READMEs (Results/Conclusion) and INDEX.md updated. Next: KIRA-Lite L2 (E123 → E122 → E124).

## 2026-12-16 ~13:30 — KIRA-Lite L3 partly done, then PAUSED (L2 and L3) for KIRA-Lite-2D (new top priority)
L3 brief (docs/KIRA-Lite_L3_Prompt.md, received ~13:15):
- Step A (E126_diag, val only) DONE: **H3 not supported** (L0 log-bias vs ρ Spearman +0.33 < 0.8; SNR 2–5 noise-energy
  correlation +0.655 [+0.651, +0.659] holds but Bayes shows the same). L0's log-bias against ρ ≈ Bayes's; the SNR 2–5 excess is
  spread / skew, not a log shift. → E126 (noise-corrected scale) NOT trained (by the brief's rule).
- Step B (E128_rho_calib, val only) DONE: ρ-calibration NOT kept (SNR 2–5 RMSE worse for all seeds, +0.036 / +0.178 / +0.172);
  no test.
- D1 (E129_sa_bayes): code done; val check DONE — matches E06 (RMSE rel. diff 2e-8; max per-signal diff CBF 5e-5).
  NOT done: `--time` (needs an idle GPU) and the single `--test`.
- D2 (E127 hybrid): not started (no folder, no code).
L2 queue kira_lite_L2a: E123 was at epoch 40 of a run expected to stop at ~45–65 (best epoch 13), i.e. more than half-way
→ let it finish. The L2a supervisor (PID 6576) was stopped at ~13:30; E123 training (PID 7920) continues and a manual chain
(logs/E123_finish_manual.log) runs E123's val_stats, val_rule and single test when it exits. E122, E124, E125 NOT started.
**Resume point:** L2 = E122_gated_distill → E124_log1p_mix (configs/queues/kira_lite_L2a.json steps 5–12; steps 1–4 = E123
done by the manual chain; restart with a new queue file of only steps 5–12, or mark steps 1–4 done in
logs/queue_kira_lite_L2a_status.json), then E125 if E123 is kept, seeds, KIRA_LITE_L2_SUMMARY. L3 = D1 `--time` + `--test`,
then D2 (E127), then KIRA_LITE_L3_SUMMARY.

## 2026-12-16 ~13:30–13:45 — KIRA-Lite-2D (LK2D) started on branch lite2d (docs/KIRA-Lite-2D_Prompt.md)
- Pause: L2a supervisor stopped; E123 finished (60 epochs, best 13): val rule NOT kept, test CBF 5.448 → E125 not
  triggered; committed to signal-experiments (76d2584). E122 / E124 not started. L3 parked (see the entry above).
- Branch lite2d from signal-experiments (68330ae). Part 1 (4803379): code/model_lite2d.py (KiraLite2D, 36,116 parameters:
  M1 6,504, FiLM 3,520, M3 18,848, M4 1,385, M5 5,859, M6 0), code/tests_lite2d.py (7 checks, ALL PASS), configs/lite2d_3.yaml
  (= kira3_fix + LK2D + edge_axes [2, 3]), code/train_lite2d.py, code/bench_lite2d.py, results/lite2d_3/README.md with the
  decision rule (before training). Deviation: FiLM ν per slice (slab mean would break per-slice independence). Aux σ head unused.
- All existing gates pass (test_model / physics / metrics / lm, check_kiras_val, sig_tests, ks_tests, ks_loss_tests,
  lite_tests, lite2_tests); results/physics_curves.png (regenerated by test_physics) restored from git.
- Profiling (bench_lite2d.py → results/lite2d_3/bench/): kira3_fix and LK2D with einsum / pad4 / sdpa / bcast attention.
- 2026-12-16 lite2d_3 trained (bcast attention; 8 epochs, 5.68 min/epoch, 45.4 min, best epoch 8) and tested once
  (eval_lite2d.py). test_main: CBF RMSE 4.41 (= kira3_fix, paired +0.004 [-0.019, +0.028]); ATT RMSE 0.152 vs 0.141
  (paired +0.0113 [+0.0101, +0.0127]). Rule: CBF pass, ATT FAIL (> +0.007), params 36,116 pass, time 25 % pass ->
  LK2D FAILS. Inference 0.076 vs 0.178 s/volume. results/LITE2D_SUMMARY.md/.json, results/lite2d_3/tables.md.
  lite2d_report.py's final console print hit cp1252 on a Unicode char after writing its files (outputs complete).
  Next: user to choose kira3_2d, lite2d_3 seeds 2-3, or resume L2.

## 2026-12-25 ~22:40 — Kim 2023 H-CNN comparison (kim-compare): Step −1, jobs paused
- Ablation queues stopped at user request (abl_rest 8380, abl_evals 2156, abl_heads3 training 13468); abl_heads3 resumes from
  epoch_0005.pt. ADNI job and compare6 complete, nothing running. GPU idle. Details + resume commands: docs/PAUSED_JOBS.md.
- Worktree D:\fiinal year project\s8 work\kira_net_kim_wt, branch kim-compare from lite2d (d2c37fa). Data / outputs resolve to
  kira_net\ through envguard (KIRA_ROOT fixed); kim_compare code, configs and result summaries are committed from the worktree.
- Disk at start: C: 18.99 GB free (stop if it falls below 18.49), D: 47 GB free (stop below 20 GB).

## 2026-12-25 ~23:10 — kim-compare Step A: faithfulness check (STOP for user decision)
- Official code cloned read-only: external/ASL_CNN @ e957fa4c (not committed, not run). Paper = papers/deep3.pdf (the named
  paper-review file does not exist).
- baselines.KimHCNN differs from H-CNN (two-network cascade, widths 32/64, sigmoid bounds, 14,562 params). New faithful
  code/kim_compare/kim_hcnn.py :: KimHCNNPaper (shared trunk, ATT after layer 3, CBF after layer 6, width 45, ReLU outputs,
  Xavier init): 14,132 params at PLD3 (18,992 in the paper configuration). tests_kim.py: all pass.
- Table, adaptations and assumptions A1-A4: results/kim_compare/STEP_A_FAITHFULNESS.md.

## 2026-12-25 ~23:20 — kim-compare Step B: pre-registration (before any Kim training)
- User decision: faithful KimHCNNPaper with A1-A4, plus additions 1-4 (raw vs scaled loss variant chosen on validation;
  dead-ReLU rule with one bias-init restart; A2/A3 as proposed; zero-output shares on test_main).
- results/kim_compare/README.md (decision rule, statistics, runs), configs/kim_compare/*.yaml (raw + scaled, seeds 1234/4321/5678),
  train_stats.json: whitening mean c = 0.00330031; target means CBF 38.23, ATT 1702.6 ms.
- Code: train_kim.py (train.py unchanged; build_model / baselines.loss swapped in process), kim_check.py (stall/divergence
  checks, validation choice), eval_kim.py (single test), run_kim.py (driver). Smoke test passed (checkpoint deleted).

## 2026-12-25 23:15 — kim-compare Step C: amendment 1 (fp16 overflow fix), kim_paper3_s1 restarted
- kim_paper3_s1 crashed at step 757 (fp16 overflow of the raw ATT-ms output outside the brain -> NaN via inf * 0 in the masked
  loss -> train.py skipped the batch -> GradScaler assertion with accum 1). Fix: Kim forward in fp32, loss masked with torch.where.
  First attempt renamed *_INCOMPLETE_20261225_2315 (kept). README amendment 1. Driver restarted.

## 2026-12-26 01:15 — kim-compare Steps C/D done (8-epoch budget) — now DEVELOPMENT results
- Trained kim_paper3_s1 (raw), kim_paper3_scaled_s1/s2/s3; all stall/dead-ReLU checks ok, no restarts. Variant chosen on
  validation: scaled (norm RMSE 0.13674 vs raw 0.17009). All tested once on test_main / test_snr_slab / Bench-H subset.
- test_main, NB − Kim (3 seeds): CBF RMSE −0.576 [−0.913, −0.231], ATT −0.0577 [−0.0642, −0.0514] -> NB better on both.
  Kim better at SNR 3 for CBF (+0.740 [+0.309, +1.173]), in ATT bands A/B for CBF, les_none for CBF, and les_infarct for ATT.
- Shared timing: NB 74.4 ms/volume, Kim 5.3, lite2d_3 76.5 (GTX 1650, AMP). Real data sub-15/16/17 done (realdata.md, figures).
- A new brief (publication-grade plan) arrived and replaces Steps B–E: these results are kept as development results
  (INVENTORY.md, DEV_8EPOCH_TABLES.md); test_main / test_snr_slab / Bench-H are now development sets with no selection on them.

## 2026-12-26 01:40 — publication-grade plan, Stage S0: pre-registration, final test sets, compute plan
- New brief replaces Steps B–E. Nothing was running; 8-epoch results committed as development results (676ef46, INVENTORY.md).
- PREREG.md: models (KIRA-NB primary vs Kim; KIRA-σ secondary), equal 20-epoch budget (lite2d_3_e20 schedule) for all, seeds
  1234/4321/5678, endpoints, bootstrap + Holm rule, S1 thresholds for every health check, S2 keep rule, R1–R5, compute plan ≈ 27 h.
- Final sets in kira_net/data/final (final_main 9101, final_snr 9107, final_shift 9103, final_ood 9105; val copies val_shift 9203,
  val_ood 9205), all hashes verified. final_ood uses BoundedSim (bit-identical to KiraSim at default bounds, selftest passed).
- seed_audit.py: 6 branches, 480 JSON files, 89 seed values, all project seed formulas -> no overlap (seed_audit.json).
- STOP for user review (intermediate stop after S0).

## 2026-12-26 — PREREG Amendment 1 (user S0 review): input-fairness wording, KIRA-NB-pvU, Kim-pv, Kim-long, S2 per-SNR reporting

## 2026-12-26 — Stage S1 done: health and failure diagnostics on 11 existing checkpoints (validation only)
- health.py (val, val_shift, val_ood, val_snr probe seed 9311, invariance/physics/no-signal probes, capacity), health_report.py.
- No run converged at 8 epochs (nor lite2d_3_e20). KIRA-σ fails variance collapse on noise-free input (σ̂ out of range). Both KIRA
  families flagged simulator-overfitted on val_shift (Kim better in absolute RMSE there). Kim: ATT regression to the mean (slope
  0.71–0.74), band C failure, CBF floor at high SNR, not M0-invariant; capacity rule "fail" (loss floor). Router "late" class never
  trained. CSF pure-noise test passes for all.
- Proposed S2 candidates C1 (SNR 3–100 + 5 % noise-free), C2 (robust_share 0.2), C3 (SNR 2–30). STOP for user review.

## 2026-12-26 — PREREG Amendment 2 (user S1 review): C1b sigma floor, C2/C3 screening configs, order; regression reference saved

## 2026-12-26 — S2 step 1: C1b sigma floor KEPT (all three pre-registered conditions pass)
- lite2d_3 x3 with σ̂_used = max(σ̂, σ_30): noise-free ATT SD ratio 0.970 / 0.977 / 0.972 (off 0.301 / 0.339 / 0.204);
  physics recovery max |rel err| 0.79 / 0.65 / 1.17 % (off 7.9 / 11.0 / 8.3 %); largest 3-seed mean RMSE change on val and
  val_snr SNR 3–30 = +0.10 % (CBF, SNR 30). lite2d_3_e20 (reported): SD ratio 0.990, recovery 0.59 %.
- From now on every KIRA-σ evaluation uses the floor (health.py --c1b, final_eval.py --c1b). Details: results/kim_compare/S2_SCREENING.md.
- Final-stage scripts written (not yet run on final sets): final_eval.py, final_analyze.py, final_timing.py, make_final_configs.py, s2_decide.py.

## 2026-12-26 — S2 done; PREREG Amendment 3 (freeze)
- C2 (robust_share 0.2) NOT kept: val_shift CBF RMSE 40.92 → 37.55 but val guard fails (CBF 5.062 > 5.021, ATT 0.1877 > 0.1809).
- C3 (SNR prior 2–30) KEPT: val_snr SNR 3 CBF 9.420 → 9.316; val CBF 4.990, ATT 0.1788 (within guard). No combination run.
- Frozen data: SNR 2–30 for every model. Final configs written (make_final_configs.py). Kim pv flag: regress 32/32 identical, tests pass.

## 2026-12-26 — Kim decision runs + PREREG Amendment 4
- kim_f20_s1 (19 ep, val CBF/ATT RMSE 5.919 / 0.2352), kim_pv_f20_s1 (20 ep, 5.559 / 0.2293), kim_long_s1 (28 ep, 5.919 / 0.2301).
- A2 triggered (Kim-pv CBF ratio 0.939 < 0.95): Kim-pv = primary comparator, Kim secondary. B not triggered (Kim-long sensitivity row).
- final_runs.json written; S3 training of the remaining 10 runs started.

## 2026-12-26 — PREREG Amendment 5 (user): comparator = unmodified H-CNN only; Kim-pv appendix-only
- final_runs.json updated (primary Kim; Kim-long sensitivity; Kim-pv appendix_only). final_eval.py --appendix -> appendix_kim_pv/;
  final_analyze.py drops appendix_only families and prints the wording/labels from final_runs.json; dry run on dev data OK
  (no Kim-pv rows). No final-set evaluation yet; S3 training continues.

## 2026-12-26 — PREREG Amendment 6 (user): KIRA-NB only; KIRA-σ set aside
- S3 chain loop stopped at 21:14 without interrupting kira_nb_f20_s2 (PID kept running); kira_sig_f20_* never started.
- New queue: kira_nb_f20_s3 → kim_f20_s2 → kim_f20_s3 → health (after kira_nb_f20_s2 FINISHED). Holm family of 2 (KIRA-NB vs Kim).
- final_runs.json updated; KIRA-σ records labelled "set aside (Amendment 6)"; UTF-8 read fix in final_analyze / final_timing.

## 2026-12-26 — PREREG Amendment 7 (user): KIRA-NB simplification study (pre-registered before any screening run)
- model_nbs.py (flags S1–S5, S7, S8; defaults = KIRA-NB), nbs_check.py CPU gate passed (same init, strict load, bit-identical for
  lite2d_nb_3 / kira_nb_c3_s1; all flags finite gradients), train_nbs.py, make_nbs_configs.py (nbs_S1–S8_s1 written),
  s7_decide.py (TOST-style rule, margins CBF ±0.0769 / ATT ±0.00179 s), s7_flag.py; health.py backward-compatible additions.
- Ablation partial-status report given to the user (read-only; nothing started on lite2d-ablations).

## 2026-12-27 — S3 training + health done (final models, val only; no final-set evaluation)
- kira_nb_f20_s1/s2/s3: 20 epochs each; val CBF RMSE 4.755 / 4.770 / 4.742 (mean 4.756, SD 0.014), ATT 0.1724 / 0.1735 / 0.1733 s
  (mean 0.1731, SD 0.0006).
- kim_f20_s1/s2/s3: 19 / 18 / 19 epochs (early stop); val CBF 5.919 / 5.930 / 6.007 (mean 5.952, SD 0.048), ATT 0.2352 / 0.2303 /
  0.2349 (mean 0.2335, SD 0.0027).
- kim_pv_f20_s1/s2/s3 (appendix only, Amendment 5): val CBF 5.559 / 5.752 / 5.505, ATT 0.2293 / 0.2252 / 0.2214.
- Health JSONs written for the new runs (no NaN/Inf). regress.py check before screening: 32/32 identical, strict load OK.
- Amendment 7 screening chain started automatically after this (baseline kira_nb_c3_s1 re-evaluation first).

## 2026-12-27 — Amendment 7 screening done (val, seed 1234, 8 epochs; committed 000e681)
- ACCEPTED: S4 (no CBF stream; Δ CBF −0.036 [−0.061, −0.010], Δ ATT −0.00038 [−0.00120, +0.00045]) and S6 (no edge loss;
  +0.002 [−0.015, +0.018], +0.00020 [−0.00047, +0.00080]).
- Rejected: S3 (worse on both), S8 (worse on both), S2 / S5 / S7 (ATT CI beyond +0.00179 s), S1 (ATT inside the margin with a
  significant loss; CBF CI lower bound −0.097 beyond −0.0769, i.e. a possible gain larger than the margin — the pre-registered
  rule is two-sided and is applied as written).
- S2 flag: matched ATT-SD threshold 0.159 s (39.25 % flagged), κ = 0.495 vs the mixture flag.
- Greedy: step 1 = S4 (nbs_S4_s1), step 2 = S4 + S6 (nbs_G2_s1, training). Then KIRA-NB-min ×3 (kira_nbmin_f20_s1–s3) on the
  last passing set, health, s7_decide final (chained, bg).

## 2026-12-27 — Amendment 7 greedy done
- Step 1 S4 (nbs_S4_s1): ACCEPTED. Step 2 S4 + S6 (nbs_G2_s1): val CBF 4.993 (Δ +0.003 [−0.020, +0.025]), ATT 0.17947
  (Δ +0.00064 [−0.00063, +0.00210]) → rejected (ATT upper bound beyond +0.00179 s). Greedy stops; S6 skipped.
- KIRA-NB-min = KIRA-NB + S4 (no CBF stream; 33,772 params vs 36,044). kira_nbmin_f20_s1–s3 configs differ from kira_nb_f20_s{k}
  only by arch.nbs / arch.cbf_stream and the run name; training (S3 budget).

## 2026-12-27 — KIRA-NB-min training; seed 3 interruption
- kira_nbmin_f20_s1 (20 ep) and kira_nbmin_f20_s2 (20 ep) finished.
- kira_nbmin_f20_s3 stopped at 14:34 (early in epoch 14) with a transient "CUDA error: an illegal memory access" inside
  torch.unique in the simulator (log kept: logs/kira_nbmin_f20_s3_train_crash1.out). Resumed at 14:39 with train.py's built-in
  resume from epoch_0013.pt (weights, optimizer, scheduler and AMP scaler restored; batch data are seeded by the patch count, so
  the data sequence is unchanged; only the torch global RNG state is not restored). No other change.
- kira_nbmin_f20_s3 finished (20 ep) after the resume. Val CBF / ATT RMSE: s1 4.748 / 0.1717, s2 4.815 / 0.1740, s3 4.706 / 0.1730
  (mean 4.756 / 0.17293).

## 2026-12-27 — Amendment 7 item 8: primary model = KIRA-NB-min
- KIRA-NB-min vs KIRA-NB (3-seed means, val): Δ CBF +0.000 [−0.009, +0.011] (margin ±0.0476), Δ ATT −0.00014 [−0.00051,
  +0.00019] s (margin ±0.00173) → equivalent → KIRA-NB-min (33,772 params; KIRA-NB without the CBF stream) is the primary model;
  KIRA-NB reported as the full model. Supporting rows (not deciding): val_shift CBF +0.111 / ATT +0.0021 (worse), val_ood
  −0.021 / −0.0005, val_snr levels −0.002 … −0.043 CBF.

## 2026-12-27 — Amendment 8 freeze + single final evaluation + analysis (STOP before Stage R)
- Amendment 8 committed ba7cf28 at 15:27 (its header says "≈ 15:40"; the commit time is the correct one), before any final-set
  evaluation. Final evaluation 15:27–16:25, once per model (13 runs; Kim-pv appendix only), then final_timing + final_analyze.
- Holm family (KIRA-NB-min vs Kim, final_main): CBF Δ −0.319 [−0.665, +0.030], p_Holm 0.091 → inconclusive (no CBF claim);
  ATT Δ −0.0585 [−0.0634, −0.0534] s, p_Holm 0.002 → better ("improves on H-CNN" allowed for ATT only).
- Secondary: KIRA-NB vs Kim CBF inconclusive / ATT better; KIRA-NB-min-pvU vs Kim CBF inconclusive / ATT better; Kim-long vs Kim
  better on both (small: −0.045 / −0.0037 s).
- Notable worse rows for KIRA-NB-min vs Kim: final_shift (CBF +6.40, ATT +0.053 s), final_main SNR 3 CBF (+1.32), bands A/B and
  lesion-free CBF (+0.59…+0.70), infarct ATT (+0.22 s). Better: SNR ≥ 15 and noise-free CBF, band C, independent / hyper lesions.
- Results: results/kim_compare/FINAL_TABLES.md, final_analysis.json, final/, appendix_kim_pv/ (raw only).

## 2026-12-28 kim-explore Stage X0 (exploratory, post-hoc)
Read-only inventory done: results/kim_explore/X0_INVENTORY.md. ALL = 4 PLDs {1.525, 2.025, 2.525, 3.025}; official H-CNN = 6-PLD + timing only (TF 2.20 already installed, no install); estimate about 15 h. STOPPED, awaiting go-ahead. No runs, no push.

## 2026-12-28/29 kim-explore setting ALL started (exploratory, post-hoc)
- PREREG_EXPLORE.md committed e316c5a before any run (user decisions 0-4 of 2026-12-28).
- ALL configs = frozen configs with plds_base (exactly 1.525/2.025/2.525/3.025 s); H-CNN-ALL whitening mean 0.0031747 (kim_stats procedure, ALL PLDs).
- Exp 1: official weights extracted (TF 2.20, CPU, read-only); head order from official code (y = ATT); NumPy check PASS max |diff| 4.5e-11.
- Analysis code reproduces the frozen P3 final verdicts exactly (CBF -0.319 [-0.665, +0.030]; ATT -0.0585 [-0.0634, -0.0534]).
- Training queue (KIRA-NB-min-ALL s1-3, H-CNN-ALL s1-3) started 23:52; phase 2 (DNN-H-ALL, health, freeze, eval, Exp 1, NLLS, Bayes, tables) queued after it. Stop after ALL tables.

## 2026-12-29 kim-explore setting ALL finished: STOP 1 (exploratory, post-hoc)
- Training: KIRA-NB-min-ALL s1-3 (20 ep each), H-CNN-ALL s1-3 (15/19/19 ep, early stopping), DNN-H-ALL s1-3 (1M voxels;
  s3 CBF net best epoch 1, kept by the pre-registered rule). Health checks pass (no non-finite outputs); freeze 8a936e0 before test.
- Health fix ead59e4: the permutation probe in health.py hard-codes 3 PLDs; a shim in kx_common permutes all of the setting's PLDs.
- final_main RMSE CBF / ATT: KIRA-NB-min 4.18 / 0.134, H-CNN 4.64 / 0.189, DNN-H 5.05 / 0.256, NLLS-ALL 9.06 / 0.483;
  published weights PT-A/B/C 75.9 / 20.3 / 35.3 (CBF), with -cal 16.2 / 12.3 / 8.65; Bayes (subset) 4.61 / 0.245.
- KIRA-NB-min vs H-CNN (ALL): CBF -0.460 [-0.789, -0.126] better; ATT -0.0550 [-0.0592, -0.0508] better (exploratory only).
- KIRA worse on final_shift (both targets), SNR 3 CBF, bands A/B and lesion-free CBF, infarct ATT, final_ood CBF.
- Figure: published-weights rows left out of rmse_vs_snr (tables only). C: free 20.09 GB vs 21.55 GB at the start; the large
  new files on C: are a Gemini CLI binary, browser/OneDrive/Windows caches and the Claude transcript, none from our jobs.
- Results: results/kim_explore/EXPLORE_TABLES.md, explore_analysis.json, figures/, final/ALL/, exp1/cal_*_ALL.json. No push.
