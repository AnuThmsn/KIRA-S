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
