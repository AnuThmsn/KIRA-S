# PREREG_EXPLORE: exploratory experiments with the final KIRA-NB-min (setting ALL, then P3)

**Status: EXPLORATORY (post-hoc).** Written 2026-12-28 on branch `kim-explore`, **after** the final pre-registered results of
`kim-compare` (bb91363, results/kim_compare/FINAL_TABLES.md) were known. Nothing below can change, replace or reinterpret a
pre-registered verdict; those stay as published in FINAL_TABLES.md. No hypothesis here gets a Holm or confirmatory claim.
This file is committed before the first run of this stage. Inventory: X0_INVENTORY.md. User decisions of 2026-12-28 are
quoted where they set a rule.

Frozen and read-only: everything under results/kim_compare/ and the checkpoints kira_nbmin_f20_s{1,2,3}, kim_f20_s{1,2,3},
kim_long_s1. They are read, never retrained, overwritten or re-evaluated on a final set. The only KIRA model in this work is
**KIRA-NB-min** (KiraLite2DNBS, arch.nbs true, cbf_stream false; 33,772 parameters at P3). No other KIRA variant is used or
reported.

## 1. PLD settings
| Setting | PLDs (s) | Source |
|---|---|---|
| **ALL** (run first) | 1.525, 2.025, 2.525, 3.025 | exactly the 4 PLDs of the real data sub-15/16/17 (X0 item 1) |
| **P3** (run second) | 1.525, 2.025, 3.025 | as in the final comparison |

In code, ALL is the existing key `plds_base` of configs/physics.yaml, whose value is exactly [1.525, 2.025, 2.525, 3.025]
(it is not the 6-PLD list; that is `pld6`). Every training log and every results file prints the PLD list used. In
simulation, ALL and P3 are column subsets of the same stored 6-PLD patches (eval_sets.model_inputs), so both settings are
scored on identical patches and voxels. On real data, ALL uses all 4 series (no PLD held out); P3 holds out 2.525 s.

## 2. Models
| Setting | Model | Runs |
|---|---|---|
| ALL | KIRA-NB-min-ALL | new: kira_nbmin_all_s{1,2,3}, seeds 1234 / 4321 / 5678 |
| ALL | H-CNN-ALL (KimHCNNPaper, K = 4, no timing channel) | new: kim_all_s{1,2,3}, same seeds |
| ALL | DNN-H-ALL | new: dnnh_all_s{1,2,3}, same seeds |
| P3 | KIRA-NB-min | frozen kira_nbmin_f20_s{1,2,3} |
| P3 | H-CNN | frozen kim_f20_s{1,2,3} |
| P3 | DNN-H-P3 | new: dnnh_p3_s{1,2,3}, same seeds |
| both | Published-weights H-CNN (Exp 1) | no training: PT-A, PT-B, PT-C, each with PT-cal |
| both | NLLS (NLLS-ALL = 4 PLDs; NLLS-3) | reference, no training (methods._nlls) |
| both | Bayes (semi-analytic voxel-wise posterior, l3_sa_bayes.SABayes, PLDs of the setting) | reference, voxel subset (section 4.4) |

### 2.1 KIRA-NB-min-ALL
configs/kim_explore/kira_nbmin_all_s{k}.yaml = configs/kim_compare/kira_nbmin_f20_s{k}.yaml with exactly two changes:
`train.plds: plds_base` and `train.name`. Everything else is identical (simulator, SNR 2-30, N 1-8, tau 1.8 s, patch
6x48x48, budget 90,000 patches, epoch 4,500 patches, early stopping after 56,250 patches with patience 3, batch 8, loss
weights, optimiser, curriculum, resynthesis PLDs "acquired_plus_dense_from_first", seed). Trained with the unchanged
code/kim_compare/train_nbs.py. Training slabs: train.py seeds each batch with seed * 10^7 + patches, so the three model
families see the same slabs as each other at the same seed (with their own PLD columns).

### 2.2 H-CNN-ALL
configs/kim_explore/kim_all_s{k}.yaml = configs/kim_compare/kim_f20_s{k}.yaml with `train.plds: plds_base`, `train.name`, and
`arch.kim_whiten_mean` recomputed for ALL by the identical procedure of code/kim_compare/kim_stats.py (200 slabs, seed stream
77, mean dM/M0 over brain voxels and all PLD channels), only the PLD list changed (code/kim_explore/kim_stats_all.py ->
results/kim_explore/train_stats_all.json). Scaled targets, fp32 trunk, output ReLU and training mask ATT < last PLD
(kim_att_limit_s 3.025, unchanged because the last PLD is the same). Trained with the unchanged
code/kim_compare/train_kim.py.

### 2.3 DNN-H
Described in every output as: "voxel-wise two-MLP baseline (own implementation, s7 Experiment H) following the separate
CBF/ATT network design of Ishida et al. (JMRI 2023; NMR Biomed 2024); standardised targets after Mastropietro et al. (2022)".
It is never called a reproduction of a published model.
- Architecture, loss and optimiser exactly as code/bench_h/dnnh_train.py: CBF MLP 5x128 and ATT MLP 4x64, ELU, kaiming-normal
  init, zero bias; input dM/M0 at the setting's PLDs, per-channel standardised (training-set mean/SD); standardised targets;
  MSE; Adam 1e-3, batch 512, gradient clip 1.0, at most 200 epochs, ATT network trained first, predictions clamped to the
  training target range. Torch seed = the run seed (1234 / 4321 / 5678). Parameters 79,682 (ALL) / 79,490 (P3).
- Training data (new code code/kim_explore/dnnh_x.py; code/bench_h is not edited): the frozen KIRA-NB-min training stream,
  i.e. kira_sim.KiraSim with configs/kim_compare/kira_nbmin_f20_s1.yaml's simulator settings (SNR 2-30, N 1-8, lesions,
  partial volume, robust_share 0, patch 6x48x48), each patch's curriculum phase drawn with the config's curriculum
  probabilities through train.sample_opts; patch seeds seed * 10^7 + i (KIRA's own per-patch seed formula), up to 2,000
  random brain voxels per patch (numpy default_rng(seed)), 1,000,000 training voxels.
- **Budget rule (pre-registered choice): the same early-stopping rule on the same validation set.** DNN-H keeps its own
  early stopping (patience 10 epochs on validation MSE in standardised units) but the validation voxels are every brain
  voxel of data/eval/val (the 64 validation patches KIRA and H-CNN use for early stopping), at the setting's PLDs.
  Justification: matching the voxel-signal count seen by KIRA in its training (about 90,000 slabs x 13,824 voxels) would
  take many hours for an MLP that converges in minutes and would test nothing extra; stopping on the same validation data
  gives every family the same stopping information.
- Order: dnnh_all_s1..3, then dnnh_p3_s1..3.

### 2.4 Published-weights H-CNN (Experiment 1, no retraining)
- Source: external/ASL_CNN (commit e957fa4), the only released checkpoint `7-6PLDs-conv3d_staged-patch_3-base_1.weights`
  (6 PLDs 0 / 0.6 / 1.2 / 1.8 / 2.4 / 3.0 s + slice-timing channel; 18,992 parameters). No 3-PLD network is released, so P3
  also uses this network.
- Head order, from the official code: MRI-DK.py `types = ['ATT','CBF']`; data_utils `ltype = ['ATT','CBF']`;
  utils/model.py `fit(data, [label[...,:1], label[..., 1:]])` with model outputs `[y, outputs]`. So the shallow head `y`
  (after the 3rd layer) is **ATT** (ms) and the deep head `output` is **CBF** (mL/100 g/min).
- Conversion: arrays are read once from the TF checkpoint with the installed TensorFlow 2.20 (tf.train.load_checkpoint,
  read-only) and saved to results/kim_explore/exp1/official_weights.npz; they are loaded into KimHCNNPaper(K = 6,
  timing_channel = True). Check: an independent NumPy implementation of the Keras forward pass (valid 3x3x3 conv, 1x1x1
  convs, ReLU, the two heads) must agree with the PyTorch model to max |difference| < 1e-5 on random inputs, else Exp 1
  stops and is reported.
- Channel mapping: one-to-one minimal-total-gap matching (user decision):

  | Setting | 1.525 | 2.025 | 2.525 | 3.025 | Empty slots |
  |---|---|---|---|---|---|
  | ALL | 1.2 | 1.8 | 2.4 | 3.0 | 0, 0.6 |
  | P3  | 1.2 | 1.8 | (not input) | 3.0 | 0, 0.6, 2.4 |

  - **PT-A**: empty slots get raw dM = 0; timing channel 0.
  - **PT-B**: empty slots get dM linearly interpolated in PLD from our PLDs, holding the nearest value beyond the ends (so
    0 and 0.6 s get the 1.525 s value; in P3, 2.4 s gets the 2.025-3.025 interpolation); timing channel 0.
  - **PT-C**: PT-A with the timing channel set to a constant equal to the mean offset between our PLDs and their matched
    slots, in ms (the paper states slice delays in ms: 27.5 ms per slice, at most 962.6 ms): ALL 175 ms
    (mean of 325 / 225 / 125 / 25); P3 191.667 ms (mean of 325 / 225 / 25).
- Input intensity domain, as their network (dM PWIs, **not** divided by voxel M0): simulation ybar (dM divided by the
  slab's brain-median M0, a single constant per slab); real data dM = Perfusion/100 (Stage R).
- Normalisation, exactly their test code (utils/mri_utils.fetch_PCASL_test_data_DK): `data = data / data[mask > 0].mean() - 1.0`,
  i.e. one scalar per volume: the mean over brain voxels **and all 7 channels as fed** (zeros and the timing channel
  included). mask = the brain mask of the volume (simulation: brain; real data: the Stage R brain mask).
  For PT-A and PT-B this is invariant to the intensity scale of dM. For PT-C it is not (their release does not fix the
  relative scale of dM and timing), so PT-C uses one fixed convention: dM in scanner-like units = ybar x 1500 (1500 = a
  round value of the real data's brain M0 medians, 1330-1705 in results/realdata/inspect/data_table.md); on real data
  dM = Perfusion/100 as in Stage R (same order). PT-C is labelled "one convention, not a faithful reconstruction".
- Inference: KimHCNNPaper.trunk(p, pad=True) (replicate padding of 1 voxel, the same border handling as the H-CNN runs)
  on the normalised 7-channel input p. Outputs: ATT ms -> s; CBF used as output (their constants).
- **PT-cal** (labelled "given extra help"): per output, `a * out + b` fitted by least squares on the validation set only
  (data/eval/val, brain voxels, at the setting's PLDs), separately for PT-A, PT-B, PT-C and each setting; then applied
  unchanged to the development and final sets.
- Evaluated per setting on val, test_main, test_snr_slab, and once (exploratory) final_main and final_snr.

## 3. Training-health checks (every new trained run, before testing)
Same probes as the final comparison via code/kim_compare/health.py's functions (validation data only): convergence (logs),
prediction-spread ratio, slope, saturation share, NaN, M0 x 10 invariance, noise-free physics recovery, pure-noise CSF
(no-signal) test, on val / val_shift / val_ood / val_snr at the setting's PLDs; outputs to results/kim_explore/health/.
DNN-H goes through the same probes through a voxel-wise predict wrapper. Thresholds and flags as in results/kim_compare/
HEALTH.md; a failed check is reported, not fixed by retraining (no retraining is allowed after test data are seen). After the
checks every new checkpoint is frozen by SHA-256 in results/kim_explore/freeze.json before any test-set evaluation.

## 4. Evaluation
### 4.1 Sets
- Development: data/eval/val (64), test_main (300, all 22 strata), test_snr_slab (6 levels x 30, floored inputs as before),
  Bench-H dev subset.
- Final, **evaluated once per model and setting, labelled exploratory**: final_main (300) and final_snr (6 x 30, floored as
  test_snr_slab); final_shift and final_ood if time allows (decided per stop, said in the report).
- Frozen P3 models: their existing per-patch statistics in results/kim_compare/final/<run>/*.npz are read, never recomputed.
  If a needed statistic is missing there, the frozen checkpoint is re-run for inference into results/kim_explore/ (inference
  only, labelled as such); nothing under results/kim_compare/ is written.

### 4.2 Metrics
The metric code of the final comparison (metrics.suff per-patch sufficient statistics over the 22 strata): RMSE, MAE, CCC,
bias, slope, for CBF and ATT; per SNR level and noise-free; strata GM / WM, edge / interior, ATT bands, lesions; shift / OOD
if run. Parameters, training time (from logs) and inference time (s/volume, one shared timing session with the protocol of
final_timing.py) per model.

### 4.3 Comparisons and verdicts (exploratory, no multiplicity claim)
Paired patch bootstrap: 2,000 resamples, MX.boot_idx(P, 2000, 0) as in final_analyze.py; learned models as 3-seed means
inside each resample; statistic Delta RMSE (A - B) on final_main stratum "all" (and per SNR in the tables). Verdict rule
exactly as final_analyze.py: better / worse / equivalent (within +/-5 % of B's RMSE) / inconclusive, from the 95 % CI. No
Holm correction and no "improves on" claim; p-values, if shown, are unadjusted and labelled.
Within each setting: KIRA-NB-min vs H-CNN, KIRA-NB-min vs DNN-H, H-CNN vs DNN-H; each learned model vs NLLS and vs Bayes;
each learned model vs the published-weights H-CNN (PT-A, PT-B, PT-C and PT-cal).
Across settings (table F): for each model, ALL vs P3 on the same patches (Delta = P3 - ALL, bootstrap CI).

### 4.4 Bayes voxel subset (fixed now, before any method is scored)
- Development: the existing Bench-H subset results/bench_h/subset_idx.npz (read-only): test_main 1,000 brain voxels per
  patch; test_snr_slab 100,000 voxels, the same positions at every level.
- Final: numpy default_rng(20261228), created by code/kim_explore/subset_final.py from the masks only: final_main 1,000
  base (brain) voxels per patch, uniform without replacement, patches in order; then final_snr 3,334 voxels in each of the
  first 10 phantoms and 3,333 in the other 20 (100,000), the same positions at every level (masks checked equal).
  Saved to results/kim_explore/subset_final_idx.npz; refuses to overwrite.
- Every comparison involving Bayes uses only these subset voxels, for both methods (paired on the subset); all other
  comparisons use all voxels. Bayes uses N = the set's averages and SNR prior 2-60, as in Bench-H.

### 4.5 Tables and figures
results/kim_explore/EXPLORE_TABLES.md, each table an ALL block then a P3 block: A overall; B per SNR + noise-free; C strata;
D shift / OOD (if run); E verdict list; F ALL -> P3 loss per model. Figures: RMSE vs SNR (CBF and ATT panels, all models),
one per setting.

## 5. Real data (Experiment 3; sub-15, sub-16, sub-17 only by these IDs)
- Preprocessing exactly as Stage R (PREREG.md section 9): dM = Perfusion/100, M0 = |mean of the 4 M0s|, brain = brain_mask &
  M0 > 500, seg2 Method A tissue fractions, tissue = brain_x & pv_CSF < 0.5, GM / WM = pv > 0.7, CSF = pv_CSF > 0.7. Each model
  gets its own input domain as in the final comparison (written per model in the report).
- **Averages: N = 4** for the main results (user decision). Sensitivity, inference only, KIRA-NB-min (both settings, 3 seeds):
  N = 1 and N = 8 in its protocol descriptor (log N), reporting the change in GM / WM CBF and ATT medians and difference
  maps vs N = 4.
- ALL: input all 4 PLDs; no held-out test (R1 not applicable); R2 agreement with NLLS-ALL (CCC, Bland-Altman), R3
  plausibility, R5 seed SD. P3: input 1.525 / 2.025 / 3.025 s, 2.525 s held out: R1 held-out RMSE / sigma_2.525, R2 vs
  NLLS-4 and NLLS-ALL (identical fits: NLLS-4 is NLLS-ALL), R3, R5. Plus P3-vs-ALL agreement per model.
- Models per setting: KIRA-NB-min (3 seeds), H-CNN (3 seeds), DNN-H (3 seeds), NLLS (setting PLDs), published-weights H-CNN
  (PT-A, plus PT-cal).
- Maps: results/realdata/stageR/maps/<setting>/<model>/sub-1X_{cbf,att}[_mean|_sd].nii.gz (seed-1234 map, 3-seed mean,
  3-seed SD; git-ignored if large).
- Figures (results/realdata/stageR/figures/<setting>/): sub-1X_compare.png, sub-1X_diff.png, and after both settings
  sub-1X_all_vs_p3.png; slices 15 / 20 / 25, jet, CBF 0-80 mL/100 g/min, ATT 0.5-3.0 s, CSF grey, one shared colour bar per
  column; diverging map centred at 0 for differences. Titles and names contain only subject ID and setting.
- results/realdata/stageR/REALDATA_TABLE.md, ALL block first. No ground truth: consistency checks, not accuracy.

## 6. Stops, commits, rules
Stops: after setting ALL in simulation (training, health, EXPLORE_TABLES ALL blocks); after P3 in simulation; after real data.
Commit on kim-explore at each stop; no push, no merge. Name check before every commit. One GPU job at a time; D: only; no
installs. Any deviation from this file is listed in EXPLORE_REPORT.md with its reason.
