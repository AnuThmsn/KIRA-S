# Stage X0 inventory (read-only), kim-explore

**Exploratory (post-hoc).** Written 2026-12-28, after the final kim-compare results (bb91363) were known. Nothing here
changes a pre-registered verdict. No training and no evaluation have been run for this stage. PREREG_EXPLORE.md is not
written yet; it will be committed before the first run, after the go-ahead.

## 1. Real data (sub-15, sub-16, sub-17)
- PLDs: 1.525, 2.025, 2.525, 3.025 s. One series per PLD (Perfusion_<pld>, M0_<pld>), already averaged. The headers do
  not give the number of averages (earlier sigma estimates assumed n_avg = 4).
- tau = 1.8 s; T1b 1.65 s, alpha 0.85, lambda 0.9. 3-D readout, so no slice timing.
- Grid 128x128x40 (sub-15) / x38 (sub-16, sub-17), 1.719 x 1.719 x 4 mm.
- Stage R preprocessing (PREREG.md section 9, seg2 Method A): dM = Perfusion/100; M0 = |mean of the 4 M0s|;
  brain = brain_mask & M0 > 500; tissue = brain_x & pv_CSF < 0.5; GM/WM = pv > 0.7. sub-17's 2.025/2.525/3.025 series are
  resampled by affine (3-5 mm shift).
- **ALL = {1.525, 2.025, 2.525, 3.025} s (4 PLDs).** P3 = {1.525, 2.025, 3.025} s. In ALL no PLD is held out, so R1
  (held-out RMSE at 2.525 s) exists only for P3.

## 2. Simulation sets
Every eval/final manifest stores plds6 = [0.525, 1.025, 1.525, 2.025, 2.525, 3.025]. ALL and P3 are column subsets of the
same patches (eval_sets.model_inputs). KIRA-NB-min takes the PLD list as an input, so KIRA-NB-min-ALL needs only
`train.plds: plds_base` (already in configs/physics.yaml). KimHCNNPaper takes K = number of PLDs.
Frozen P3 results (results/kim_compare/final/*/*.npz) hold per-patch stats (2 x patches x 22 strata x 9), so paired
comparisons against the frozen P3 models can read them without re-running anything.

## 3. Official H-CNN weights (external/ASL_CNN, commit e957fa4, not in this repo)
- One TF2 object checkpoint: `7-6PLDs-conv3d_staged-patch_3-base_1.weights.*` (about 76 KB). 18,992 parameters.
- Model `conv3d_staged`: Conv3D 3x3x3 (7 -> 45, valid) -> two 1x1x1 (45) -> head `y` (1); then three more 1x1x1 (45) ->
  head `output` (1). All ReLU. Which head is ATT and which is CBF is checked in Exp 1 against the training code.
- 7 input channels = 6 PLDs (0, 0.6, 1.2, 1.8, 2.4, 3.0 s; tau 1.8 s, 1.7 s at PLD 0) + slice-timing channel.
  **No 3-PLD network is released.**
- Input = dM PWIs (not divided by M0); test normalisation `x / mean(x[brain]) - 1`. Outputs ATT in ms and CBF in
  mL/100 g/min (labels were NLLS maps; training mask ATT < 3962.5 ms).
- Reading: TensorFlow 2.20 is **already installed** and reads the checkpoint (tf.train.load_checkpoint). No install is
  needed. TF is used only to extract the arrays to .npz; inference is PyTorch plus a NumPy check.

## 4. DNN-H
- The s7 Experiment-H DNN (notebook "dnn-elm-noise (7)", code/bench_h/dnnh_*.py). Two ELU MLPs: CBF 5x128, ATT 4x64.
  Input dM/M0 at the PLDs, per-channel standardised; standardised targets; MSE; Adam 1e-3, batch 512, clip 1.0,
  up to 200 epochs, early stop patience 10; outputs clamped to the training range.
- 79,490 parameters at P3; 79,682 at ALL. Input width is a parameter, so it trains on any PLD list (new code goes under
  code/kim_explore; code/bench_h is not edited).
- Source: the s7 notebook design. The standardised-target idea is cited in the repo as Mastropietro et al. 2022
  (an IVIM network, not ASL). To be confirmed by the user.

## 5. figures_seg2 (sub-1X_lk2d.png)
Slices 15/20/25 (code/realdata/figures.py, slices_for); colormap jet with bad = white; CBF 0-80 mL/100 g/min;
ATT 0.5-3.0 s; each panel titled with its 1-99 % range.

## 6. Compute and disk (estimate)
| Item | Hours |
|---|---|
| KIRA-NB-min-ALL, 3 seeds (about 2.2 h each) | 6.6 |
| H-CNN-ALL, 3 seeds (about 1.1 h each) | 3.3 |
| DNN-H-ALL and DNN-H-P3 (data + training) | 0.8 |
| Health checks | 0.3 |
| Exp 1 (convert, verify, PT-A/PT-B/PT-cal on val/dev/final, 2 settings) | 0.5 |
| Dev + final evaluation of new models | 1.0 |
| NLLS-4 and NLLS-3, full sets | 0.6 |
| Bayes on a fixed voxel subset (as in Bench-H) | 0.2 |
| Tables, bootstrap, figures | 0.5 |
| Real data (12+ models, NLLS, Bayes, figures) | 1.0 |
| **Total** | **about 15** |

Disk on D:: checkpoints < 5 MB; prediction/stat files about 2-3 GB; DNN-H voxel data about 0.1 GB. D: has 42 GB free, so
it stays above the 20 GB floor. Bayes on every voxel of every set would add about 8 h per setting; the voxel subset
avoids that.

## Addendum (2026-12-28, revised prompt with queued Stage F)
- DNN-H now has 3 seeds (1234 / 4321 / 5678) in **each** setting: 6 runs, about 20-25 min each with data generation,
  so about 2.3 h instead of 0.8 h. It is trained on voxel signals drawn from the frozen KIRA-NB-min simulator stream
  (SNR 2-30, N 1-8, lesions, partial volume), not on lite2d_3's config as in Bench-H.
- Proposed DNN-H budget rule (to pre-register): its own early-stopping rule (patience 10, up to 200 epochs) on the same
  validation patches as KIRA. Matching the voxel-signal count KIRA sees in 20 epochs would take many hours for an MLP
  that converges in minutes, so it would add compute without testing anything useful.
- Exp 1 says "h5 arrays": the release is a TF checkpoint (.index/.data), not .h5. The arrays come from the checkpoint
  through the installed TF 2.20, are saved once to .npz, and the NumPy check reads that .npz. h5py is not needed.
- Revised total: **about 17 h** (under 30 h; no cuts needed).
- Stage F (ADNI fine-tuning, branch adni-ft from adni-nb, local only, never pushed; results/adni_ft/ git-ignored first)
  is queued. Nothing is done for it until Exp 1-3 are reported and the user says go; it then starts with F0 and stops.
