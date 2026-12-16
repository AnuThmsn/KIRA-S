# LK2D-NB (lite2d_nb_3) seeds 2 and 3: 3-seed simulation, Bench-H and real data (seg2)

User brief, 2026-12-17 ("LK2D-NB: seeds 2 and 3, Bench-H on 3 seeds, and real data with the seg2 segmentation"). LK2D-NB is
the main model. Branch `lite2d`. **These rules were written and committed before training or testing seeds 2 and 3.**

## Runs (Part 1)
- `configs/lite2d_nb_3_s2.yaml` (seed 4321) and `configs/lite2d_nb_3_s3.yaml` (seed 5678): copies of `lite2d_nb_3.yaml` that
  change only the run name and the top-level `seed` (lite2d_nb_3 used the default 1234). These are the same seeds as
  lite2d_3_s2 / _s3. A check that the loaded configs are identical apart from `seed` and `train.name` passed.
- Training: `python code/train_lite2d_nb.py lite2d_nb_3_s{2,3}.yaml`, one after the other. Parallel CPU work must not slow an
  epoch by more than 20 %. The reference is lite2d_nb_3's mean epoch (logs/lite2d_nb_3.log).

## Testing (Part 2, once per model)
- `code/lite2d_nb_3seed/eval_nb_seed.py <run>` calls `code/eval_lite2d_nb.py`'s `main()` unchanged, with its module-level run
  name set to the seed's run.
- It covers test_main (300 patches, 22 strata), test_snr_slab (noise-free, 10–50), the Bench-H subset statistics, calibration
  and timing. Outputs go in `results/lite2d_nb_3_s{2,3}/eval/`, and the script refuses to evaluate a run twice.
- lite2d_nb_3's saved statistics are reused; it is not re-tested.
- Bench-H subset scoring of the seeds is part of this same evaluation (`benchh_subset.npz`): it uses the fixed subset (seed
  20261216) and the same `stats_of` as Bench-H. DNN-H, NLLS-3 and Bayes come from results/bench_h/eval and are not
  recomputed.

## 3-seed analysis (code/lite2d_nb_3seed/analyze_nb.py)
**Statistics.**
- Per-seed pooled metrics (`metrics.from_suff`) give the mean ± SD over the 3 seeds.
- Paired differences use one patch bootstrap (`metrics.boot_idx(P, 2000, seed 0)`) shared by every model, with 95 %
  percentile CIs.

**Comparisons.**
1. **NB − lite2d_3, 3 seeds vs 3 seeds.** The statistic is the mean over NB seeds minus the mean over lite2d_3 seeds of the
   metric. NB's original rule is re-checked on test_main overall (`all`): **NB is usable without σ̂ if the CBF RMSE upper
   CI ≤ +5 % and the ATT RMSE upper CI ≤ +10 %** of lite2d_3's 3-seed-mean RMSE. The difference at each test_main SNR level
   (3, 5, 10, 15, 20, 30; patches grouped by their SNR) is descriptive.
2. **NB − kira3_fix**, 3-seed mean vs one run, under lite2d_3's original pass rule: CBF RMSE upper CI ≤ +0.22 and ATT RMSE
   upper CI ≤ +0.007 s. It is reported either way.
3. **Bench-H on 3 seeds.** NB 3-seed mean minus R (DNN-H, NLLS-3, Bayes), on test_main and at each test_snr_slab level, using
   the Bench-H decision rule unchanged:
   - RMSE and MAE are ruled (Bayes MAE uses the posterior median);
   - **better** if hi < 0, **worse** if lo > 0, otherwise **inconclusive**;
   - "(< 5 %)" is added when the CI lies within ±5 % of R;
   - CCC is reported but not ruled.

## Real data (Part 3; code/realdata/seg2/nb_seg2.py, outputs in results/realdata/seg2/)
**Inputs.** The same as the seg2 run:
- the Method A tissue fractions (`seg2/<sub>/pv.nii.gz`);
- ΔM = Perfusion / 100 and M0 = the mean of the 4 M0 volumes;
- brain = brain_mask & M0 > 500, which is the model's region as in every real-data run;
- PLDs 1.525 / 2.025 / 3.025 s, with 2.525 s held out.

No σ̂ is used. LK2D-NB never reads it; a placeholder is passed and is bit-exact irrelevant (checked).

**Outputs.**
- Per seed: `<sub>/nb{,_s2,_s3}_{cbf,att,cbf_sd,att_sd,flag}.nii.gz`.
- 3-seed means: `<sub>/nb_mean_*`. lite2d_3's 3-seed means: `<sub>/lk2d_mean_*`, from the existing seg2 seed maps.

**Masks.** GM / WM = pv > 0.7 inside brain. These are the seg2 masks used for every seg2 table. The extracted-brain mask is
also reported, as a second, stricter region for the GM / WM fractions.

**Tables and timing.**
- Tissue statistics, agreement with NLLS-4, the held-out 2.525 s check (RMSE/σ, bias/σ, r in GM, WM and brain) and NB seed
  variability, all with the functions used before (code/realdata/analysis.py).
- Timing: GPU (3 warm-ups + 10 runs) and CPU (fp32), for NB against lite2d_3 and NLLS-3 (code/realdata/run_nb.py's method).
- SNR (b): noise injection with code/realdata/snr.py's seeds and method, at SNR 10, 5 draws, for the 3-seed-mean NB. Levels at
  or above a subject's native SNR are N/A. lite2d_3 and NLLS-3 rows come from results/realdata/snr.json.

**Figures.** Reference style, from the 3-seed mean maps, in `results/realdata/seg2/figures_nb/`.

### Amendment 1 (before any training result or real-data run): regions and SNR (b)
- **Statistics region.** The brief asks for "pv > 0.7 inside the extracted brain", so every real-data statistic in this job
  uses **brain_x = brain & extracted brain**. That covers the tissue statistics, the implausible fractions, agreement, the
  held-out check and the voxel-wise SD.
  - The extracted brain is `seg2/<sub>/brain_extracted_A.nii.gz`: ASL voxels at least 50 % inside Method A's extraction.
  - GM = brain_x & pv_GM > 0.7 and WM = brain_x & pv_WM > 0.7.
  - The model input region is unchanged (brain = mask & M0 > 500, as in the seg2 run), so the maps are the seg2 maps.
  - For continuity with earlier tables, the held-out residual over the old region (brain) is also given. Figures are white
    outside brain_x.
- **SNR (b).** The native SNR and the noise draws are exactly those of code/realdata/snr.py: native SNR from
  results/realdata/analysis.json, rng seed `1000·level + draw`.
  - NB (3-seed mean) and **lite2d_3 (3-seed mean, re-run on the same noisy data with the seg2 fractions and σ_eff as in
    snr.py)** are both computed here, so the comparison uses the same pv.
  - NLLS-3 does not use pv, and its rows are reused from results/realdata/snr.json. Its "change vs native" is measured over
    the old region, as before.

## Summary (Part 4)
results/LITE2D_NB_3SEED_SUMMARY.md / .json: main table, SNR table, verdict tables, real-data table and limitations.

## Results
Filled in after testing (2026-12-17). Full numbers: results/LITE2D_NB_3SEED_SUMMARY.md, sim.json, results/realdata/seg2/nb_tables.md.

- **Training.** Seeds 2 and 3 trained 8 epochs each, exit 0, every epoch within the 400 s limit (seed 2 about 338–368 s, seed 3 about 331–362 s).
- **NB rule (vs lite2d_3, 3 vs 3 seeds): NOT met.**
  - test_main CBF RMSE 4.91 ± 0.03 vs 4.39 ± 0.03, Δ +0.52 [+0.44, +0.62]: the upper CI is +14.2 % (limit +5 %).
  - ATT 0.154 ± 0.000 vs 0.150 ± 0.002, Δ +0.0044 [+0.0030, +0.0057]: the upper CI is +3.8 % (limit +10 %, met).
  - The CBF gap is largest at low SNR (test_main SNR 3: +1.31; SNR 5: +0.47) and small from SNR 10 up (+0.06 to +0.12).
  - Result: NB is not usable without σ̂ by its rule. Seeds 2 and 3 confirm the single-seed result (+14.5 %).
- **lite2d_3's rule vs kira3_fix: NOT met.** CBF upper +0.610 (limit +0.22); ATT upper +0.0151 (limit +0.007).
- **Bench-H (NB 3-seed mean − each reference, subset).**
  - test_main: NB is better than DNN-H, NLLS-3 and Bayes on all four ruled measures.
  - Noise-free: NB CBF is worse than NLLS-3 (RMSE +0.42 [+0.00, +0.87], MAE +0.18) and inconclusive vs Bayes; ATT is better than all three references.
  - SNR 10–20: NB is better than all three.
  - SNR 30–50: CBF RMSE vs NLLS-3 and Bayes is inconclusive, and the other ruled measures stay better.
- **Noise-free stability.** NB is stable across seeds (CBF 0.80 ± 0.08, ATT 0.086 ± 0.000). lite2d_3 varies widely (5.12 ± 0.96 / 0.275 ± 0.050). This is a description only, not a ruled comparison.
- **Real data (seg2 Method A, 3-seed means).**
  - σ is ignored: changing σ (option A ×1, ×2) gave bit-exact identical outputs for all 9 subject × seed maps.
  - GM/WM CBF ratio: NB 1.50 / 1.21 / 1.24; lite2d_3 1.50 / 1.25 / 1.27 (sub-15/16/17).
  - Held-out RMSE/σ: NB 2.09 / 3.06 / 2.17; lite2d_3 2.09 / 3.21 / 2.21; NLLS-3 2.15 / 3.32 / 2.41. NB is lowest for sub-16 and sub-17 and tied with lite2d_3 for sub-15. These are consistency checks, not accuracy.
  - NB seed SD of GM CBF: 0.03–0.37 ml/100 g/min.
- **Timing.**
  - Bench-H protocol: NB 0.085 s/volume and kira3_fix 0.188 s/volume, timed in one run.
  - The earlier lite2d_3 value (0.216 s) comes from a separate run. On real data the two were timed in the same run and take the same time: GPU 0.47–0.49 vs 0.48–0.50 s; CPU 4.1–4.5 vs 4.2–4.5 s. So no speed advantage for NB is claimed.
- **Correction before reporting.** summary_nb.py was edited after its first run, and the summary regenerated before it was committed. Its fixed text said that NB's noise-free results vary with the seed, and it gave no caveat on the timing comparison; the numbers did not support either.
