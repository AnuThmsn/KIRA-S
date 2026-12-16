# Real-data tissue segmentation, version 2 (seg2)

User brief, 2026-12-16 ("Fix the real-data tissue segmentation, then seeds 2 and 3 of KIRA-Lite-2D", Part 1). Code:
code/realdata/seg2/. Outputs: results/realdata/seg2/. Subjects: sub-15, sub-16, sub-17. The earlier segmentation
(code/realdata/segment.py, results/realdata/<sub>/pv.nii.gz) is left as it is.

**This section (methods and the pre-registered choice) was written and committed before any segmentation was run and
before any CBF or ATT statistic was computed with new tissue fractions.**

## Problem
Every method gives a GM/WM CBF ratio of about 1, but the CBF maps show cortex at about 35–45 and deep WM at about 10–20.

A second likely cause was found before running anything, from the old QC figure (results/realdata/sub-15/qc_segmentation.png)
and the mask sizes. The provided `brain_mask` contains scalp and skull: 178,914 / 258,295 / 213,842 voxels × 11.8 mm³ =
2.1 / 3.0 / 2.5 L, while an adult brain is about 1.2–1.5 L. The old 4-class mixture labelled part of the scalp ring as WM, so
"WM, pv > 0.7" includes non-brain voxels.

## 1a. Structural image check (code/realdata/seg2/inspect_struct.py)
- The script reports the header: shape, voxel size, orientation and `descrip`. That field holds TE and time; there is no series
  description and no JSON sidecar in the subject folders.
- It reports median Structural intensities in CSF, GM and WM regions. To avoid using the Structural to judge itself, the
  regions come from Method B (M0-based): posterior > 0.9, inside the brain mask eroded by 3 voxels in-plane to drop the
  scalp ring. Structural voxels are mapped to them through the header affines.
- Rule for the likely contrast:
  - T1: WM > GM > CSF;
  - T2: CSF > GM > WM;
  - FLAIR: GM > WM > CSF, with CSF darkest.
- One axial slice is saved as a PNG.

## 1b. Two segmentation methods
**Method A, ANTsPy 0.6.3** (`antspyx`, installed into cache\pylib with `--no-deps` plus its 4 missing dependencies, about 90 MB)
1. The Structural (0.49–0.6 mm) is resampled to 1 mm isotropic (linear) for speed. That is still much finer than the
   1.72 × 1.72 × 4 mm ASL voxels.
2. N4 bias correction (`ants.n4_bias_field_correction`, defaults).
3. Rigid registration of the Structural (moving) to the mean M0 (fixed), Mattes mutual information. It is **initialised from
   the header affines**: an identity transform in scanner space is passed explicitly, not ANTs' default centre-of-mass start.
4. **Brain extraction (deviation from the brief, added because of the scalp problem above).** This step uses no CBF, ATT or
   perfusion data. Inside the registered ASL brain mask (mapped to Structural space), voxels above the Otsu threshold of the N4
   Structural are kept. Then:
   - erode by 3 mm (ball) to cut the scalp from the brain;
   - keep the largest connected component;
   - dilate by 3 mm;
   - fill holes slice by slice and in 3-D, to bring back the ventricles;
   - apply a 4 mm closing to bring back sulcal CSF;
   - intersect with the registered mask.

   This is the "registered brain mask" for Atropos. Mask voxels outside it are non-brain and get pv = (GM 0, WM 0, CSF 1),
   as the old segmentation did for non-brain tissue.
5. Atropos, 3 classes, `kmeans[3]` initialisation, MRF `[0.1, 1x1x1]`, inside the extracted brain. Channel 1 is the N4
   Structural; channel 2 is the mean M0 resampled into Structural space (Atropos supports several channels). The classes are
   named from the class means:
   - CSF = the highest mean M0;
   - of the other two, GM = the higher mean M0, because M0 is roughly proton-density weighted and GM > WM.

   The Structural order is reported as a cross-check.
6. Probabilities are moved to ASL space with the registration (linear) on a 2 × 2 × 4 super-sampled ASL grid, then averaged
   over each ASL voxel. This gives the partial-volume fractions.

**Method B, M0-based (no Structural).** A 3-class Gaussian mixture (scikit-learn, seed 0, 3 initialisations) on the mean M0
inside brain = brain_mask & M0 > 500, at ASL resolution. The posteriors are the fractions. The classes are named by mean:
CSF > GM > WM. The class means are reported. Mask voxels with M0 ≤ 500 get pv = (0, 0, 1). Method B uses the brain mask as
given, scalp included, as the brief describes it. Its fractions therefore include non-brain tissue.

## 1c. Pre-registered choice (CBF and ATT are never used)
Method A is used if **both** of the following hold. Otherwise Method B is used.
1. **Registration QC passes.**
   - The tissue-boundary overlay on M0 (GM/WM 0.5 contours, slices 15/20/25, `qc_A_<sub>.png`) looks aligned for every
     subject. This is judged by eye from the PNG, before any CBF statistic.
   - The mutual information between M0 and the Structural (Mattes MI from `ants.image_mutual_information`, inside the ASL
     brain mask) improves after registration over the header-only alignment, for every subject.
2. **Every subject's tissue fractions are plausible:** GM 0.35–0.60, WM 0.25–0.50 and CSF ≤ 0.30.
   - For Method A they are measured inside its extracted brain, the mask it segments. With the scalp included, any 3-class
     method's "CSF" class would also hold the non-brain volume.
   - For Method B they are reported inside brain = mask & M0 > 500.

For both methods and every subject, the report gives:
- the fractions;
- the Dice overlap between A and B for GM > 0.7 and for WM > 0.7, inside brain;
- a QC overlay PNG per method.

## 1d. With the chosen fractions
- lite2d_3 (LK2D) and kira3_fix are re-run on sub-15/16/17 with the chosen pv, using the same inputs as run_inference.py.
  NLLS-3 and NLLS-4 maps are reused from results/realdata/<sub>/.
- Tissue statistics for every method, with GM = brain & pv_GM > 0.7 and WM = brain & pv_WM > 0.7: GM and WM CBF and ATT, the
  GM/WM ratio, and the implausible fractions.
- The held-out 2.525 s check and agreement with NLLS-4, for the new LK2D and kira3_fix maps.
- New figures in results/realdata/seg2/figures_seg2/, in the reference style (slices 15/20/25, jet, CBF 0–80, ATT 0.5–3.0),
  plus a side-by-side figure at slice 20.
- A before/after table, old segmentation vs new, per subject and method: GM CBF, WM CBF, GM/WM ratio and the held-out
  residual.

## Amendment 1 (2026-12-16, after Method B and the first Method A run on sub-15; before any CBF or ATT statistic)
**Observation.** The mean M0 has no usable GM/WM/CSF contrast.
- Method B's three classes came out as "whole brain" (named CSF), a thin rim (named GM) and the scalp (named WM). Its QC
  is qc/qc_B_*.png.
- In Method A on sub-15, the mean M0 over the voxels of each Atropos class was 2448 / 2376 / 2305. Restricted to pure ASL
  voxels (class fraction > 0.8) it was 2495 / 2391 / 2396, a spread under 5 %.
- Naming by M0 put the label "CSF" on deep white matter (154 mL of pure voxels in a 980 mL brain) and "WM" on the ventricles
  (QC qc/qc_A_sub-15.png). The M0 order rule above is therefore unusable. So is 1a's plan to take CSF/GM/WM regions from
  Method B.

**Amended rules** (they use geometry and Structural intensity only, never perfusion):
- **GM** = the Atropos class with the largest share of the outer 3 mm shell of the extracted brain (the cortical ribbon).
- **Contrast** (1a) is set by GM's intensity rank in the N4 Structural:
  - GM brightest → **FLAIR**: CSF is the darkest class, WM the middle one;
  - GM darkest → impossible for T1, T2 or FLAIR; reported, and Method A fails QC;
  - GM in the middle → T1 if the header TE < 30 ms (WM brightest, CSF darkest), otherwise T2 (CSF brightest, WM darkest).
- 1a reports the Structural median intensity of each named class (hard labels), the shell shares and the header TE.
- Everything else in Method A is unchanged: N4, the rigid MI registration, brain extraction, Atropos settings including the
  M0 channel, and the projection to ASL.
- The pre-registered choice (1c) is unchanged.
- Method B stays as pre-registered and is reported as run.

## Amendment 2 (2026-12-16, after Method A's second run; before any CBF or ATT statistic)
In sub-17, brain extraction kept only 382 mL. The N4 Structural still has a strong frontal intensity drop, so the 2-class Otsu
threshold separated "bright posterior tissue" from everything else (QC by eye; no perfusion data used). The extraction
threshold is now the **lower threshold of a 3-class Otsu**, which separates dark CSF, bone and air from all tissue. It is
applied to all three subjects, and nothing else changed. Extracted brain volumes are now 1,010 / 1,226 / 912 mL (sub-15 / 16
/ 17).

## Decision (1c), recorded before any CBF or ATT statistic with the new fractions
| Subject | Contrast (TE) | Structural median CSF / WM / GM | A: GM / WM / CSF (extracted brain) | B: GM / WM / CSF (brain) | Mattes MI header → registered | Dice A–B GM > 0.7 / WM > 0.7 | A passes |
|---|---|---|---|---|---|---|---|
| sub-15 | FLAIR (110 ms) | 1386 / 2382 / 3172 | 0.558 / 0.327 / 0.115 | 0.201 / 0.388 / 0.411 | −0.518 → −0.546 | 0.05 / 0.00 | yes |
| sub-16 | FLAIR (110 ms) | 712 / 1912 / 2475 | 0.458 / 0.404 / 0.137 | 0.251 / 0.426 / 0.323 | −0.588 → −0.620 | 0.17 / 0.00 | yes |
| sub-17 | FLAIR (140 ms) | 549 / 1037 / 1416 | 0.435 / 0.417 / 0.149 | 0.187 / 0.436 / 0.376 | −0.490 → −0.523 | 0.05 / 0.00 | yes |

- **Registration overlay, judged by eye** (qc/qc_A_*.png, qc/reg_*.png): aligned for all three subjects. Ventricles labelled CSF
  match the bright ventricles on M0, and the GM ribbon and Structural contours follow the M0 brain edge.
- Mattes MI is more negative after registration in all three, so registration improved MI. The histogram MI also improved
  (choice.json).
- **Method A is chosen.** Its pv is copied to results/realdata/seg2/<sub>/pv.nii.gz.
- Method B's fractions are implausible for every subject. Its "WM" class is mostly scalp, and its "CSF" class is the whole
  brain. That is why the Dice overlap with A is near 0.

## Results

**Summary.** The cause was the segmentation:
- The provided brain mask includes scalp and skull, and the old 4-class mixture labelled a scalp/skull ring as WM
  (figures_seg2/<sub>_tissue_masks.png).
- With Method A, the GM/WM CBF ratio rises from 0.80–1.07 to **1.19–1.50** for every method. That includes NLLS-3 and NLLS-4,
  whose maps did not change. So the change comes from the tissue masks, not from the models.
- WM CBF drops by about 8–11 ml/100 g/min, and GM CBF changes by ≤ 1.2.
- The ratio is still below the expected 2–3. Possible reasons, none of them tested here:
  - partial volume in the 1.72 × 1.72 × 4 mm ASL voxels, where pv > 0.7 GM voxels still contain WM and the label is smeared
    by the readout point-spread;
  - residual registration error of about 1 voxel;
  - WM ASL signal near the noise floor.
- LK2D's and kira3_fix's maps changed only slightly with the new fractions:
  - held-out brain residual 1.92 / 2.46 / 1.82 (LK2D) vs 1.93 / 2.50 / 1.95 before;
  - LK2D's CBF CCC with NLLS-4 fell slightly (0.905 / 0.866 / 0.907 → 0.874 / 0.826 / 0.894), while kira3_fix's stayed about the
    same or rose.

Full tables: tables.md and analysis2.json. Choice and fractions: choice.json, <sub>/method_a.json, <sub>/method_b.json.
QC: qc/qc_A_<sub>.png, qc/qc_B_<sub>.png, qc/reg_<sub>.png. Structural slice: inspect/<sub>_structural_axial.png.

Figures, in figures_seg2/:
- <sub>_lk2d.png, <sub>_kira3_fix.png, <sub>_nlls3.png and <sub>_nlls4.png;
- <sub>_side_by_side_slice20.png;
- <sub>_tissue_masks.png.

### Ratios and the before/after summary

| Subject | Method | GM CBF old → new | WM CBF old → new | GM/WM old → new | held-out brain RMSE/σ old → new |
|---|---|---|---|---|---|
| sub-15 | LK2D | 30.9 → 30.5 | 29.2 → 20.3 | 1.06 → **1.50** | 1.93 → 1.92 |
| sub-15 | kira3_fix | 31.0 → 30.5 | 30.0 → 20.3 | 1.03 → **1.50** | 1.97 → 1.94 |
| sub-15 | NLLS-3 | 31.3 → 30.7 | 29.8 → 20.6 | 1.05 → **1.49** | 2.11 → 2.11 |
| sub-15 | NLLS-4 | 31.0 → 30.6 | 29.0 → 20.5 | 1.07 → **1.49** | 1.36 → 1.36 |
| sub-16 | LK2D | 26.2 → 27.3 | 31.0 → 22.0 | 0.85 → **1.24** | 2.50 → 2.46 |
| sub-16 | kira3_fix | 26.3 → 27.5 | 32.7 → 21.9 | 0.80 → **1.25** | 2.61 → 2.55 |
| sub-16 | NLLS-3 | 26.6 → 27.6 | 32.1 → 22.4 | 0.83 → **1.24** | 2.79 → 2.79 |
| sub-16 | NLLS-4 | 26.5 → 26.0 | 29.5 → 21.8 | 0.90 → **1.19** | 1.49 → 1.49 |
| sub-17 | LK2D | 22.5 → 22.6 | 26.6 → 17.8 | 0.85 → **1.27** | 1.95 → 1.82 |
| sub-17 | kira3_fix | 22.9 → 22.7 | 28.0 → 18.1 | 0.82 → **1.26** | 2.15 → 1.96 |
| sub-17 | NLLS-3 | 23.1 → 22.9 | 27.5 → 18.3 | 0.84 → **1.25** | 2.33 → 2.33 |
| sub-17 | NLLS-4 | 22.7 → 22.8 | 25.3 → 17.8 | 0.90 → **1.28** | 1.20 → 1.20 |

