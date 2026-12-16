# Real ASL data: KIRA-Lite-2D (lite2d_3) inference — LOCAL ONLY (git-ignored; real-data values)

Brief: results/realdata/BRIEF.md (user, 2026-12-16). Branch `lite2d`; code in code/realdata/ (pushed, code only). Inference
only: nothing is trained or fine-tuned. Subjects by ID only: sub-15, sub-16, sub-17.

## 0. Data (inspection: results/realdata/inspect/data_table.md)
- ASL: 3-D NIfTI, 128 × 128 × 40 (sub-15) / 38 (sub-16, sub-17), voxels 1.719 × 1.719 × 4.0 mm, RAS, int16; 4 PLDs
  (1.525, 2.025, 2.525, 3.025 s), each PLD a separate series (Perfusion_<pld>, M0_<pld>); no repeats (already averaged).
- Structural: T2-weighted 3-D (TE 110–140 ms), 0.5–0.6 × 0.49 × 0.49 mm (296–320 × 512 × 512).
- No JSON sidecars; headers give only TE 11 ms and TR 4.7–4.9 s (consistent with a 3-D readout).
- sub-17: the 2025 / 2525 / 3025 series (perfusion and M0) have affines shifted 3–5 mm from the brain mask / 1525 series.
- M0 between PLDs: sub-15 within 1–3 % (corr ≥ 0.999); sub-16 differs 10–18 % (corr 0.94; likely motion between series);
  sub-17 compared after resampling.
- Perfusion images: non-negative, Perfusion / M0 ≈ 0.2–0.3 in brain → scaled ΔM (not ΔM/M0).
- Training simulator: 3.5 mm isotropic voxels, 24 × 64 × 64 test volumes, 6 × 48 × 48 training slabs. Real data: 1.72 mm
  in-plane (half the simulator's voxel size; the 7 × 7 in-plane kernels cover half the physical extent), 4 mm slices.
  Run at native resolution (fully convolutional in-plane; LK2D slices independent).

## 1. Input choices and assumptions (fixed 2026-12-16, before any inference)
- **Scale / conventions** (user: as the earlier real-data notebook bayesian_nifti_<subject>_final.ipynb):
  ΔM = Perfusion / 100; M0 = |mean of the four M0 volumes| (also for sub-16, whose M0s differ 10–18 %: reported);
  brain = brain_mask & M0 > 500; τ = 1.8 s, T1b = 1.65 s, α = 0.85, λ = 0.9 (= the simulator / configs/physics.yaml);
  PLDs from the file names; 3-D readout → no slice-timing shift. Background suppression: not modelled (unknown).
- **Grid**: every series on the brain-mask grid; sub-17's shifted series resampled by the header affines (trilinear).
- **Model PLDs**: 1.525, 2.025, 3.025 s (LK2D, kira3_fix, NLLS-3). 2.525 s held out (only NLLS-4 uses it; check in §4).
- **Normalisation**: exactly preprocess.finish: ȳ_k and σ̂_k divided by the brain-median M0; m0rel = M0 / brain-median M0;
  σ̂ floor 0.1 × median (inactive for a constant σ̂_k); weights w from σ̂.
- **Noise σ̂_k** (user's choice A after the diagnosis in results/realdata/noise/noise.md):
  - Diagnosis: the background (outside the mask, away from the head) is 44–65 % exact zeros forming a contiguous scanner mask
    (96–98 % of a zero voxel's neighbours are zero); the positive values form a narrow bell around a positive offset
    (≈ 1.4–2.2 ΔM units, ≈ 1.8 typical; SD ≈ 0.33–0.45), about 2.4× narrower than a Rayleigh of that mean and with almost no
    values near 0 → the background looks like **averaged magnitude noise with a positive offset (≈ 1.8)**.
    ΔM inside the brain may carry the same positive bias in low-signal voxels, for every method including NLLS; the offset
    is **not** subtracted, only reported.
  - Estimator: σ_k = 1.4826 × MAD of the positive background values, per PLD and subject, on background voxels at least
    2 voxels from any zero-mask voxel (non-zero region eroded twice, 3 × 3 × 3), so interpolation into the scanner mask
    (sub-17's resampled series) does not enter. One σ_k for every voxel. Values (ΔM units) in results/realdata/noise/sigma_k.json:
    sub-15 0.311 / 0.371 / 0.356 / 0.356; sub-16 0.386 / 0.400 / 0.386 / 0.400; sub-17 0.474 / 0.307 / 0.342 / 0.311
    (PLD 1525 / 2025 / 2525 / 3025). The within-brain 3 × 3-median-residual estimate is 4–6× smaller (probably biased low by
    image smoothing); both are biased if the images are smoothed (correlated noise).
  - n_avg = 4: in preprocess.finish n_avg only switches on a 3 × 3 × 3 smoothing of σ̂ when n_avg < 3 and never divides σ̂ by
    √N; σ_k is already the noise of the averaged image, so n_avg = 4 (≥ 3) uses it unchanged (4 = the test sets' value).
  - SNR = median GM ΔM at 2.025 s / σ_2025 (reported in §4; brain-median version: 10.5 / 6.9 / 8.3).
  - Sensitivity: LK2D also with σ_k × 0.5, × 2 and σ_k / 0.655 (Gaussian-equivalent noise if the background is averaged
    magnitude noise).
- **Tissue fractions** (user: no install): Structural resampled to ASL space through the header affines (both in scanner
  coordinates; no registration); bias correction = division by a Gaussian-smoothed copy (σ ≈ 20 mm) inside the mask;
  Gaussian mixture (scikit-learn) on the corrected intensities inside the mask; posteriors averaged over the structural
  voxels inside each ASL voxel → pv (sums to 1 in the mask). QC overlay per subject; GM / WM / CSF volume fractions reported.
  **Change after the first QC (before any inference):** the planned 3-class GMM with T2 ordering labelled almost the whole
  brain GM (GM fraction 0.68–0.79), because the Structural is FLAIR-like (CSF dark, GM slightly brighter than WM) and the
  brain mask includes skull and scalp. Used instead: 4 classes by ascending mean = dark (CSF, bone), WM, GM, bright
  (scalp fat / non-brain); pv_CSF = dark + bright (non-perfused). Resulting mask fractions GM / WM / CSF+non-brain:
  sub-15 0.348 / 0.412 / 0.241; sub-16 0.293 / 0.422 / 0.285; sub-17 0.249 / 0.428 / 0.323. QC: alignment of Structural,
  M0 and mask looks right for all three; cortical ribbon GM, deep GM partly labelled WM (weak FLAIR contrast).
  Sensitivity: LK2D with a "no-anatomy" pv (every brain voxel = training-mean fractions GM 0.432 / WM 0.466 / CSF 0.098).
- **Methods**: LK2D (checkpoints/lite2d_3/best.pt, 8-slice slabs, exact since slices are independent), kira3_fix
  (checkpoints/kira3_fix/best.pt, 3-D, whole volume), NLLS-3 and NLLS-4 (methods._nlls, Levenberg–Marquardt, bounds CBF 0–200,
  ATT 0.1–4.0 s). KIRA models in fp16 autocast on GPU as in evaluation (fp32 on CPU). NLLS has no learned SD: CBF / ATT SD maps
  from the LM Jacobian at the fit (σ_k, Cramér–Rao); NLLS flag = ATT ≤ first PLD or ATT ≥ last PLD + τ (the KIRA flag is the
  probability of these two regimes).
- **ATT at the bounds** (implausible fraction): ATT ≤ 0.11 s or ≥ 3.99 s for every method.

## Results
See REALDATA_SUMMARY.md (main findings, all tables, figure list); tables.md, snr_results.md, analysis.json, snr.json.
