# Real-data brief (user, 2026-12-16) — LOCAL ONLY (git-ignored; contains data folder names)

Start: once the DNN benchmark results are done.

KIRA-Lite-2D on real ASL data: inference, timing, SNR results and CBF/ATT maps

Branch lite2d. Model: lite2d_3 (KIRA-Lite-2D, 36,116 parameters, 3 PLDs). Comparators: kira3_fix (3D, 3 PLDs) and NLLS. until this is done, unless I say otherwise.

Rules (as before, plus privacy)
- D: only, never write to C:.
- New files only, in code/realdata/ and results/realdata/. Don't edit existing code, configs or checkpoints.
- Do not train or fine-tune anything. This is inference only.
- Privacy: these are real people's scans. Never commit any NIfTI, map, figure, table or log that contains real-data values or subject names.
- In every output, use the IDs sub-15, sub-16, sub-17, not the folder names.
- Commit and push code only. Keep all real-data outputs local under kira_net/results/realdata/, not staged.
- Ask me before pushing any real-data result.

0. Data (inspect first, change nothing)
Location: D:\fiinal year project\s8 work\newdata\. Subjects = folders "15 …", "16 …", "17 …" (sub-15, sub-16, sub-17). Each contains:
brain_mask.nii.gz; M0_1525/2025/2525/3025.nii.gz; Perfusion_1525/2025/2525/3025.nii.gz; Structural.nii.gz
Also search s8 work for the script that made the earlier figure "biji Dataset - NLLS ASL Results (Slices 15, 20, 25)". If it exists, reuse its plotting style and NLLS settings by import or by copying them into a new file.
For every file, report in a table: shape and number of dimensions (3D, or 4D with repeats); voxel size, affine and orientation, and whether it matches the other files; data type, value range, and the median inside the brain mask; whether the perfusion images look like ΔM (control − label) or already ΔM/M0.
Also report: whether any JSON sidecars or headers give τ, readout type (2D multi-slice or 3D), slice timing, number of averages, background suppression and M0 scaling; whether the M0 images differ between PLDs.
Stop and ask me if any of these can't be found or inferred: τ, readout type and slice timing, number of averages, background suppression, M0 scaling. List the default you'd use for each. Suggested defaults: τ = 1.8 s; PLDs from file names; 3D readout, so no slice-timing shift; α = 0.85, λ = 0.9, T1b = 1.65 s, matching the simulator.

1. Inputs for the model (write the choices in results/realdata/README.md before running)
- PLDs: the model uses 1.525, 2.025 and 3.025 s. 2.525 s is held out and used only for the check in section 4.
- ΔM, M0 and normalisation: exactly as preprocess.finish / model_inputs expect: ȳ_k in units of the brain-median M0, m0rel = voxel M0 / brain-median M0.
- Use the mean of the M0 volumes unless the M0s differ meaningfully between PLDs; if so, report it.
- If the readout is 2D multi-slice, add each slice's acquisition delay to its PLD.
- Noise σ̂_k: 4D with repeats: ȳ = mean, σ̂ = SD/√N, as in training. 3D (already averaged): σ_k per PLD from voxels outside the brain mask with a robust MAD of ΔM; use as σ̂_k for every voxel; set n_avg consistently with how preprocess uses it. Check the code and document the choice.
- Report the SNR per subject: median GM ΔM at 2.025 s / σ̂.
- Tissue fractions (pv GM/WM/CSF): segment Structural.nii.gz into GM/WM/CSF and bring to ASL space. Preferred: ANTsPy (antspyx; Atropos 3-class + rigid registration). Large installs need approval; install only under D:\...\s8 work\cache\pylib, ask first, stating the size. If not approved / not available: 3-class Gaussian mixture on Structural intensities inside the brain mask, after a rigid registration with SimpleITK (small). Downsample to ASL resolution by averaging to get PV fractions. Save a QC overlay PNG per subject.
- Resolution: report ASL voxel size and matrix vs the training simulator's. Run at native resolution.

2. Run inference and time it
For each subject: CBF, ATT, CBF SD, ATT SD and the ATT-unreliable flag:
- LK2D: lite2d_3 best checkpoint, 3 PLDs, whole volume slice by slice (6-slice slabs or all at once).
- kira3_fix: 3 PLDs.
- NLLS-3: same 3 PLDs, existing NLLS method.
- NLLS-4: all 4 PLDs including 2.525 s (best classical reference).
Save each map as NIfTI with the original affine: results/realdata/sub-XX/{model}_{cbf,att,cbf_sd,att_sd,flag}.nii.gz.
Timing table per subject and model: loading + preprocessing (excl. segmentation); segmentation + registration (one-off); GPU inference after 3 warm-ups, mean ± SD of 10 runs with torch.cuda.synchronize(); same on CPU only; NLLS time; total per subject; voxels per second and peak VRAM.

3. Figures (same style as the "biji" NLLS figure)
Per subject and method (LK2D, kira3_fix, NLLS-3, NLLS-4), one PNG: title like "sub-15 - KIRA-Lite-2D (3 PLD) ASL Results (Slices 15, 20, 25)"; 3 rows for slices 15, 20, 25 (if fewer slices, same relative positions, state which); 2 columns: CBF 0–80 mL/100 g/min, ATT 0.5–3.0 s; jet colour map, one colour bar per panel; panel titles "CBF Slice 15 (min–max ml/100g/min)" / "ATT Slice 15 (min–max s)", min/max = 1st/99th percentiles inside the brain mask; white outside the mask, same orientation as the reference image, 200 dpi.
Also one side-by-side per subject: NLLS-4 | NLLS-3 | kira3_fix | LK2D, CBF and ATT at slice 20.

4. Real-data results (consistency checks)
Per subject and model: tissue statistics (mean ± SD CBF and ATT in GM pv_GM > 0.7 and WM pv_WM > 0.7; GM/WM CBF ratio, expected ~2–3; fraction implausible: CBF < 0 or > 150, ATT at the bounds). Agreement with NLLS-4 inside the brain mask: CCC, mean difference, Bland–Altman limits, CBF and ATT. Held-out PLD check (key test): from each 3-PLD model's CBF and ATT re-synthesise ΔM at 2.525 s (Buxton), compare with measured Perfusion_2525: RMSE and correlation in GM and WM; residual normalised by σ̂ (1 = consistent within noise). Speed summary.

5. SNR-based results at SNR 10, 20, 30, 40, 50
(a) Simulation: test_snr_slab, 30 patches per level, GM or WM ≥ 0.5: CBF and ATT RMSE, MAE, bias with CIs per level for LK2D, kira3_fix, NLLS-3. Reuse LK2D's saved statistics (no re-test); run NLLS-3 on the slabs if not yet run.
(b) Real data, noise injection: add Gaussian noise to the three input PLDs to effective SNR 10–50, 5 draws per level; only levels below native SNR ("N/A (native SNR = x)" otherwise). Per level: CBF/ATT RMSE and bias vs the model's own native prediction, GM/WM means, held-out 2.525 s residual.
Write both into results/realdata/snr_results.md; plot CBF RMSE vs SNR ((a) vs truth, (b) vs native), LK2D, kira3_fix, NLLS-3 lines.

6. Report and stop
results/realdata/README.md and REALDATA_SUMMARY.md (local): data table; input choices / assumptions; timing table; tissue statistics; agreement with NLLS-4; held-out PLD check; SNR tables; figure list.
Commit and push code only. In chat: data/assumption table; timing table; per subject GM/WM CBF and ATT and held-out residual per model; SNR table (a) and (b) where possible; PNG paths.
Then stop and ask: whether to push any real-data results, and what next.
