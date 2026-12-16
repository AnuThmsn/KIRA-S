# Real-data summary: KIRA-Lite-2D (LK2D) on real multi-PLD pCASL (LOCAL ONLY; do not commit)

Subjects by ID only (sub-15, sub-16, sub-17). Inference only; nothing trained or fine-tuned. Inputs, noise and segmentation
choices: README.md (this folder). Code: code/realdata/ (branch lite2d).

## Data and assumptions

| Item | Value |
|---|---|
| ASL grid | 128 × 128 × 40 (sub-15) / 38 (sub-16, sub-17); 1.72 × 1.72 × 4 mm; RAS; int16; one volume per PLD (no repeats) |
| PLDs | 1.525, 2.025, 2.525, 3.025 s. Models use 1.525 / 2.025 / 3.025; 2.525 s held out (NLLS-4 uses all four) |
| ΔM | Perfusion / 100 (scanner scaling, as in the earlier notebook) |
| M0 | mean of the four M0 volumes; brain = mask & M0 > 500 |
| Fixed physics | τ = 1.8 s, T1b = 1.65 s, α = 0.85, λ = 0.9 |
| sub-17 grid | the 2025 / 2525 / 3025 series are shifted 3–5 mm; resampled to the 1525 grid by affine (linear) |
| σ̂_k | option A: 1.4826 × MAD of the positive background values, background eroded 2 voxels from any zero, one σ per PLD per subject; n_avg = 4, not divided by √N again |
| Background | averaged magnitude noise with a positive offset (≈ 1.8 ΔM units); not subtracted. ΔM in low-signal brain voxels may carry the same positive bias, for every method including NLLS |
| Tissue fractions | Structural (FLAIR-like) resampled by affine, bias-corrected, 4-class GMM; GM / WM / CSF+other = 0.35/0.41/0.24, 0.29/0.42/0.29, 0.25/0.43/0.32 |
| Native SNR | median GM ΔM(2.025) / σ_2025 = 19.1 / 11.4 / 14.5 |

## Main findings (what the numbers show, nothing more)

1. **Tissue values.** All four methods give similar GM CBF in each subject (≈ 31, 26, 23 ml/100 g/min). GM/WM CBF ratios are
   0.80–1.07 for every method, NLLS-4 included; the usual 2–3 is not seen. Because it holds for every method, this points to
   the data (4 mm slices / smoothing, the background offset, the FLAIR-based segmentation), not to LK2D.
2. **Agreement with NLLS-4.** LK2D CBF CCC 0.87–0.91, ATT CCC 0.74–0.77; NLLS-3 is slightly higher on ATT (0.81–0.82), which is
   expected since NLLS-3 and NLLS-4 are the same estimator. Agreement with NLLS-4 is not accuracy.
3. **Held-out 2.525 s.** Among the 3-PLD methods LK2D has the lowest brain residual in all three subjects (1.93 / 2.50 / 1.95 σ
   vs NLLS-3 2.11 / 2.79 / 2.33). These are descriptive (no CIs; neighbouring voxels are correlated). All 3-PLD methods are
   ≈ 2σ, above the 1σ expected from noise alone; NLLS-4, which used the point, is 1.2–1.5σ.
4. **Sensitivity.** σ̂ × 0.5, × 2, / 0.655 and no-anatomy pv move LK2D GM/WM CBF by ≤ ≈ 1 ml/100 g/min and ATT by ≤ 0.07 s.
5. **SNR (a), simulation with truth.** LK2D CBF RMSE is lower than NLLS-3 at SNR 10 (2.88 [2.51, 3.30] vs 4.96 [4.33, 5.60]);
   at SNR 20 the CIs only just separate (upper 2.05 vs lower 2.08); at 30–50 the CIs overlap (no difference shown).
   ATT RMSE is lower for LK2D at every level (0.09–0.11 vs 0.27–0.46 s). LK2D has a small negative CBF bias (−0.12 to −0.16,
   CI excludes 0) at every level. LK2D vs kira3_fix: CIs overlap at every level. Separate (unpaired) CIs only; paired
   differences were not computed here.
6. **SNR (b), real data, noise injection.** Only SNR 10 is below every subject's native SNR, so 20–50 are N/A. At SNR 10 the LK2D
   maps move less from their native-SNR values than the NLLS-3 maps (CBF RMSE 4.2 / 1.6 / 2.9 vs 9.4 / 4.3 / 6.7). This is
   robustness to added noise, not accuracy; the SD over 5 draws is ≤ 0.04.

## Figures (local)

- Per subject and method (biji style, slices 15 / 20 / 25): figures/sub-{15,16,17}_{lk2d,kira3_fix,nlls3,nlls4}.png
- Side by side at slice 20: figures/sub-{15,16,17}_side_by_side_slice20.png
- SNR: figures/snr_cbf_rmse.png
- QC: sub-XX/qc_segmentation.png; noise/hist_sub-XX.png

## Data inspection
| Subject | File | shape (ndim) | voxel mm | orient. | same grid as mask | dtype | min | max | median in mask |
|---|---|---|---|---|---|---|---|---|---|
| sub-15 | brain_mask (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | float32 | 0 | 1 | 1 |
| sub-15 | M0_1525 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -126 | 4032 | 1649 |
| sub-15 | M0_2025 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -104 | 4065 | 1693 |
| sub-15 | M0_2525 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -115 | 4029 | 1693 |
| sub-15 | M0_3025 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -113 | 4068 | 1705 |
| sub-15 | Perfusion_1525 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | 0 | 2013 | 474 |
| sub-15 | Perfusion_2025 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | 0 | 1489 | 389 |
| sub-15 | Perfusion_2525 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | 0 | 1038 | 308 |
| sub-15 | Perfusion_3025 (as listed) | (128, 128, 40) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -9 | 898 | 243 |
| sub-15 | Structural (as listed) | (296, 512, 512) (3D) | [0.6, 0.4883, 0.4883] | RAS | False | int16 | 0 | 1.036e+04 | — |
| sub-16 | brain_mask (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | float32 | 0 | 1 | 1 |
| sub-16 | M0_1525 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -94 | 4520 | 1419 |
| sub-16 | M0_2025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -239 | 4517 | 1426 |
| sub-16 | M0_2525 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -176 | 4531 | 1424 |
| sub-16 | M0_3025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -169 | 4470 | 1400 |
| sub-16 | Perfusion_1525 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | 0 | 1452 | 283 |
| sub-16 | Perfusion_2025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | 0 | 1209 | 269 |
| sub-16 | Perfusion_2525 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -3 | 908 | 248 |
| sub-16 | Perfusion_3025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -4 | 820 | 235 |
| sub-16 | Structural (as listed) | (320, 512, 512) (3D) | [0.5, 0.4883, 0.4883] | RAS | False | int16 | 0 | 8309 | — |
| sub-17 | brain_mask (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | float32 | 0 | 1 | 1 |
| sub-17 | M0_1525 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | -83 | 4716 | 1332 |
| sub-17 | M0_2025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | False | int16 | -123 | 4769 | — |
| sub-17 | M0_2525 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | False | int16 | -141 | 4659 | — |
| sub-17 | M0_3025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | False | int16 | -93 | 4716 | — |
| sub-17 | Perfusion_1525 (lower-case name) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | True | int16 | 0 | 2240 | 278 |
| sub-17 | Perfusion_2025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | False | int16 | -2 | 1906 | — |
| sub-17 | Perfusion_2525 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | False | int16 | -1 | 1026 | — |
| sub-17 | Perfusion_3025 (as listed) | (128, 128, 38) (3D) | [1.7188, 1.7188, 4.0] | RAS | False | int16 | 0 | 754 | — |
| sub-17 | Structural (as listed) | (296, 512, 512) (3D) | [0.6, 0.5, 0.5] | RAS | False | int16 | 0 | 1.37e+04 | — |


## Timing (s; GPU GTX 1650, AMP fp16 for KIRA; CPU fp32)

| Subject | brain voxels | load + preprocess | segmentation (one-off) | LK2D GPU (mean ± SD, 10 runs) | kira3_fix GPU | LK2D CPU | kira3_fix CPU | NLLS-3 GPU | NLLS-4 GPU | LK2D voxels/s (GPU) | peak VRAM LK2D / kira3_fix (GB) | total LK2D / kira3_fix / NLLS-3 / NLLS-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-15 | 178,519 | 0.54 | 30 | 0.500 ± 0.001 | 1.167 ± 0.001 | 4.40 ± 0.02 (3+10) | 9.86 ± 0.40 (3+10) | 1.31 | 1.60 | 356,699 | 0.42 / 1.82 | 31.3 / 31.9 / 32.1 / 32.4 |
| sub-16 | 244,774 | 0.54 | 33 | 0.478 ± 0.001 | 1.108 ± 0.001 | 4.29 ± 0.11 (3+10) | 11.61 ± 0.75 (3+10) | 2.99 | 3.19 | 512,579 | 0.42 / 1.73 | 34.3 / 34.9 / 36.8 / 37.0 |
| sub-17 | 211,874 | 1.14 | 28 | 0.478 ± 0.001 | 1.108 ± 0.001 | 4.11 ± 0.01 (3+10) | 8.77 ± 0.31 (3+10) | 2.52 | 2.87 | 443,203 | 0.41 / 1.73 | 29.7 / 30.4 / 31.8 / 32.1 |

## Tissue statistics (GM: pv_GM > 0.7, WM: pv_WM > 0.7; brain = mask & M0 > 500)

| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | CBF implausible | ATT at bounds | flag > 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| sub-15 | LK2D | 30.9 ± 7.6 | 29.2 ± 12.9 | 1.06 | 1.44 ± 0.31 | 1.81 ± 0.41 | 0.0000 | 0.0000 | 0.370 |
| sub-15 | kira3_fix | 31.0 ± 7.6 | 30.0 ± 13.5 | 1.03 | 1.41 ± 0.34 | 1.81 ± 0.47 | 0.0000 | 0.0000 | 0.366 |
| sub-15 | NLLS-3 | 31.3 ± 7.8 | 29.8 ± 13.6 | 1.05 | 1.31 ± 0.60 | 1.68 ± 0.65 | 0.0001 | 0.0086 | 0.251 |
| sub-15 | NLLS-4 | 31.0 ± 7.5 | 29.0 ± 12.3 | 1.07 | 1.33 ± 0.56 | 1.71 ± 0.58 | 0.0000 | 0.0016 | 0.237 |
| sub-16 | LK2D | 26.2 ± 6.4 | 31.0 ± 12.9 | 0.85 | 1.67 ± 0.43 | 2.09 ± 0.40 | 0.0000 | 0.0000 | 0.245 |
| sub-16 | kira3_fix | 26.3 ± 6.6 | 32.7 ± 14.2 | 0.80 | 1.61 ± 0.49 | 2.13 ± 0.49 | 0.0000 | 0.0000 | 0.280 |
| sub-16 | NLLS-3 | 26.6 ± 7.1 | 32.1 ± 14.6 | 0.83 | 1.52 ± 0.69 | 1.98 ± 0.66 | 0.0000 | 0.0036 | 0.195 |
| sub-16 | NLLS-4 | 26.5 ± 6.1 | 29.5 ± 12.2 | 0.90 | 1.60 ± 0.62 | 1.97 ± 0.58 | 0.0000 | 0.0005 | 0.164 |
| sub-17 | LK2D | 22.5 ± 6.3 | 26.6 ± 11.9 | 0.85 | 1.83 ± 0.41 | 2.05 ± 0.35 | 0.0000 | 0.0000 | 0.157 |
| sub-17 | kira3_fix | 22.9 ± 6.5 | 28.0 ± 13.3 | 0.82 | 1.83 ± 0.48 | 2.11 ± 0.42 | 0.0001 | 0.0000 | 0.167 |
| sub-17 | NLLS-3 | 23.1 ± 6.8 | 27.5 ± 13.0 | 0.84 | 1.75 ± 0.65 | 1.97 ± 0.59 | 0.0001 | 0.0021 | 0.124 |
| sub-17 | NLLS-4 | 22.7 ± 6.1 | 25.3 ± 10.9 | 0.90 | 1.79 ± 0.57 | 1.93 ± 0.53 | 0.0000 | 0.0003 | 0.107 |

## Agreement with NLLS-4 (brain): CCC, mean difference, Bland–Altman 95 % limits

| Subject | Method | CBF CCC | CBF mean diff | CBF LoA | ATT CCC | ATT mean diff (s) | ATT LoA (s) |
|---|---|---|---|---|---|---|---|
| sub-15 | LK2D | 0.905 | -0.49 | [-10.1, 9.1] | 0.773 | +0.070 | [-0.65, 0.79] |
| sub-15 | kira3_fix | 0.910 | +0.55 | [-9.2, 10.2] | 0.787 | +0.080 | [-0.64, 0.81] |
| sub-15 | NLLS-3 | 0.916 | +1.13 | [-8.7, 10.9] | 0.808 | -0.022 | [-0.83, 0.78] |
| sub-16 | LK2D | 0.866 | +0.16 | [-11.9, 12.2] | 0.767 | +0.073 | [-0.63, 0.77] |
| sub-16 | kira3_fix | 0.871 | +1.85 | [-10.3, 14.0] | 0.795 | +0.102 | [-0.60, 0.80] |
| sub-16 | NLLS-3 | 0.872 | +2.30 | [-10.2, 14.8] | 0.824 | -0.001 | [-0.76, 0.76] |
| sub-17 | LK2D | 0.907 | +0.02 | [-10.7, 10.8] | 0.737 | +0.069 | [-0.56, 0.70] |
| sub-17 | kira3_fix | 0.902 | +2.14 | [-9.1, 13.4] | 0.755 | +0.137 | [-0.48, 0.76] |
| sub-17 | NLLS-3 | 0.902 | +2.43 | [-9.1, 14.0] | 0.822 | +0.024 | [-0.64, 0.68] |

## Held-out 2.525 s check (ΔM predicted from each method's CBF and ATT vs measured Perfusion_2525 / 100; residual in units of σ_2525)

| Subject | Method | GM RMSE/σ | GM bias/σ | GM r | WM RMSE/σ | WM bias/σ | WM r | brain RMSE/σ | brain r |
|---|---|---|---|---|---|---|---|---|---|
| sub-15 | LK2D | 2.11 | +0.30 | 0.865 | 1.92 | +0.12 | 0.840 | 1.93 | 0.918 |
| sub-15 | kira3_fix | 2.11 | +0.31 | 0.866 | 1.96 | +0.24 | 0.835 | 1.97 | 0.915 |
| sub-15 | NLLS-3 | 2.17 | +0.45 | 0.861 | 2.10 | +0.24 | 0.813 | 2.11 | 0.904 |
| sub-15 | NLLS-4 (used 2.525 s) | 1.62 | +0.35 | 0.924 | 1.30 | +0.10 | 0.929 | 1.36 | 0.960 |
| sub-16 | LK2D | 2.69 | -0.31 | 0.623 | 2.48 | +0.88 | 0.636 | 2.50 | 0.698 |
| sub-16 | kira3_fix | 2.71 | -0.28 | 0.612 | 2.59 | +1.12 | 0.617 | 2.61 | 0.675 |
| sub-16 | NLLS-3 | 2.86 | -0.19 | 0.588 | 2.71 | +1.02 | 0.598 | 2.79 | 0.649 |
| sub-16 | NLLS-4 (used 2.525 s) | 1.78 | -0.23 | 0.836 | 1.38 | +0.43 | 0.871 | 1.49 | 0.892 |
| sub-17 | LK2D | 2.24 | -0.07 | 0.797 | 1.97 | +0.70 | 0.731 | 1.95 | 0.831 |
| sub-17 | kira3_fix | 2.33 | +0.02 | 0.777 | 2.14 | +0.93 | 0.697 | 2.15 | 0.807 |
| sub-17 | NLLS-3 | 2.47 | +0.15 | 0.756 | 2.29 | +0.88 | 0.661 | 2.33 | 0.773 |
| sub-17 | NLLS-4 (used 2.525 s) | 1.37 | -0.01 | 0.930 | 1.18 | +0.36 | 0.907 | 1.20 | 0.941 |

## LK2D sensitivity (σ̂ and tissue fractions)

| Subject | LK2D run | GM CBF | WM CBF | GM ATT | WM ATT | held-out brain RMSE/σ | held-out GM bias/σ |
|---|---|---|---|---|---|---|---|
| sub-15 | baseline | 30.9 | 29.2 | 1.44 | 1.81 | 1.93 | +0.30 |
| sub-15 | σ × 0.5 | 31.0 | 29.7 | 1.45 | 1.82 | 1.99 | +0.33 |
| sub-15 | σ × 2 | 31.1 | 28.5 | 1.44 | 1.82 | 1.91 | +0.34 |
| sub-15 | σ / 0.655 | 31.0 | 28.8 | 1.44 | 1.82 | 1.91 | +0.31 |
| sub-15 | no-anatomy pv | 31.0 | 29.0 | 1.45 | 1.75 | 1.97 | +0.34 |
| sub-16 | baseline | 26.2 | 31.0 | 1.67 | 2.09 | 2.50 | -0.31 |
| sub-16 | σ × 0.5 | 26.5 | 31.6 | 1.68 | 2.09 | 2.63 | -0.20 |
| sub-16 | σ × 2 | 26.3 | 30.1 | 1.69 | 2.09 | 2.37 | -0.27 |
| sub-16 | σ / 0.655 | 26.2 | 30.5 | 1.68 | 2.09 | 2.42 | -0.33 |
| sub-16 | no-anatomy pv | 26.1 | 30.5 | 1.69 | 2.04 | 2.56 | -0.33 |
| sub-17 | baseline | 22.5 | 26.6 | 1.83 | 2.05 | 1.95 | -0.07 |
| sub-17 | σ × 0.5 | 22.8 | 27.1 | 1.85 | 2.06 | 2.07 | +0.06 |
| sub-17 | σ × 2 | 22.7 | 25.9 | 1.83 | 2.07 | 1.91 | +0.01 |
| sub-17 | σ / 0.655 | 22.5 | 26.2 | 1.83 | 2.07 | 1.91 | -0.07 |
| sub-17 | no-anatomy pv | 22.5 | 26.3 | 1.85 | 2.02 | 2.01 | -0.06 |

Native SNR (median GM ΔM at 2.025 s / σ_2025): sub-15 19.1; sub-16 11.4; sub-17 14.5



## (a) Simulation with ground truth: test_snr_slab (30 patches per level, GM or WM ≥ 0.5; 95 % patch-bootstrap CIs)

LK2D and kira3_fix: saved statistics (LK2D not re-tested). NLLS-3: run on the slabs here.

| SNR | Method | CBF RMSE | CBF MAE | CBF bias | ATT RMSE (s) | ATT MAE (s) | ATT bias (s) |
|---|---|---|---|---|---|---|---|
| 10 | LK2D | 2.88 [2.51, 3.30] | 2.06 [1.87, 2.26] | -0.12 [-0.20, -0.06] | 0.114 [0.095, 0.135] | 0.072 [0.062, 0.083] | -0.013 [-0.024, -0.003] |
| 10 | kira3_fix | 2.83 [2.47, 3.25] | 2.02 [1.84, 2.22] | -0.13 [-0.21, -0.07] | 0.102 [0.083, 0.124] | 0.063 [0.053, 0.073] | -0.015 [-0.026, -0.005] |
| 10 | NLLS-3 | 4.96 [4.33, 5.60] | 3.18 [2.85, 3.53] | 0.67 [0.55, 0.79] | 0.464 [0.431, 0.495] | 0.301 [0.268, 0.333] | -0.071 [-0.085, -0.058] |
| 20 | LK2D | 1.71 [1.41, 2.05] | 1.15 [1.04, 1.29] | -0.14 [-0.21, -0.08] | 0.098 [0.079, 0.117] | 0.059 [0.050, 0.069] | -0.008 [-0.019, 0.002] |
| 20 | kira3_fix | 1.65 [1.38, 1.95] | 1.13 [1.02, 1.25] | -0.15 [-0.20, -0.10] | 0.093 [0.075, 0.112] | 0.055 [0.046, 0.065] | -0.014 [-0.025, -0.003] |
| 20 | NLLS-3 | 2.38 [2.08, 2.71] | 1.58 [1.43, 1.76] | 0.13 [0.07, 0.19] | 0.352 [0.313, 0.387] | 0.206 [0.174, 0.239] | -0.036 [-0.047, -0.025] |
| 30 | LK2D | 1.32 [1.02, 1.65] | 0.84 [0.74, 0.95] | -0.15 [-0.22, -0.09] | 0.092 [0.074, 0.111] | 0.054 [0.045, 0.064] | -0.004 [-0.015, 0.006] |
| 30 | kira3_fix | 1.24 [1.00, 1.50] | 0.82 [0.73, 0.91] | -0.15 [-0.20, -0.11] | 0.089 [0.071, 0.108] | 0.052 [0.042, 0.061] | -0.010 [-0.020, 0.000] |
| 30 | NLLS-3 | 1.59 [1.39, 1.82] | 1.07 [0.97, 1.19] | 0.01 [-0.04, 0.06] | 0.306 [0.266, 0.342] | 0.171 [0.139, 0.202] | -0.018 [-0.028, -0.007] |
| 40 | LK2D | 1.13 [0.82, 1.47] | 0.68 [0.60, 0.78] | -0.15 [-0.22, -0.10] | 0.090 [0.072, 0.109] | 0.052 [0.042, 0.061] | -0.000 [-0.010, 0.010] |
| 40 | kira3_fix | 1.04 [0.81, 1.30] | 0.67 [0.59, 0.75] | -0.15 [-0.19, -0.11] | 0.087 [0.069, 0.105] | 0.049 [0.040, 0.059] | -0.005 [-0.015, 0.005] |
| 40 | NLLS-3 | 1.22 [1.06, 1.39] | 0.82 [0.74, 0.91] | -0.03 [-0.08, 0.01] | 0.282 [0.242, 0.317] | 0.152 [0.122, 0.183] | -0.008 [-0.018, 0.003] |
| 50 | LK2D | 1.04 [0.72, 1.39] | 0.60 [0.52, 0.69] | -0.16 [-0.23, -0.11] | 0.090 [0.070, 0.108] | 0.050 [0.041, 0.060] | 0.004 [-0.006, 0.014] |
| 50 | kira3_fix | 0.94 [0.71, 1.20] | 0.58 [0.51, 0.65] | -0.15 [-0.19, -0.11] | 0.087 [0.068, 0.105] | 0.048 [0.038, 0.058] | -0.001 [-0.011, 0.010] |
| 50 | NLLS-3 | 1.00 [0.87, 1.14] | 0.67 [0.61, 0.75] | -0.06 [-0.10, -0.01] | 0.267 [0.227, 0.302] | 0.142 [0.112, 0.171] | -0.001 [-0.011, 0.009] |

## (b) Real data, noise injection (5 draws; mean ± SD over draws; change vs the method's own native-SNR prediction, brain)

Robustness to noise on real anatomy, not accuracy. Native SNR = median GM ΔM at 2.025 s / σ_2025.

| Subject | SNR | Method | CBF RMSE vs native | CBF bias | ATT RMSE vs native (s) | ATT bias (s) | GM CBF | WM CBF | GM ATT | WM ATT | held-out RMSE/σ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-15 | 10 | LK2D | 4.18 ± 0.01 | -1.11 ± 0.02 | 0.093 ± 0.001 | -0.011 ± 0.001 | 31.1 ± 0.0 | 28.5 ± 0.0 | 1.44 ± 0.00 | 1.81 ± 0.00 | 2.01 ± 0.00 |
| sub-15 | 10 | kira3_fix | 4.15 ± 0.01 | -0.84 ± 0.02 | 0.108 ± 0.001 | -0.009 ± 0.001 | 31.2 ± 0.0 | 29.5 ± 0.0 | 1.39 ± 0.00 | 1.81 ± 0.00 | 2.03 ± 0.00 |
| sub-15 | 10 | NLLS-3 | 9.44 ± 0.04 | 0.90 ± 0.02 | 0.566 ± 0.000 | -0.023 ± 0.001 | 31.6 ± 0.0 | 30.9 ± 0.0 | 1.31 ± 0.00 | 1.66 ± 0.00 | 2.43 ± 0.00 |
| sub-15 | 20 | — | N/A (native SNR = 19.1) | | | | | | | | |
| sub-15 | 30 | — | N/A (native SNR = 19.1) | | | | | | | | |
| sub-15 | 40 | — | N/A (native SNR = 19.1) | | | | | | | | |
| sub-15 | 50 | — | N/A (native SNR = 19.1) | | | | | | | | |
| sub-16 | 10 | LK2D | 1.61 ± 0.00 | -0.18 ± 0.01 | 0.043 ± 0.000 | -0.001 ± 0.000 | 26.2 ± 0.0 | 30.8 ± 0.0 | 1.67 ± 0.00 | 2.09 ± 0.00 | 2.50 ± 0.00 |
| sub-16 | 10 | kira3_fix | 1.81 ± 0.00 | -0.13 ± 0.01 | 0.058 ± 0.000 | 0.001 ± 0.000 | 26.3 ± 0.0 | 32.7 ± 0.0 | 1.61 ± 0.00 | 2.13 ± 0.00 | 2.61 ± 0.00 |
| sub-16 | 10 | NLLS-3 | 4.34 ± 0.02 | 0.08 ± 0.01 | 0.359 ± 0.000 | -0.008 ± 0.001 | 26.7 ± 0.0 | 32.2 ± 0.0 | 1.53 ± 0.00 | 1.97 ± 0.00 | 2.82 ± 0.00 |
| sub-16 | 20 | — | N/A (native SNR = 11.4) | | | | | | | | |
| sub-16 | 30 | — | N/A (native SNR = 11.4) | | | | | | | | |
| sub-16 | 40 | — | N/A (native SNR = 11.4) | | | | | | | | |
| sub-16 | 50 | — | N/A (native SNR = 11.4) | | | | | | | | |
| sub-17 | 10 | LK2D | 2.89 ± 0.01 | -0.69 ± 0.02 | 0.078 ± 0.000 | -0.005 ± 0.001 | 22.5 ± 0.0 | 26.2 ± 0.0 | 1.83 ± 0.00 | 2.06 ± 0.00 | 1.96 ± 0.00 |
| sub-17 | 10 | kira3_fix | 2.96 ± 0.01 | -0.50 ± 0.02 | 0.095 ± 0.001 | 0.007 ± 0.001 | 22.9 ± 0.0 | 27.8 ± 0.0 | 1.84 ± 0.00 | 2.13 ± 0.00 | 2.16 ± 0.00 |
| sub-17 | 10 | NLLS-3 | 6.72 ± 0.01 | 0.17 ± 0.02 | 0.475 ± 0.002 | -0.042 ± 0.001 | 23.3 ± 0.0 | 27.7 ± 0.0 | 1.74 ± 0.00 | 1.93 ± 0.00 | 2.44 ± 0.00 |
| sub-17 | 20 | — | N/A (native SNR = 14.5) | | | | | | | | |
| sub-17 | 30 | — | N/A (native SNR = 14.5) | | | | | | | | |
| sub-17 | 40 | — | N/A (native SNR = 14.5) | | | | | | | | |
| sub-17 | 50 | — | N/A (native SNR = 14.5) | | | | | | | | |
