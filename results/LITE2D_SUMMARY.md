# KIRA-Lite-2D (LK2D) summary — lite2d_3, 3 PLDs, seed 1234

Brief: docs/KIRA-Lite-2D_Prompt.md. Branch `lite2d`. Run README with the decision rule (written before training):
results/lite2d_3/README.md. Full tables (all strata, per-seed signal models, test_snr_slab): results/lite2d_3/tables.md.
Machine-readable: results/LITE2D_SUMMARY.json (written by code/lite2d_report.py). Single test run: code/eval_lite2d.py,
2026-12-16 14:34–14:42 → results/lite2d_3/eval/.

**Verdict: LK2D FAILS the pre-registered rule.** CBF, parameter and training-time criteria pass; the ATT criterion fails
(ATT RMSE +0.011 s worse than kira3_fix, upper CI +0.0127 > +0.007).

## Architecture (code/model_lite2d.py)
Pure 2-D (every spatial kernel is (1, k, k); slices are processed independently — checked exactly in
code/tests_lite2d.py). M2 σ̂ pooled across PLDs; M1 KIRA-Lite encoder (d 24, 1 layer, 2 heads, broadcast attention);
per-slice FiLM from [descriptor, ν]; M3 C = 32, 3 depthwise (1, 7, 7) blocks; M4 3-component ATT mixture; M5 KIRA's
scale-equivariant log-CBF head; M6 Buxton re-synthesis without residual basis. Deviation from the brief: ν per slice, not
per slab. Unit tests (7/7 pass): permutation, scale equivariance (~1e-6), per-slice independence (0.0), K-masking,
finite forward/backward, parameter count, attention-mode equivalence.

## Parameters per block

| Block | LK2D | kira3_fix | kira6_2d |
|---|---|---|---|
| M1 | 6,504 | 20,288 | 20,288 |
| FiLM | 3,520 | 14,748 | 14,748 |
| M3 | 18,848 | 68,736 | 49,920 |
| M4 | 1,385 | 9,948 | 9,948 |
| M5 | 5,859 | 13,555 | 10,675 |
| M6 | 0 | 2,212 | 2,212 |
| **Total** | **36,116** | 129,487 | 107,791 |

## Speed

Training-step profile (results/lite2d_3/speed.md; batch 8 slabs 6 × 48 × 48, AMP, GTX 1650):

| Variant | fwd + loss (s) | backward (s) | step (s) | aten::bmm (s) | est. min / epoch | VRAM train / val (GB) |
|---|---|---|---|---|---|---|
| kira3_fix | 0.208 | 1.876 | 2.374 | 1.390 | 22.54 | 1.86 / 0.48 |
| LK2D einsum (before fix) | 0.100 | 0.857 | 1.256 | 0.693 | 11.97 | 0.91 / 0.34 |
| LK2D pad4 | 0.118 | 0.245 | 0.722 | 0.043 | 6.97 | 1.01 / 0.40 |
| LK2D sdpa | 0.103 | 0.235 | 0.622 | 0.065 | 6.02 | 0.96 / 0.46 |
| **LK2D bcast (chosen)** | 0.095 | 0.189 | 0.571 | 0 | 5.54 | 0.91 / 0.35 |

Actual training (logs/lite2d_3.log): 8 epochs (early stop), 5.68 min / epoch (25 % of kira3_fix's 22.6), 45.4 min wall,
best epoch 8.

Inference (test volume 24 × 64 × 64, eval.json):

| Model | s / volume | s / 1M voxels | peak VRAM (GB) |
|---|---|---|---|
| LK2D | 0.076 | 0.78 | 0.61 |
| kira3_fix | 0.178 | 1.81 | 0.66 |
| KIRA-Lite L0 s1 (signal, brain voxels) | 0.053 | 0.64 | — |
| KIRA-S3 (signal, brain voxels) | 0.091 | 1.10 | — |

## test_main overall (300 patches; GM or WM ≥ 0.5; 95 % patch-bootstrap CIs)

| Method | CBF MAE | CBF RMSE | CBF CCC | ATT MAE (s) | ATT RMSE (s) | ATT CCC |
|---|---|---|---|---|---|---|
| **LK2D (lite2d_3)** | 2.48 [2.27, 2.70] | 4.41 [3.96, 4.86] | 0.969 | 0.086 [0.080, 0.092] | 0.152 [0.139, 0.165] | 0.953 |
| kira3_fix | 2.46 [2.24, 2.67] | 4.41 [3.94, 4.87] | 0.969 | 0.075 [0.070, 0.081] | 0.141 [0.127, 0.154] | 0.960 |
| kira3_final | 2.64 [2.42, 2.87] | 4.85 [4.35, 5.35] | 0.962 | 0.085 [0.080, 0.091] | 0.147 [0.134, 0.159] | 0.957 |
| NLLS-3 | 4.41 [3.93, 4.90] | 9.61 [8.45, 10.72] | 0.870 | 0.329 [0.309, 0.348] | 0.513 [0.490, 0.535] | 0.639 |
| KIRA-S3 (signal) | 3.42 [3.12, 3.72] | 5.94 [5.40, 6.45] | 0.947 | 0.189 [0.179, 0.199] | 0.277 [0.263, 0.291] | 0.823 |
| E78 3-seed mean ± SD (signal) | 3.27 ± 0.03 | 5.62 ± 0.09 | 0.951 | 0.188 ± 0.000 | 0.277 ± 0.001 | 0.822 |
| L0 (KIRA-Lite) 3-seed mean ± SD | 3.48 ± 0.01 | 6.16 ± 0.05 | 0.942 | 0.189 ± 0.000 | 0.277 ± 0.000 | 0.822 |
| KIRA-6 (6 PLDs) | 1.94 [1.77, 2.10] | 3.66 [3.24, 4.07] | 0.979 | 0.031 [0.028, 0.034] | 0.075 [0.064, 0.086] | 0.989 |
| KIRA-6-2D (6 PLDs) | 1.96 [1.79, 2.13] | 3.67 [3.26, 4.08] | 0.979 | 0.035 [0.032, 0.038] | 0.080 [0.068, 0.091] | 0.987 |

## Paired differences LK2D − kira3_fix (same 300 patches; negative = LK2D better)

| Stratum | Target | ΔMAE | ΔRMSE | ΔCCC |
|---|---|---|---|---|
| Overall | CBF | +0.025 [+0.021, +0.030] | +0.004 [−0.019, +0.028] | −0.0001 [−0.0004, +0.0003] |
| Overall | ATT (s) | +0.0105 [+0.0096, +0.0114] | +0.0113 [+0.0101, +0.0127] | −0.0074 [−0.0086, −0.0063] |
| GM | CBF | +0.030 [+0.025, +0.035] | +0.049 [+0.029, +0.068] | −0.0009 |
| GM | ATT (s) | +0.0089 | +0.0101 [+0.0088, +0.0116] | −0.0069 |
| WM | CBF | +0.022 | −0.034 [−0.064, −0.000] | +0.0010 |
| WM | ATT (s) | +0.0118 | +0.0123 [+0.0109, +0.0139] | −0.0083 |
| ATT band A | ATT (s) | +0.0103 | +0.0122 [+0.0101, +0.0142] | −0.0797 |
| ATT band B | ATT (s) | +0.0105 | +0.0131 [+0.0118, +0.0146] | −0.0147 |
| ATT band C | ATT (s) | +0.0113 | +0.0127 [+0.0089, +0.0165] | −0.0233 |

The ATT deficit is uniform (+0.010 to +0.013 s RMSE in every stratum and band). CBF is equivalent overall and in WM
(slightly better), slightly worse in GM (+0.05). test_snr_slab: LK2D CBF RMSE is +0.05 to +0.10 worse at SNR 10–50 and
−0.09 [−0.29, +0.04] at noise-free; ATT +0.003 to +0.012 s worse.

Calibration (z = error / predicted SD): LK2D CBF SD(z) 1.03, 90 % coverage 0.891; ATT SD(z) 0.98, coverage 0.920
(kira3_fix: CBF 1.01 / 0.899; ATT 0.88 / 0.946).

## Decision (rule in results/lite2d_3/README.md, written before training)

| # | Criterion | Value | Pass |
|---|---|---|---|
| 1 | CBF RMSE paired upper CI ≤ +0.22 | +0.028 | yes |
| 2 | ATT RMSE paired upper CI ≤ +0.007 s | +0.0127 | **no** |
| 3 | inference parameters ≤ 40,000 | 36,116 | yes |
| 4 | training min / epoch ≤ 60 % of 22.6 | 5.68 (25 %) | yes |

**LK2D fails.** It matches kira3_fix on CBF with 28 % of the parameters, 25 % of the training time per epoch and 43 % of the
inference time per volume, but its ATT RMSE is 8 % worse (0.152 vs 0.141 s); that is still better than every signal model
(0.277) and NLLS-3 (0.513), and close to kira3_final (0.147). Single seed; not re-tuned after the test.
