# lite2d_3 — KIRA-Lite-2D (LK2D), 3 PLDs, pure 2-D, ≤ 40,000 parameters

Brief: docs/KIRA-Lite-2D_Prompt.md (2026-12-16). Branch `lite2d`. Code: code/model_lite2d.py (model), code/tests_lite2d.py
(unit tests), code/train_lite2d.py (train.py with the model swapped), code/bench_lite2d.py (bench_train.py, output here).
Config: configs/lite2d_3.yaml = kira3_fix.yaml with the LK2D model and the in-plane CBF edge loss (edge_axes [2, 3], as
kira6_2d); same simulator, 6 × 48 × 48 slabs, budget 40,000, schedule, seed 1234, early stopping and selection.

## Question
Can a ≤ 40k-parameter pure-2-D KIRA for PLD3 match kira3_fix (129,487 parameters, 3-D kernels) on test_main at a
fraction of its training and inference cost?

## What was changed (vs kira3_fix) — see code/model_lite2d.py
- M2: no weights; σ̂ pooled across the acquired PLDs per voxel (E71a2), so equal M2 weights; ρ = log(σ̂_pool / ‖y‖).
- M1: KIRA-Lite token encoder (d 24, 1 layer, 2 heads, FFN 48, 4 Fourier pairs).
- FiLM: [protocol descriptor, ν] → 16 → 3 blocks × 32; ν = per-slice tissue-weighted (pv_GM + pv_WM) mean of ρ. **Deviation
  from the brief** ("mean ρ over the slab"): a slab mean would couple the slices and break the required per-slice
  independence, so ν is taken per slice.
- M3: C = 32, 3 depthwise (1, 7, 7) blocks, MLP × 2, tissue gate, per-slice FiLM.
- M4: 3-component Gaussian mixture ATT head (1×1, hidden 32) on [h, ρ]; weights = router (regime CE 0.2, default lam).
- M5: KIRA's log CBF = s − log M0rel − g + r + const (exact scale equivariance); CBF stream two (1, 3, 3) convs × 12;
  g hidden 48; r hidden 16; Gaussian log-CBF variance (hidden 16); point estimate exp(log CBF) (median).
- M6: Buxton re-synthesis at the acquired + dense PLDs ≥ the first PLD; residual basis off (c = 0, no parameters).
- Aux log σ head: not used (optional in the brief; it would need a new loss term in train.py, which is not changed).

## Decision rule (written 2026-12-16, before any training or test result)
Evaluated **once** on test_main (300 patches; mask = brain voxels with GM or WM fraction ≥ 0.5, the existing evaluate.py
strata), paired bootstrap CIs over patches against kira3_fix with the method of results/kira3_fix/fix_vs_final.md
(metrics.boot_idx, pooled_ci, paired_diff_ci; difference = LK2D − kira3_fix). **LK2D passes** if, on test_main overall,
ALL hold:
1. CBF RMSE: upper 95 % CI of the paired difference ≤ +0.22 (5 % of 4.41). MAE reported.
2. ATT RMSE: upper 95 % CI of the paired difference ≤ +0.007 s (5 % of 0.141).
3. Inference parameters ≤ 40,000.
4. Training time per epoch ≤ 60 % of kira3_fix's (22.6 min → ≤ 13.56 min; mean over lite2d_3's epochs from logs/lite2d_3.log).
Reported, not deciding: inference time per test volume and per 1M voxels (vs kira3_fix and KIRA-Lite), peak VRAM,
calibration (SD of z, 90 % coverage) for CBF and ATT, strata GM / WM / ATT bands A–C, test_snr_slab levels.

## Results
Training (logs/lite2d_3.log): attention mode bcast (chosen by profiling, speed.md); 8 epochs, early stop, best epoch 8
(val loss −0.779, val CBF MAE 2.600, val ATT MAE 0.0996); 5.68 min / epoch, 45.4 min wall. Tested once (eval_lite2d.py,
2026-12-16 14:34–14:42); full tables in tables.md, summary in results/LITE2D_SUMMARY.md / .json.

test_main overall: LK2D CBF MAE 2.48, RMSE 4.41 [3.96, 4.86], CCC 0.969; ATT MAE 0.086, RMSE 0.152 [0.139, 0.165],
CCC 0.953. kira3_fix: CBF 2.46 / 4.41 / 0.969; ATT 0.075 / 0.141 / 0.960.

Paired LK2D − kira3_fix (overall): CBF ΔRMSE +0.004 [−0.019, +0.028], ΔMAE +0.025 [+0.021, +0.030]; ATT ΔRMSE
+0.0113 [+0.0101, +0.0127], ΔMAE +0.0105 [+0.0096, +0.0114]. The ATT deficit is +0.010 to +0.013 s in every stratum
(GM, WM, bands A–C).

Rule:
1. CBF RMSE upper CI +0.028 ≤ +0.22 — **pass**.
2. ATT RMSE upper CI +0.0127 ≤ +0.007 — **fail**.
3. Parameters 36,116 ≤ 40,000 — **pass**.
4. Training 5.68 min / epoch = 25 % of 22.6 (≤ 60 %) — **pass**.

Reported: inference 0.076 s / volume (0.78 s / 1M voxels) vs kira3_fix 0.178 s (1.81 s); peak inference VRAM 0.61 vs
0.66 GB. Calibration: CBF SD(z) 1.03, 90 % coverage 0.891; ATT SD(z) 0.98, coverage 0.920. test_snr_slab: CBF RMSE
+0.05 to +0.10 worse at SNR 10–50, −0.09 [−0.29, +0.04] noise-free; ATT +0.003 to +0.012 s worse.

## Conclusion
**LK2D fails the rule** on criterion 2 (ATT). It matches kira3_fix on CBF with 28 % of the parameters and runs 4× faster
in training and 2.3× faster in inference, but ATT RMSE is 0.011 s (8 %) worse; still far better than the signal models
(0.277) and NLLS-3 (0.513). Single seed (1234); nothing re-tuned after the test.
