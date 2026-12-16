# dnn_bench — KIRA-Lite-2D (lite2d_3) against published DNNs on test_main (PLD3)

Brief: user message of 2026-12-16 ("Benchmark KIRA-Lite-2D against published DNNs on the same test patches (PLD3)").
Branch `lite2d`. LK2D is **not** re-tested: its saved test_main / test_snr_slab statistics (results/lite2d_3/eval/) are reused,
as are those of kira3_fix, KIRA-S3, E78 (3 seeds), L0 (3 seeds) (same file) and kira3_final, NLLS-3, KIRA-6, KIRA-6-2D
(results/eval/test_main_stats.npz).

## Question
On the same 300 test_main patches, mask and bootstrap method, is LK2D (36,116 parameters) better than, equivalent to or worse
than the published DNN baselines re-implemented in code/baselines.py (Kim-3 H-CNN, Luciw-3 3D U-Net + MC dropout, QTMnet-3
3D U-Net + CBAM) and the voxel-wise MLP-3, when all spatial DNNs are trained on the same data and budget?

## Fairness settings (fixed 2026-12-16, before any benchmark, training or test result)
Configs configs/kim3_bench.yaml, luciw3_bench.yaml, qtmnet3_bench.yaml = kim3 / luciw3 / qtmnet3.yaml (model, PLD3) with the
`train:` block of kira3_fix.yaml / lite2d_3.yaml:
- same simulator (kira_sim, default config), slabs 6 × 48 × 48, batch 8, accum 1, robust_share 0, curriculum a 0.15 /
  b 0.55 / c 0.30 (default, as kira3_fix), seed 1234 → the identical stream of training slabs (seed = 1234·10⁷ + patches);
- budget 40,000 patches (8 whole epochs of 4,496), epoch 4,500, early stopping allowed after 25,000, patience 3,
  selection by the lowest validation loss (train.py, val set of 64 patches) — same as LK2D and kira3_fix;
- LR schedule as kira3_fix: warm-up 5 % (250 steps), cosine, floor 2 %; AdamW, wd 1e-4, clip 1.0, AMP.
  The old configs' budget 25,000, curriculum a = 0 and warmup_steps 150 are replaced.
- Each paper's own loss (Kim: RMSE; U-Nets: L1; targets / 60 and / 1.5 s), architecture and output bounds
  (CBF = 200·sigmoid, ATT = 0.1 + 4·sigmoid) as implemented in code/baselines.py, unchanged.
- Learning rate: 2e-3 for all (kim3 / luciw3 / qtmnet3.yaml set none, so the default 2e-3 is their own LR).
  **Divergence** = non-finite validation loss, or more than 10 skipped non-finite batches in one epoch, or validation loss
  higher than epoch 1's at epoch 3 or later on two consecutive epochs. On divergence: record it, train a new run
  `<name>_lrhalf` (new config, LR 1e-3) once, and say so; the diverged run is kept, not overwritten.
- Luciw-3: MC dropout (p 0.1) with 50 passes at test time (mean = prediction), as methods.py; validation / selection uses
  the deterministic net (dropout off), as train.py does for every baseline.
- **Adaptation (recorded):** the two U-Nets halve every axis twice, so a 6-slice slab would pool 6 → 3 → 1 and break the
  skip connections. code/train_dnn_bench.py builds them as UNet3DPad: each spatial axis replicate-padded to a multiple of 4,
  output cropped back. Same weights / state_dict keys as baselines.UNet3D; on 24 × 64 × 64 test volumes no padding occurs and
  the output equals baselines.UNet3D exactly (checked, max |Δ| 0). Kim's H-CNN has no pooling and is unchanged.
- Parameters (PLD3): Kim-3 14,562 (the "≈ 19k" is the PLD6 version, 19,746), Luciw-3 85,458, QTMnet-3 193,541; MLP-3
  (signal model, 4 × 128) 50,434.
- MLP-3: the existing signal checkpoint checkpoints/signal/mlp3/best.pt (not retrained), scored on every brain voxel of the
  test_main patches with dM/M0 = ybar / voxel M0 (PLD3), exactly as KIRA-S3 / E78 / L0 in code/eval_lite2d.py.
- Inference of the spatial DNNs in fp32 (as methods._learned); timing on the first 20 test_main volumes, GPU otherwise idle.
- Order: Kim-3, Luciw-3, QTMnet-3 (cheapest first) under the job supervisor; each tested once on test_main and
  test_snr_slab by code/eval_dnn_bench.py right after its training; then MLP-3 and timing of the saved comparators.

## Decision rule (written 2026-12-16, before any result)
For each DNN D ∈ {Kim-3, Luciw-3, QTMnet-3, MLP-3} and each target T ∈ {CBF RMSE, ATT RMSE}: paired difference
Δ = RMSE(LK2D) − RMSE(D) on test_main overall (brain voxels with GM or WM ≥ 0.5; same 300 patches), 95 % patch-bootstrap
CI [lo, hi] (metrics.boot_idx, 2,000 resamples, seed 0; metrics.paired_diff_ci), margin m = 5 % of D's RMSE:
- **LK2D better** if hi < 0;
- **LK2D worse** if lo > 0;
- **equivalent** if −m ≤ lo and hi ≤ +m (reported alongside "better" / "worse" when both hold);
- **inconclusive** if none of the above.
MAE and CCC (with CIs), parameters, training time and inference time are reported, not deciding. Strata GM / WM / ATT bands
A–C and the test_snr_slab levels are reported, not deciding.

## Results
Pending.

## Conclusion
Pending.
