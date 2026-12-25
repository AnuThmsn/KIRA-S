# LK2D-NB vs Kim et al. 2023 H-CNN: pre-registration

Written 2026-12-25 (Step B), **before any Kim training**, and committed before the first run. Branch kim-compare (worktree
`kira_net_kim_wt`). The model is `code/kim_compare/kim_hcnn.py :: KimHCNNPaper`. Its faithfulness, adaptations and assumptions
A1–A4 are in `STEP_A_FAITHFULNESS.md`. The user approved the faithful model with A1–A4 plus additions 1–4 below on 2026-12-25.

## Question
How does LK2D-NB (no noise input, 3 seeds) compare with the closest published DNN, Kim 2023 H-CNN? Both are retrained on
our simulator under identical conditions, then run on our real data. Neither model takes a noise estimate.
lite2d_3 (σ̂ input, 3 seeds) is reported as secondary.

## Models and runs

| Run | Variant | Seed | When |
|---|---|---|---|
| kim_paper3_s1 | raw targets (A1): loss = RMSE(ATT, ms) + RMSE(CBF, mL/100 g/min), as the official code | 1234 | always |
| kim_paper3_scaled_s1 | identical except targets CBF / 60 and ATT[s] / 1.5; outputs rescaled back (×60, ×1.5 s) | 1234 | always |
| kim_paper3_s2 / _s3, or kim_paper3_scaled_s2 / _s3 | the variant chosen on the validation set (rule below) | 4321 / 5678 | after the choice |

- **Training (identical for all):** the `train:` block of `lite2d_nb_3.yaml`.
  - Same simulator; 6×48×48 slabs; curriculum A/B/C.
  - Budget 40,000 slabs; early stopping allowed after 25,000, patience 3 (< 0.5 % improvement); batch 8.
  - Warm-up (5 %) + cosine LR schedule; gradient clip 1.0; AMP; robust_share 0.
  - Seeds 1234 / 4321 / 5678, the same seeds as the NB runs, so the training slabs are identical.
- **Changes for Kim:** only the model, its loss and its optimiser settings: Adam, LR 1e-3, β (0.9, 0.999), ε 1e-8, no weight decay.
  - This is AdamW with weight decay 0, which is mathematically Adam.
- **In-training decisions:** validation set only (train.py unchanged). Selection = best validation loss, i.e. each variant's own loss.
- **A2 training mask:** brain voxels with true ATT < 3.025 s. Every voxel is predicted and tested.
- **A3 whitening:** input ΔM/M0 → x / c − 1, with c a fixed scalar.
  - c = mean ΔM/M0 over brain voxels of 200 training-distribution slabs (phase B options, PLD3, seed stream 77, separate from the training seeds).
  - Computed by `code/kim_compare/kim_stats.py`, stored in `train_stats.json` and in every Kim config. The value is recorded below once computed, before training.
- **A4 output ReLU:** kept.

## Variant choice (addition 1; validation set only)
1. After both seed-1234 runs finish, compute on the validation set (64 slabs, all brain voxels, pooled):
   - mean normalised RMSE = (CBF RMSE / 60 + ATT RMSE [s] / 1.5) / 2, for each best.pt.
2. The lower value is the chosen variant; only that variant gets seeds 4321 and 5678.
3. Both seed-1234 variants are tested once.
4. The report compares NB with the chosen variant (3 seeds) as the main result. The other variant (seed 1234) is shown as sensitivity, against NB seed 1234.

## Dead-ReLU rule (addition 2) and divergence rule
- **Stalled:** after epoch 1, more than 50 % of validation brain voxels have CBF output exactly 0 (or ATT output exactly 0); **or** the validation loss does not fall between epochs 1 and 3 (val loss at epoch 3 ≥ epoch 1).
  - The run is then restarted once as `<run>_bias`.
  - The restart has the same Xavier weights (same seed), with the final-layer biases set to the training-target means: CBF and ATT over training-mask voxels of the same 200 slabs, in the variant's units (`train_stats.json`).
  - Nothing else changes; ReLU outputs are kept.
  - The stalled run's logs and checkpoints are kept, and both are reported. The stalled run is not tested.
- **Diverged:** validation loss non-finite; or, at epoch ≥ 3, above epoch 1's on two consecutive epochs.
  - The run is recorded and retrained once with LR halved as `<run>_lrhalf`. The diverged run is kept.
- **If both rules apply:** the stall rule is checked first, at epochs 1 and 3. A restarted run is checked again under both rules but not restarted a second time.
- **Implementation:** each run is trained to epoch 1 (`--max-epochs 1`), checked (`kim_check.py`), continued to epoch 3, checked, then completed.
  - train.py resumes from the epoch checkpoint, so the result is the same as an uninterrupted run except for GPU non-determinism.

## Test (each final model once)
- **Sets:** test_main (300 patches, 22 strata of `eval_lite2d_nb.py`); test_snr_slab (noise-free, 10, 20, 30, 40, 50); the Bench-H voxel subset.
- **Same inputs as the NB evaluation:** `eval_sets.model_inputs`; slab inputs floored as in `eval_lite2d_nb.py`, which Kim ignores.
- **Reused statistics:** NB (`results/lite2d_nb_3{,_s2,_s3}/eval`) and lite2d_3 (`results/lite2d_3{,_s2,_s3}/eval`) on identical patches and strata (checked by assertion). They are not retested.
- **Zero outputs (addition 4):** share of exactly-zero CBF and ATT outputs over test_main brain voxels, for every Kim run.

## Metrics
- CBF and ATT RMSE, MAE, Lin's CCC, bias: overall, per SNR (3, 5, 10, 15, 20, 30), noise-free and slab levels, strata (GM / WM, edge / interior, lesion types, ATT bands A–C).
- Parameters, training minutes per epoch, total time, peak VRAM.
- Inference seconds per volume: all models timed in **one session**, same protocol (24×64×64 test volumes, 3 warm-ups, CUDA synchronised).
- Uncertainty: NB calibration reported; Kim "no uncertainty output".

## Statistics and decision rule (fixed now)
- **Per seed pair** (NB seed i vs Kim seed i): paired patch bootstrap, 2,000 resamples (`metrics.boot_idx`, seed 0), of Δ = RMSE(NB) − RMSE(Kim); 95 % CI.
- **Main:** 3-seed mean difference. CI from the same patch resamples, averaging over the 3 seeds within each resample (as `code/lite2d_nb_3seed/analyze_nb.py`).
- **Decision** for CBF RMSE and ATT RMSE on test_main overall, checked in this order:
  1. **NB better** if the CI upper end < 0;
  2. **NB worse** if the CI lower end > 0;
  3. **equivalent** if the CI lies within ±5 % of Kim's 3-seed mean RMSE;
  4. otherwise **inconclusive**.
- Per-SNR, noise-free and strata rows use the same rule as supporting evidence only.
- **Sensitivity:** NB seed 1234 vs the non-chosen variant seed 1234, per-seed rule.
- If Kim is better or equivalent on something, the report says so.

## Real data (Step D; consistency only, no ground truth)
- **Data:** sub-15/16/17, seg2 pv, same inputs as NB. Kim 3 seeds (chosen variant) with the same A3 whitening constant.
- **Reported:** held-out 2.525 s RMSE/σ (brain, GM, WM; Buxton re-synthesis from each method's CBF/ATT); GM/WM CBF and ATT means; GM/WM ratio; share of tissue voxels with CBF > 100; CSF CBF median.
- **Figure:** one per subject, slice 20: NB vs Kim vs NLLS-4, in the style of `figures_seg2/*_lk2d.png`, CSF greyed out.
- ADNI data is not used.

## Recorded values (filled before training)
- whitening mean c = 0.00330031 (mean ΔM/M0 over 6,533,610 brain values of 200 slabs; train_stats.json)
- training-target means over 2,133,614 training-mask voxels: CBF 38.228 mL/100 g/min, ATT 1702.6 ms (scaled units: 0.6371, 1.1351); used only for a stalled-run restart

## Amendment 1 (2026-12-25 23:15, implementation fix; made before any test result and before any run finished)
- **What happened:** kim_paper3_s1 crashed at step 757 (epoch 2). Under AMP, the raw ATT output in ms overflowed fp16 (max 65,504) at one voxel outside the brain.
  - The loss masked by multiplication, and inf × 0 = NaN, so the loss was non-finite.
  - train.py skipped the batch, and with accum 1 the AMP grad scaler then raised "No inf checks were recorded".
  - No brain voxel was affected.
- **Fix** (`kim_hcnn.py`; nothing else changed):
  - (1) the Kim forward runs in fp32 even under AMP;
  - (2) the loss excludes masked voxels with `torch.where`.
  - What the loss measures is unchanged. The outputs are no longer rounded to fp16.
- **Restart:** the first attempt (1 epoch trained, epoch-1 check "ok") was renamed `checkpoints/kim_paper3_s1_INCOMPLETE_20261225_2315` (logs and check file likewise; kept, not used).
  - kim_paper3_s1 restarts from scratch with the fixed code. All Kim runs use the fixed code.
