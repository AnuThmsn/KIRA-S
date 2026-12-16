# lite2d_3 seeds 2 and 3 (3-seed KIRA-Lite-2D)

User brief, 2026-12-16 ("Fix the real-data tissue segmentation, then seeds 2 and 3 of KIRA-Lite-2D", Part 2). Branch `lite2d`.
These rules were written and committed **before** training or testing seeds 2 and 3.

## Runs
- `configs/lite2d_3_s2.yaml` (seed 4321) and `configs/lite2d_3_s3.yaml` (seed 5678). Each is a copy of `lite2d_3.yaml`; only
  the run name and the top-level `seed` change. lite2d_3 itself used the default seed 1234. In `train.py` the seed sets both
  the weight initialisation and the stream of fresh training slabs (`seed × 10^7 + patches`). The simulator, budget
  (8 epochs × 4,496 slabs), broadcast attention, schedule, early stopping and selection on the fixed validation set are
  unchanged. A check that the loaded configs are identical apart from `seed` and `train.name` passed.
- Training: `python code/train_lite2d.py configs/lite2d_3_s{2,3}.yaml` (no code changes), one after the other on the GPU.
- Parallel CPU work (Part 1 segmentation) is allowed only if it slows training by less than 20 %. Reference: lite2d_3's
  mean epoch time of 5.68 min (logs/lite2d_3.log), so the limit is 6.82 min per epoch. If an epoch runs slower than that,
  the CPU work is paused until training ends.

## Testing (once per model)
`python code/eval_lite2d.py --run lite2d_3_s{2,3}`: the same script and inputs as lite2d_3. It covers test_main (300 patches, all
22 strata, kira3_fix recomputed and checked against its saved stats), test_snr_slab (noise-free, 10, 20, 30, 40, 50), calibration and
timing. The outputs go in results/lite2d_3_s{2,3}/eval/. The script refuses to run a second time.

## 3-seed analysis (code/lite2d_3seed/, results/lite2d_3seed/)
- Mean ± SD over the 3 seeds (lite2d_3, _s2, _s3) of each metric (RMSE, MAE, CCC, bias), per stratum and per SNR level.
- **Paired comparison against kira3_fix using the seed mean** follows `e8lib.seed_paired`. There is one patch bootstrap
  (`boot_idx(300, 2000, seed 0)`, the same resamples for every model). The statistic is the mean of the 3 seeds' metrics
  minus kira3_fix's metric, and the 95 % CI uses the bootstrap percentiles. kira3_fix has one seed, so the t interval over
  seed pairs does not apply; the spread across seeds is reported as the SD.
- **lite2d_3's original pass rule, re-checked on the 3-seed mean** (test_main overall, the `all` stratum):
  1. the upper CI of the CBF RMSE difference (3-seed mean − kira3_fix) is ≤ +0.22;
  2. the upper CI of the ATT RMSE difference is ≤ +0.007 s.

  Criteria 3 (parameters ≤ 40k) and 4 (epoch time ≤ 60 % of kira3_fix) are reported with the actual numbers. The verdict
  is "passes on the 3-seed mean" only if both 1 and 2 hold. lite2d_3's own single-seed verdict (FAIL on ATT) is not changed.

## Bench-H on 3 seeds
- Seeds 2 and 3 are scored on the fixed Bench-H voxel subset (results/bench_h/subset_idx.npz, seed 20261216), on test_main and
  on test_snr_slab at each level. Scoring uses `code/bench_h` (`score.build('lk2d')`) with each seed's checkpoint. lite2d_3's
  subset stats come from results/bench_h/eval. DNN-H, NLLS-3 and Bayes are read from their saved subset stats in
  results/bench_h/eval and are not recomputed.
- The statistic is the 3-seed-mean metric minus R's metric (R = DNN-H, NLLS-3, Bayes), with the same patch-bootstrap
  resamples for every model and a 95 % CI. It covers RMSE, MAE, CCC and |bias| as in BENCH_H.
- The decision rule is BENCH_H's, unchanged. For metrics where lower is better: **LK2D better** if hi < 0, **LK2D worse**
  if lo > 0, otherwise **inconclusive**. CCC uses the sign flipped. A better or worse result whose CI lies within ±5 % of R
  is flagged "(< 5 %)".

## Real data, seed variability
Seeds 2 and 3 are run on sub-15/16/17 with the tissue fractions chosen in Part 1 (results/realdata/seg2/). Across the 3 seeds
(lite2d_3 re-run with the same fractions, then s2 and s3), the report gives:
- the SD of GM CBF, WM CBF, GM ATT and WM ATT (pv > 0.7);
- the SD of the held-out 2.525 s residual (brain RMSE/σ);
- the median over brain voxels of the voxel-wise SD of CBF and of ATT.

These are descriptive only; there is no decision rule.

## Results (filled in after testing)
Full tables: results/LITE2D_3SEED_SUMMARY.md / .json and results/lite2d_3seed/tables.md.

**Training.** Both seeds ran all 8 epochs (35,968 slabs); the best checkpoint was the last epoch.
- lite2d_3_s2: val loss −0.838, CBF MAE 2.591, ATT MAE 0.0979.
- lite2d_3_s3: val loss −0.836, CBF MAE 2.578, ATT MAE 0.0982.
- Epoch times were 336–383 s. Seed 2's epochs 1–4 (379–383 s) overlapped the Part 1 CPU work: +11–13 % against lite2d_3's 340 s,
  under the 20 % limit.

**Tests and checks.**
- Each seed was tested once (logs/eval_lite2d_3_s{2,3}.out).
- In every evaluation, the recomputed kira3_fix matched its saved stats (max relative difference 1.3e-7). Across the three
  evaluations its pooled metrics agree to about 1e-8. Seed 3's per-patch sums differ only by fp16 GPU noise, so the
  consistency check compares pooled RMSE/MAE (relative 1e-4), not raw sums.
- Bench-H subset scoring reproduced each seed's own full-set test stats (max relative difference 4.5e-8 and 0.0).

**Pass rule on the 3-seed mean (test_main, all).**
- CBF RMSE: −0.021 [−0.049, +0.007], within +0.22, so **met**.
- ATT RMSE: +0.0089 [+0.0073, +0.0107]. The upper CI of +0.0107 is above +0.007, so **NOT met**.
- **LK2D FAILS on the 3-seed mean, on ATT**, as lite2d_3 did on its single seed. The 3-seed mean ATT RMSE is 0.150 ± 0.002
  (per seed 0.152 / 0.148 / 0.149) against kira3_fix's 0.141.

**Bench-H (3-seed mean vs DNN-H, NLLS-3 and Bayes).**
- On test_main and at SNR 10–20, LK2D is better on all four ruled metrics against all three references.
- At SNR 30–50, CBF RMSE against NLLS-3 and Bayes is inconclusive (except SNR 30 vs NLLS-3, which is better). Every other
  ruled metric is better.
- Noise-free, LK2D is worse than all three. The single-seed conclusions are unchanged.

**Seed variability.**
- Simulation: seed SDs are small on noisy data (CBF RMSE SD 0.01–0.07) but large on noise-free data (CBF RMSE 5.06 ± 0.92,
  ATT 0.281 ± 0.052).
- Real data (seg2 fractions): across seeds, the SD of GM and WM CBF is ≤ 0.23 ml/100 g/min, of ATT ≤ 0.032 s and of the held-out
  residual ≤ 0.052 σ. The median voxel-wise SD is 0.53–0.74 (CBF) and 0.035–0.040 s (ATT).

