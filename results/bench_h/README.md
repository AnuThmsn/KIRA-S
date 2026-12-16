# Bench-H: KIRA-Lite-2D (lite2d_3) vs DNN-H, NLLS-3 and Bayes, PLD3

Brief: user, 2026-12-16 ("Benchmark KIRA-Lite-2D against DNN-H, NLLS and Bayes"). This brief **replaces** the earlier DNN
benchmark (Kim / Luciw / QTMnet / MLP-3; results/dnn_bench/), which is not trained or evaluated further.
Branch `lite2d`; code in code/bench_h/, outputs in results/bench_h/. Everything here was written **before any Bench-H
result** except the sections marked "Results" (and the SA-Bayes timing, which is a speed measurement, not a result).

## Why the s7 test grid is not used
The s7 "Experiment H" benchmark (experiments/E00_benchmark, E05, E06) tests isolated voxel signals: a CBF × ATT grid, 4 PLDs,
Rician Mc + Ml noise, background suppression. LK2D is a spatial model: it needs neighbouring voxels, and the grid has none.
So the comparison is done the other way round: the three references are brought onto **LK2D's test data**, at 3 PLDs
(1.525, 2.025, 3.025 s):
- `test_main`: 300 patches (24 × 64 × 64), voxels with GM or WM fraction ≥ 0.5 ("base" voxels, stratum `all`);
- `test_snr_slab`: 30 patches per level, at noise-free and SNR 10, 20, 30, 40, 50 (same phantoms at every level), stratum `all`
  (base voxels).
All four methods see the same voxels and the same noise.

## The four methods
- **LK2D** (KIRA-Lite-2D, checkpoints/lite2d_3/best.pt, 36,116 parameters): spatial; inputs as eval_lite2d.py
  (eval_sets.model_inputs; test_snr_slab with sig_eval.floored inputs). **Not re-tested**: its saved statistics
  (results/lite2d_3/eval/) give its full-set numbers. See "Voxel subset" for the deterministic re-run needed for paired
  comparisons on a voxel subset.
- **DNN-H** = the s7 Experiment-H DNN (DNN-G), **retrained** on our 3-PLD simulator.
  - Architecture and recipe as experiments/E00_benchmark and the s7 notebook (`dnn-elm-noise (7)`, StandardizedNet /
    train_standardized): two separate ELU MLPs, CBF 5 hidden layers × 128, ATT 4 hidden layers × 64, kaiming-normal init,
    zero bias; inputs standardised per channel with the training mean / SD; MSE on standardised targets; Adam 1e-3,
    batch 512, gradient clipping at 1.0, max 200 epochs, early stopping with patience 10 on the validation MSE (best
    weights kept); predictions de-standardised and clamped to the training-target range.
  - **Input: ΔM/M0 at the 3 PLDs only, no SNR or σ̂ information**, as in the original.
  - The saved s7 weights cannot be applied directly: they were trained on different physics (4 PLDs, background-suppressed
    Mc + Ml magnitude signals, T1t, absolute signal scale ×1e5, CBF U(0, 100) × ATT U(0.5, 3.0)); here the inputs are
    ΔM/M0 from the KIRA simulator at 3 PLDs.
  - **Generator (training and validation data)**: code/kira_sim.KiraSim, the phantom generator that LK2D was trained with
    and that the KIRA-S signal sets draw their truths from, with **lite2d_3's configuration** (configs/lite2d_3.yaml:
    patch 6 × 48 × 48, PLD3, robust_share 0, lesions on) and LK2D's training mixture: each patch is drawn as curriculum
    phase A / B / C with probability 0.15 / 0.55 / 0.30 (LK2D's curriculum shares), with exactly train.py's sample options
    for that phase (A: no lesions, SNR 15–30; B: SNR log-U 3–30; C: 50 % hard cases), n_avg U{1..8}, BS 0.85–0.98, coil-gain
    term, M0 per tissue, shortcut noise for N > 4: i.e. the same physics, SNR mixture and noise model as LK2D's training.
    Voxels: up to 2,000 random brain voxels per patch (as the signal sets), input ybar / M0 at the 3 PLDs, targets the
    voxel's true CBF and ATT. 1,000,000 training and 100,000 validation voxels. Seed 42 (s7): patch seeds 42·10⁸ + i
    (train) and 42·10⁸ + 10⁷ + i (val), disjoint from LK2D's training seeds (1234·10⁷ + …) and from every test set; torch
    seed 42 for initialisation and shuffling.
  - Scored voxel by voxel on the test patches with inputs prepared as KIRA-S3, E78 and L0 in eval_lite2d.py: ΔM/M0 =
    ybar / voxel M0 at the PLD3 channels.
- **NLLS-3**: methods._nlls (Levenberg–Marquardt, bounds CBF 0–200, ATT 0.1–4.0) at PLD3. Saved statistics:
  test_main = results/eval/test_main_stats.npz `NLLS-3`; test_snr_slab = already run on 2026-12-16 with sig_eval.floored
  inputs (code/realdata/snr.py, part (a); simulation data only), copied here. Deterministic re-run for the voxel subset
  (see below).
- **Bayes**: the voxel-wise Bayes optimum: E06's posterior (one σ shared by the PLDs, N = 4, σ log-uniform over SNR 2–60
  integrated out, prior = the 601 × 281 histogram of the 2,000,000 training truths, raw σ̂), computed with the
  semi-analytic version experiments/litecode/l3_sa_bayes.py (E129; matches E06 on validation to 2e-8 relative RMSE).
  **Posterior mean for RMSE, CCC and bias; posterior median for MAE.** Inputs ΔM/M0 and σ̂/M0 = ybar / M0, sig / M0 at PLD3.
  Bayes is the best any **single-voxel** method can do (under its model and prior); a spatial model can beat it because it
  uses neighbouring voxels.

## SA-Bayes speed check (`--time`, reproduced in code/bench_h/sab_time.py → sab_timing.json)
The original `--time` writes into experiments/E129_sa_bayes/ (outside this job's folders), so the identical measurement
(E06's 100k test_signal subset, 2,000-signal warm-up, GPU otherwise idle) is reproduced here: **0.242 ms per voxel
(241.7 s per 1M) at chunk 64, 0.228 ms (228.0 s per 1M) at chunk 256**, GTX 1650.
Scoring every test voxel = 20,372,268 test_main base voxels + 6 × 2,019,957 test_snr_slab voxels = 32.5M voxels →
**2.06 h > 2 h**, so the voxel-subset rule applies.

## Voxel subset (fixed before any result)
- **test_main: 300,000 voxels = 1,000 base voxels per patch** (every patch has ≥ 31,865), uniformly without replacement.
- **test_snr_slab: 100,000 voxels per level = 3,334 base voxels in each of the first 10 patches and 3,333 in the other
  20**, the same voxel positions at every level (the phantoms are the same at every level; the masks are checked equal).
- numpy default_rng(20261216), one stream per set in patch order; indices saved to results/bench_h/subset_idx.npz before
  any method is scored. Selection depends only on the masks.
- **Every method is scored on the subset** (paired comparisons on the same voxels). LK2D and NLLS-3 have only per-patch
  aggregate statistics saved, so to score them on the subset they are re-run (frozen weights / deterministic fit; no
  choice depends on the result). **Reproduction check**: the re-run's full-set pooled RMSE and MAE (CBF and ATT; test_main
  `all` and each slab level) must match the saved statistics within 0.5 % (relative); if not, stop and report. The saved
  full-set numbers remain LK2D's and NLLS-3's official full-set results.
- Full-set numbers (all base voxels) are also reported for LK2D, DNN-H and NLLS-3 (not Bayes).

## Metrics and CIs
Per-patch sufficient statistics (metrics.suff) on the subset voxels; pooled RMSE, MAE, bias, CCC (Lin, population
variances); 95 % patch-bootstrap CIs (2,000 resamples over patches, metrics.boot_idx seed 0; 300 patches for test_main,
30 per slab level). Paired differences LK2D − R use the same resampled patches (metrics.paired_diff_ci).

## Decision rule (written before any result)
For each reference R ∈ {DNN-H, NLLS-3, Bayes}, the paired difference **d = LK2D − R** with its 95 % CI [lo, hi], on
test_main overall and at each test_snr_slab level (noise-free, 10, 20, 30, 40, 50), for CBF RMSE, CBF MAE, ATT RMSE, ATT MAE
(for Bayes: RMSE vs the posterior mean, MAE vs the posterior median):
- **LK2D better** if hi < 0;
- **LK2D worse** if lo > 0;
- **equivalent** if neither, and the whole CI lies within ±5 % of R's value (−0.05·R < lo and hi < 0.05·R);
- otherwise **inconclusive**.
"Better" / "worse" take precedence; when a better / worse CI also lies within ±5 % of R it is flagged "(< 5 %)" so that
a statistically clear but small difference is not over-read. CCC and bias are reported with CIs but not ruled on.
"LK2D beats R at a level" means better on that metric at that level; the conclusion is stated per metric and level.

## Timing (same method for all four)
First test_main volumes (24 × 64 × 64), GPU otherwise idle, after a warm-up: seconds per volume = time to estimate every
brain voxel of the volume (LK2D: the whole volume as in eval_lite2d.py, AMP fp16; DNN-H: brain voxels, fp32; NLLS-3:
methods._nlls on the volume; Bayes: SA-Bayes on brain voxels, chunk 256), and seconds per 1M brain voxels = s per volume /
brain voxels per volume. Volumes timed: 20 (LK2D, DNN-H), 5 (NLLS-3), 2 (Bayes). Parameters: LK2D 36,116; DNN-H CBF + ATT
nets; NLLS-3 and Bayes 0 (Bayes stores the 601 × 281 prior). DNN-H training time is reported (data generation separately).

## Outputs
code/bench_h/: sab_time.py, dnnh_data.py, dnnh_train.py, subset.py, score.py, timing.py, report.py.
results/bench_h/: README.md, tables.md, figure snr_rmse.png, eval/*.npz (per-patch statistics), dnnh/ (weights, log);
results/BENCH_H_SUMMARY.md and .json.

## Results
See results/BENCH_H_SUMMARY.md (conclusion + all tables), tables.md, snr_rmse.png, timing.json; BENCH_H_SUMMARY.json
(every CI). Reproduction check passed for LK2D and NLLS-3 (max relative difference 0.0). DNN-H trained 11.5 min (ATT net
18 epochs, best 8; CBF net 29 epochs, best 19).
