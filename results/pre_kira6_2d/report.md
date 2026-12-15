# KIRA-Net v2 — final retrain report (2026-12-13)

Simulation only (plain single-T1 Buxton simulator; residual term off). One training seed per model.

## Training (fresh retrain, identical schedule for both models)
6×48×48 slabs, batch 8, epochs of 4,496 slabs, budget 40,000 → 8 whole epochs; cosine LR over 5,000 steps, 250 warm-up steps;
early stopping allowed after 25,000 slabs (patience 3, ≥ 0.5 % val-loss improvement). Learning curves: `results/eval/training_curves.png`
(final and fast runs).

| Model | Epochs run | Stopping | best.pt | Slabs used | Voxel curves | Time | Final val MAE CBF / ATT |
|---|---|---|---|---|---|---|---|
| KIRA-6 | 8 | budget reached (no early stop) | epoch 8 | 35,968 | 388,900,713 | 1 h 53 min | 2.058 / 0.0389 s |
| KIRA-3 | 8 | budget reached (no early stop) | epoch 8 | 35,968 | 388,900,713 | 3 h 03 min | 2.776 / 0.0962 s |

Both models still improved in the last epoch, so they are probably under-trained. KIRA-3's validation curve was noisy
(epoch 3 CBF MAE 6.6, epoch 7 val loss went up). KIRA-3 epochs took ~23 min vs ~14 min for KIRA-6; a short profile found no
KIRA-3-specific cost; the cause was not identified.

## Main results — test_main (300 frozen patches)
Full tables: `main_table.md`; strata `eval/stratified_tables.md`; paired differences `eval/paired_differences.md`;
figures in `eval/`. Preliminary (fast-run, 4-epoch) tables kept separately in `preliminary_fast/`.

| Method | CBF MAE | CBF RMSE | CBF CCC | ATT MAE (s) | ATT RMSE (s) | ATT CCC |
|---|---|---|---|---|---|---|
| KIRA-6 | 1.94 | 3.66 | 0.979 | 0.031 | 0.075 | 0.989 |
| KIRA-3 | 2.64 | 4.85 | 0.962 | 0.085 | 0.147 | 0.957 |
| NLLS-6 | 3.29 | 7.93 | 0.908 | 0.111 | 0.242 | 0.894 |
| NLLS-3 | 4.41 | 9.61 | 0.870 | 0.329 | 0.513 | 0.639 |

Compared with the preliminary run, the final retrain lowered KIRA-6 CBF MAE 2.10 → 1.94 and KIRA-3 2.95 → 2.64; ATT MAE 0.039 → 0.031
and 0.099 → 0.085 s.

## Pre-registered equivalence (KIRA-3 vs KIRA-6, GM per-patch MAE, TOST α 0.05)
CBF (±2): equivalent overall, band A, band B; **not shown** for band C (diff 1.81, 90 % CI 1.55–2.07, p 0.11).
ATT (±0.05 s): equivalent band B (0.031); **not shown** band C (0.048, CI 0.040–0.055); band A fails as expected (not identifiable with PLD3).
Equivalent ≠ no difference: KIRA-3 is reliably worse in every row.

## Unseen data (`unseen_comparison.md`)
- test_unseen (100 new brains, same distribution): KIRA-6 CBF MAE 2.09, KIRA-3 2.85; ATT 0.033 vs 0.091 s — consistent with test_main.
- test_shift (dispersion, macrovascular signal, SNR 2–30; effects absent from training): every method fails badly (CBF MAE 22–28,
  ATT MAE 0.54–0.70 s, CCC ≤ 0.42). KIRA still ranks ahead of NLLS on CBF, but the models do not generalise to this shift.

## Caveats
Simulation only; single-T1 model; plain simulator for training; one seed; reduced budgets; tree bank stopped at 1,000;
band shares ~35/58/7 % (A/B/C) instead of ~40/40/20, so band-C CIs are wide; calibration (conformal) not run.
