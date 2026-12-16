# E78_s2 — E78_combined, seed 2 (E79 ensemble member)
Status: finished, test-evaluated once (for the single-seed mean ± SD)     Date: 2026-12-16

## Question
Seed variability of the E78 configuration; member 2 of the E79 ensemble.

## What was changed vs E78_combined
`seed: 1234` (E78_combined: 4321). Seed sets the initialisation and the per-epoch noise / permutation streams.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E78_s2` (queue e7_stageC); `e7_eval.py E78_s2 --ref E70b_ref`.

## Results
60 epochs (early stop), best epoch 29, 28.0 min. Test (once): test_signal CBF RMSE 5.122 [4.829, 5.416], MAE 2.864
[2.763, 2.980], bias +0.520; Δ vs E70b_ref CBF RMSE −0.101 [−0.129, −0.072], MAE −0.041; ATT RMSE 0.2713 (Δ −0.0003
[−0.0006, −0.0001]), MAE 0.1798 (Δ −0.0003). Closure of the CBF gap 25 % (RMSE) / 18 % (MAE); ATT +3 % / +3 %.
test_voxels CBF RMSE Δ −0.212 [−0.246, −0.175].

## Conclusion
Same direction as E78_combined (CBF better, here with ATT not worse), but half the CBF gain: the seed-to-seed spread is
large relative to the effect (best epoch 29 vs 39; CBF bias +0.52 vs +0.11). See E79 / STAGE_BC_SUMMARY.md for mean ± SD.
