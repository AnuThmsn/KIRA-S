# E78_s3 — E78_combined, seed 3 (E79 ensemble member)
Status: finished, test-evaluated once (for the single-seed mean ± SD)     Date: 2026-12-16

## Question
Seed variability of the E78 configuration; member 3 of the E79 ensemble.

## What was changed vs E78_combined
`seed: 5678` (E78_combined: 4321).

## Setup + command
`python experiments/kscode/ks_train.py experiments/E78_s3` (queue e7_stageC); `e7_eval.py E78_s3 --ref E70b_ref`.

## Results
82 epochs (early stop), best epoch 62, 37.6 min. Test (once): test_signal CBF RMSE 4.991 [4.656, 5.330], MAE 2.794
[2.684, 2.919]; Δ vs E70b_ref CBF RMSE −0.232 [−0.279, −0.180], MAE −0.111; ATT RMSE 0.2715 (Δ −0.0001 [−0.0005, +0.0002]),
MAE 0.1799. Closure of the CBF gap 57 % / 51 %; ATT +1 % / +2 %. test_voxels CBF RMSE 5.552 (Δ −0.388 [−0.479, −0.292]).
The success thresholds are met by this seed on its own.

## Conclusion
The best of the three seeds. It is not a pre-selected model (the brief fixes E78 = seed 4321 and E79 = the 3-seed
ensemble), so it does not count as meeting the criterion; it shows the criterion is within the seed spread of the E78
configuration. Single-seed mean ± SD (3 seeds): CBF RMSE 5.045 ± 0.069, MAE 2.821 ± 0.038; ATT RMSE 0.2719 ± 0.0008.
