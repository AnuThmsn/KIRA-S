# E75 — data2x (4M training truths, same schedule in steps)
Status: finished, screened on val — **not kept**     Date: 2026-12-16

## Question
Is the CBF gap a data limit? Twice the distinct training truths (train + train_b, 4M), with the same number of optimiser
steps per epoch (epoch_size 2,000,000 → 1953 steps/epoch) and the same cosine schedule, so only the data diversity changes.

## What was changed vs E70b_ref
`extra_train: [train_b]` (2M new truths from 1000 new phantoms, seeds 7,050,000+; made by `make_train_b.py`),
`epoch_size: 2000000` (each epoch draws 2M of the 4M truths; per-pass permutation seeded `seed*7919 + q`).

## Setup + command
`python experiments/E75_data2x/make_train_b.py` (once), `python experiments/kscode/ks_train.py experiments/E75_data2x`
(queue e7_stageB2); screen vs E70b_ref (`e7_screen.py`).

## Results (val, paired vs E70b_ref; STAGE_B_val_screen.md)
60 epochs (early stop), best epoch 33, 25.7 min.
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | **+0.057 [+0.045, +0.068]** | **+0.026 [+0.022, +0.029]** | +0.0012 [+0.0005, +0.0020] | +0.0005 |
| SNR 2–5 | **+0.111 [+0.082, +0.139]** | **+0.079 [+0.065, +0.093]** | +0.0022 | +0.0018 |
| SNR 5–10 | +0.023 (n.s.) | +0.022 | +0.0018 | +0.0006 |
| SNR 10–20 | +0.010 (n.s.) | −0.004 | +0.0002 | −0.0005 |
| SNR 20–40 / 40–60 | +0.023 / **+0.045 (+5.0 %)** | +0.000 / +0.006 | +0.0000 / +0.0002 | −0.0002 / −0.0000 |

No drop beyond the CI half-width, and CBF RMSE at SNR 40–60 is 5 % worse → not kept. Closure of the val gap (all):
CBF RMSE −11 %, MAE −7 %.

## Conclusion
More distinct truths do not help. In the selection bands (val SNR ~10 and ~20) E75 matches the reference (best selection
score 0.3176 vs 0.3170), but its best checkpoint comes earlier in the cosine schedule (epoch 33 vs 53, higher learning
rate), and that checkpoint is worse at low and high SNR. Part of the deficit is therefore which checkpoint selection picked
rather than the data, but nothing in the curves shows a gain from the extra truths: the reference already sees fresh noise
every epoch, and the gap is variance in the noise descriptor and output statistic (E70_diag), not truth coverage. E78 uses the 2M set.

## Notes
No test evaluation (not kept). train_b stays on disk (data/signal/train_b) for possible later use.
