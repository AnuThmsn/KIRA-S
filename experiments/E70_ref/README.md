# E70_ref — KIRA-S3 retrained with rule v3 + val-RMSE selection (Stage-B reference)
Status: finished — **superseded as the Stage-B reference by E70b_ref** (selection change); record kept     Date: 2026-12-16

## Question
Reference for the CBF-gap job: the old kiras3 run, unchanged except for checkpoint selection / early stopping on val
RMSE (z-units) instead of the val NLL, and divergence rule v3.

## What was changed vs kiras3
Only the selection criterion (`sel_strata: all`: mean of CBF RMSE / SD_cbf and ATT RMSE / SD_att on the whole val set,
200,000 signals, SNR 2–60) and the divergence rule (v3). Data, seed, schedule, loss, σ̂ floor (1e-4‖y‖ only), descriptor
N = 4 and the unbounded r term are those of kiras3. Check: epochs 1–6 reproduce kiras3's logged train / val losses to
every printed digit.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E70_ref` (queue configs/queues/e7_stageB.json).

## Results (training)
60 epochs (early stop at the minimum epoch count), best epoch 27, 27.2 min (≈ 26 s/epoch; kiras3: 73 epochs, best 53,
68 min at 52 s/epoch). The selection metric plateaus at 0.438 ± 0.002 from epoch ~20 on (best 0.4377 at epoch 44, not an
improvement of ≥ 0.1 % over epoch 27), while the val NLL keeps improving to epoch ~53 — so RMSE selection stops earlier
than NLL selection did. Test numbers (vs the old KIRA-S3 and E06): Stage C (e7_eval).

## Conclusion
Was the reference for E71a only; superseded by E70b_ref (see "Selection change" below).

## Notes
Epoch-to-epoch noise of the selection metric (±0.002 ≈ 0.5 %) is of the order of the effects being screened; paired
val CIs in the screen account for the val-sample noise, not for which epoch happened to be selected.

## Selection change (2026-12-16 01:00, before any test evaluation)
After E70_ref and the first candidate (E71a) the whole-val selection turned out to pick early checkpoints: the pooled
RMSE-z is dominated by SNR 2–5 (largest CBF errors), whose RMSE is best early in training, while SNR ≥ 10 keeps
improving. Val CBF RMSE (kiras3 epoch 53 / E70_ref epoch 27 / E71a epoch 11): SNR 2–5 8.985 / 8.888 / 8.822;
SNR 20–40 1.568 / 1.598 / 1.651; SNR 40–60 0.901 / 0.982 / 0.958. Each candidate would land at a random point of this
low-vs-high-SNR trade-off, and the screen's "no SNR bin worse by > 2 %" check would mostly measure where the checkpoint
happened to fall. 'Whole val' was my reading of "as in E01v3"; E01v3 selected on mid-SNR bands, and the KIRA analogue
(bands ~10 [8.5, 11.5) and ~20 [17, 23.5)) was already ks_train's default before any Stage-B result. Stage B was
therefore restarted with that selection: E70b_ref (new reference), E71a2 (re-run of E71a), E71b (aborted at epoch 3,
kept as E71b_selall_aborted) and all later candidates. No test set had been evaluated. The whole-val screen of E71a is
kept as STAGE_B_val_screen_selall.md.
