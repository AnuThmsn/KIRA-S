# lite2d_3_e20: lite2d_3 (seed 1234) trained for up to 20 epochs with early stopping

The user asked on 2026-12-17 to "train the model that provided the open output for more epoch around 20 epoch with early stopping if possible". The open output was results/realdata/seg2/figures_seg2/sub-16_lk2d.png. That figure comes from lite2d_3: KIRA-Lite-2D with a σ̂ input, seed 1234, trained for 8 epochs.

## Run (written before training results)

- **Config:** configs/lite2d_3_e20.yaml is lite2d_3.yaml with only these changed:
  - `name`;
  - `budget` 40,000 → 90,000, which gives 20 whole epochs of 4,496 patches;
  - `early_stop_after` 25,000 → 56,250, the same 62.5 % share of the budget.
- **Unchanged:** seed 1234, model, data and simulator, batch, LR, weight decay and curriculum shares (A 15 % / B 55 % / C 30 %).
- **Schedule:** the cosine LR and the curriculum now stretch over 20 epochs instead of 8, so this is a longer schedule, not 8 epochs plus 12 more.
- **Early stopping** (built into train.py):
  - The run stops once at least 56,250 patches have been seen and val loss has not improved by at least 0.5 % for 3 epochs in a row.
  - The checkpoint with the best val loss is kept (`best.pt`), as for lite2d_3.
- **Command:** `python code/train_lite2d.py lite2d_3_e20.yaml`, with logs in logs/lite2d_3_e20.{log,out}.

## Testing (only when the user asks; once)

- **Test:** eval as for lite2d_3 (test_main, test_snr_slab, Bench-H subset).
- **Comparison with lite2d_3 seed 1234:** paired patch bootstrap (2,000 resamples, 95 % CI), on CBF and ATT RMSE and MAE.
- **Decision rule:**
  - better if the CI upper end is below 0;
  - worse if the CI lower end is above 0;
  - otherwise inconclusive.
- **Caveat:** this is one seed. The 3-seed spread of lite2d_3 (CBF RMSE SD 0.03 on test_main; 0.96 at noise-free) is reported next to the difference. A difference smaller than that spread is not claimed as a training-length effect.

## Results
### Training (2026-12-17 04:28–06:38, GTX 1650)

- **Run:** all 20 epochs, 89,920 fresh patches, exit 0. Total 129.6 min, 6.48 min per epoch; the epochs were slower than lite2d_3's 5.68.
- **Early stopping never triggered.** Once it was allowed (from epoch 13), val loss improved by at least 0.5 % at epochs 13, 15, 17, 18 and 19.
- **Best checkpoint: epoch 19** (val loss −1.054); `best.pt` is that checkpoint. Epoch 20 (−1.057) was only 0.3 % better, below the 0.5 % threshold, so it was not kept as best.

### Validation set (the same set for both runs; not a test result)

| Run | Best epoch | Val loss | Val CBF MAE | Val ATT MAE (s) |
|---|---|---|---|---|
| lite2d_3 (8 epochs) | 8 | −0.779 | 2.600 | 0.0996 |
| lite2d_3_e20 (20 epochs) | 19 | −1.054 | 2.482 | 0.0896 |

These are the validation numbers used to choose the checkpoint, so they are biased in favour of each run's own best epoch. This README does not claim an improvement on them; any claim waits for the single test described above.

Per-epoch values: logs/lite2d_3_e20.log.
