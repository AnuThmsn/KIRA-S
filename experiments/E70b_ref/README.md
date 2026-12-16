# E70b_ref — Stage-B reference (kiras3 retrained, rule v3, mid-SNR band RMSE selection)
Status: finished (training); test evaluation in Stage C     Date: 2026-12-16

## Question
Reference for every Stage-B candidate: kiras3 retrained unchanged except for divergence rule v3 and checkpoint selection /
early stopping on val RMSE in z-units (mean of CBF / SD_cbf and ATT / SD_att RMSE in the val SNR bands ~10 [8.5, 11.5)
and ~20 [17, 23.5); ks_train default). Replaces E70_ref (whole-val selection picked under-trained checkpoints; see
E70_ref/README.md, "Selection change").

## What was changed vs kiras3
Selection criterion and divergence rule only; data, seed, schedule, loss, σ̂ floor (1e-4‖y‖), descriptor N = 4, unbounded r as kiras3.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E70b_ref` (queue configs/queues/e7_stageB2.json).

## Results (training)
73 epochs (early stop), best epoch 53, 31.3 min. **Bit-identical to kiras3**: same epochs (73, best 53) and val
predictions identical to the kiras3 checkpoint (max |diff| 0.0 for CBF and ATT on all 200,000 val signals). So the
reference is exactly the old KIRA-S3, and E06's test gaps apply to it (test_signal CBF RMSE 5.223 vs Bayes 4.818, MAE
2.905 vs 2.685; ATT RMSE 0.2716 vs 0.2591). Val (whole set): CBF RMSE 5.397, MAE 3.018; ATT RMSE 0.2847, MAE 0.1882.

## Conclusion
Reference for E71a2–E75. Its test evaluation (Stage C) will reproduce E06's KIRA-S3 row.

## Test evaluation (once, 2026-12-16 06:05; results.md / results.json)
`python experiments/e7code/e7_eval.py E70b_ref --ref E70b_ref`. Identical to the old KIRA-S3 row (the weights are bit-identical):
test_signal CBF RMSE 5.223 [4.925, 5.524], MAE 2.905 [2.792, 3.029]; ATT RMSE 0.2716, MAE 0.1801; snr10 CBF RMSE 3.743;
noise-free 0.114; test_voxels CBF RMSE 5.940 [5.425, 6.460], MAE 3.422. Success criterion not met (by design: this is the reference).
Inference 1.66 s per 1M signals. Ran alongside E78_combined's training (GPU shared).
