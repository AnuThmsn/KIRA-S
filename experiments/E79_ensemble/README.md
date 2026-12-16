# E79 — ensemble (3 seeds of E78_combined)
Status: test-evaluated once — success criterion **not met** (CBF RMSE 5.026 vs ≤ 5.02)     Date: 2026-12-16

## Question
Does averaging three seeds of the E78 configuration remove enough variance to close the rest of the CBF gap?

## What was changed vs E78_combined
No training of its own: `ensemble: [E78_combined, E78_s2, E78_s3]` (seeds 4321, 1234, 5678); CBF averaged on the linear
scale (each member's mixture mean), ATT averaged (`e7lib.predictor`).

## Setup + command
`python experiments/e7code/e7_eval.py E79_ensemble --ref E70b_ref` (results.md / results.json).

## Results
247,839 params in total, 93.3 min training in total (27.6 + 28.0 + 37.6), inference 5.40 s per 1M signals.
| | test_signal CBF RMSE | CBF MAE | CBF bias | ATT RMSE | ATT MAE | test_voxels CBF RMSE |
|---|---|---|---|---|---|---|
| E70b_ref | 5.223 | 2.905 | +0.173 | 0.2716 | 0.1801 | 5.940 |
| **E79 ensemble** | **5.026** [4.713, 5.341] | **2.812** [2.707, 2.931] | +0.251 | 0.2717 | 0.1798 | 5.602 |
| single seeds (mean ± SD) | 5.045 ± 0.069 | 2.821 ± 0.038 | +0.11 / +0.52 / +0.12 | 0.2719 ± 0.0008 | 0.1800 ± 0.0003 | 5.625 ± 0.092 |

Δ vs E70b_ref (test_signal): CBF RMSE −0.197 [−0.227, −0.166], MAE −0.093 [−0.108, −0.079]; ATT RMSE +0.0001 [−0.0002,
+0.0003], MAE −0.0002 [−0.0004, −0.0001] (ATT not worse). Gap to Bayes: CBF RMSE +0.208 (49 % closed), MAE +0.127 (42 %);
ATT RMSE +0.0126 (−1 %), MAE +0.0097 (+2 %). SNR 2–5: CBF RMSE −0.338, ATT RMSE +0.0009. test_voxels CBF RMSE −0.337 [−0.405, −0.266].

## Conclusion
The ensemble is about as good as the average seed, not better: CBF RMSE 5.026 (criterion ≤ 5.02 missed by 0.006), MAE
2.812 (met). ATT is not worse here, unlike E78_combined alone, so the ensemble meets the ATT part. Averaging does not help
CBF because the seeds differ mainly in a shared-direction bias (seed 2: +0.52), which averaging keeps, rather than in
independent per-signal noise; the residual gap is not member variance.
