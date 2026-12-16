# E78_pld6 — E78 configuration at PLD6 (confirmation, 1 seed)
Status: finished, test-evaluated once — **does not confirm** (CBF worse than the old KIRA-S6 overall)     Date: 2026-12-16

## Question
Does the E78 configuration also close the CBF gap to the Bayes optimum at PLD6 ([0.525 … 3.025] s)?

## What was changed vs E78_combined
`k: 6`. Everything else identical (cbf_mix + pool_feat + sigma_pool + lin_cbf 0.02, band selection, rule v3, seed 4321).
There is no PLD6 counterpart of E70b_ref; the comparison is with the old KIRA-S6 checkpoint (kiras6), which was trained
with the old protocol, so the PLD6 difference mixes the E78 changes with the selection-protocol change.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E78_pld6` (queue e7_stageC); `e7_eval.py E78_pld6 --ref E78_pld6`
(no separate reference row; "old" = kiras6).

## Results
60 epochs (early stop), best epoch 27, 34.3 min; inference 2.27 s per 1M signals.
| Set | CBF RMSE (old) | CBF MAE (old) | Δ CBF RMSE vs old | Δ CBF MAE vs old | ATT RMSE (old) | Δ ATT RMSE vs old |
|---|---|---|---|---|---|---|
| test_signal | 4.332 (4.297) | 2.339 (2.317) | +0.035 [−0.006, +0.080] | **+0.023 [+0.012, +0.033]** | 0.1642 (0.1643) | −0.0001 [−0.0018, +0.0017] |
| — SNR 2–5 | 7.399 (7.279) | 5.109 (4.993) | **+0.120 [+0.016, +0.236]** | **+0.115** | 0.2614 (0.2596) | +0.0018 |
| — SNR 5–10 | 3.699 (3.796) | 2.493 (2.527) | **−0.097 [−0.135, −0.055]** | −0.034 | 0.1587 (0.1619) | −0.0032 |
| — SNR 10–20 | 2.120 (2.139) | 1.322 (1.330) | −0.019 [−0.037, −0.003] | −0.008 | 0.1044 (0.1064) | −0.0020 |
| snr10 / snr20 | 2.916 / 1.566 (2.982 / 1.611) | 1.835 / 0.947 | −0.066 / −0.044 | −0.017 / −0.005 | 0.1291 / 0.0865 | −0.0019 / +0.0003 |
| test_voxels | 4.936 (4.831) | 2.747 (2.715) | **+0.106 [+0.031, +0.183]** | +0.032 | 0.1613 (0.1624) | −0.0011 |

Gap to the PLD6 Bayes optimum on test_signal: CBF RMSE +0.260 (old +0.225 → closure −15 %), CBF MAE +0.134 (−20 %);
ATT RMSE +0.0066 (+1 %), ATT MAE +0.0034 (−2 %). CBF bias at SNR 2–5 +1.09 (old +0.39).

## Conclusion
Not confirmed. At PLD6 the configuration helps CBF at SNR 5–20 (as at PLD3) but is worse at SNR 2–5, with a large positive
bias there, so overall CBF is not better (RMSE n.s., MAE +0.023) and test_voxels is worse (+0.11). ATT is unchanged.
Caveats: one seed (at PLD3 the seed SD of CBF RMSE was 0.07 overall and 0.15 at SNR 2–5), an early best epoch (27),
and no PLD6 reference trained under the same protocol, so the PLD6 result cannot separate the changes from the
selection protocol or the seed. A PLD6 E70b-style reference and more seeds would be needed to settle it.
