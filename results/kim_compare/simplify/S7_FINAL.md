# Amendment 7 item 4: KIRA-NB-min vs KIRA-NB (validation only, 3-seed means, S3 budget)

## Decision

Margins: CBF ±0.0476 (2 × seed SD 0.0281, 1 % 0.0476); ATT ±0.00173 s (2 × seed SD 0.00114, 1 % 0.00173).

| Candidate | params | val CBF RMSE | Δ CBF [95 % CI] | val ATT RMSE | Δ ATT [95 % CI] | Decision |
|---|---|---|---|---|---|---|
| KIRA-NB-min vs KIRA-NB (3 seeds) | 33772 | 4.756 | +0.000 [-0.009, +0.011] | 0.17293 | -0.00014 [-0.00051, +0.00019] | **ACCEPTED** |

Supporting rows (Δ RMSE vs baseline; not deciding), CBF / ATT:

| Candidate | val_snr noise_free | val_snr 3 | val_snr 5 | val_snr 10 | val_snr 15 | val_snr 20 | val_snr 30 | val bandA | val bandB | val bandC | val_shift | val_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KIRA-NB-min vs KIRA-NB (3 seeds) | -0.043 / +0.0001 | -0.016 / -0.0014 | -0.010 / -0.0010 | -0.002 / -0.0005 | -0.006 / -0.0003 | -0.010 / -0.0003 | -0.018 / -0.0005 | +0.011 / +0.0005 | -0.006 / -0.0011 | +0.002 / -0.0004 | +0.111 / +0.0021 | -0.021 / -0.0005 |

**Primary model: KIRA-NB-min** (KIRA-NB reported as the full model)
