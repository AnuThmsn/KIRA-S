# E70_diag — where KIRA-S's gap to the Bayes optimum is (Stage A of the CBF-gap job)
Status: done (no training)     Date: 2026-12-16

## Question
KIRA-S3 sits +8 % CBF RMSE / +5 % ATT RMSE above the Bayes optimum on test_signal (E06). Where is that gap (SNR, ATT band,
CBF range), is it bias or variance, and what do the noise input, the output statistic and the calibration suggest?

## What was done
No retraining; existing kiras3 / kiras6 checkpoints, inputs as the reported signal table and E06 (σ̂ floors 1e-4‖y‖ and
0.1 × median). Test signals = E06's first 100,000 of test_signal with E06's posterior mean / median.
- A0: Bayes optimum (E06 method) on the first 30,000 val signals, PLD3 and PLD6 → `bayes_val_pld{3,6}.npz` (for Stage-B val screens).
- A1: gap per SNR bin / ATT band / CBF range; MSE split into conditional bias² and within-cell variance (cells: CBF 5 ×
  ATT 0.25 s × SNR bin, bias² corrected for cell size); share of the total CBF MSE gap per SNR bin.
- A2: σ̂ input (a) per PLD (current), (b) pooled √(mean_k σ̂_k²), (c) oracle true σ = snr_ref / SNR / √4; SD of s − s_true.
- A3: exp(log CBF) vs the log-normal mean exp(m + v/2) − 1, against the Bayes mean / median.
- A4: SD of the standardised errors and 90 % coverage per SNR bin.

Command: `python experiments/E70_diag/diag.py` (≈ 6 min; A0 ≈ 6 min more on first run). Full tables: `results.md` / `results.json`.
Noise-model check: mean σ̂² / σ² = 0.9996 (the noise model used for σ_true is right).

## Results (PLD3 unless stated)
**A1 — the CBF gap lives at low SNR and is excess variance.**
| SNR bin | n | CBF RMSE (Bayes) | gap RMSE | gap MAE | share of the CBF MSE gap |
|---|---|---|---|---|---|
| 2–5 | 26,959 | 8.80 (8.08) | +0.72 [+0.47, +0.97] | +0.63 | **82 %** |
| 5–10 | 20,391 | 4.67 (4.40) | +0.27 | +0.13 | 11 % |
| 10–20 | 20,223 | 2.69 (2.46) | +0.23 | +0.09 | 6 % |
| 20–40 | 20,446 | 1.40 (1.33) | +0.08 | +0.02 | 1 % |
| 40–60 | 11,981 | 0.78 (0.75) | +0.03 | −0.00 | 0 % |

Overall the MSE gap (+4.2) = conditional bias² −2.6 + variance +6.8: KIRA-S is *less* biased than the posterior mean
but noisier — the Bayes estimator shrinks low-SNR estimates harder towards the prior. Consistent with that, KIRA-S beats
the posterior mean for CBF > 60 (−0.55 RMSE) and loses for CBF 20–60 (+0.76). ATT gap also concentrated at SNR 2–5
(+0.025 of +0.013 overall) and band C. PLD6 (KIRA-S6): same picture, 71 % of the CBF MSE gap at SNR 2–5.

**A2 — the noise estimate matters, mainly through the SNR information (ρ), not through s.**
| σ input | CBF RMSE all | Δ vs (a) [CI] | CBF RMSE SNR 2–5 | Δ vs (a) | ATT RMSE all | SD(s − s_true) all / 2–5 / 40–60 |
|---|---|---|---|---|---|---|
| (a) per PLD | 5.223 | – | 8.802 | – | 0.2716 | 0.239 / 0.344 / 0.148 |
| (b) pooled | 5.208 | −0.015 [−0.045, +0.015] | 8.727 | −0.075 [−0.173, +0.007] | 0.2711 | 0.180 / 0.292 / 0.044 |
| (c) oracle σ | 5.090 | **−0.132 [−0.177, −0.088]** | 8.487 | **−0.315 [−0.441, −0.200]** | 0.2683 | 0.180 / 0.292 / 0.044 |

The per-PLD 1/σ̂² weights add a lot of noise to s (SD 0.148 vs 0.044 at SNR 40–60), but the network compensates
through g and r, so (b) without retraining gains nothing overall (it helps at SNR 2–5 and hurts at 5–20, where the
network was trained on per-PLD weights). (b) and (c) give the same s, so the whole oracle gain (one third of the CBF RMSE
gap, and ATT −0.0034) comes from knowing the noise level exactly: σ̂_k has only 3 degrees of freedom per PLD. PLD6:
pooled ±0, oracle −0.030 [−0.051, −0.010].

**A3 — output statistic.** The log-normal mean is worse overall (RMSE +0.215, MAE +0.090) because it is much worse at
SNR 2–5 (+0.52), but better at every SNR ≥ 5 (−0.08 at 5–10 … −0.01 at 40–60). The median-type exp(log CBF) is the
better single choice; an SNR-dependent statistic is not worth a candidate (the gain above SNR 5 is small).

**A4 — calibration** is close to nominal (SD z ATT 1.02, CBF 0.97; 90 % coverage 0.91 / 0.91). At SNR 2–5 the CBF
errors have mean z +0.18 (log CBF too high relative to the predicted spread); at SNR 40–60 the variances are too large
(SD z 0.85–0.86, coverage 0.95). No sign of a badly mis-specified NLL.

## Conclusion
The CBF gap is a low-SNR variance problem: 82 % of it is at SNR 2–5, where the network shrinks less than the Bayes
estimator. The clearest lever is a better noise-level estimate: with the exact σ the gap shrinks by a third without
retraining, and the gain comes from ρ (SNR information), not from the M2 weights. So E71a (pooled σ̂, trained) and E71c
(explicit pooled-noise scalar into g and the router) are the most promising Stage-B candidates; E71b (equal M2 weights
only) addresses s, which A2 suggests matters less. A3 argues against switching the output statistic; A4 does not
suggest a broken NLL, though E73 (mixture) could still help where the low-SNR posterior is skewed.

## Notes
- MAE gaps are vs the posterior median, RMSE gaps vs the posterior mean (as E06).
- The bias²/variance split depends on the cell size; with ~50 signals per cell the corrected bias² is still slightly noisy.
