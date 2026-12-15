# E06 — Bayes optimum on KIRA's own signal benchmark (analysis, not a trained model)
Status: done     Date: 2026-12-15

## Question
How far are KIRA-S3 / KIRA-S6 from the best possible estimator on KIRA's own signal benchmark, given the information KIRA-S receives (ybar and σ̂ per PLD, N = 4; SNR not given)? (User, 2026-12-15: needed to know the headroom before Stages 2–3 there.)

## What was changed
Nothing in existing code. New script `bayes_kira.py`: exact posterior on a 601 × 281 grid (CBF 0–150 step 0.25, ATT 0.3–3.8 step 0.0125) with
- prior = 2-D histogram of the 2,000,000 training truths (the truths KIRA-S trained on; test truths are from disjoint phantoms of the same generator);
- likelihood = the KIRA signal noise model: ybar_k ~ N(S_k, σ²/N), (N−1)N σ̂_k²/σ² ~ χ²_{N−1}, one σ per signal, S = plain single-T1 Buxton. The Gaussian form was checked against `sig_common.noisy` (200k draws: bias < 3e-6, variance ratio 0.994–1.006, E[σ̂²] ratio 0.996–1.003);
- σ integrated out analytically over log-uniform SNR 2–60 (the test_signal range): p ∝ A^(−NK/2) [P(NK/2, A/σ_min²) − P(NK/2, A/σ_max²)].
Outputs: posterior mean (RMSE-optimal) and posterior median (MAE-optimal). Sets: first 100,000 signals of test_signal and first 50,000 of each test_snr_signal level 10–50 (noise-free level skipped: σ = 0 is outside the prior). KIRA-S3/6 and MLP-3/6 (best checkpoints, σ̂ floor 0.1 × median as in the reported signal table) scored on identical signals. Run time 82 min (GTX 1650, shared with Stage-1 training).
Calibration check (10k test signals, PLD3): standardised CBF error SD 0.92–0.96 in every SNR band, |z| > 4 for 0.06 %. Per-phantom subsets show shrinkage bias towards the prior mean, as expected of a posterior mean.

## Results (`results.md` has CCC, bias and paired 95 % CIs of every gap)
| PLD | Set | CBF RMSE Bayes | CBF RMSE KIRA-S (gap) | CBF RMSE MLP | CBF MAE Bayes (median) | CBF MAE KIRA-S | ATT RMSE Bayes | ATT RMSE KIRA-S (gap) | ATT MAE Bayes (median) | ATT MAE KIRA-S |
|---|---|---|---|---|---|---|---|---|---|---|
| PLD3 | test_signal | 4.818 | 5.223 (+8 %) | 5.469 | 2.685 | 2.905 | 0.2591 | 0.2716 (+5 %) | 0.1701 | 0.1801 |
| PLD3 | snr10 | 3.466 | 3.743 (+8 %) | 4.683 | 2.322 | 2.440 | 0.2495 | 0.2576 (+3 %) | 0.1740 | 0.1812 |
| PLD3 | snr20 | 1.851 | 1.977 (+7 %) | 3.123 | 1.216 | 1.257 | 0.1998 | 0.2041 (+2 %) | 0.1292 | 0.1334 |
| PLD3 | snr30 | 1.239 | 1.301 (+5 %) | 2.484 | 0.815 | 0.832 | 0.1788 | 0.1833 (+3 %) | 0.1109 | 0.1140 |
| PLD3 | snr40 | 0.924 | 0.958 (+4 %) | 2.213 | 0.615 | 0.620 | 0.1692 | 0.1736 (+3 %) | 0.1014 | 0.1042 |
| PLD3 | snr50 | 0.744 | 0.778 (+5 %) | 2.054 | 0.498 | 0.497 | 0.1640 | 0.1685 (+3 %) | 0.0960 | 0.0987 |
| PLD6 | test_signal | 4.072 | 4.297 (+6 %) | 4.318 | 2.205 | 2.317 | 0.1576 | 0.1643 (+4 %) | 0.0801 | 0.0835 |
| PLD6 | snr10 | 2.762 | 2.982 (+8 %) | 3.054 | 1.775 | 1.852 | 0.1243 | 0.1309 (+5 %) | 0.0659 | 0.0688 |
| PLD6 | snr20 | 1.480 | 1.611 (+9 %) | 1.736 | 0.927 | 0.952 | 0.0829 | 0.0862 (+4 %) | 0.0356 | 0.0365 |
| PLD6 | snr30 | 0.998 | 1.076 (+8 %) | 1.266 | 0.623 | 0.630 | 0.0630 | 0.0670 (+6 %) | 0.0245 | 0.0247 |
| PLD6 | snr40 | 0.750 | 0.798 (+6 %) | 1.083 | 0.475 | 0.475 | 0.0539 | 0.0591 (+10 %) | 0.0194 | 0.0192 |
| PLD6 | snr50 | 0.607 | 0.662 (+9 %) | 0.974 | 0.390 | 0.385 | 0.0502 | 0.0557 (+11 %) | 0.0164 | 0.0159 |

## Conclusion
- On KIRA's benchmark KIRA-S is 4–9 % above the Bayes-optimal CBF RMSE and 2–11 % above the optimal ATT RMSE (PLD3: +8 % CBF, +5 % ATT on test_signal), vs ≤ 1.5 % for the best models on the s7 benchmark. Stage 2/3 effects are therefore measurable here.
- The CBF MAE of KIRA-S is close to the posterior-median optimum at high SNR (PLD3 SNR 50: 0.497 vs 0.498; PLD6 SNR 40–50: equal or marginally below). A marginally negative gap at a fixed SNR level is possible because the Bayes estimator is optimal for the test_signal SNR mix (log-U 2–60), not for each fixed level, and SNR 40–50 lie near the upper edge of its noise prior.
- MLP-3 is far from the optimum at high SNR (CBF RMSE 2.05 vs 0.74 at SNR 50): its error does not fall with SNR, KIRA-S's does.
