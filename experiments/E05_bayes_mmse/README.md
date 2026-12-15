# E05 — Bayes MMSE reference (analysis, not a trained model)
Status: done (conclusion corrected 2026-12-15, see E05b)     Date: 2026-12-15

## Question
How much room is there to beat the benchmark DNN at all? What is the lowest RMSE any estimator with the DNN's information can reach on this benchmark?

## What was changed
Nothing in existing code. New script `bayes_mmse.py`: exact posterior mean of CBF and ATT under the benchmark's own training distribution (CBF ~ U(0,100), ATT ~ U(0.5,3), SNR uniform over the 12 levels, **SNR not given** — marginalised, as for the DNN) and its exact noise model (X = Mc + Ml, Rician magnitudes). Posterior on a 401 × 251 (CBF × ATT) grid; density of Mc + Ml tabulated by FFT convolution of two Rice densities (step σ/8) for SNR ≤ 100; Gaussian approximation for SNR 200 / 500 / noise-free (σ 0.3). Sanity checks: noise-free signals recovered; SNR-10 repeated draws centred on truth. Run time 6.8 min (GTX 1650; ran while E11 trained, so E11's epoch times around 20:17–20:24 are slightly inflated).

## Results (seed-123 grid; realisation 0 = table protocol)
| SNR | Model | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC |
|---|---|---|---|---|---|---|---|
| 10 | table DNN row | 4.1092 | 3.2233 | 0.9895 | 0.3583 | 0.2333 | 0.8610 |
| 10 | DNN-G | 4.2676 | 3.2983 | 0.9871 | 0.3026 | 0.2105 | 0.9046 |
| 10 | **Bayes MMSE** | 4.2384 | 3.2767 | 0.9873 | 0.3020 | 0.2107 | 0.9054 |
| 15 | table DNN row | 3.2821 | 2.4624 | 0.9936 | 0.3090 | 0.2028 | 0.8987 |
| 15 | DNN-G | 3.5560 | 2.7040 | 0.9911 | 0.2625 | 0.1802 | 0.9293 |
| 15 | **Bayes MMSE** | 3.5601 | 2.7178 | 0.9911 | 0.2617 | 0.1807 | 0.9300 |

20 realisations, paired Bayes − DNN-G: CBF RMSE −0.029 [−0.036, −0.022] (SNR 10), −0.019 [−0.028, −0.010] (SNR 15); ATT RMSE −0.0008 [−0.0012, −0.0004], −0.0006 [−0.0009, −0.0003]. Per-realisation CBF RMSE (20 realisations of the 2,392-point grid): Bayes 4.189–4.305 (mean 4.238, SD 0.035) at SNR 10, 3.459–3.634 (mean 3.572, SD 0.045) at SNR 15; DNN-G 4.210–4.337 and 3.477–3.669. All SNR levels: `results.md`.

## Posterior median (added)
The posterior mean is RMSE-optimal and the posterior median MAE-optimal **averaged over the training distribution**. On the test grid (one SNR, CBF ≥ 10) the median even has lower RMSE (SNR 10: CBF 4.210 vs 4.238; SNR 15: 3.521 vs 3.560, ATT 0.2535 vs 0.2617), so the E05 numbers are the optimum *for estimators trained on the benchmark's mixed-SNR distribution without SNR information*, not a strict floor for this test. Earlier outputs kept as results_v1.*.

## E05b — strict bound for the table protocol (`oracle_protocol.py`, `oracle_protocol.md`)
Bayes estimator that knows the test protocol: SNR fixed at the test level, prior CBF U(10, 100), ATT U(0.5, 3).
| SNR | Estimator | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE | CBF RMSE, 20 realisations |
|---|---|---|---|---|---|---|
| 10 | table DNN row | 4.1092 | 3.2233 | 0.3583 | 0.2333 | – |
| 10 | oracle posterior mean | 4.0578 | 3.1710 | 0.2915 | 0.2003 | 3.949–4.093 |
| 10 | oracle posterior median | 4.0738 | 3.1497 | 0.2957 | 0.1981 | 3.965–4.111 |
| 15 | table DNN row | 3.2821 | 2.4624 | 0.3090 | 0.2028 | – |
| 15 | oracle posterior mean | 3.2934 | 2.4919 | 0.2431 | 0.1656 | 3.267–3.431 |
| 15 | oracle posterior median | 3.3101 | 2.4884 | 0.2462 | 0.1632 | 3.289–3.456 |

## Conclusion (corrected)
- For estimators with the DNN's information and training distribution (no SNR input, trained on the 12-level SNR mix), the optimum is E05: CBF RMSE 4.238 / 3.560, ATT 0.302 / 0.262 at SNR 10 / 15 (posterior mean), and DNN-G is within 0.03 CBF RMSE and 0.001 ATT RMSE of it. Beating DNN-G is possible only by these margins.
- **Correction of the first version:** the table's DNN CBF row is *not* impossible on this benchmark. It lies at the strict protocol-aware bound (E05b: 4.058 / 3.293; 20-realisation ranges 3.95–4.09 and 3.27–3.43). It needs information the mixed-SNR DNN does not use — knowledge of the test SNR (e.g. SNR-specific training) or of the CBF ≥ 10 range. Its ATT (0.358 / 0.309) is far above the bound (0.292 / 0.243), so it is a different model or setup with a different trade-off.
- To reach the table's CBF numbers a model needs the SNR (or σ̂) as input → E07 (needs the user's go-ahead).
