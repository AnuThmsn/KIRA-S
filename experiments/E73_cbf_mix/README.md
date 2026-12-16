# E73 — cbf_mix (CBF head = 2-component Gaussian mixture on log(CBF + 1))
Status: finished, screened on val — **kept** (largest Stage-B effect); test evaluated     Date: 2026-12-16

## Question
Low-SNR CBF posteriors are skewed / bimodal (E70_diag: the gap at SNR 2–5 is excess variance); is one Gaussian on
log(CBF + 1) mis-specified? Does a 2-component mixture head, with the mixture mean in linear space as the point
estimate, close the CBF gap?

## What was changed vs E70b_ref
`abl: {cbf_mix: true}`: component 1 = the original head (mean softplus(log CBF), variance by the delta method incl. the
ATT-variance propagation); component 2 = offset, log-variance and weight from a small head on (h, protocol descriptor)
(+2,627 parameters, initial weight 0.12); loss = mixture NLL on log(CBF + 1) instead of the Gaussian NLL; point estimate
o['cbf'] = Σ_j π_j (exp(m_j + v_j/2) − 1). Everything else as E70b_ref.

## Setup + command
`python experiments/kscode/ks_train.py experiments/E73_cbf_mix`; screen vs E70b_ref (`e7_screen.py`); test
`python experiments/e7code/e7_eval.py E73_cbf_mix --ref E70b_ref` (incl. the A3 output statistics: component-1
exp(log CBF), mixture mean, mixture median).

## Results (val, 200,000 signals, paired vs E70b_ref; STAGE_B_val_screen.md)
73 epochs (early stop), best epoch 53, 32.2 min.
| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE | gap to Bayes CBF RMSE (ref → E73) |
|---|---|---|---|---|---|
| all | **−0.171 [−0.197, −0.147]** | **−0.084 [−0.102, −0.067]** | +0.0002 [−0.0003, +0.0006] | −0.0003 [−0.0005, −0.0001] | +0.643 → +0.432 |
| SNR 2–5 | **−0.229 [−0.270, −0.191]** | **−0.143** | +0.0011 [+0.0001, +0.0019] | +0.0007 | +1.153 → +0.863 |
| SNR 5–10 | **−0.214 [−0.261, −0.168]** | **−0.111** | −0.0009 | −0.0008 | +0.395 → +0.165 |
| SNR 10–20 | **−0.202 [−0.263, −0.150]** | −0.084 | −0.0005 | −0.0007 | +0.330 → +0.079 |
| SNR 20–40 | −0.098 [−0.161, −0.050] | −0.027 | +0.0001 | −0.0006 | +0.227 → +0.084 |
| SNR 40–60 | −0.035 (n.s.) | −0.002 | +0.0003 | −0.0005 | +0.140 → +0.069 |

Closure of the val gap (all): CBF RMSE +33 %, MAE +32 %; ATT RMSE −2 %, MAE +1 %. No metric worse by > 2 % (largest:
ATT RMSE SNR 2–5 +0.3 %). Test results: results.md (evaluated once).

## Conclusion
The single most effective change: a mixture CBF head removes about a third of the val CBF gap to the Bayes optimum
(two thirds or more at SNR 5–20) with ATT unchanged. This supports the brief's hypothesis that one Gaussian on
log(CBF + 1) is mis-specified where the posterior is skewed. Enters E78.

## Notes
How much of the gain is the mixture fit vs the mean-type point estimate is answered by the test-set output statistics
(component-1 exp(log CBF) vs mixture mean vs mixture median) in results.md.

## Test results (evaluated once; results.md)
| Set | CBF RMSE (old KIRA-S3) | CBF MAE (old) | ATT RMSE (old) | ATT MAE (old) |
|---|---|---|---|---|
| test_signal | **5.089** (5.223) | **2.845** (2.905) | 0.2721 (0.2716) | 0.1797 (0.1801) |
| SNR 10 / 20 / 30 / 40 / 50 | 3.535 / 1.892 / 1.281 / 0.966 / 0.791 (3.743 / 1.977 / 1.301 / 0.958 / 0.778) | | | |
| noise-free | 0.130 (0.114) | 0.065 (0.050) | 0.1484 (0.1484) | |
| test_voxels | 5.685 (5.940) | 3.287 (3.422) | 0.2773 (0.2770) | 0.1885 (0.1887) |

Paired vs E70b_ref (= old KIRA-S3) on test_signal: CBF RMSE −0.133 [−0.160, −0.108], MAE −0.060 [−0.078, −0.044];
ATT RMSE +0.0005 [+0.0000, +0.0010], ATT MAE −0.0003 [−0.0006, −0.0001]. Gap closure on test_signal: CBF RMSE 33 %,
MAE 27 % (SNR 2–5: 26 % / 19 %; SNR 5–10: 62 % / 53 %; SNR 10–20: 67 % / 63 %); SNR 40–60 and the SNR 40 / 50 levels
slightly worse (closure −10 % to −41 %, i.e. +0.01 CBF RMSE). Success criterion (CBF RMSE ≤ 5.02, MAE ≤ 2.84, ATT not
worse beyond its CI half-width): **not met** — CBF just short on both, and ATT RMSE +0.0005 exceeds its half-width
(0.00045) by a hair. Output statistics on test (not used for any choice): mixture mean 5.089 / 2.845, mixture median
5.047 / 2.810; component 1 alone is not a usable estimate (15.8 RMSE: the components share the posterior mass).
