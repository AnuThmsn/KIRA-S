# PLD3 choice (pre-registered, frozen)

Chosen 3-PLD set: **[1.525, 2.025, 3.025] s** (lowest mean score). Frozen in `configs/physics.yaml`.

## Procedure
- 10,000 single-voxel draws from the section 4d prior, approximated per voxel:
  - ATT bands A/B/C sampled at 40/40/20 %, uniform within each band over 0.3–3.8 s;
  - tissue GM/WM 50/50;
  - CBF uniform 40–90 (GM) or 15–35 (WM), times a ±15 % texture factor.
- Fisher information of (CBF, ATT) under Gaussian noise with equal σ per PLD:
  - σ set by SNR 10, defined as mean GM ΔM/M0 at 1.525 s (5.980e-03) / σ of one PWI;
  - N = 4 averages per PLD.
- score = CRLB(ATT)/3.5² + CRLB(CBF)/150², averaged over the draws.

**Regularisation (a necessary deviation).** Every 3-subset starts at or after 1.525 s.
With the single-T1 model, ∂ΔM/∂ATT = 0 whenever ATT ≤ w₁ (section 1c), so the Fisher matrix is
singular there and the plain mean CRLB is infinite for all four subsets. To make the scores finite
and comparable, the prior's information diag(12/150², 12/3.5²) is added to the Fisher matrix
(a Bayesian CRLB, using the variance of a uniform prior over each range). An unidentifiable
parameter then scores at most its prior variance. The unregularised quantities are listed too.

## Scores
| Subset (s) | Score (SNR 10) | mean SD ATT (s) | mean SD CBF | draws with ATT identifiable (w1 < ATT < wK + tau) | median unregularised SD ATT where identifiable (s) |
|---|---|---|---|---|---|
| [1.525, 2.025, 2.525] | 0.03882 | 0.511 | 5.19 | 59.6 % | 0.145 |
| [1.525, 2.025, 3.025] **(chosen)** | 0.03690 | 0.504 | 4.24 | 59.6 % | 0.140 |
| [1.525, 2.525, 3.025] | 0.03921 | 0.519 | 4.68 | 59.6 % | 0.145 |
| [2.025, 2.525, 3.025] | 0.05400 | 0.692 | 4.23 | 39.4 % | 0.181 |

Score by SNR (regularised):

| Subset | SNR 3 | SNR 5 | SNR 10 | SNR 15 | SNR 20 | SNR 30 |
|---|---|---|---|---|---|---|
| [1.525, 2.025, 2.525] | 0.05448 | 0.04606 | 0.03882 | 0.03641 | 0.03534 | 0.03447 |
| [1.525, 2.025, 3.025] | 0.05225 | 0.04328 | 0.03690 | 0.03524 | 0.03459 | 0.03409 |
| [1.525, 2.525, 3.025] | 0.05244 | 0.04479 | 0.03921 | 0.03716 | 0.03606 | 0.03496 |
| [2.025, 2.525, 3.025] | 0.06684 | 0.05977 | 0.05400 | 0.05227 | 0.05154 | 0.05097 |

Same subset chosen at every SNR level: **True**.

PLD6 = [0.525, 1.025, 1.525, 2.025, 2.525, 3.025] s. Both protocols use the same number of
averages per PLD, so the 3-PLD scan takes half the time of the 6-PLD scan.
