# KIRA-S divergence diagnosis (KIRA-S3, original settings, same seeds, 8 epochs eager)

Settings: peak LR 1e-3 (10-epoch warm-up), lambda_s 0.5, re-synthesis at all 12 dense PLDs, no residual clipping.
Raw per-step record: diag_kiras3.npz / .json; log: logs/signal_diag_kiras3.log.

| Epoch | LR (end) | loss mean / max | re-synth mean / max | max resid/σ | max log CBF | CBF NLL max | ATT NLL max | max grad norm (M5_r) | skipped |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1e-4 | 116 / 802 | 230 / 1.6e3 | 362 | 5.4 | 32.6 | 2.09 | 2.3e3 | 0 |
| 2 | 2e-4 | 52.6 / 187 | 106 / 373 | 280 | 5.3 | 1.8 | 0.64 | 958 | 0 |
| 3 | 3e-4 | 46.2 / 955 | 94 / 1.9e3 | 568 | 9.0 | 13.4 | 0.43 | 2.1e5 | 0 |
| 4 | 4e-4 | 1.7e7 / 3.4e10 | 3.5e7 / 6.8e10 | 3.4e6 | 18.3 | 1.2e3 | 0.29 | 1.6e13 | 0 |
| 5 | 5e-4 | 64 / 3.6e4 | 130 / 7.2e4 | 3.7e3 | 10.9 | 0.46 | 0.33 | 6.5e6 | 0 |
| 6 | 6e-4 | 7.9e8 / 1.5e12 | 1.6e9 / 3.1e12 | 2.7e7 | 18.4 | 1.1e3 | 0.33 | 6.9e14 | 2 |
| 7 | 7e-4 | 106 / 8.4e4 | 200 / 1.7e5 | 1.0e4 | 13.1 | 5.8e3 | 0.38 | 2.4e7 | 2 |
| 8 | 8e-4 | 1.1e13 / 2.1e16 | 2.1e13 / 4.2e16 | 5.2e9 | 27.2 | 117 | 0.22 | 1.2e19 | 1 |

Findings
1. The re-synthesis term is what explodes. Even in normal steps it dominates the loss (mean 100-230 vs ~1 for each NLL);
   p99 normalised residual ~200 σ, mostly at dense PLDs before the first acquired PLD (1.525 s for PLD3), where the protocol
   carries no information. Pre-clip gradient norms are ~1e4 at ordinary steps, so after clipping to 1 the update follows the
   re-synthesis gradient almost exclusively.
2. Spikes start at epoch 3 (LR 3e-4): single samples reach log CBF 18-27 (CBF ~1e8-1e11), their residual reaches 1e6-1e9 σ,
   the batch loss 1e10-1e16, and the backward pass overflows to inf (all 5 non-finite steps: loss terms finite, gradients inf).
3. The largest gradients are always in M5_r (the log-additive shape term on sorted u, which adds linearly to log CBF), then
   M5_g, M1 and the trunk. ATT NLL and router CE never spike; CBF NLL spikes only as a consequence of the log-CBF excursions.
4. Anomaly detection on the first failing step found no invalid op (overflow, not NaN-producing arithmetic).
5. ρ ranged [-9.8, 5.6] (low end = σ floor / small-σ̂ N = 1 cases; high end = near-zero signals); expert log-variance down to -8.2.
   Neither is directly implicated, but both are now clamped.

Conclusion: an unbounded, re-synthesis-dominated loss acting through log CBF (M5_r). LR 3e-4 alone would not prevent it
(spikes begin at 3e-4). The applied stabilisers target this path: re-synthesis restricted to acquired PLDs + dense PLDs ≥ the
first acquired PLD, λ_s 0.1, per-sample residuals clipped at 10 σ (bounded loss and zero gradient for runaway samples),
ρ clamped to [-6, 3], expert log-variance to [-7, 2], peak LR 3e-4 with 5-epoch warm-up; the exact NaN guard is kept.
If skipped steps or log-CBF excursions persist, the next candidate is bounding M5_r (e.g. tanh), not applied yet.
