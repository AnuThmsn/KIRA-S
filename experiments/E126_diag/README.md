# E126_diag — KIRA-Lite L3 Step A: is the low-SNR CBF bias the noise energy in ‖y‖? (H3; validation only)

## Question
At low SNR the M2 scale s = log‖y‖_W is inflated by noise energy, and KIRA-Lite's CBF head uses s with a fixed
coefficient 1. Does the CBF log-bias follow the predicted inflation, i.e. does it rise with ρ = log(σ̂/‖y‖) and, at fixed
SNR (2–5), with the realised noise energy? (Brief: docs/KIRA-Lite_L3_Prompt.md, Step A.)

## Exact definitions used (checked in the code)
- **Weights W.** M2 in KIRA-Lite (litecode/lite_model.py, `KiraLite.forward`) uses EQUAL weights: W_k = 1 for each
  acquired PLD, so ‖y‖_W² = Σ_k y_k² over the K = 3 PLDs of PLD3.
- **σ̂.** The model input: σ̂_k = SD over the N averages / √N (the SD of the averaged signal, sig_common.noisy), floored
  as in the test evaluation (sig_common.floor_sig with med_frac 0.1). The model pools σ̂_pool² = mean_k σ̂_k², and
  ρ = log(σ̂_pool / ‖y‖) (the model's ν; clamp [−6, 3] inside the model). Hence Σ_k W_k σ̂_k² = K σ̂_pool² = 3 e^{2ρ} ‖y‖².
- **True σ.** Val (data/signal/val, 200k) has N = 4 and σ_pwi = snr_ref / SNR at every PLD, so the true SD of each
  averaged PLD signal is σ = snr_ref / (2 SNR) and Σ_k W_k σ_k² = 3 σ².
- **Formula.** E‖y_obs‖² = ‖y_true‖² + 3 σ² (white noise, equal weights), y_true = physics.buxton(CBF, ATT, PLD3).
  **Predicted log-CBF bias** = ½ log(1 + 3 σ² / ‖y_true‖²).
- **Realised noise energy** = ‖y_obs‖² − ‖y_true‖² (y_obs = the stored ybar, PLD3).

## Setup
- Val 200k, inputs exactly as the test evaluation (σ̂ floor 0.1 × median, descriptor N = 4).
- Models: E120 (L0) seeds 4321 / 1234 / 5678 (E120_lite, E120_lite_s2, E120_lite_s3, best checkpoints), E78 seed 1
  (E78_combined/full_val.npz), Bayes posterior mean (E06 posterior cached in E70_diag/bayes_val_pld3.npz, first 30k val).
- Command: `python experiments/litecode/l3_rho_diag.py` → results.json, tables.md, PNGs (≤ 150 dpi).
1. Bias against ρ: 20 equal-count ρ bins (edges = quantiles of ρ over the val signals with CBF_true ≥ 10). Per bin and
   model: mean log(ĉ / c) (CBF_true ≥ 10; ĉ clipped at 1e-3 before the log, count reported) and mean ĉ − c.
   Bayes uses the same edges (first 30k only).
2. Predicted bias per bin: mean of ½ log(1 + 3 σ² / ‖y_true‖²); also the realised input inflation
   mean log(‖y_obs‖ / ‖y_true‖) per bin.
3. Within val SNR 2–5 (CBF_true ≥ 10): bias against the realised noise energy (20 equal-count bins), and the same
   against the relative noise energy (‖y_obs‖² − ‖y_true‖²) / ‖y_true‖².

## Decision rule (written before computing anything)
**H3 is supported** if BOTH hold:
1. For KIRA-Lite, the per-bin mean log-bias (3-seed mean of the per-bin means of the three E120 seeds) rises with ρ:
   Spearman correlation across the 20 ρ bins ≥ 0.8. (Per-seed values are reported, not part of the rule.)
2. Within val SNR 2–5 (CBF_true ≥ 10), the per-signal KIRA-Lite log-bias (mean over the three seeds of log(ĉ / c))
   correlates positively with the realised noise energy ‖y_obs‖² − ‖y_true‖²: Spearman correlation with a 95 %
   bootstrap CI (2,000 resamples of signals, seed 0) entirely above 0.

**Share of the SNR 2–5 bias accounted for** (reported, not part of the rule): mean predicted log-bias / mean observed
KIRA-Lite log-bias within SNR 2–5, CBF_true ≥ 10; and in CBF units, mean c (√(1 + 3σ²/‖y_true‖²) − 1) / mean (ĉ − c),
for CBF_true ≥ 10 and for all CBF.

## Results
Full tables: tables.md; data: results.json; figures: bias_vs_rho.png, snr2_5_bias_vs_noise_energy.png (val only).

**Rule (1) fails.** L0's per-bin mean log(ĉ/c) (3-seed mean) does not rise monotonically with ρ: Spearman across the 20 ρ
bins **+0.329** (seeds +0.253 / +0.368 / +0.054; E78 −0.060; Bayes +0.417), threshold 0.8. The log-bias stays within ±0.003 up
to ρ ≈ −3, rises to +0.013 at ρ ≈ −1.7 (SNR ≈ 4.6) and falls to **−0.068** in the highest-ρ bin (SNR ≈ 3.8); Bayes follows
almost the same curve (+0.017 at −1.9, −0.075 in the last bin), E78 goes lower (−0.167). The predicted noise-energy inflation
½log(1 + 3σ²/‖y_true‖²) rises to +0.29 in the last bin; none of the estimators follows it there (prior shrinkage dominates).

**Rule (2) holds but does not discriminate.** At val SNR 2–5 (CBF_true ≥ 10) the per-signal L0 log-bias correlates with the
realised noise energy: Spearman **+0.655 [+0.651, +0.659]**; but the Bayes posterior mean, which is almost unbiased there,
correlates just as strongly (+0.637; E78 +0.673): any estimator responds to the noise that is in the data.

**Share of the SNR 2–5 bias.** CBF_true ≥ 10: predicted log-bias +0.088 (realised input inflation +0.046) against the observed
L0 log-bias +0.045 (Bayes +0.011, E78 +0.002), so the prediction is 2.0 × the observed log-bias (share 1.97); in CBF units the
predicted +2.68 is 1.50 × L0's +1.79 (Bayes +0.07, E78 +0.28). All CBF: predicted +2.86 vs L0 +1.98 (share 1.45). The
noise-energy curve therefore over-predicts the bias rather than explaining part of it, and it predicts the same bias for
Bayes and E78, which have almost none.

| ρ bin (mean ρ / SNR) | predicted log-bias | L0 log-bias | Bayes log-bias | L0 CBF bias | E78 CBF bias | Bayes CBF bias |
|---|---|---|---|---|---|---|
| 1 (−5.23 / 45) | +0.0001 | +0.0019 | +0.0001 | +0.11 | +0.05 | +0.01 |
| 10 (−3.15 / 13.7) | +0.0036 | −0.0021 | +0.0022 | +0.04 | +0.21 | +0.00 |
| 15 (−2.29 / 6.6) | +0.0203 | +0.0097 | +0.0101 | +0.82 | +0.42 | +0.22 |
| 17 (−1.92 / 5.1) | +0.0405 | +0.0112 | +0.0171 | +0.93 | +0.01 | +0.18 |
| 18 (−1.70 / 4.6) | +0.0631 | +0.0134 | +0.0117 | +0.97 | −0.37 | +0.00 |
| 19 (−1.40 / 4.1) | +0.1103 | +0.0065 | −0.0019 | +0.69 | −1.21 | −0.68 |
| 20 (−0.77 / 3.8) | +0.2941 | −0.0684 | −0.0751 | −0.82 | −3.39 | −2.10 |

## Conclusion
**H3 is not supported** (rule 1 fails: Spearman +0.33 < 0.8). KIRA-Lite already removes the noise-energy inflation of s about as
well as the Bayes posterior does on the log scale: its mean log-bias against ρ is close to Bayes's in every bin. Its excess
CBF bias at SNR 2–5 (+1.8 vs Bayes +0.1 at CBF ≥ 10) is not a shift of log CBF but comes from the spread / skew of its
log-scale errors (a mean on the CBF scale over a wider log-error distribution, plus the exp(m + v/2) mixture mean seen in
E122_diag). By the brief, **E126 (noise-corrected scale s\*) is not trained**: replacing s by s\* would shift log CBF by a fixed
function of ρ that the trained network already compensates.

## Notes
Val only; no test data and no training. E120 / E78 numbers are not changed.
