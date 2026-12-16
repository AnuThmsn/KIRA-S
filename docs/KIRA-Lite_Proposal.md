# KIRA-Lite — proposed lightweight signal model (user, 2026-12-16)

## Benchmark reality (s7 table protocol, realisation 0)
H-DELM CBF RMSE 4.036 / 3.256 (SNR 10/15) is below the SNR-known Bayes bound (E05b 4.058 / 3.293) → not beatable on CBF RMSE/CCC on these test signals; CBF MAE bound 3.150 / 2.488 vs H-DELM 3.161 / 2.438. ATT bound 0.292 / 0.243 vs H-DELM 0.358 / 0.309 → ATT clearly beatable.
Realistic claim: beat H-DELM on all ATT metrics, match CBF within the bound, beat DNN-G at a fraction of its size. Verify how the H-DELM row was produced before using it in the thesis.

## Evidence used
Keep: M2 scale–shape split + noise input (KIRA-S vs MLP at SNR 50: 0.78 vs 2.05 CBF RMSE), 2-component mixture CBF head (E73, 1/3 of gap), pooled σ̂ + noise scalar (E71a2/E71c), β-NLL (E80/E81 val: 17–34 % of E78's remaining gap), val-RMSE checkpoint selection, training SNR matched to use.
Shrink: width (E74 no gain), data (E75/E12a no gain). E78 params: M1 20.3k, trunk 36.1k, experts 12.9k, g 8.2k, heads ~5k.

## Architecture (~20–25k params, to be counted)
- M2 split (0): s, u, ρ from pooled σ̂ (or known σ).
- Token encoder (~6k): [u, ρ, γ(τ+w), γ(w)] with 4 Fourier pairs, d = 24, 1 attention layer, mean+max pool.
- Trunk (~11k): 2 residual blocks, width 48, FiLM on noise level.
- ATT head (~2k): 3-component mixture density head, weights supervised by regime CE (replaces router + 3 experts).
- CBF head (~2.5k): log CBF = s − g + r, 2-component mixture on g; scale equivariance kept.
- Aux SNR head (training only, ~0.1k).

## Losses / training
β-NLL (β 0.5–1, val-chosen) on both heads; regime CE 0.2; aux log σ loss 0.1; optional Bayes-teacher distillation (fixed-noise subset).
Outputs: posterior mean (RMSE), median (MAE), conformal 90 % intervals, identifiability flag.
SNR distribution matched to use; mid-SNR val-RMSE selection; 3 seeds per conclusion.
Candidates: grid-posterior CBF head, CRPS loss, set encoder over raw averages (real data).

## Status
Proven: split, noise input, mixture CBF head, pooled noise, β-NLL (val), RMSE selection, width/data don't help.
Untested: 1 attention layer / d 24 / 2 blocks; merged ATT mixture head; noise FiLM; aux SNR loss; distillation.

## Success targets
KIRA benchmark PLD3: CBF RMSE ≤ 5.05 (E78 3-seed level), ATT not worse, ≤ 25k params; stretch ≤ 4.95 (~70 % of gap to 4.818).
s7 + SNR input: ATT better than H-DELM on all metrics; CBF within 2 % of the SNR-known bound.

Note (Claude): where this proposal and docs/KIRA-Lite_Urgent_Prompt.md differ, the urgent brief's specifics are used for
E120/E121 (β = 1.0 fixed; conformal intervals not required; raw-variance 90 % coverage reported). The posterior median
(for MAE) and the identifiability flag are reported as extra outputs.
