# E128_rho_calib — KIRA-Lite L3 Step B: post-hoc ρ-calibration of L0's CBF (no retraining)

## Question
Can a fixed correction of log CBF as a function of ρ only, fitted on validation, remove L0's low-SNR CBF bias without
hurting higher SNR? (Brief: docs/KIRA-Lite_L3_Prompt.md, Step B.) This is **post-hoc calibration** of the existing E120
checkpoints, not a new model.

## What is changed
ĉ' = ĉ · exp(f(ρ)), with ρ = the model's own ν = log(σ̂_pool / ‖y‖) (clamped [−6, 3] as inside the model). ATT and
every other output are untouched. f is fitted separately for each E120 seed (its own val predictions).
- **Method (fixed now):** cubic least-squares spline (scipy.interpolate.LSQUnivariateSpline, k = 3) with 6 interior knots
  at the ρ quantiles 1/7 … 6/7 of the fit data (8 knots including the two boundary knots).
- **Fit data:** first half of val (signals 0–99,999), CBF_true ≥ 5; target log CBF_true − log ĉ (ĉ clipped at 1e-3).
- **Outside the fit range [ρ_lo, ρ_hi]:** above ρ_hi f = f(ρ_hi); below ρ_lo f(ρ) = f(ρ_lo) · exp(2 (ρ − ρ_lo)) (the noise
  energy term vanishes as e^{2ρ}, so the correction fades for (near) noise-free inputs).
- **Scale test:** scaling (y, σ̂) by c leaves ρ unchanged, so the corrected CBF scales exactly with c. Checked on 10,000
  val signals for c = 3.7, 0.21, 40: max |ĉ'(c·y) / (c ĉ'(y)) − 1| for the corrected and the uncorrected model (float32);
  pass if the corrected error is ≤ the uncorrected error + 1e-6.

## Setup
`python experiments/litecode/l3_rho_calib.py` → results.json / tables.md (val second half: signals 100,000–199,999).

## Decision rule (written before any fit or result)
Judged on the **second half** of val, per val SNR bin (2–5, 5–10, 10–20, 20–40, 40–60), paired 95 % block-bootstrap CIs
(e7lib.paired) of corrected − uncorrected. The correction is **kept** only if, **for each of the three E120 seeds**:
1. CBF RMSE at SNR 2–5 is better, CI entirely below 0;
2. no bin above SNR 5 is worse beyond its CI (no CI entirely above 0);
3. ATT is untouched (identical arrays; true by construction, checked).
If kept: test it once on the three E120 seeds as **"L0 + ρ-calibration"** (E78 protocol), reported next to E78 and
labelled post-hoc calibration.

## Results
Tables: tables.md; data and the fitted splines: results.json; curves: rho_calib.png. Val second half (100,000 signals),
corrected − uncorrected CBF RMSE, paired 95 % CIs:

| seed | all | SNR 2–5 | 5–10 | 10–20 | 20–40 | 40–60 | SNR 2–5 bias uncal → cal |
|---|---|---|---|---|---|---|---|
| s1 | +0.018 [+0.006, +0.029] | **+0.036 [+0.011, +0.060]** | +0.008 [−0.006, +0.020] | +0.001 | −0.001 | −0.004 | +2.44 → +2.40 |
| s2 | +0.078 [+0.058, +0.100] | **+0.178 [+0.131, +0.224]** | −0.013 [−0.038, +0.003] | −0.008 | −0.002 | −0.000 | +2.09 → +2.39 |
| s3 | +0.077 [+0.058, +0.097] | **+0.172 [+0.130, +0.210]** | −0.003 [−0.019, +0.009] | −0.008 | **−0.006 [−0.008, −0.004]** | **−0.007 [−0.011, −0.004]** | +2.15 → +2.40 |

ATT identical (all seeds, all bins). Scale test passed: max |ĉ'(c·y)/(c ĉ'(y)) − 1| ≤ 1.7e-6 for c = 3.7 / 0.21 / 40, the
same as without the correction (float32 rounding).

## Conclusion
**Not kept** for any seed: rule (1) fails, SNR 2–5 CBF RMSE gets worse (+0.04 to +0.18), so there is no test evaluation of
"L0 + ρ-calibration". Fitting the mean log error against ρ pushes log CBF up in the highest-ρ bins (where L0's mean log
error is negative, like Bayes's: Step A), which raises CBF where the errors are largest. This agrees with Step A: L0's
SNR 2–5 excess is not a ρ-dependent shift of log CBF, so a ρ-only correction cannot remove it. Small gains at SNR 20–60
(−0.006 / −0.007 for s3) do not change the decision.
