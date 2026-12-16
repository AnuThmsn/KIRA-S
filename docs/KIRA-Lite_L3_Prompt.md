# KIRA-Lite L3: test the noise-energy bias, fix it in the architecture, and build the semi-analytic hybrid

(Brief received 2026-12-16 ~13:15, saved verbatim.)

**Priority and timing**
- Do not stop, slow down or reorder anything already running, except where step C says so.
- The L2 queue (E123 → E122 → E124, then E125 and seeds if earned) keeps its rules.
- Steps A, B and D1 need no training. Run them now, alongside the L2 queue, but only if they slow L2 epochs by less than 20%; otherwise wait for a gap between runs.
- When everything here is done, stop and ask me before doing anything else.

**Rules (same as before)**
- Everything stays on D: under `s8 work`; never write to C:.
- New files only, in `experiments/litecode/`, and one `experiments/E12x_*` folder with a README.md per run. Don't edit or overwrite any existing file or result.
- Validation only, until the single test evaluation of each trained or final model (E78 protocol, `e7_eval`).
- Write each decision rule into the README **before** looking at the result it decides.
- Push `signal-experiments` after each part. Never merge to main. No 2D work.

## Hypothesis (H3)
At low SNR the signal norm is inflated by noise energy. For white noise of SD σ_k at PLD k:

  E‖y_obs‖_W² = ‖y_true‖_W² + Σ_k W_k σ_k²

Here use the same weights W as M2's ‖·‖_W, and the same σ̂ definition as the model input, i.e. the SD of the averaged signal. Check both in the code and write the exact formula you use in the README.

The CBF head uses s = log‖y‖_W with a fixed coefficient of 1, so this inflation goes straight into CBF. The network can only undo it through ρ = log(σ̂/‖y‖), and a small model does so imperfectly. Evidence so far:
- At test SNR 2–5, every KIRA model overestimates CBF: old KIRA-S3 +1.2, E78 +1.0, KIRA-Lite +2.1. Bayes overestimates by only +0.2.
- KIRA-Lite slightly underestimates at SNR 5–20 (−0.2 to −0.4), which fits an imprecise learned correction that overshoots.

The predicted bias in log CBF is ½·log(1 + Σ W_k σ_k² / ‖y_true‖_W²).

## Step A: check H3 on existing checkpoints (validation only, no training)
Run on the full val set (200k), with inputs exactly as in the test evaluation. Models: E120 (all 3 seeds), E78 (seed 1) and the Bayes posterior mean (cached E06 posterior, first 30k val).

1. **Bias against ρ.** Bin by ρ (about 20 equal-count bins). For each bin and model, give the mean of log(CBF_hat / CBF_true), using only CBF_true ≥ 10, and the bias in CBF units.
2. **Predicted bias.** Overlay the predicted ½·log(1 + Σ W_k σ_k² / ‖y_true‖_W²) per bin, computed from the noise-free y and the true σ.
3. **Spread at fixed SNR.** Within the SNR 2–5 bin, show the same bias against the actual noise energy, i.e. against ‖y_obs‖_W² − ‖y_true‖_W². This separates the effect from SNR itself.
4. **Save the figures** as PNGs in `experiments/E126_diag/`.

Decision rule (write it before computing): **H3 is supported** if both hold:
- For KIRA-Lite, the log-bias rises with ρ, with a Spearman correlation across bins of at least 0.8.
- At SNR 2–5, it correlates positively with the realised noise energy (95% bootstrap CI above 0).

Report H3 as supported or not, and how much of KIRA-Lite's SNR 2–5 bias the predicted curve accounts for.

## Step B: correct the bias after training (no retraining)
Fit a correction of log CBF as a function of ρ only, on the **first half** of val:
- method: isotonic regression, or a cubic spline with at most 8 knots;
- target: log CBF_true − log CBF_hat;
- use only CBF_true ≥ 5.

Apply it to E120, all three seeds. Because it depends only on ρ, the exact CBF scaling is kept; check this with the scale test.

Judge it on the **second half** of val, per SNR bin: CBF RMSE and bias, with paired CIs against the uncorrected model.

Decision rule (write it first): the correction is kept if all three hold:
- SNR 2–5 RMSE is better, with the CI entirely below 0;
- no bin above SNR 5 is worse beyond its CI;
- ATT is untouched (it is, by construction).

If kept, test it once on the three E120 seeds, as **"L0 + ρ-calibration"**: the same checkpoints plus a fixed function fitted on val. Report it next to E78. Clearly label it as post-hoc calibration, not a new model.

## Step C: fix it in the architecture, E126 (one run, train only if Step A supports H3)
Same as L0 (E120 recipe, seed 4321, 24,861 parameters), except that the CBF head's scale term uses the noise-corrected scale:

  s* = ½·log(max(‖y‖_W² − Σ W_k σ̂_k², ε·‖y‖_W²))

- Choose ε before training (suggested 0.05) and fix it in the config.
- In the log CBF formula, s* replaces s. All other inputs stay as they are: u, ρ and the token encoder are unchanged.
- s* is exactly scale-equivariant when y and σ̂ are scaled together. Add this to the unit tests; they must pass exactly.
- **If E123 is kept**, train E126 with E123's point loss included as well (λ 0.2, κ 3101.66, δ 1), and use E123 as the reference instead of L0.

Queueing:
- E126 goes into the L2 queue **right after E123's test evaluation, before E122**. This is the only reordering allowed.
- If Step A does not support H3, don't train E126; say so and why.

Decision rule: the same three-part validation rule as L2, against L0 (or against E123, as above). Test once, whether kept or not.

## Step D: semi-analytic Bayes and the hybrid model
Background: given ATT, the Buxton signal is linear in CBF (y = CBF · k(ATT), with M0, α, λ and T1b inside k). With Gaussian noise, the likelihood is then Gaussian in CBF:
- mean ĉ(ATT) = ⟨y, k⟩_Σ / ⟨k, k⟩_Σ
- variance 1 / ⟨k, k⟩_Σ, with Σ = diag(σ̂²).

**D1: semi-analytic Bayes (no training; run now, alongside L2).**
- Compute the posterior over (CBF, ATT) with the 2D integral reduced to a 1D ATT grid, using the same prior as E06.
- For each ATT node, integrate the Gaussian CBF likelihood against the CBF prior analytically or semi-analytically. For example, if the prior is a histogram, sum erf terms over its bins. Integrate ATT on a grid at least as fine as E06's.
- Output the posterior mean, median and SD for CBF and ATT.

Check against E06 on the 20k val subset:
- posterior-mean RMSE must agree with E06 to within 0.5% for CBF and ATT;
- report the largest difference on any single signal.

Report the speed on the GPU in s per 1M signals, next to KIRA-Lite's 1.15 s and E06's time per signal.

If it matches, test it once on test_signal and the SNR levels, as **"semi-analytic Bayes (SA-Bayes)"**. It should reproduce E06's numbers; it is a fast version of the same method, not a new estimator. Report it in the summary as a deployable classical baseline.

**D2: hybrid KIRA (one training run, E127; after the L2 queue finishes, or earlier if the GPU is free).**
- **Network:** KIRA-Lite's encoder, FiLM, trunk and ATT head, unchanged. The ATT head already gives a 3-component Gaussian mixture p(ATT | y). Remove the CBF head: g, r and the CBF mixture.
- **CBF:** E[CBF | y] = ∫ E[CBF | y, ATT] · p(ATT | y) dATT. Compute it on a fixed ATT quadrature (for example 64 nodes over the mixture's range), with E[CBF | y, ATT] from D1's analytic conditional (Gaussian likelihood times the training CBF prior). Report the CBF variance by the law of total variance.
- **Loss:** the same ATT loss as L0, plus a CBF loss on the hybrid estimate. Use either the scale-equivariant point loss of E123, or a NLL of a Gaussian with the hybrid mean and variance. Pick one before training and fix it in the config.
- **Scale behaviour:** CBF scaling becomes approximate wherever the CBF prior matters. Report the error from the unit test.
- **Parameters:** state the new count. It should be about 22.5k with the CBF head gone.

Decision rules (write them before training):
- **E127 is kept over L0** under the same three-part validation rule. Test it once, whether kept or not.
- **E127 is "Bayes-level"** if its test_signal CBF RMSE is within 2% of SA-Bayes and ATT is not worse than L0.

## Report
Write `experiments/KIRA_LITE_L3_SUMMARY.md` (and .json):
1. **Step A:** H3 supported or not; bias against ρ (figure and table); the share of the SNR 2–5 bias explained by noise energy.
2. **Step B:** validation and test results of the ρ-calibration, next to E78.
3. **E126:** per SNR level and per bin (RMSE and bias); paired CIs against L0 (or E123) and against E78; parameters, training time and inference time.
4. **D1:** agreement with E06, speed, and test results.
5. **E127:** the same tables as E126, plus parameters and speed, and whether it is Bayes-level.
6. **One final table** of test_signal CBF RMSE (overall, SNR 2–5, noise-free), ATT RMSE, bias at SNR 2–5, parameters and inference time, with rows: Bayes/SA-Bayes, E78, old KIRA-S3, L0, the best L2 model, L0 + ρ-calibration, E126 and E127.

Post the Step A result in chat as soon as it is ready, before E126 is queued. Then commit and push `signal-experiments`, post the final table in chat, and **stop and ask**.

**Time estimate**
- A and B: about 20 min, no training.
- D1: about 30–60 min to build and check, mostly coding.
- E126: about 25 min training plus 4 min test.
- E127: about 30 min training plus test.
- Most of it overlaps the L2 queue.
