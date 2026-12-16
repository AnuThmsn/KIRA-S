# E122_diag — KIRA-Lite L2 Step 0 diagnostics (validation / distillation data only; no training, no test data)

## Question
Where does KIRA-Lite's +2.3 CBF bias at SNR 2–5 come from (H2: log-CBF mixture mean inflation near CBF ≈ 0), and are the
Bayes distillation targets worse than the truth at high SNR (H1: grid-limited)?

## What was changed
Nothing trained. Script `experiments/litecode/l2_diag.py` (brief docs/KIRA-Lite_L2_Prompt.md, Step 0).

## Setup + command
- Val subset: first 20,000 val signals (N = 4, SNR log-U 2–60); E06 posterior mean from the cached E70_diag/bayes_val_pld3.npz
  (first 30,000 val signals, E06 method). Models: E120 (L0) and E121 (L1) best checkpoints, E78 seed 1 (E78_combined/full_val.npz).
  Inputs as the test evaluation (σ̂ floor 0.1 × median).
- Distillation targets: data/distill_pld3 (300,000 training signals, sha256_all 0e4c85da97e4…).
- `python experiments/litecode/l2_diag.py` → results.json. Ran alongside the seeds queue: 11 s, seed-2 epoch times unchanged (19.3–20.5 s).

## Results

### 1. CBF bias (RMSE) per val SNR bin

| SNR bin | n | Bayes mean | E78 s1 | L0 (E120) | L1 (E121) |
|---|---|---|---|---|---|
| snr2-5 | 5462 | +0.119 (7.895) | +0.676 (8.515) | +2.365 (9.365) | +2.508 (9.510) |
| snr5-10 | 4123 | -0.158 (4.360) | -0.280 (4.488) | -0.426 (4.480) | -0.296 (4.488) |
| snr10-20 | 4034 | -0.104 (2.465) | -0.146 (2.525) | -0.395 (2.605) | -0.373 (2.592) |
| snr20-40 | 4099 | -0.043 (1.240) | -0.044 (1.323) | -0.117 (1.303) | -0.217 (1.303) |
| snr40-60 | 2282 | -0.034 (0.764) | -0.026 (0.817) | +0.000 (0.794) | -0.173 (0.815) |
| all | 20000 | -0.034 (4.749) | +0.085 (5.067) | +0.454 (5.466) | +0.484 (5.535) |

Bayes has **no** large positive bias at SNR 2–5 (+0.12); E78 +0.68, L0 +2.37, L1 +2.51. The inflation is specific to KIRA-Lite.

### 2. SNR 2–5: CBF bias (RMSE) by true-CBF bin

| true CBF | n | Bayes mean | E78 s1 | L0 | L1 | L0 − Bayes bias |
|---|---|---|---|---|---|---|
| 0-10 | 100 | +10.464 (11.496) | +8.317 (10.036) | +10.920 (13.329) | +11.134 (13.505) | +0.456 |
| 10-20 | 474 | +5.806 (7.942) | +4.125 (7.656) | +6.287 (10.268) | +6.422 (10.498) | +0.481 |
| 20-40 | 2521 | +0.925 (6.309) | +0.835 (7.662) | +2.729 (8.932) | +2.821 (9.109) | +1.804 |
| 40-60 | 1788 | -1.716 (7.544) | -0.224 (8.297) | +1.217 (8.701) | +1.376 (8.876) | +2.933 |
| >60 | 579 | -4.167 (12.824) | -1.379 (12.261) | -0.359 (11.370) | -0.049 (11.266) | +3.808 |

All estimators shrink towards the prior at SNR 2–5 (positive bias at low CBF, negative at high CBF). L0's excess over Bayes is
+0.5 at CBF 0–20 but +1.8 / +2.9 / +3.8 at 20–40 / 40–60 / > 60: the extra bias is a near-uniform upward shift (and less shrinkage at
high CBF), largest in absolute terms at mid / high CBF where most signals are, **not concentrated near CBF ≈ 0**.

### 4. L0 at SNR 2–5: mixture mean exp(m + v/2) vs mixture median, by true CBF

| true CBF | n | mean / median (mean of ratio) | median of ratio | 90th pct | mean − median | bias of mean | bias of median |
|---|---|---|---|---|---|---|---|
| 0-10 | 100 | 1.174 | 1.163 | 1.297 | +2.362 | +10.920 | +8.557 |
| 10-20 | 474 | 1.097 | 1.076 | 1.204 | +1.944 | +6.287 | +4.343 |
| 20-40 | 2521 | 1.046 | 1.029 | 1.103 | +1.337 | +2.729 | +1.392 |
| 40-60 | 1788 | 1.018 | 1.012 | 1.036 | +0.808 | +1.217 | +0.409 |
| >60 | 579 | 1.011 | 1.005 | 1.017 | +0.616 | -0.359 | -0.975 |

The lognormal inflation is real and largest in relative terms at low CBF (×1.17 at 0–10, ×1.05 at 20–40, ×1.01 above 60); in
absolute terms mean − median is 2.4 / 1.9 / 1.3 / 0.8 / 0.6. It explains part of the excess (about 1.3 of the +1.8 excess over Bayes at
CBF 20–40, 0.8 of +2.9 at 40–60), not all of it.

### 3. Distillation-target quality (grid step CBF 0.25, ATT 0.0125 s)

Bayes target − truth on the 300k distillation set. RMSE / SD = RMSE over the RMS posterior SD (1 = as the posterior SD suggests);
RMSE / (step/2) = in half grid steps; 'SD < 2 steps' = share of signals whose posterior SD is below 2 grid steps.

| SNR | n | CBF RMSE | CBF bias | CBF RMSE / SD | CBF RMSE / (step/2) | CBF SD < 2 steps | ATT RMSE | ATT bias | ATT RMSE / SD | ATT RMSE / (step/2) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2-3 | 31969 | 9.329 | +0.238 | 1.02 | 74.6 | 0.00 | 0.3776 | +0.0060 | 1.03 | 60.4 |
| 3-4 | 22847 | 7.579 | +0.046 | 1.00 | 60.6 | 0.00 | 0.3418 | +0.0019 | 1.00 | 54.7 |
| 4-5 | 17780 | 6.590 | -0.074 | 0.99 | 52.7 | 0.00 | 0.3196 | -0.0039 | 1.00 | 51.1 |
| 5-6 | 14638 | 5.989 | -0.061 | 1.02 | 47.9 | 0.00 | 0.2980 | -0.0037 | 0.99 | 47.7 |
| 6-8 | 22912 | 4.753 | -0.002 | 0.96 | 38.0 | 0.00 | 0.2701 | -0.0023 | 0.98 | 43.2 |
| 8-10 | 17549 | 3.980 | -0.027 | 0.95 | 31.8 | 0.00 | 0.2503 | -0.0022 | 0.99 | 40.1 |
| 10-12 | 14524 | 3.539 | -0.076 | 0.98 | 28.3 | 0.00 | 0.2345 | -0.0045 | 1.00 | 37.5 |
| 12-15 | 17765 | 2.891 | -0.025 | 0.95 | 23.1 | 0.00 | 0.2147 | +0.0002 | 0.99 | 34.4 |
| 15-20 | 22742 | 2.318 | -0.004 | 0.93 | 18.5 | 0.00 | 0.1982 | +0.0023 | 0.98 | 31.7 |
| 20-30 | 32428 | 1.694 | -0.013 | 0.92 | 13.6 | 0.04 | 0.1734 | -0.0004 | 0.98 | 27.7 |
| 30-40 | 22602 | 1.181 | -0.015 | 0.88 | 9.4 | 0.19 | 0.1577 | +0.0001 | 0.98 | 25.2 |
| 40-60 | 32225 | 0.884 | -0.014 | 0.88 | 7.1 | 0.38 | 0.1462 | -0.0028 | 0.97 | 23.4 |
| 60-100 | 6308 | 0.537 | -0.002 | 0.76 | 4.3 | 0.61 | 0.1404 | +0.0011 | 0.98 | 22.5 |
| 100-200.5 | 8670 | 0.336 | -0.006 | 0.78 | 2.7 | 0.86 | 0.1358 | -0.0003 | 1.01 | 21.7 |
| noise-free | 15041 | 0.000 | +0.000 | 0.00 | 0.0 | 1.00 | 0.0000 | +0.0000 | 0.00 | 0.0 |

The targets are unbiased and calibrated (RMSE / SD 0.93–1.03 up to SNR 20; 0.76–0.88 above, i.e. closer to the truth than the SD
suggests); their error is always several half grid steps (≥ 2.7 for CBF, ≥ 21 for ATT). **There is no SNR above which a target is
worse than its posterior SD suggests or within the grid limit**, so H1 in its grid-limited form is not supported. Noise-free targets
equal the truth (by construction) with variance step²/12.

### 3b. E121's distillation loss on the distillation set, per SNR bin

| SNR | share of total distill loss | mean total | mean z-MSE | mean KL log(CBF+1) | mean KL ATT |
|---|---|---|---|---|---|
| 2-3 | 0.125 | 0.131 | 0.126 | 0.155 | 0.116 |
| 3-4 | 0.051 | 0.074 | 0.060 | 0.096 | 0.081 |
| 4-5 | 0.031 | 0.059 | 0.043 | 0.080 | 0.070 |
| 5-6 | 0.023 | 0.053 | 0.035 | 0.075 | 0.068 |
| 6-8 | 0.035 | 0.051 | 0.032 | 0.075 | 0.066 |
| 8-10 | 0.026 | 0.049 | 0.028 | 0.075 | 0.067 |
| 10-12 | 0.021 | 0.048 | 0.025 | 0.074 | 0.065 |
| 12-15 | 0.024 | 0.045 | 0.022 | 0.072 | 0.064 |
| 15-20 | 0.029 | 0.043 | 0.017 | 0.074 | 0.064 |
| 20-30 | 0.042 | 0.043 | 0.010 | 0.085 | 0.067 |
| 30-40 | 0.035 | 0.052 | 0.007 | 0.119 | 0.076 |
| 40-60 | 0.067 | 0.070 | 0.004 | 0.176 | 0.093 |
| 60-100 | 0.021 | 0.110 | 0.003 | 0.305 | 0.129 |
| 100-200.5 | 0.051 | 0.197 | 0.002 | 0.576 | 0.207 |
| noise-free | 0.419 | 0.932 | 0.035 | 1.678 | 1.981 |

Where the distillation pressure goes: noise-free samples (5 % of the set) carry **42 %** of E121's distillation loss and SNR 60–200
another 7 %, almost all of it KL from the near-zero target variances (step²/12) that the model's variance floor cannot follow; the MSE part
is small there. This is the likely cause of L1's noise-free CBF RMSE (0.25 → 1.15) and high-SNR bias, rather than wrong targets.

## Conclusion
- H2 partly: the lognormal mean inflates (×1.05–1.17 at SNR 2–5) and explains roughly half of L0's excess bias, but L0 also has an
  upward shift across all CBF bins; Bayes itself is unbiased overall at SNR 2–5, so the target is the gap to Bayes / E78.
- H1 not in its grid-limited form: the Bayes targets are as good as their posterior SD says at every SNR. What hurts at high SNR / noise-free
  is the KL to near-zero target variances. The brief's gate (w = 1 below SNR 8, → 0 at 15; off where the CBF SD < 2 grid steps) removes
  exactly those samples, so Step 0 gives **no reason to change the SNR cutoff**; E122 uses it as specified.

## Notes
- Val only; the E06 posterior on val was already cached (E70_diag), nothing recomputed.
