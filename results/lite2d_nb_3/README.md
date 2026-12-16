# lite2d_nb_3: KIRA-Lite-2D without a noise input (LK2D-NB), PLD3

Brief: user, 2026-12-16 ("KIRA-Lite-2D without a noise input"). Branch `lite2d`. New files only: code/model_lite2d_nb.py,
code/tests_lite2d_nb.py, code/train_lite2d_nb.py, configs/lite2d_nb_3.yaml, code/eval_lite2d_nb.py (+ report), and real-data
scripts in code/realdata/ (new files). model_lite2d.py, train.py, every existing config and result are unchanged.
Everything above "Results" was written **before any LK2D-NB result**.

## Why
Real scans arrive already averaged, so the per-voxel σ̂ that lite2d_3 takes as an input cannot be measured (background
estimates disagreed by up to 30×). LK2D-NB never receives σ̂: it must infer the noise level from the data and its spatial
context, as DNN-H does (no SNR input). **"Without noise" means without the noise input**: training data stay noisy, with
lite2d_3's SNR mixture.

## Model (code/model_lite2d_nb.py, subclass of KiraLite2D)
Identical to lite2d_3 except that no input depends on σ̂. Every inference-time use of σ̂ in model_lite2d.py / preprocess:
| Use in lite2d_3 | Where | LK2D-NB |
|---|---|---|
| ρ_k = log(σ_pool / ‖y‖ + ε) on every token | M1 token encoder input | removed: tokens are [u_k, γ(τ + w_k), γ(w_k)] (17 inputs) |
| ν = per-slice tissue-weighted mean of ρ | FiLM input | removed: FiLM on the protocol descriptor only (per patch) |
| clamp(ρ) as an extra channel | M4 ATT head input | removed: head 1×1 (C → 32) → GELU → 1×1 (32 → 9) |
| w = 1/σ̂² (preprocess.finish) | batch dict | never read by either model (unchanged; not used) |
Kept (not σ̂): s = log‖y‖, u = y/‖y‖, protocol descriptor (sorted PLDs, mask, τ, log n_avg: a protocol setting), CBF stream,
g, r, CBF-variance head. The model never reads x["sig"] or x["w"].
**Training-only σ (not model inputs; train.py unchanged):** the M6 re-synthesis loss weights residuals by the simulator's
TRUE single-average noise SD (batch["sigma_pwi1"]); the validation loss (selection) builds that weight from the val set's
σ̂ (train.validate). ATT / CBF NLL, router CE and the edge loss use no σ. The CBF and ATT SD heads stay and now learn the
noise level from the data; their calibration is reported.
Parameters: 36,044 (lite2d_3 36,116; −72 = ρ column of the token input 24, ν input of FiLM 16, ρ channel of the ATT head 32).

## Unit tests (results/lite2d_nb_3/unit_tests.json): ALL PASS before training
σ̂ / w changes no output bit-exactly (random, 0, ×1e6, NaN; fp32 and AMP; einsum and bcast); PLD permutation invariance;
scale equivariance with y and M0 scaled (no σ); per-slice independence (other slices bit-identical); K-masking (masked K = 6
== K = 3); finite forward/backward (zero-signal voxels, all-zero patch, tiny signal; fp32 and AMP); attention variants
identical; parameter count.

## Training (configs/lite2d_nb_3.yaml = lite2d_3.yaml with only the model changed)
Same simulator (KiraSim), slabs 6 × 48 × 48, PLD3, budget 40,000 fresh patches (8 epochs × 4,496), curriculum A/B/C,
robust_share 0, early stopping (allowed after 25,000 patches, patience 3), selection (best val loss), seed 1234, broadcast
attention, AMP. `python code/train_lite2d_nb.py configs/lite2d_nb_3.yaml`.

## Test (once; code/eval_lite2d_nb.py; lite2d_3 is not re-tested)
As code/eval_lite2d.py: test_main (300 patches; mask = brain voxels with GM or WM ≥ 0.5; strata overall, GM, WM, ATT
bands A/B/C), test_snr_slab (noise-free, 10, 20, 30, 40, 50; sig_eval.floored inputs, which LK2D-NB ignores), calibration
(SD of z, 90 % Gaussian coverage; CBF on log(CBF + 1) moments, ATT with att_sd), inference time per 24 × 64 × 64 volume and
per 1M voxels, peak VRAM.
Comparators from saved statistics: lite2d_3 (results/lite2d_3/eval/), and from Bench-H (finished): DNN-H, NLLS-3 and Bayes
on the Bench-H voxel subset (results/bench_h/eval/; LK2D-NB is additionally scored on that same subset for paired
comparisons with them). 95 % patch-bootstrap CIs (2,000 resamples, metrics.boot_idx seed 0); paired differences on the
same patches.

## Decision rule (written before any result)
LK2D-NB is **usable without σ̂** if, on test_main overall (all base voxels, 300 patches), the paired difference
LK2D-NB − lite2d_3 has
- CBF RMSE: upper 95 % CI ≤ +5 % of lite2d_3's CBF RMSE, **and**
- ATT RMSE: upper 95 % CI ≤ +10 % of lite2d_3's ATT RMSE.
Otherwise it is **not usable without σ̂** under this rule. Reported either way, with MAE, CCC, bias, GM / WM / band strata
and the SNR levels as descriptive results (no further verdicts).

## Real data (results/realdata/nb/, local only, never committed)
sub-15, sub-16, sub-17; PLDs 1.525, 2.025, 3.025 s with 2.525 s held out; inputs and settings exactly as the lite2d_3
real-data run (ΔM = Perfusion/100, M0 = mean of the four M0 volumes, brain = mask & M0 > 500, τ 1.8 s, the same GMM tissue
fractions, n_avg 4). No σ̂ is needed (a placeholder array is passed and ignored). Maps (CBF, ATT, their SDs, flag), figures
as before, side by side NLLS-4 | NLLS-3 | LK2D (σ̂ option A) | LK2D-NB, timing, tissue statistics, agreement with NLLS-4,
held-out 2.525 s check, lite2d_3's σ̂ × 0.5 / × 2 movement vs LK2D-NB; SNR (a) simulation and (b) noise injection
(native SNR from the option-A σ; 5 draws; levels ≥ native SNR N/A).

## Results
See results/LITE2D_NB_SUMMARY.md (conclusion and all tables), tables.md, test_main_by_snr.md, snr_rmse.png,
unit_tests.json. **Verdict: not usable without σ̂ under the rule** (CBF RMSE upper CI +14.5 % > +5 %; ATT +2.4 % ≤ +10 %).
Training: 8 epochs, 44.6 min, best epoch 8.
