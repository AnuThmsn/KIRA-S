# Claude Code prompt — E07: SNR as an input on the s7 benchmark (beat the H-DELM table fairly)

Paste everything below the line into Claude Code, opened in `D:\fiinal year project\s8 work\kira_net\`, on branch `signal-experiments`. Let the queue that is running now (E78_s3, E79_ensemble, E78_pld6, STAGE_BC_SUMMARY) finish first; queue this after it.

---

Read `experiments/INDEX.md`, `experiments/E00_benchmark/`, `experiments/E01v3_ref/`, `experiments/E05_bayes_mmse/` (including `oracle_protocol.py` / E05b), `experiments/STAGE1_val_screen_v3.md`, `experiments/E73_cbf_mix/`, `experiments/E71c_pool_feat/` and `experiments/bmcode/` before changing anything.

## Why

On the s7 "Experiment H" benchmark, KIRA-S (E01v3) and DNN-G are both within ~1 % of the Bayes optimum **without SNR information** (E05: CBF RMSE 4.238 / 3.560 at SNR 10 / 15). The target table's DNN and H-DELM CBF numbers (4.109 / 3.282 and 4.036 / 3.256) lie below that optimum and at the **SNR-known** bound (E05b: 4.058 / 3.293), so they need SNR information. E07 gives the models that information and tests whether KIRA-S then beats the table, compared fairly against a DNN that gets the same information.

Target (H-DELM row, realisation 0 = table protocol):

| SNR | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC |
|---|---|---|---|---|---|---|
| 10 | 4.0357 | 3.1610 | 0.9899 | 0.3579 | 0.2327 | 0.8619 |
| 15 | 3.2563 | 2.4380 | 0.9937 | 0.3087 | 0.2021 | 0.8992 |

**Pre-registered success:** the best E07 KIRA-S model beats H-DELM on all 12 numbers on realisation 0, **and** on the 20-realisation means, with the CI of each CBF difference excluding zero. Report also the paired difference vs E07a (the DNN with the same SNR input): "better than H-DELM" alone is not enough to claim an architectural advantage.

## Ground rules

Same as the previous signal jobs: everything on D: (nothing on C:); never overwrite; new code behind flags (defaults unchanged; `check_kiras_val.py` and the s7 regression check must still pass); one folder per experiment `experiments/E07x_<name>/` with README.md (template: Question, What was changed vs reference, Setup + command, Results, Conclusion, Notes), config.yaml, train.log, history.csv, results.md/json, ckpt/; update `experiments/INDEX.md`; divergence rule v3 and checkpoint selection on **val RMSE** (as E01v3); the DNN's own training set (1M, rng 42) and validation set (100k, rng 99); test = seed-123 grid (realisation 0 + 20 realisations) and the notebook's random test set (rng 7). Selection on validation only; test evaluated once per finished model. Log in `docs/progress.md`; commit after each step; no push/merge without asking.

## How the SNR enters (define once, use everywhere)

The benchmark generates each training signal at one of its SNR levels with a known noise SD σ (per signal; noise-free samples have σ = 0). Input feature: **ℓ = log(σ / σ_ref)** with σ_ref the SNR-10 σ, and a flag for noise-free (σ = 0 → ℓ = a fixed floor value, flag = 1). Use the same definition at training and test. Justification for the thesis: in practice σ is measured per scan (background region or repeated averages), so it is legitimately available.

## Steps

**E07_0 — Bounds (analysis).** Extend E05/E05b: (a) Bayes posterior mean/median **with SNR known** under the benchmark's *training* prior (CBF U(0,100), ATT U(0.5,3)) — the bound for a model trained on the DNN's data with SNR input; (b) keep E05b (SNR known, CBF ≥ 10) as the strict test-grid bound. Report both at all SNR levels.

**E07a — DNN-G architecture + SNR input.** Same architecture and training recipe as the saved DNN-G (from the s7 notebook), with ℓ and the flag appended to the input. This is the fair baseline.

**E07b — DNN per SNR level (hypothesis check).** Train the DNN-G architecture separately on SNR-10-only and SNR-15-only data (same total signals per model as the notebook used, or document the number). Goal: does this reproduce the table's DNN row (4.109 / 3.282)? Report the comparison; it tells us how the table was most likely produced.

**E07c — KIRA-S + SNR.** E01v3 configuration with the known σ used instead of a constant: ρ_k = log(σ/‖y‖_W) for every PLD, M2 weights equal (σ is shared), and ℓ + flag fed as an extra scalar into the CBF head g and the router (as E71c).

**E07d — E07c + mixture CBF head** (E73: 2-component Gaussian mixture on log CBF; point estimate = mixture mean).

**E07e — E07d + the kept s7 changes**, each added only if it passes the val screen on top of E07d (screen them one at a time with the Stage-1 rule, then combine): λ_lin = 0.05 (E15av3), ATT-band loss weights (E18), log-signal tokens (E14v3). Do not add E16 (log-normal mean) on top of the mixture.

**E07f — Robustness to a wrong SNR.** For E07a and the best KIRA-S model, evaluate (no retraining) with ℓ perturbed: σ × {0.7, 0.85, 1.15, 1.3} and with ℓ drawn with 15 % log-normal error per signal. Report CBF/ATT RMSE at SNR 10 and 15. This shows how much the gain depends on knowing σ exactly.

**E07g — Seeds.** For the best KIRA-S model and E07a, train 2 more seeds each; report mean ± SD over 3 seeds and the paired difference KIRA-S − DNN per seed.

## Report

`experiments/E07_SUMMARY.md`:
1. The target table extended with: H-DELM, table DNN, DNN-G (no SNR), E01v3 (no SNR), E07a, E07b, best E07 KIRA-S (single seed and 3-seed mean ± SD), bounds E05, E07_0a, E05b — at SNR 10 and 15, all six metrics, with CIs.
2. Paired differences: best KIRA-S vs E07a, vs H-DELM (unpaired, table numbers), vs DNN-G.
3. Gap to the SNR-known bound for each model (% closure as before).
4. Whether the success criterion is met, stated plainly.
5. E07b: does a per-SNR DNN reproduce the table row?
6. E07f robustness table.
7. Training time and parameters for each model.

**STOP** after the summary and report it. Do not start Stage 2/3 ablations, s7 Stage-1 leftovers (E11v3, E12b, E17, E19) or any 2D work without asking.
