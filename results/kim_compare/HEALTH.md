# Stage S1: training-health and failure diagnostics (validation data only)

> **KIRA-σ (lite2d_3 family, C1b sigma floor): set aside (Amendment 6).** Its entries below are kept on record unchanged; KIRA-σ is not compared or claimed in the final study (PREREG Amendment 6).

2026-12-26. PREREG.md §6 thresholds, applied by code/kim_compare/health_report.py to the per-run results of
code/kim_compare/health.py (results/kim_compare/health/*.json). Full tables: HEALTH_TABLES.md. Figures: health/figures/.
No test set was read. Data: val (seed 9001, 64 patches), val_shift (9203), val_ood (9205), the validation SNR probe val_snr
(seed 9311, 20 phantoms × noise-free / 3 / 5 / 10 / 15 / 20 / 30), and synthetic probes (seeds 9301, 9320, 9330).

Checkpoints: KIRA-NB = lite2d_nb_3 × 3 seeds, KIRA-σ = lite2d_3 × 3, Kim = kim_paper3_scaled × 3 (all 8-epoch budget);
plus Kim-raw (kim_paper3_s1) and KIRA-σ-e20 (lite2d_3_e20, 20 epochs). The final 20-epoch models are checked again in S3.

## 1. Pass / fail summary

| Check | KIRA-NB | KIRA-σ | Kim | Notes |
|---|---|---|---|---|
| 4.1a convergence | not converged (3/3) | not converged (3/3) | not converged (3/3) | every run still improving > 0.5 %/epoch at its end, incl. lite2d_3_e20 (+0.87, +1.15, +0.28 %); the study is a fixed equal-budget comparison (Amendment 1) |
| 4.1b capacity | pass | pass | **fail** (0.124; raw 0.256) | see §2.1: the rule is scale-dependent and weakly informative |
| 4.2a simulator overfitting | **flagged** (shift CBF 1.63×, shift ATT 1.50×, ood CBF 1.26× Kim's ratio) | **flagged** (shift CBF 1.70×, ATT 1.54×) | not flagged | Kim is also better in *absolute* val_shift RMSE (§3) |
| 4.2b seed stability | pass (all 22 endpoints ≤ 10 %) | **flag**: noise-free CBF RMSE 11.6 ± 5.5 (48 %), noise-free ATT 0.52 ± 0.17 (32 %) | pass | |
| 4.3a variance collapse | pass (min SD ratio 0.91) | **FAIL** at noise-free: ATT SD ratio 0.20–0.34 | pass (min 0.79) | KIRA-σ-e20: 0.57 (pass, slope −0.45) |
| 4.3b regression to mean | ATT slope 0.88–0.90 (pass); SNR 3 0.82–0.86 | ATT slope 0.89–0.91; noise-free 0.16–0.26 (flag) | **flag**: ATT slope 0.71–0.74 overall, 0.67–0.69 at SNR 3 | Kim-raw ATT slope 0.60 |
| 4.3c saturation | 0 | 0 | ≤ 2.4e-4 exact-zero CBF | |
| 4.3d non-finite | 0 | 0 | 0 | |
| 4.3e mixture collapse | no | no | — | the "late" component is never trained (§2.3) |
| 4.3f variance floor | 0 % | 0 % | — | |
| 4.3g attention heads | entropy 0.44–0.77 (none collapsed) | 0.49–0.89 | — | |
| 4.3h FiLM | used (|γ−1| 0.06–0.07) | used (0.08–0.10) | — | |
| 4.3i dead units | — | — | pass (≤ 11 %); Kim-raw **flag** (c4 56 %) | |
| 4.4a M0 × 10 | pass (CBF ratio 0.10000, ATT Δ < 1e-6 s) | pass | reported: CBF ratio 0.076–0.089, ATT shifts up to 1 s (p99) | Kim is not M0-scale invariant |
| 4.4b PLD order | pass (≤ 2.4e-6) | pass | — | |
| 4.4c pv reliance | uniform +1.9–2.7 % CBF / +5.5–6.7 % ATT; shuffle +4–5 % / +14–15 % | uniform +4–6 % / +6 %; shuffle +10–12 % / +15–16 % | — (no pv input) | none > 20 % except KIRA-σ-e20 shuffle ATT +24.5 % (flag) |
| 4.4d shift | pass (0) | pass (1e-6) | pass (0) | |
| 4.4d left-right flip | **fail** (max rel 0.38–0.50) | **fail** (0.29–0.52) | **fail** (3.4–3.8) | expected for learned kernels; RMSE unchanged (e.g. 3.680 vs 3.685) |
| 4.4e CBF monotonicity | pass | pass | pass | |
| 4.4f physics recovery | pass 2/3 (0.6 %, 0.7 %); s2 1.15 % (**fail**) | **fail** 3/3 (7.9–11 %) | reported (1.6–3.4 %) | KIRA-σ failure = noise-free probe, §2.2 |
| 4.4g no signal (CSF) | pass (median CBF 0.5–0.9 at SNR 10) | pass (0.5–1.0) | pass (0.2–1.2) | flag median 0.21–0.38 |

## 2. Findings that matter

**2.1 Capacity rule (4.1b).** Kim-scaled and both KIRA architectures fit the fixed batch well. Kim's fresh model ends *below* the trained model's loss
on the same batch (scaled 0.231 vs 0.257; raw 466 vs 319 is the exception: raw ms units, still falling). KIRA's fresh models fall
from L0 ≈ 100 to 0.054 (NB) and −0.417 (σ), most of the way to the trained losses −0.685 and −1.116 but not reaching them in 500 steps.
Kim "fails" the 90 % rule only because its loss (sum of two RMSEs) has a floor set by the batch's irreducible noise: a 3×3×3
voxel-wise network cannot memorise the noise of 110,592 voxels. KIRA "passes" largely because its initial loss is dominated by a huge
re-synthesis term. Reported as pre-registered; I read it as "no capacity problem in Kim-scaled or KIRA", not as a defect of Kim.

**2.2 KIRA-σ collapses on noise-free input.** With σ̂ ≈ 0 (floored at 1e-4·‖y‖, as in every earlier noise-free evaluation) the
σ̂-derived inputs (ρ, ν) fall far outside the training range (SNR 3–30). Noise-free ATT predictions shrink towards the mean (SD ratio
0.20–0.34, slope 0.16–0.26; −0.45 for the 20-epoch run) and CBF RMSE is 11.6 ± 5.5 (KIRA-NB 0.97, Kim 2.82). This is the known
lite2d_3 noise-free instability; 20 epochs make it worse, not better. It also explains KIRA-σ's physics-recovery failure (probes are
noise-free). KIRA-NB has no σ̂ input and no such failure.

**2.3 The router's "late" regime is never trained.** Late = ATT ≥ max PLD + τ = 3.025 + 1.8 = 4.825 s, but the training ATT clip is
3.8 s: a training batch has 0 late voxels (30,277 early, 54,725 normal). Component 2 is effectively a free third Gaussian
(mean π 0.02–0.14 in band C). Not a collapse by the rule; reported as a design property.

**2.4 ATT below the first PLD is not identifiable.** On noise-free probes every model returns a constant ATT for true ATT 0.5–1.5 s
(KIRA-NB 1.14–1.19 s, Kim 1.16–1.28 s, KIRA-σ 1.44–1.70 s). With PLD3 (first PLD 1.525 s) the signal carries almost no ATT
information there. Shared physics limit, not a model failure; band A ATT RMSE 0.235 (KIRA-NB) vs 0.258 (Kim).

**2.5 No-signal and the CSF question.** Pure-noise CSF patches give median CBF ≤ 1.2 for every model at SNR 10 (pass). The training
loss already covers CSF voxels (KIRA: whole brain mask; Kim: brain & ATT < 3.025 s); CSF-dominant voxels are 1.3 % of the mask with a
partial-volume target CBF median of 7.8. So the high real-data CSF CBF (≈ 18–29 in the 8-epoch real-data run) is **not** a
pure-noise failure; partial-volume or segmentation mismatch on real data is the likelier cause. Default candidate (b) has no measured
S1 failure to target, so I don't propose it (§5).

## 3. Top 3 failure modes per model (val unless stated; family means)

**KIRA-NB**
1. *Simulator mismatch (dispersion + macrovascular signal).* val_shift CBF RMSE 41.0 (8.3× its val 4.93) vs Kim 31.6 (5.1×); ATT
   0.715 vs Kim 0.651. Kim is better in absolute terms. Both models fail badly; neither was trained on dispersion or aBV
   (robust_share 0).
2. *Lowest SNR.* SNR 3 CBF RMSE 9.42 vs Kim 8.35 (+13 %), SNR 5 6.32 vs 6.03 (+5 %) (ATT still better: 0.195 vs 0.256). Same as the
   development test (9.24 vs 8.50).
3. *Low/moderate CBF in ordinary tissue and small infarcts.* No-lesion CBF 3.52 vs Kim 3.17 (+11 %); true-CBF deciles 1–4 (< 34)
   4.0–4.4 vs Kim 3.5–3.7 (+15–20 %); ATT bands A/B CBF 3.02 / 4.19 vs Kim 2.89 / 3.83. Infarcts (778 voxels, 0.02 %): CBF bias
   +4.9, ATT bias +0.32 s, ATT RMSE 0.514 vs Kim 0.303. KIRA-NB's overall CBF advantage comes from band C (11.1 vs 17.1),
   independent-voxel lesions (13.9 vs 22.8), the top CBF decile (9.7 vs 16.0) and high SNR (SNR 30: 1.55 vs 3.01).

**KIRA-σ**
1. *Noise-free collapse* (§2.2): CBF 11.6 ± 5.5, ATT SD ratio 0.20–0.34 (variance-collapse FAIL), seed-unstable.
2. *Simulator mismatch:* val_shift CBF 39.8 (8.7×, flagged), ATT 0.710.
3. *Small infarcts:* CBF RMSE 7.69 vs Kim 5.90 (bias +6.3), ATT 0.555 vs 0.303.

**Kim**
1. *Long ATT (band C, > 2.525 s):* CBF RMSE 17.1 vs KIRA-NB 11.1, ATT 0.532 vs 0.252, with ATT bias −0.357 s and CBF bias −6.6:
   late arrival is underestimated and CBF with it. Overall ATT regression to the mean (slope 0.71–0.74, flag).
2. *High CBF and heterogeneous voxels:* top CBF decile (> 62.8) 15.95 vs 9.74; independent-voxel lesions 22.8 vs 13.9; stenosis
   ATT 0.354 vs 0.228.
3. *Does not use high SNR:* CBF RMSE flattens at ≈ 3.0 from SNR 20 to 30 and 2.82 noise-free (KIRA-NB 1.55 and 0.97); ATT 0.148 at
   SNR 30 vs 0.098. Also not M0-scale invariant (CBF ratio 0.076–0.089 instead of 0.1 for M0 × 10).

**Edges** are not a top failure for any model: distance-0 vs > 5 voxels CBF RMSE 5.47 vs 4.50 (KIRA-NB, +22 %), 6.85 vs 5.97 (Kim, +15 %).

## 4. Implications for the final comparison

- The 20-epoch budget is justified: no model is converged at 8 epochs.
- KIRA-σ's noise-free failure will affect final_snr (noise-free level); it is a known σ̂-input problem, not a budget problem.
- The simulator-shift flag is a real weakness of both KIRA models vs Kim: it will show up on final_shift.

## 5. Proposed S2 candidates (for the user's decision; not yet in PREREG)

Each is a single change targeting a failure measured above. Screening as PREREG §7 (seed 1234, 8 epochs, val), with per-SNR and per-band reporting
(Amendment 1 D).

| # | Change | Targeted failure / metric | Data change → Kim retrained on same data if kept? |
|---|---|---|---|
| C1 | Training SNR prior 3–100 log-uniform + 5 % noise-free samples (default (a)) | KIRA-σ noise-free collapse: noise-free ATT SD ratio (≥ 0.5 needed) and noise-free CBF / ATT RMSE | yes |
| C2 | robust_share 0.2: dispersion (θ 0.05–0.3 s) + macrovascular (aBV 0–1.5 %) in 20 % of training patches (existing simulator option, configs/default.yaml `robust`) | simulator mismatch: val_shift CBF and ATT RMSE | yes |
| C3 | Training SNR prior lower bound 3 → 2 (log-uniform 2–30) | KIRA-NB lowest-SNR CBF: val_snr SNR 3 CBF RMSE | yes |

Not proposed: (b) CSF/background target 0 (no measured failure, §2.5); (c) edge band or edge loss (edges not a top failure); (d)
longer budget (already the final plan); architecture or capacity changes (no failure needs them); small infarcts (0.02 % of voxels;
no single-change remedy without changing the receptive field).

**Decision needed on C1:** C1 targets a KIRA-σ failure, but PREREG §7 screens on KIRA-NB, where noise-free is not failing (0.97).
Options: screen C1 on KIRA-σ (seed 1234, one 8-epoch run) with its keep rule judged on KIRA-σ's targeted metric and the +1 % guard
on KIRA-σ's val RMSEs; or screen it on KIRA-NB as written, where it can only pass via a > 2 × seed-SD gain in noise-free metrics.
