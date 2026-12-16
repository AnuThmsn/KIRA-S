# KIRA-Lite-2D: a lightweight 2D spatial KIRA for 3 PLDs (new top priority)

(Brief received 2026-12-16 ~13:28, saved verbatim.)

0. Pause everything else first
L2 queue (E123 → E122 → E124 → E125/seeds):
If E123 is more than half-way through training, let E123 finish its training, val checks and single test, then pause.
Otherwise stop it cleanly now, and mark its folder README "interrupted — no results; rerun from scratch on resume".
Do not start E122, E124 or E125.
L3 (bias / hybrid, docs/KIRA-Lite_L3_...): if it has been received, park it; if any check is running, let it finish (they're short), then park it.
Record the pause in docs/progress.md and in memory: what finished, what was skipped, and the exact resume point.
Push signal-experiments before starting. Do this work on a new branch lite2d made from signal-experiments. Push it after each part. Never merge into main.
Rules as before:
D: only, never write to C:.
New files only; don't edit or overwrite existing code, configs or results.
Validation for every choice; test once per model.
Write decision rules in the README before any result.
This is the 2D work I'm now explicitly starting. Nothing 3D, and no PLD6 runs unless listed below.
1. Goal and why

On the same 300 test_main patches (GM or WM fraction ≥ 0.5), spatial KIRA beats every signal-only model on CBF. At 3 PLDs, kira3_fix has CBF RMSE 4.41 / MAE 2.46 and ATT RMSE 0.141. The signal models score: E78 about 5.63, KIRA-S3 5.94, KIRA-Lite about 6.16 (test_voxels).

At 6 PLDs, pure 2D (kira6_2d, 108k parameters) matched 3D on CBF (3.67 vs 3.66), with ATT about 7% worse and about 10% faster per step. But spatial KIRA-3 is large (129,487 parameters) and slow to train: about 22.6 min per epoch, about 3 h per run. Its backward pass is 2.4× slower than KIRA-6's, almost all of it in aten::bmm.

Build KIRA-Lite-2D (LK2D):

the KIRA design with KIRA-Lite's lessons;
3 PLDs (PLD3 = 1.525, 2.025, 3.025 s);
2D in-plane kernels only;
at most 40,000 parameters;
target: CBF and ATT not worse than kira3_fix beyond a small margin, at a fraction of the training and inference cost.
2. Architecture (new file code/model_lite2d.py; reuse physics, M2 and data code by import)

Input, outputs and the physics chain are the same as KiraNet (code/model.py). All spatial kernels are (1, k, k): each slice is processed independently, as in kira6_2d.

Block	KIRA (kira3_fix)	LK2D (proposal)	Evidence
M2 scale–shape split	as is	as is (no weights); σ̂ pooled across PLDs as in E71a2	KIRA-S tracks Bayes at high SNR; pooled σ̂ helped (E71a2)
M1 token encoder	d 32, 2 layers, 2 heads, 8 freq pairs	d 24, 1 layer, 2 heads, FFN 48, 4 freq pairs (KIRA-Lite's)	KIRA-Lite: same ATT as E78 with 6.5k parameters
FiLM	protocol descriptor → 4 blocks × 48	protocol descriptor + noise level ν (mean ρ over the slab, as in KIRA-Lite) → 3 blocks × C	noise conditioning helped (E71c, E70_diag)
M3 spatial stream	48 ch, 4 depthwise (3,7,7) blocks, MLP ×2, tissue gate	C = 32 ch, 3 depthwise (1,7,7) blocks, MLP ×2, tissue (pv) gate	kira6_2d: 2D equals 3D on CBF
M4 ATT head	router + 3 experts (1×1 convs, hidden 64)	3-component Gaussian mixture head (1×1 convs, hidden 32), mixture weights supervised by the regime labels (CE 0.2), as KIRA-Lite	replaces 12.9k with about 2k in KIRA-Lite
M5 CBF head	log CBF = s − log M0rel − g + r + const; CBF stream one (3,3,3) conv × 16; g hidden 96; Gaussian log-CBF variance	same formula and exact scale equivariance; CBF stream two (1,3,3) convs × 12 (5×5 receptive field: more spatial pooling for CBF); g hidden 48; r hidden 16; keep the point estimate CBF = exp(log CBF) (the median, not exp(m + v/2), to avoid the low-SNR inflation KIRA-Lite showed)	CBF error is mostly noise, so spatial pooling helps CBF most; KIRA-Lite's exp(m + v/2) mean inflated the low-SNR bias
M6	Buxton re-synthesis at acquired + dense PLDs ≥ first PLD; residual basis off	same as kira3_fix	kira3_fix: CBF RMSE 4.85 → 4.41
Aux	–	optional training-only log σ head (as KIRA-Lite); not counted in inference parameters	KIRA-Lite

Parameter budget:

Size C, the hidden widths and the FiLM width so the inference total is ≤ 40,000. Print param_report per block, and report it.
If the budget forces a choice, cut M3's MLP ratio first, not the number of blocks or the 7×7 kernel.
3. Speed fixes (before training)
Profile one LK2D training step and one kira3_fix step with torch.profiler, as in results/kira6_2d/benchmark.md.
Attention with K = 3 is the suspected slow path. KIRA-3's aten::bmm costs 1.39 s/step against 0.12 for KIRA-6. Try padding the token axis from 3 to 4 with a masked dummy token. Do it inside the new encoder only, so outputs are mathematically identical; check that with a unit test to 1e-6. Keep the padding only if it is faster.
Also try torch.nn.functional.scaled_dot_product_attention with the boolean mask. Report all three timings and use the fastest exact option.
Use AMP as in the spatial pipeline. Report peak VRAM; the GTX 1650 has 4 GB.
4. Unit tests (new code/tests_lite2d.py; all must pass before training)
PLD-order permutation invariance.
CBF scale equivariance and ATT scale invariance, when y, σ̂ and M0 are scaled together.
Per-slice independence: changing slice z must not change any output on other slices.
Masked K = 6 input with 3 PLDs active gives the same output as K = 3.
Forward and backward stay finite, including σ̂ → 0 and zero-signal voxels.
Parameter count ≤ 40,000 (inference).
If the speed padding is used, padded and unpadded attention give the same output.
Also run all existing gates and tests (spatial and signal); they must still pass.
5. Runs (configs in configs/, new names; results in results/<name>/)

Same simulator, slabs (6 × 48 × 48), budget, schedule, seeds, early stopping and selection as kira3_fix. Only the model and what's listed change.

lite2d_3 (LK2D, seed as kira3_fix): the main run.
kira3_2d (reference: full-size KIRA-3 with 2D kernels): kira3_fix with m3_kernel [1,7,7], cbf_kernel [1,3,3] and edge_axes [2,3], as kira6_2d did for PLD6. This separates the effect of going 2D from the effect of going lite.
It is long (about 3 h).
Run it after lite2d_3, so the main answer comes first.
Only if lite2d_3 passes (section 6): seeds 2 and 3 of lite2d_3, for the final numbers.

Training-time measurement: report wall-clock minutes, epochs and the best epoch for each run, and s per training step and min per epoch against kira3_fix's 22.6 min.

6. Evaluation and decision rule (write into results/lite2d_3/README.md before training)
Evaluate once, on test_main (300 patches), with the existing main_table pipeline and the same mask.
Strata: overall, GM, WM, and ATT bands A/B/C.
Also the SNR-level slab sets, if the pipeline has them (test_snr_slab).
Paired bootstrap CIs over patches against kira3_fix: same method as results/kira3_fix/fix_vs_final.md.
Comparators in the tables:
kira3_fix, kira3_final and kira3_2d (once run);
NLLS-3;
signal models on the same voxels: KIRA-S3, E78 (3-seed), KIRA-Lite L0 (3-seed).
Also give KIRA-6 and KIRA-6-2D as the 6-PLD upper reference.

LK2D passes if, on test_main overall, all of these hold:

CBF RMSE is no more than 5% worse than kira3_fix: the paired difference's upper CI is ≤ +0.22. Also report MAE.
ATT RMSE is no more than 5% worse than kira3_fix: upper CI ≤ +0.007 s.
Inference parameters are ≤ 40,000.
Training time per epoch is ≤ 60% of kira3_fix's.

Also report, without it deciding anything:

inference time per whole test volume and per 1M voxels, against kira3_fix and KIRA-Lite;
peak VRAM;
calibration (SD of z, 90% coverage), for CBF and ATT.
7. Report and stop

Write results/lite2d_3/README.md and results/LITE2D_SUMMARY.md (and .json). Include:

Architecture and parameter table per block, against kira3_fix and kira6_2d.
Speed: profiler table before and after the attention fix, s/step, min/epoch, inference time, VRAM.
Main table on test_main: CBF and ATT MAE/RMSE/CCC with CIs, overall and per stratum, with all the comparators above.
Paired differences against kira3_fix (and against kira3_2d when available).
Pass or fail against section 6.

Commit and push lite2d after each part. In chat, post:

the parameter table and speed numbers as soon as the model is built and tested, before training;
then the main table when lite2d_3 is tested.

Then stop and ask me: whether to run kira3_2d, the seeds, or resume L2.

Time estimate

Build, tests and profiling: about 45 min.
lite2d_3: depends on the speed gain; expect 1–2 h if an epoch drops to about 10 min.
Test: about 15 min.
