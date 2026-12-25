# Kim et al. 2023 H-CNN: faithfulness check (kim-compare Step A)

Sources:
- **Official code:** github.com/UcdIrisLab/ASL_CNN, commit `e957fa4c5a362baf6fb4d1e8eb9c949946a625a7` (2023-10-03), cloned read-only to `D:\fiinal year project\s8 work\external\ASL_CNN\` (not committed, not run). Files read: `utils/model.py` (`_conv3d_staged_model`), `MRI-DK.py`, `utils/net_utils.py`, `utils/mri_utils.py`, `utils/data_utils.py`, `pre_proc.py`.
- **Paper:** Kim et al., MRM 2023;90:583–595, DOI 10.1002/mrm.29674 (`papers/deep3.pdf`). The review file `claude/paper_reviews/07_Kim2023_MRM_H-CNN.md` named in the brief does not exist, so the paper itself was read.
- **Existing re-implementation:** `code/baselines.py :: KimHCNN` ("re-implemented from the papers (no public code used)").

## Difference table

| Item | Paper | Official code | `baselines.KimHCNN` | Faithful `KimHCNNPaper` (this job) |
|---|---|---|---|---|
| Topology | partially shared trunk: shallow layers → ATT, deeper layers → CBF (Fig. 2B) | **one** trunk: 3×3×3 conv → 1×1 → 1×1 → **ATT head**; same features → 1×1 ×3 → **CBF head** | **two separate networks**: ATT net; CBF net fed the PWIs + predicted ATT (cascade) | as official code |
| First layer | 3×3×3 conv on 3×3×3 patches | `Conv3D(45, 3, relu, valid)` on 3×3×3 patches | `Conv3d(K, 32, 3, replicate pad)` (+ a second one in the CBF net) | `Conv3d(K, 45, 3)`, replicate pad (fully convolutional; = patch mode at interior voxels, tested) |
| Hidden width | 45 kernels (chosen from 5–65) | 45 everywhere | 32 → 64 → 32 | 45 |
| Depth to ATT / CBF | 3 shared → ATT; 3 more → CBF | 3 → ATT; 6 → CBF | 3 → ATT; 3 (separate net) → CBF | 3 → ATT; 6 → CBF |
| ATT dependence of CBF | implicit (deeper layers on shared features) | implicit; ATT output **not** fed back (`con=False`) | explicit: predicted ATT is an input channel of the CBF net | implicit, as official |
| Activations | ReLU in hidden layers | ReLU in hidden layers **and on both outputs** | ReLU hidden; **sigmoid bounds**: CBF = 200·σ, ATT = 0.1 + 4·σ | ReLU hidden and outputs (no bounds) |
| Target units / scaling | ATT in ms, CBF in mL/100 g/min (all tables) | raw labels from the NIfTI maps, no scaling | CBF / 60, ATT[s] / 1.5 inside the loss | raw: ATT in **ms**, CBF in mL/100 g/min (assumption A1) |
| Loss | RMSE | `loss_rmse` per output (batch RMSE), outputs summed with equal weight | RMSE per target on scaled targets, summed, brain-masked | RMSE(ATT ms) + RMSE(CBF), masked (A1, A2) |
| Training voxels | brain mask (GM + WM) with ATT < 3962.5 ms (= 3000 ms longest PLD + 962.5 ms max slice delay) | patches whose centre is in the mask | all brain voxels | brain & ATT < longest PLD + 0 slice delay = 3.025 s (A2) |
| Input | PWIs + slice-timing delay map | `PWI_timing.nii`, whitened **x / mean(x) − 1** (train: mean of all training patches; test: mean over the brain) | 100·ΔM/M0, no whitening | ΔM/M0 whitened x / c − 1, with c a fixed training-distribution mean (A3) |
| Slice-timing channel | yes (27.5 ms/slice) | yes (7th channel for 6 PLDs) | no | no (adaptation (a)) |
| Initialisation | Xavier uniform | Keras default: glorot_uniform kernels, zero biases | PyTorch default (Kaiming-uniform, a = √5) | Xavier uniform, zero biases |
| Optimiser | Adam; LR 1e-3 (chosen from 0.1–0.0001) | Adam(lr 1e-3, β 0.9/0.999, ε 1e-8), no weight decay | train.py AdamW (lr 2e-3, wd 1e-4) | Adam lr 1e-3, β 0.9/0.999, ε 1e-8, wd 0 |
| LR schedule / stopping | stop if the training-error decrease at the 10th epoch < 1e-4 | ReduceLROnPlateau(×0.5, patience 10), EarlyStopping(val, patience 30), 200 epochs, 20 % validation split | lite2d budget rules | brief: lite2d_nb_3 budget (40,000 slabs), warm-up + cosine shape, early stop after 25,000 with patience 3 (adaptation) |
| Batch | not stated | 256 patches (= 256 voxels) | 8 slabs | 8 slabs of 6×48×48 (brief) |
| Parameters | **18,992** (6 PLDs + timing; text p. 593) | 18,992 by construction | **14,562** (PLD3; docstring says "~19k") | **14,132** (PLD3, no timing); 18,992 with K = 6 + timing (both tested) |
| Uncertainty output | no | no | no | no |

Parameter count check: 7·27·45 + 45 + 2·(45·45 + 45) + (45 + 1) + 3·(45·45 + 45) + (45 + 1) = 18,992; with 3 input channels: 3·27·45 + 45 + … = 14,132.

## Unavoidable adaptations

- (a) **No slice-timing channel.** Our simulator has a 3-D readout with no slice delay, so the map would be constant.
- (b) **PLD3** = 1.525 / 2.025 / 3.025 s. The paper trains one network per PLD subset, so this is consistent with it.
- (c) **Fully convolutional inference with replicate padding** on the 3×3×3 first layer.
  - The official test mode uses a valid convolution on the whole volume and leaves the border voxels at 0.
  - Interior voxels are identical to patch mode (test: max |Δ| 7e-9).
- (d) **Training regime from the brief** (simulator, slabs, budget, cosine shape, batch 8) replaces the official 200 epochs with ReduceLROnPlateau / EarlyStopping. AMP fp16 is used, as for the other models.

## Assumptions (code silent or not applicable as written)

- **A1 Target units:** the official code feeds raw labels. The paper reports ATT in ms everywhere, so the targets are ATT in ms and CBF in mL/100 g/min.
  - Consequence: the summed RMSE loss is dominated by ATT, because typical ATT errors are ~100 ms against CBF errors of ~5.
  - That matches the official code's behaviour, if its labels were in ms.
  - Alternative: the scaling in baselines.py (CBF / 60, ATT / 1.5 s), which balances the two terms.
- **A2 Training mask:** brain voxels with ATT < 3.025 s, which is the paper's "longest PLD + maximum slice delay" with zero slice delay.
  - Alternative: the paper's literal 3.9625 s.
  - Voxels above the limit are excluded from the loss only; they are still predicted and tested.
- **A3 Whitening constant:** a fixed scalar c = mean ΔM/M0 over brain voxels of the training distribution, used at training and test.
  - The official test rule (divide by each test volume's own brain mean) would rescale every test slab by its own mean CBF and erase absolute CBF information on our small test slabs.
  - With a fixed c, the whitening is a fixed affine rescaling, which is harmless.
- **A4 Output ReLU:** kept as in the official code.
  - At Xavier initialisation with zero biases, only ~0.1 % of CBF outputs are positive on random inputs.
  - If training stalls with dead outputs, the brief's divergence rule (non-finite loss or rising validation loss) may not catch it. It would be reported, not changed.

## Unit tests (`code/kim_compare/tests_kim.py`, results in `tests.json`): all pass
- **Parameters:** 18,992 (paper configuration) and 14,132 (PLD3).
- **Shapes:** 6×48×48 and 24×64×64.
- **Branch structure:**
  - the ATT output has zero gradient with respect to layers 4–6 and the CBF head, and a non-zero gradient with respect to layers 1–3;
  - CBF depends on layers 4–6 and not on the ATT head.
- **Patch equivalence:** fully convolutional and patch-wise outputs agree at interior voxels (max |Δ| 7.5e-9).
- **Initialisation:** Xavier-uniform bound and zero biases.
- **Whitening:** x / c − 1.
