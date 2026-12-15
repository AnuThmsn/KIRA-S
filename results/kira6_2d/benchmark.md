# KIRA-6-2D: training benchmark and KIRA-3 epoch profile

Generated 2026-12-14T04:06:33. Phase-B training steps (re-synthesis on), batch 8 slabs of 6 x 48 x 48, AMP fp16, GPU otherwise idle. Component times use torch.cuda.synchronize() between components (so they add up to the synchronised step time); 'unsynced' = real throughput without the extra syncs. Validation = one full pass over the 64-patch val set (24 x 64 x 64).

## 200 training steps: kira6_final vs kira6_2d

| Component (s/step, mean) | kira6_final | kira6_2d |
|---|---|---|
| simulation | 0.2647 | 0.2641 |
| input prep | 0.0469 | 0.0471 |
| forward + loss | 0.3195 | 0.3004 |
| backward | 0.7732 | 0.6421 |
| optimiser | 0.0067 | 0.0068 |
| forward + backward | 1.0926 | 0.9425 |
| step, synced (s) | 1.4116 | 1.2612 |
| step, unsynced (s) | 1.3978 | 1.2577 |
| validation pass (s) | 23.8 | 22.5 |
| peak VRAM, training (GB) | 2.61 | 2.59 |
| peak VRAM, validation (GB) | 0.68 | 0.68 |
| estimated epoch (562 steps + val, min) | 13.5 | 12.2 |
| parameters | 129,487 | 107,791 |

kira6_2d / kira6_final: forward+backward x0.863, step x0.900, validation x0.945, peak training VRAM x0.993.

## One KIRA-3 epoch (562 steps + validation), component profile

| Component | KIRA-3 total (s) | KIRA-3 s/step | KIRA-6 s/step (200-step run) | KIRA-3 / KIRA-6 |
|---|---|---|---|---|
| simulation | 147.5 | 0.2625 | 0.2647 | 0.99 |
| input prep | 15.4 | 0.0274 | 0.0469 | 0.58 |
| forward + loss | 116.8 | 0.2078 | 0.3195 | 0.65 |
| backward | 1053.8 | 1.8751 | 0.7732 | 2.43 |
| optimiser | 3.8 | 0.0067 | 0.0067 | 1.01 |
| validation | 17.4 | | 23.8 (per pass) | 0.73 |
| **epoch total** | **1355 s = 22.6 min** | | | |

Logged kira3_final epochs: ~1,370 s; kira6_final epochs 2-8: ~820 s (logs/kira{3,6}_final.log).

## torch.profiler: largest per-step differences in self CUDA time (KIRA-3 − KIRA-6)

| op | KIRA-3 CUDA s/step | KIRA-6 CUDA s/step | diff | KIRA-3 calls/step | KIRA-6 calls/step |
|---|---|---|---|---|---|
| aten::bmm | 1.3924 | 0.1176 | +1.2748 | 14 | 14 |
| aten::mm | 0.1428 | 0.2812 | -0.1385 | 23 | 23 |
| aten::addmm | 0.0501 | 0.1006 | -0.0505 | 11 | 11 |
| aten::native_layer_norm | 0.0260 | 0.0520 | -0.0259 | 4 | 4 |
| aten::native_layer_norm_backward | 0.0238 | 0.0472 | -0.0234 | 4 | 4 |
| aten::copy_ | 0.0534 | 0.0732 | -0.0198 | 634 | 655 |
| aten::select | 0.0311 | 0.0399 | -0.0088 | 773 | 992 |
| aten::sort | 0.0188 | 0.0264 | -0.0076 | 58 | 82 |
| aten::nonzero | 0.0223 | 0.0298 | -0.0075 | 68 | 92 |
| aten::as_strided | 0.0440 | 0.0503 | -0.0063 | 2495 | 2814 |
| aten::t | 0.0000 | 0.0061 | -0.0061 | 0 | 158 |
| aten::index | 0.0227 | 0.0288 | -0.0060 | 90 | 114 |
| aten::zero_ | 0.0054 | 0.0000 | +0.0054 | 142 | 0 |
| aten::masked_fill_ | 0.0000 | 0.0053 | -0.0053 | 0 | 33 |
| aten::gt | 0.0053 | 0.0000 | +0.0053 | 76 | 0 |

Full op tables: results/kira6_2d/bench/*_profile.txt.