# LK2D training-step benchmark and attention variants (bench_lite2d.py = bench_train.py)

Phase-B training steps, batch 8 slabs of 6 × 48 × 48, AMP fp16, GPU otherwise idle (GTX 1650), 2026-12-16. Components with
torch.cuda.synchronize() between them (30 steps kira3_fix, 60 steps LK2D, after 10 warm-up steps); unsynced = real throughput;
profiler = 3 steps (self CUDA time per step). Epoch estimate = 562 steps × unsynced step + one validation pass.

| Variant | params | sim | prep | fwd + loss | backward | optimiser | step synced | step unsynced | aten::bmm (attention) | val pass (s) | est. min / epoch | vs kira3_fix | peak VRAM train / val (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kira3_fix (KiraNet, 3-D) | 129,487 | 0.262 | 0.027 | 0.208 | 1.876 | 0.0064 | 2.381 | 2.374 | 1.3896 | 18.5 | 22.54 | 100% | 1.86 / 0.48 |
| LK2D einsum (KiraNet's attention) | 36,116 | 0.276 | 0.028 | 0.100 | 0.857 | 0.0054 | 1.267 | 1.256 | 0.6933 | 12.0 | 11.97 | 53% | 0.91 / 0.34 |
| LK2D pad 3 → 4 tokens | 36,116 | 0.262 | 0.028 | 0.118 | 0.245 | 0.0052 | 0.658 | 0.722 | 0.0434 | 12.7 | 6.97 | 31% | 1.01 / 0.40 |
| LK2D SDPA (bool mask) | 36,116 | 0.255 | 0.027 | 0.103 | 0.235 | 0.0051 | 0.625 | 0.622 | 0.0648 | 11.9 | 6.02 | 27% | 0.96 / 0.46 |
| LK2D broadcast multiply-sum (no bmm) — **chosen** | 36,116 | 0.259 | 0.026 | 0.095 | 0.189 | 0.0052 | 0.575 | 0.571 | 0.0000 | 11.5 | 5.54 | 25% | 0.91 / 0.35 |

All four LK2D attention variants are the same function (code/tests_lite2d.py: encoder max |Δ| 0 / 3.6e-7 / 3.0e-7 for
pad4 / sdpa / bcast vs einsum). With K = 3 tokens the einsum path's batched 3 × 3 matmuls (aten::bmm) dominate the backward pass
(0.69 s / step); padding to 4 tokens cuts bmm to 0.043 s, SDPA to 0.065 s, and the broadcast form removes bmm entirely
(attention becomes elementwise multiply-sums). **Chosen: bcast** (fastest exact option), fixed in configs/lite2d_3.yaml
(arch.attn: bcast) before training. Op tables: *_profile.txt.
