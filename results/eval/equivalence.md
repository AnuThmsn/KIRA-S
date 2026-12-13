# Pre-registered equivalence test: KIRA-3 vs KIRA-6

Paired TOST on per-patch GM MAE over the 300 test_main patches.
- Margins (fixed in advance): ±2 mL/100 g/min (CBF), ±0.05 s (ATT).
- α = 0.05; the 90 % CI of the mean difference (KIRA-3 − KIRA-6) must lie inside the margins.
- Band rows use GM voxels within that ATT band; patches without such voxels are dropped.

| Target | Voxels | Claim status | n | mean diff | 90 % CI | p (TOST) | verdict |
|---|---|---|---|---|---|---|---|
| CBF | all GM | claimed | 300 | 0.69 | [0.65, 0.74] | 3.37e-140 | **equivalent** |
| CBF | GM band A | claimed | 300 | 0.65 | [0.61, 0.70] | 1.31e-150 | **equivalent** |
| CBF | GM band B | claimed | 300 | 0.60 | [0.56, 0.64] | 1.2e-168 | **equivalent** |
| CBF | GM band C | claimed | 157 | 1.81 | [1.55, 2.07] | 0.114 | **not shown equivalent** |
| ATT | GM band B | claimed | 300 | 0.031 | [0.028, 0.033] | 4.05e-31 | **equivalent** |
| ATT | GM band C | claimed | 157 | 0.048 | [0.040, 0.055] | 0.312 | **not shown equivalent** |
| ATT | GM band A | expected to fail: not identifiable with PLD3 | 300 | 0.093 | [0.089, 0.097] | 1 | **not shown equivalent** |
| ATT | all GM | not claimed (includes band A) | 300 | 0.059 | [0.056, 0.062] | 1 | **not shown equivalent** |