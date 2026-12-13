# Pre-registered equivalence test: KIRA-3 vs KIRA-6

Paired TOST on per-patch GM MAE over the 300 test_main patches.
- Margins (fixed in advance): ±2 mL/100 g/min (CBF), ±0.05 s (ATT).
- α = 0.05; the 90 % CI of the mean difference (KIRA-3 − KIRA-6) must lie inside the margins.
- Band rows use GM voxels within that ATT band; patches without such voxels are dropped.

| Target | Voxels | Claim status | n | mean diff | 90 % CI | p (TOST) | verdict |
|---|---|---|---|---|---|---|---|
| CBF | all GM | claimed | 300 | 0.81 | [0.76, 0.87] | 3.61e-109 | **equivalent** |
| CBF | GM band A | claimed | 300 | 0.65 | [0.60, 0.69] | 5.05e-142 | **equivalent** |
| CBF | GM band B | claimed | 300 | 0.70 | [0.66, 0.74] | 3.12e-145 | **equivalent** |
| CBF | GM band C | claimed | 157 | 2.91 | [2.45, 3.38] | 0.999 | **not shown equivalent** |
| ATT | GM band B | claimed | 300 | 0.033 | [0.031, 0.035] | 1.51e-35 | **equivalent** |
| ATT | GM band C | claimed | 157 | 0.074 | [0.060, 0.088] | 0.998 | **not shown equivalent** |
| ATT | GM band A | expected to fail: not identifiable with PLD3 | 300 | 0.096 | [0.092, 0.100] | 1 | **not shown equivalent** |
| ATT | all GM | not claimed (includes band A) | 300 | 0.064 | [0.060, 0.067] | 1 | **not shown equivalent** |