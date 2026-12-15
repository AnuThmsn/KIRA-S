# Pre-registered equivalence test: KIRA-3 vs KIRA-6

Paired TOST on per-patch GM MAE over the 300 test_main patches.
- Margins (fixed in advance): ±2 mL/100 g/min (CBF), ±0.05 s (ATT).
- α = 0.05; the 90 % CI of the mean difference (KIRA-3 − KIRA-6) must lie inside the margins.
- Band rows use GM voxels within that ATT band; patches without such voxels are dropped.

| Target | Voxels | Claim status | n | mean diff | 90 % CI | p (TOST) | verdict |
|---|---|---|---|---|---|---|---|
| CBF | all GM | claimed | 300 | 0.53 | [0.49, 0.58] | 6.8e-160 | **equivalent** |
| CBF | GM band A | claimed | 300 | 0.53 | [0.49, 0.58] | 7.89e-152 | **equivalent** |
| CBF | GM band B | claimed | 300 | 0.50 | [0.46, 0.54] | 5.36e-182 | **equivalent** |
| CBF | GM band C | claimed | 157 | 0.83 | [0.66, 1.01] | 1.99e-21 | **equivalent** |
| ATT | GM band B | claimed | 300 | 0.018 | [0.016, 0.019] | 2.88e-116 | **equivalent** |
| ATT | GM band C | claimed | 157 | 0.015 | [0.011, 0.020] | 9.66e-24 | **equivalent** |
| ATT | GM band A | expected to fail: not identifiable with PLD3 | 300 | 0.097 | [0.092, 0.102] | 1 | **not shown equivalent** |
| ATT | all GM | not claimed (includes band A) | 300 | 0.052 | [0.049, 0.055] | 0.878 | **not shown equivalent** |