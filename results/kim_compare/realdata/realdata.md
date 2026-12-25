# Real data (sub-15/16/17, seg2): LK2D-NB vs Kim H-CNN vs NLLS (consistency only, no ground truth)

brain_x = brain & extracted brain; GM / WM = brain_x & pv > 0.7; tissue = brain_x & pv_CSF <= 0.5; CSF = brain_x & pv_CSF > 0.7. Held-out 2.525 s: RMSE of the Buxton re-synthesis from each method's CBF / ATT, in units of sigma_2525 (NLLS-4 used that PLD). NB and Kim: 3-seed mean maps (seed SD in brackets).

| Subject | Method | GM CBF | WM CBF | GM/WM | GM ATT (s) | WM ATT (s) | CBF > 100 (tissue) | CSF CBF median | held-out brain | GM | WM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-15 | LK2D-NB (3-seed mean) | 30.4 (0.0) | 20.3 (0.0) | 1.50 (0.00) | 1.39 (0.02) | 1.54 (0.02) | 0.0000 | 27.5 | 2.09 (0.01) | 2.10 | 2.00 |
| sub-15 | Kim H-CNN (3-seed mean) | 30.5 (0.0) | 20.4 (0.1) | 1.49 (0.01) | 1.47 (0.00) | 1.56 (0.01) | 0.0000 | 29.1 | 2.06 (0.01) | 2.08 | 1.96 |
| sub-15 | NLLS-4 (uses 2.525 s) | 30.6 | 20.5 | 1.49 | 1.33 | 1.46 | 0.0000 | 29.4 | 1.58 | 1.62 | 1.46 |
| sub-15 | NLLS-3 | 30.7 | 20.6 | 1.49 | 1.30 | 1.39 | 0.0000 | 29.1 | 2.15 | 2.17 | 2.07 |
| sub-16 | LK2D-NB (3-seed mean) | 26.6 (0.4) | 22.0 (0.1) | 1.21 (0.01) | 1.82 (0.04) | 1.78 (0.01) | 0.0000 | 18.5 | 3.06 (0.06) | 3.20 | 2.88 |
| sub-16 | Kim H-CNN (3-seed mean) | 27.0 (0.2) | 22.2 (0.2) | 1.21 (0.01) | 1.89 (0.00) | 1.76 (0.01) | 0.0000 | 21.2 | 3.05 (0.09) | 3.12 | 2.90 |
| sub-16 | NLLS-4 (uses 2.525 s) | 26.0 | 21.8 | 1.19 | 1.78 | 1.61 | 0.0000 | 20.9 | 1.85 | 1.85 | 1.86 |
| sub-16 | NLLS-3 | 27.6 | 22.4 | 1.24 | 1.78 | 1.56 | 0.0001 | 21.4 | 3.32 | 3.45 | 3.11 |
| sub-17 | LK2D-NB (3-seed mean) | 22.3 (0.1) | 18.0 (0.1) | 1.24 (0.01) | 1.71 (0.02) | 1.94 (0.01) | 0.0000 | 17.6 | 2.17 (0.02) | 2.16 | 2.08 |
| sub-17 | Kim H-CNN (3-seed mean) | 22.8 (0.2) | 18.5 (0.3) | 1.23 (0.01) | 1.73 (0.01) | 1.90 (0.02) | 0.0000 | 19.8 | 2.17 (0.07) | 2.15 | 2.16 |
| sub-17 | NLLS-4 (uses 2.525 s) | 22.8 | 17.8 | 1.28 | 1.67 | 1.80 | 0.0000 | 19.5 | 1.41 | 1.43 | 1.33 |
| sub-17 | NLLS-3 | 22.9 | 18.3 | 1.25 | 1.62 | 1.79 | 0.0000 | 19.8 | 2.41 | 2.38 | 2.37 |
