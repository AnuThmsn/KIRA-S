# KIRA-6-2D training: per-epoch wall time and time-to-target

Target = within 5 % of kira6_final's final val MAE (epoch 8): CBF <= 2.1609 (final 2.0580), ATT <= 0.04081 s (final 0.03887). Val = 64 frozen patches, voxels with GM or WM >= 0.5.
Epoch wall time includes validation (val_time_s where logged). kira6_final's wall times are from its own run (2026-12-13), not a re-run.

## kira6_final

| epoch | phase | wall (s) | of which val (s) | cumulative (min) | val MAE CBF | val MAE ATT (s) |
|---|---|---|---|---|---|---|
| 1 | A | 969 | — | 16.1 | 4.3170 | 0.15790 |
| 2 | B | 811 | — | 29.7 | 2.9300 | 0.08575 |
| 3 | B | 818 | — | 43.3 | 2.4420 | 0.05686 |
| 4 | B | 814 | — | 56.9 | 2.4650 | 0.05372 |
| 5 | B | 829 | — | 70.7 | 2.1540 | 0.04511 |
| 6 | B | 836 | — | 84.6 | 2.1090 | 0.04154 |
| 7 | C | 841 | — | 98.6 | 2.0860 | 0.04124 |
| 8 | C | 837 | — | 112.6 | 2.0580 | 0.03887 |

Time-to-target: CBF epoch 5 (70.7 min); ATT epoch 8 (112.6 min)

## kira6_2d

| epoch | phase | wall (s) | of which val (s) | cumulative (min) | val MAE CBF | val MAE ATT (s) |
|---|---|---|---|---|---|---|
| 1 | A | 726 | 23 | 12.1 | 3.7750 | 0.13080 |
| 2 | B | 742 | 23 | 24.5 | 3.0900 | 0.10930 |
| 3 | B | 753 | 22 | 37.0 | 2.5850 | 0.06645 |
| 4 | B | 742 | 22 | 49.4 | 2.5220 | 0.05539 |
| 5 | B | 748 | 22 | 61.8 | 2.2800 | 0.05291 |
| 6 | B | 783 | 22 | 74.9 | 2.1490 | 0.04459 |
| 7 | C | 794 | 22 | 88.1 | 2.0970 | 0.04322 |
| 8 | C | 767 | 23 | 100.9 | 2.0670 | 0.04213 |

Time-to-target: CBF epoch 6 (74.9 min); ATT not reached

kira6_2d final val MAE: CBF 2.0670 vs 2.0580, ATT 0.04213 vs 0.03887 (kira6_final); mean epoch wall 757 s vs 844 s.