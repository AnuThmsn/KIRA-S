# E00 — Reproduce the target benchmark (DNN row)
Status: done (benchmark reproduced bit-exactly; the table's DNN row is not reproducible from any saved weights)     Date: 2026-12-15

## Question
Can the benchmark behind the target table be re-created exactly, so that KIRA-S can be trained and tested on the same
distribution and the same test signals as the DNN? (User, 2026-12-15: "just compare the DNN only, get better results than the DNN".)
The first pass (README_first_pass_blocked.md) stopped because no path was given; the user then pointed to `s7 work`.

## Source (read-only)
- Notebook: `D:\fiinal year project\s7 work\notebooks\dnn-elm-noise (7).ipynb` ("Experiment H").
- Weights: `D:\fiinal year project\s7 work\saved weights\exp g-h\` (DNN-G CBF/ATT nets, X_mean/X_std, target mean/std).
- Read-only copies with SHA-256: `kira_net/data/benchmark/` (`MANIFEST.sha256`). Text dump for reading: `kira_net/tmp/s7src/`.

## Benchmark protocol (ported verbatim to `bench.py`)
- Physics: single-compartment pCASL, PLDs [1.525, 2.025, 2.525, 3.025] s, τ 1.8 s, T1t 1.2 s, T1a 1.66 s, α 0.85, β 0.75 (background suppression), λ 0.9; SCALE 1e5.
- Noise: X = Mc + Ml, each magnitude sqrt((S + e1)² + e2²), e ~ N(0, SIG_REF_SC / SNR), SIG_REF_SC = signal at CBF 50, ATT 1.6 s, PLD 2.0 s = 334.2039.
- Training data: CBF ~ U(0, 100), ATT ~ U(0.5, 3.0), SNR uniform over {5, 8, 10, 12, 15, 20, 30, 50, 100, 200, 500, ∞}; train 1,000,000 (rng 42), val 100,000 (rng 99), random test 100,000 (rng 7).
- Test (the SNR table): 2,392-point grid CBF linspace(10, 100, 46) × ATT linspace(0.5, 3.0, 52), one realisation per SNR level from `default_rng(123)` consumed in the SNR order above. Metrics: RMSE, MAE, bias, Lin's CCC (population variances). Predictions clamped to the training ranges.
- DNN-G: two ELU MLPs on standardised X (CBF 5×128, ATT 4×64), MSE on standardised targets, Adam 1e-3, batch 512, patience 10. Input is X only (no SNR information).

## Checks
| Check | Result |
|---|---|
| Signal at CBF 50, ATT 1.5 s | [485.16655, 319.84150, 210.85251, 139.00254] = notebook |
| SIG_REF_SC | 334.2038963941252 |
| `make_data.py`: regenerated train set → X_mean / X_std / target mean, std | identical to the saved exp g-h files (max abs diff 0.0) |
| `reproduce_dnn.py`: saved DNN-G on the seed-123 grid | identical to the notebook's printed DNN-G SNR table |

## Results (`reproduce_dnn.md`)
| Model | SNR | CBF RMSE | CBF MAE | CBF CCC | ATT RMSE | ATT MAE | ATT CCC |
|---|---|---|---|---|---|---|---|
| table DNN row | 10 | 4.1092 | 3.2233 | 0.9895 | 0.3583 | 0.2333 | 0.8610 |
| DNN-G (saved, reproduced) | 10 | 4.2676 | 3.2983 | 0.9871 | 0.3026 | 0.2105 | 0.9046 |
| table DNN row | 15 | 3.2821 | 2.4624 | 0.9936 | 0.3090 | 0.2028 | 0.8987 |
| DNN-G (saved, reproduced) | 15 | 3.5560 | 2.7040 | 0.9911 | 0.2625 | 0.1802 | 0.9293 |

The table's DNN row matches none of the saved weights (CBF better than DNN-G, ATT worse; `version 3` weights belong to a different simulator, X_mean differs) and no notebook output contains it.

## Conclusion — target used from Stage 1 on
- KIRA-S is trained on exactly the DNN's data (the regenerated 1M / 100k sets, `data/benchmark/sets/`) and tested on the identical seed-123 grid signals.
- "Better than the DNN" requires both: (a) better than the saved DNN-G, **paired on the same test signals** (with bootstrap CIs); and (b) better than the table's DNN row (unpaired; its signals cannot be regenerated, so only a point comparison). Per metric the stricter value is the table row for CBF and DNN-G for ATT.
- Extra test realisations (same rng continued, 20 per SNR) are used only for confidence intervals; the headline numbers use realisation 0 = the table protocol.

## Notes / issues
- Reading outside `s8 work` was read-only; nothing was written outside `s8 work\kira_net\`.
