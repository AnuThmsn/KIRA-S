# E00 — Reproduce the H-DELM target benchmark
Status: failed (blocked — benchmark source not found)     Date: 2026-12-15 – 2026-12-15

## Question
Can the benchmark behind the target table ("H-DELM (Proposed)": Bayesian, NLLS, WDM, DNN, H-DELM at SNR 10 and 15) be located and one of its baselines reproduced, so that KIRA-S can be trained and tested on the same distribution?

## What was changed
Nothing. No code, data, checkpoint or result was modified; no training was run.

## Setup — what was searched (read-only)
- The job brief leaves the source as `<FILL IN: path to the notebook/scripts/data ...>`; no path was supplied.
- Searched all of `D:\fiinal year project\` (excluding caches/checkpoints) for the method name (`H-DELM`, `HDELM`, `DELM`) and for the table's exact numbers (H-DELM 4.0357 / 3.1610 / 0.3579 / 3.2563, DNN 4.1092 / 3.2233 / 3.2821, Bayesian 4.228 / 0.3688 / 3.409, NLLS 5.541 / 0.4770 / 5.098, WDM 5.048 / 0.4734 / 4.340) in .ipynb, .py, .md, .txt, .csv, .json, .tex files, and in the text layer of all 63 PDFs (PyMuPDF). **No file contains the table or the name H-DELM.** The few numeric hits were coincidental digit matches (e.g. 4.2280…, CSV columns in dnn_pld_reduction).

## Closest candidate (does NOT reproduce the table)
`D:\fiinal year project\s7 work\notebooks\dnn-elm-noise (7).ipynb` and `dnn-ishida-paper-2-trial.ipynb` (DNN-G, ELM, DNN+ELM "Hybrid", Residual ELM):
- PLDs [1.525, 2.025, 2.525, 3.025] s, τ 1.8 s, T1a 1.66 s, T1t 1.2 s, α 0.85; CBF 0–100, ATT 0.5–3.0 s; Rician noise via separate control/label magnitudes (X = Mc + Ml); N_train 1,000,000, N_val 100,000; evaluation on a 2,392-point physiological grid; seed 42, ELM seeds 0–4.
- Their printed SNR 10 / 15 results: DNN+ELM CBF RMSE 4.2420 / 3.5315 (notebook 7) and 4.2001 / 3.4953 (ishida-paper-2-trial); DNN-G 4.2676 / 3.5560 and 4.2256 / 3.5309. Table: H-DELM 4.0357 / 3.2563, DNN 4.1092 / 3.2821. ATT: notebooks ~0.30 / 0.25 RMSE vs table 0.358 / 0.309. **Not a match** (differences far beyond rounding), so the table was produced with a different version, data set or SNR definition.
- `D:\fiinal year project\dnn  for  ASL parameter estimation\experiments_unet_4pld\audit\snr_wise_model_comparison.md` cites a different "historical PDF" table (Bayesian 5.030 / 3.968 at SNR 10, Residual ELM 4.2580) — also not the target table.
- WDM is defined in the Ishida 2024 papers and `s6 work\new approach\weighted_delay_approach.ipynb`; none of these contain the target numbers.

## Results
None. Per the brief ("If it does not match, or the source cannot be found, STOP"), Stages 1–5 were not started.

## Conclusion
The target benchmark could not be located on D:, so no valid "better than H-DELM" comparison is possible yet. Needed from the user: the notebook/script (or Kaggle notebook + dataset) that produced the table, ideally with the saved test signals and the DNN/H-DELM weights or predictions.

## Notes / issues
- Reading outside `s8 work` was read-only; nothing was written outside `s8 work\kira_net\`.
