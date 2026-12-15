# Signal-level experiments — index

| ID | Name | Stage | Status | One-line result | Folder |
|---|---|---|---|---|---|
| E00 | benchmark | 0 | done | s7 'Experiment H' benchmark reproduced bit-exactly (data normalisation and saved DNN-G SNR table identical). Table DNN row not reproducible from saved weights → target = beat DNN-G (paired) and the table row (unpaired). | [E00_benchmark](E00_benchmark/) |
| E01 | kiras_bm | 1 | failed (divergence rule) | Stopped at epoch 25: val NLL rose 3 epochs in a row (+2 %, +2 %, +1.4 %) while val RMSE kept improving, 0 skipped steps — noise, not divergence. Best epoch 22. | [E01_kiras_bm](E01_kiras_bm/) |
| E01r | kiras_bm_cont | 1 | done (REF) | Test SNR 10: CBF RMSE 4.316 (DNN-G 4.268), ATT 0.304 (0.303), ATT MAE 0.2075 (0.2105). E01 continued from its epoch-25 checkpoint with divergence rule v2 (3 rises AND > 10 % of max(abs(best),1) above best) | [E01r_kiras_bm_cont](E01r_kiras_bm_cont/) |
| E02 | mlp_bm | 1 | done | Test SNR 10: CBF RMSE 4.538 (DNN-G 4.268), ATT 0.302 (0.303); CBF worse, ATT tie | [E02_mlp_bm](E02_mlp_bm/) |
| E05 | bayes_mmse | 1 (analysis) | done | Bayes optimum without SNR info (DNN's information): CBF RMSE 4.238 / 3.560, ATT 0.302 / 0.262 — DNN-G within 0.03 / 0.001. E05b strict protocol-aware bound (SNR known, CBF ≥ 10): 4.058 / 3.293, ATT 0.292 / 0.243 — the table DNN CBF row sits at this bound (needs SNR information). | [E05_bayes_mmse](E05_bayes_mmse/) |
| E11 | wide_deep | 1 | failed (divergence rule v2) | Val NLL unstable (spike at epoch 21, 3 rises to +0.40 above best at epoch 25); best epoch 18 kept | [E11_wide_deep](E11_wide_deep/) |
| E16 | lognormal_mean | 1 | screened: keep | Eval-only on E01r: CBF MAE 15 −0.027 [−0.043, −0.012], CBF RMSE 15 −0.056 on val | [E16_lognormal_mean](E16_lognormal_mean/) |
| E01v3 | ref | 1 | done (REF, rule v3) | Test SNR 10 / 15: CBF RMSE 4.279 / 3.575 (DNN-G 4.268 / 3.556; Bayes 4.238 / 3.560), ATT MAE 0.2076 / 0.1758 (DNN-G 0.2105 / 0.1802, better). CBF tie at SNR 15, +0.03 at SNR 10. | [E01v3_ref](E01v3_ref/) |
| E16v3 | lognormal_mean | 1 | screened: keep | Eval-only on E01v3: CBF RMSE 15 −0.039 [−0.053, −0.023] on val | [E16v3_lognormal_mean](E16v3_lognormal_mean/) |
| E06 | bayes_kira | 2–3 (analysis) | done | Bayes optimum on KIRA's signal benchmark (ybar + σ̂, SNR marginalised): KIRA-S3 +8 % CBF RMSE, +5 % ATT RMSE above it on test_signal; KIRA-S6 +6 % / +4 %. Real headroom for Stages 2–3. | [E06_bayes_kira](E06_bayes_kira/) |
| E15a | lin_cbf005 | 1 | aborted | Stopped at epoch 26 when the queue switched to rule v3 (had not failed); superseded by E15av3 | [E15a_lin_cbf005](E15a_lin_cbf005/) |
| E15av3 | lin_cbf005 | 1 | screened: keep | λ_lin = 0.05: val CBF MAE −0.018 / −0.015, RMSE −0.026 / −0.016 (SNR 10 / 15), ATT MAE −0.0006 / −0.0009, all CIs exclude 0 | [E15av3_lin_cbf005](E15av3_lin_cbf005/) |
| E15b | lin_cbf010 | 1 | screened: not kept | λ_lin = 0.10: val CBF MAE +0.035 / +0.039, ATT MAE +0.002 worse (CIs exclude 0) | [E15b_lin_cbf010](E15b_lin_cbf010/) |
| E18 | band_weights | 1 | screened: keep | ATT-band loss weights: val CBF RMSE −0.056 / −0.036, CBF MAE −0.040 / −0.032 (SNR 10 / 15); ATT RMSE +0.004 worse (1.3 %, within 2 % tolerance) | [E18_band_weights](E18_band_weights/) |
| E14v3 | log_tokens | 1 | screened: keep | log-signal token feature: val CBF MAE −0.018 / −0.017, CBF RMSE −0.023 / −0.011 (n.s. at 15); ATT MAE +0.0012 worse (0.5 %, within tolerance) | [E14v3_log_tokens](E14v3_log_tokens/) |
| E13bv3 | snr_logu_bench | 1 | screened: keep (marginal) | training SNR log-U 5-500: only CBF MAE 15 −0.017 [−0.031, −0.002] significant; ATT RMSE +0.002 / +0.003 worse (≤ 0.8 %) | [E13bv3_snr_logu_bench](E13bv3_snr_logu_bench/) |
| E70_diag | diag | B (CBF gap) | done | 82 % of KIRA-S3's CBF MSE gap to Bayes at SNR 2–5, excess variance; oracle σ closes 1/3 of the CBF RMSE gap without retraining (via SNR information, not the M2 weights) | [E70_diag](E70_diag/) |
