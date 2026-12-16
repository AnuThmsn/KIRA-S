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
| E70_ref | ref | B (CBF gap) | superseded (record) | kiras3 retrained, whole-val RMSE selection: best epoch 27, trades high-SNR accuracy for SNR 2–5 (val SNR 40–60 CBF RMSE 0.982 vs kiras3 0.901) → selection switched to mid-SNR bands, see README | [E70_ref](E70_ref/) |
| E71a | sigma_pool | B | record (whole-val selection) | best epoch 11; CBF RMSE all −0.023 but > 2 % worse at SNR 10–60 → re-run as E71a2 | [E71a_sigma_pool](E71a_sigma_pool/) |
| E71b (aborted) | m2_equal_w | B | aborted at epoch 3 | stopped for the selection change; re-run as E71b_m2_equal_w | [E71b_selall_aborted](E71b_selall_aborted/) |
| E70b_ref | ref | B (CBF gap) | done (REF) | kiras3 retrained with rule v3 + mid-SNR band RMSE selection: bit-identical to kiras3 (best epoch 53); test gap = E06's KIRA-S3 gap | [E70b_ref](E70b_ref/) |
| E71a2 | sigma_pool | B | screened: keep | pooled σ̂: val CBF RMSE −0.029 [−0.039, −0.020] (SNR 2–5 −0.060), CBF MAE −0.011; ATT unchanged; small (≈ 2–3 % of the val gap) | [E71a2_sigma_pool](E71a2_sigma_pool/) |
| E71b | m2_equal_w | B | screened: keep (conflicts with E71a2) | equal M2 weights: CBF better at SNR ≥ 5 (−0.01 to −0.02 RMSE), not at SNR 2–5; overall n.s.; E71a2 preferred for E78 | [E71b_m2_equal_w](E71b_m2_equal_w/) |
| E71c | pool_feat | B | screened: keep | pooled-noise scalar into g + router: CBF RMSE −0.038 / −0.026 at SNR 5–10 / 10–20, nothing at SNR 2–5; overall CBF n.s.; ATT MAE −0.0004 | [E71c_pool_feat](E71c_pool_feat/) |
| E72a | lin_cbf005 | B | screened: not kept | linear CBF loss λ 0.05: val CBF RMSE +0.043 overall, +0.102 at SNR 2–5 (worse); opposite of the s7 result | [E72a_lin_cbf005](E72a_lin_cbf005/) |
| E72b | lin_cbf002 | B | screened: keep (weak) | linear CBF loss λ 0.02: val CBF RMSE −0.011, SNR 2–5 −0.038; +0.013–0.017 above SNR 5; sign disagrees with λ 0.05 | [E72b_lin_cbf002](E72b_lin_cbf002/) |
| E73 | cbf_mix | B | screened: keep | 2-component mixture CBF head: val CBF RMSE −0.171 [−0.197, −0.147] (33 % of the val gap closed); test_signal CBF RMSE 5.089 (old 5.223, 33 % closure), MAE 2.845 (27 %); success criterion just missed | [E73_cbf_mix](E73_cbf_mix/) |
| E73m | cbf_mix_median | B (eval only) | screened: not kept | mixture median vs mean on E73: better at SNR 2–5, > 2 % worse at SNR 5–20 → E78 keeps the mean | [E73m_cbf_mix_median](E73m_cbf_mix_median/) |
| E74 | wide | B | screened: not kept | trunk width 128 (202k params vs 80k): val CBF n.s. (+0.005), ATT RMSE +0.0007; gap is not capacity | [E74_wide](E74_wide/) |
| E75 | data2x | B | screened: not kept | 4M truths, same steps: val CBF RMSE +0.057 overall, +0.111 at SNR 2–5, +5 % at 40–60; equal in the selection bands, earlier checkpoint (epoch 33) | [E75_data2x](E75_data2x/) |
| E78 | combined | C | done (test once) | E73 + E71a2 + E71c + E72b: test_signal CBF RMSE 5.021 (ref 5.223, 50 % closure), MAE 2.804 (46 %); ATT RMSE +0.0012 → criterion not met (by 0.001 on CBF RMSE, and ATT) | [E78_combined](E78_combined/) |
| E78_s2 | combined_seed2 | C | done (test once) | seed 1234: CBF RMSE 5.122 / MAE 2.864 (25 % closure); ATT not worse | [E78_s2](E78_s2/) |
| E78_s3 | combined_seed3 | C | done (test once) | seed 5678: CBF RMSE 4.991 / MAE 2.794 (57 %); ATT not worse; meets the thresholds alone (not a pre-selected model) | [E78_s3](E78_s3/) |
| E79 | ensemble | C | done (test once) | 3 seeds of E78: CBF RMSE 5.026 / MAE 2.812 (49 % / 42 % closure), ATT not worse → criterion not met by 0.006; single seeds 5.045 ± 0.069 | [E79_ensemble](E79_ensemble/) |
| E78_pld6 | combined_pld6 | C | done (test once) | E78 config at PLD6: CBF RMSE 4.332 vs old KIRA-S6 4.297 (closure −15 %); better at SNR 5–20, worse at 2–5 (+0.12); voxels +0.11; ATT ≈ → not confirmed (1 seed, no PLD6 protocol reference) | [E78_pld6](E78_pld6/) |
