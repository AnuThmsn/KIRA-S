Per-voxel maps for test_main (kira3_final = KIRA3_*, kira6_final = KIRA6_*), 10 patches per file, arrays [10, 24, 64, 64] (pv [10, 3, ...], pi [10, 3, ...]).
cbf_true, att_true: ground truth. brain, metric (GM or WM >= 0.5 within brain; the evaluation mask), pv, lesion.
<model>_cbf: reported CBF; _cbf_oracle: M5 fed true ATT + true regime; _cbf_lognormal: exp(mu + var/2) - 1;
_att, _att_var: ATT mean and variance (mixture); _var_log_cbf: variance of log CBF; _l1p_mu, _l1p_var: mean and variance of log(CBF + 1); _flag: P(regime 0 or 2); _pi: regime probabilities.
snr: per patch; patch_index: position in test_main (0-299).
