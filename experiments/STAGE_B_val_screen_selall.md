# Stage-B validation screen vs E70_ref (KIRA val, 200,000 signals, PLD3; paired 95 % block-bootstrap CIs)

Keep rule (pre-registered): at least one CBF/ATT MAE/RMSE in {all, SNR 2–5, 5–10} drops by more than its CI half-width, and no CBF/ATT MAE/RMSE in {all and the five SNR bins} is worse by > 2 %. Gap to Bayes on the first 30,000 val signals (RMSE vs posterior mean, MAE vs posterior median); closure = (gap_ref − gap) / gap_ref.

Reference values (all / 2–5 / 5–10): CBF_RMSE 5.3660 / 8.8875 / 5.0067; CBF_MAE 3.0100 / 6.1859 / 3.3869; ATT_RMSE 0.2852 / 0.3957 / 0.3012; ATT_MAE 0.1885 / 0.2916 / 0.2148

| Candidate | Keep | CBF RMSE all | CBF MAE all | CBF RMSE 2–5 | CBF MAE 2–5 | CBF RMSE 5–10 | ATT RMSE all | ATT MAE all | closure CBF RMSE / MAE (all) | closure ATT RMSE / MAE (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| E71a_sigma_pool | no | -0.023 [-0.044, -0.003] | -0.002 [-0.008, +0.004] | -0.065 [-0.115, -0.020] | -0.003 [-0.027, +0.021] | -0.008 [-0.044, +0.030] | -0.0006 [-0.0012, -0.0001] | +0.0019 [+0.0016, +0.0022] | +6 % / +3 % | +13 % / -9 % |

## Reasons

- E71a_sigma_pool: drops ['CBF RMSE all', 'ATT RMSE all', 'CBF RMSE snr2-5', 'ATT MAE snr2-5', 'ATT RMSE snr2-5', 'CBF MAE snr5-10', 'ATT RMSE snr5-10']; worse > 2 %: ['ATT MAE snr10-20 (+2.3 %)', 'CBF RMSE snr20-40 (+3.3 %)', 'ATT MAE snr20-40 (+3.4 %)', 'ATT MAE snr40-60 (+3.7 %)']

## All strata (difference vs reference; gap to Bayes in brackets)

### E71a_sigma_pool

| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | -0.0234 [-0.0444, -0.0028] (+0.5747) | -0.0019 [-0.0078, +0.0044] (+0.3031) | -0.0006 [-0.0012, -0.0001] (+0.0127) | +0.0019 [+0.0016, +0.0022] (+0.0084) |
| snr2-5 | -0.0652 [-0.1148, -0.0198] (+0.9807) | -0.0028 [-0.0272, +0.0209] (+0.7654) | -0.0023 [-0.0039, -0.0008] (+0.0204) | -0.0012 [-0.0019, -0.0005] (+0.0137) |
| snr5-10 | -0.0079 [-0.0445, +0.0299] (+0.3960) | -0.0206 [-0.0312, -0.0111] (+0.2189) | -0.0012 [-0.0022, -0.0001] (+0.0132) | +0.0014 [+0.0006, +0.0022] (+0.0092) |
| snr10-20 | +0.0375 [+0.0053, +0.0700] (+0.3562) | +0.0070 [-0.0014, +0.0157] (+0.1537) | +0.0007 [-0.0005, +0.0018] (+0.0102) | +0.0035 [+0.0027, +0.0044] (+0.0076) |
| snr20-40 | +0.0535 [+0.0178, +0.0906] (+0.2941) | +0.0097 [+0.0010, +0.0201] (+0.0820) | +0.0018 [+0.0009, +0.0028] (+0.0052) | +0.0039 [+0.0033, +0.0045] (+0.0053) |
| snr40-60 | -0.0234 [-0.0698, +0.0191] (+0.1811) | -0.0029 [-0.0125, +0.0059] (+0.0342) | +0.0023 [+0.0017, +0.0030] (-0.0021) | +0.0035 [+0.0030, +0.0040] (+0.0018) |

Reference gap to Bayes (val 30k): all CBF RMSE +0.609, MAE +0.314; snr2-5 CBF RMSE +1.042, MAE +0.781; snr5-10 CBF RMSE +0.438, MAE +0.249; snr10-20 CBF RMSE +0.385, MAE +0.164; snr20-40 CBF RMSE +0.230, MAE +0.069; snr40-60 CBF RMSE +0.200, MAE +0.040

