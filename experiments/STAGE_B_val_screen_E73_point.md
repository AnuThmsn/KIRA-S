# Stage-B validation screen vs E73_cbf_mix (KIRA val, 200,000 signals, PLD3; paired 95 % block-bootstrap CIs)

Keep rule (pre-registered): at least one CBF/ATT MAE/RMSE in {all, SNR 2–5, 5–10} drops by more than its CI half-width, and no CBF/ATT MAE/RMSE in {all and the five SNR bins} is worse by > 2 %. Gap to Bayes on the first 30,000 val signals (RMSE vs posterior mean, MAE vs posterior median); closure = (gap_ref − gap) / gap_ref.

Reference values (all / 2–5 / 5–10): CBF_RMSE 5.2258 / 8.7567 / 4.7606; CBF_MAE 2.9339 / 6.1242 / 3.2529; ATT_RMSE 0.2849 / 0.3997 / 0.2961; ATT_MAE 0.1879 / 0.2947 / 0.2117

| Candidate | Keep | CBF RMSE all | CBF MAE all | CBF RMSE 2–5 | CBF MAE 2–5 | CBF RMSE 5–10 | ATT RMSE all | ATT MAE all | closure CBF RMSE / MAE (all) | closure ATT RMSE / MAE (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| E73m_cbf_mix_median | no | -0.020 [-0.050, +0.012] | -0.023 [-0.035, -0.011] | -0.106 [-0.177, -0.040] | -0.129 [-0.163, -0.091] | +0.105 [+0.069, +0.143] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +11 % / +9 % | +0 % / +0 % |

## Reasons

- E73m_cbf_mix_median: drops ['CBF MAE all', 'CBF MAE snr2-5', 'CBF RMSE snr2-5']; worse > 2 %: ['CBF RMSE snr5-10 (+2.2 %)', 'CBF RMSE snr10-20 (+2.3 %)']

## All strata (difference vs reference; gap to Bayes in brackets)

### E73m_cbf_mix_median

| Stratum | CBF RMSE | CBF MAE | ATT RMSE | ATT MAE |
|---|---|---|---|---|
| all | -0.0197 [-0.0495, +0.0116] (+0.3859) | -0.0234 [-0.0346, -0.0109] (+0.1959) | +0.0000 [+0.0000, +0.0000] (+0.0141) | +0.0000 [+0.0000, +0.0000] (+0.0071) |
| snr2-5 | -0.1065 [-0.1770, -0.0401] (+0.6962) | -0.1290 [-0.1631, -0.0912] (+0.5464) | +0.0000 [+0.0000, +0.0000] (+0.0279) | +0.0000 [+0.0000, +0.0000] (+0.0191) |
| snr5-10 | +0.1047 [+0.0692, +0.1425] (+0.2574) | +0.0315 [+0.0142, +0.0494] (+0.1334) | +0.0000 [+0.0000, +0.0000] (+0.0095) | +0.0000 [+0.0000, +0.0000] (+0.0055) |
| snr10-20 | +0.0638 [+0.0374, +0.0935] (+0.1564) | +0.0184 [+0.0091, +0.0292] (+0.0606) | +0.0000 [+0.0000, +0.0000] (+0.0073) | +0.0000 [+0.0000, +0.0000] (+0.0035) |
| snr20-40 | +0.0238 [+0.0070, +0.0431] (+0.1214) | +0.0047 [+0.0004, +0.0110] (+0.0349) | +0.0000 [+0.0000, +0.0000] (+0.0047) | +0.0000 [+0.0000, +0.0000] (+0.0012) |
| snr40-60 | +0.0067 [-0.0017, +0.0171] (+0.0846) | +0.0010 [-0.0009, +0.0033] (+0.0158) | +0.0000 [+0.0000, +0.0000] (-0.0029) | +0.0000 [+0.0000, +0.0000] (-0.0013) |

Reference gap to Bayes (val 30k): all CBF RMSE +0.432, MAE +0.214; snr2-5 CBF RMSE +0.863, MAE +0.680; snr5-10 CBF RMSE +0.165, MAE +0.086; snr10-20 CBF RMSE +0.079, MAE +0.033; snr20-40 CBF RMSE +0.084, MAE +0.026; snr40-60 CBF RMSE +0.068, MAE +0.011

