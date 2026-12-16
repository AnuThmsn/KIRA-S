# LK2D-NB on the real data (LOCAL ONLY — never commit; subjects by ID only)

Model: KIRA-Lite-2D without a noise input (checkpoints/lite2d_nb_3/best.pt; results/lite2d_nb_3/README.md). Inputs exactly as the
lite2d_3 real-data run (results/realdata/README.md): ΔM = Perfusion/100, M0 = mean of the four M0, brain = mask & M0 > 500,
τ 1.8 s, the same GMM tissue fractions, n_avg 4, PLDs 1.525 / 2.025 / 3.025 s, 2.525 s held out. No σ̂ needed: a placeholder is
passed and ignored — checked bit-exact against option-A σ, × 0.5 and × 2 on every subject.
Code: code/realdata/run_nb.py, nb_tables.py.

Maps: nb/<sub>/lk2d_nb_{cbf,att,cbf_sd,att_sd,flag}.nii.gz.
Figures: nb/figures/<sub>_lk2d_nb.png (3 slices × CBF / ATT, as before) and <sub>_side_by_side_nb_slice20.png
(NLLS-4 | NLLS-3 | LK2D option-A σ | LK2D-NB). Panel titles give the 1st–99th percentile in the brain slice (as the earlier figures).
Tables: nb/tables.md (timing, tissue statistics, held-out 2.525 s, agreement with NLLS-4, σ̂ movement, SNR (b)). nb.json: everything.

Summary:
- LK2D-NB's real-data maps are close to lite2d_3's: GM/WM CBF within 0.4 ml/100 g/min, GM ATT within 0.03 s; brain RMS difference
  CBF 2.2–2.6, ATT 0.09–0.13 s — about the same size as lite2d_3's own movement when its σ̂ is halved or doubled (CBF RMS 2.2–3.4,
  ATT 0.07–0.11 s). LK2D-NB has nothing to tune: its maps do not move.
- Held-out 2.525 s brain residual (RMSE/σ): LK2D-NB 1.94 / 2.45 / 1.94 vs lite2d_3 1.93 / 2.50 / 1.95 vs NLLS-3 2.11 / 2.79 / 2.33
  (sub-15 / 16 / 17). No CIs (voxels are correlated).
- Agreement with NLLS-4 is slightly lower than lite2d_3's (CBF CCC 0.85–0.90 vs 0.87–0.91; ATT CCC 0.66–0.76 vs 0.74–0.77).
- SNR (b) at SNR 10 (the only level below every native SNR): LK2D-NB's CBF moves slightly more than lite2d_3's (4.55 / 1.80 / 3.13
  vs 4.18 / 1.61 / 2.89) and its ATT slightly less (0.088 / 0.038 / 0.063 vs 0.093 / 0.043 / 0.078); both far less than NLLS-3.
- GM/WM CBF ratio remains 0.83–1.05 for every model (data issue noted in the main README).
