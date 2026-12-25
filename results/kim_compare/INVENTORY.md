# kim-compare inventory (2026-12-26, before the publication-grade plan of PREREG.md)

Everything below was produced under the first Kim brief (Steps A–D, 8-epoch budget). It is kept unchanged. Under the new plan, test_main / test_snr_slab / Bench-H are DEVELOPMENT sets and these 8-epoch results are development results only.

Nothing was running when the new brief arrived (driver finished 2026-12-26 01:12:56; shared timing 01:13; real data afterwards), so no run was stopped.

## Checkpoints (originals in kira_net/checkpoints/<run>/; copies of best.pt/config/meta/FINISHED committed in checkpoints/<run>/)

| Run | Status | Epochs | best.pt SHA-256 |
|---|---|---|---|
| kim_paper3_s1 | FINISHED (8-epoch budget) | 8 | `f4def1e22d2cacec47e535b65c09e77fc57ebf02fe2bcaf7ef8fce706b4e3bff` |
| kim_paper3_scaled_s1 | FINISHED (8-epoch budget) | 8 | `5336c4c31af7c6b2722cb7855f6f20110d3dd529440e6a90228c10e33e6b347e` |
| kim_paper3_scaled_s2 | FINISHED (8-epoch budget) | 8 | `90c8c3aa1f8e3f2d8889cf48898594815799336f526ec323ab91a19fc2751d83` |
| kim_paper3_scaled_s3 | FINISHED (8-epoch budget) | 8 | `451f480783c3d7b86bd5fbbbb04683f9b338afdf6ee9826e36c9fc6b3d000745` |
| kim_paper3_s1_INCOMPLETE_20261225_2315 | crashed at step 757 of epoch 2 (fp16 overflow; Amendment 1); kept, not used | 1 | `b20e4bfd1165c4774e03be179f4586b4923d199ba4edfd519d4267ccab7ed456` |

Also in kira_net/checkpoints (not copied; originals): kim_paper3_*/epoch_0008.pt (resume state), INCOMPLETE run epoch_0001(_opt).pt. Pre-existing, not from this job: kim3_bench (old baselines.KimHCNN, Bench-H era).

## Logs (copied to logs/; originals in kira_net/logs/)

kim_driver.log, kim_select.out, kim_paper3_{s1,scaled_s1,scaled_s2,scaled_s3}{.log,_train.out,_check.out,_eval.out}, kim_paper3_s1*_INCOMPLETE_20261225_2315*. Smoke logs not copied.

## Results (results/kim_compare/)

- STEP_A_FAITHFULNESS.md, tests.json, train_stats.json, README.md (pre-registration of the first brief + Amendment 1)
- checks/*.json (stall/dead-ReLU checks at epochs 1, 3, 8; select.json = variant choice on validation), checks/incomplete/
- driver_state.json; eval/<run>/ (test_main, test_snr_slab, Bench-H subset: DEVELOPMENT); analysis.json; timing.json
- realdata/ (realdata.json/.md, infer_log.json, figures/*_slice20.png; NIfTI maps git-ignored)
- DEV_8EPOCH_TABLES.md (tables_kim.py)

## Reused in the new plan

- KimHCNNPaper, A1–A4, Amendment 1 (fp32 trunk, where-masked loss); variant choice kim_paper3_scaled (val norm-RMSE 0.13674 vs raw 0.17009).
- lite2d_3_e20 (seed 1234, 20 epochs, best epoch 19), best.pt SHA-256 `e1055b1533a11aaa902ea1dd6ddf20d66c2d5d95b9b29094395ff6f72db90c78`.
