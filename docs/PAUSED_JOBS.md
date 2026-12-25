# Paused jobs (written 2026-12-25 ~22:40, before the Kim H-CNN comparison, branch kim-compare)

The user asked for the running jobs to be paused (not cancelled) so that the Kim 2023 H-CNN comparison can run now.
Nothing below was deleted, edited or committed by the Kim job. The Kim job uses its own worktree
`D:\fiinal year project\s8 work\kira_net_kim_wt` (branch kim-compare, from lite2d d2c37fa); the main checkout
`kira_net\` stays on lite2d-ablations and `kira_net_adni_wt\` on adni-nb, both untouched.

## Inventory at pause time

| Job | Branch | State | Stopped PIDs | Last completed work |
|---|---|---|---|---|
| Ablations (lite2d-ablations) | lite2d-ablations (main checkout, last commit e403c39) | paused 2026-12-25 22:31 at user request | queue supervisor abl_rest (8380), queue supervisor abl_evals (2156, was waiting for abl_rest), training abl_heads3 (13468) | Q3: 5 runs trained + tested, interim table; Stage 2 analyses; abl_heads1 trained (8 epochs, not yet tested); abl_heads3 at epoch 5 of 8 (checkpoint `checkpoints/abl_heads3/epoch_0005.pt` + `_opt.pt`, written 2026-12-24 18:55, loads OK) |
| ADNI NB job | adni-nb (worktree kira_net_adni_wt, 2bf4874) | not running: Stages 0-5 complete | none | complete |
| ADNI 6-subject comparison (compare6) | adni-nb | not running: complete (run6 + analyze6 done 2026-12-24 17:37) | none | complete; the abl_rest step compare6_gpu_slot2 will skip (run6_done.json exists) |

Other queue status files in `logs/` that are not "complete" (bm_stage1c/d, dnn_bench, e7_stageB, followup, kira_lite_L2a, lite_A1,
sig_eval, sig_k3, sig_k6) belong to old, abandoned queues; no supervisor or chain script for them is running. No python process was
running and the GPU was idle (nvidia-smi 0 %, 0 MiB) when this file was written.

## Must be redone

- abl_heads3 epoch 6 (partial, ~25 % done when paused) is redone from epoch_0005.pt. This run was also interrupted twice by
  Windows sleep (2026-12-24 ~19:00 and 2026-12-25 ~01:03; CUDA "unknown error" on wake), resumed from epoch_0005 each time:
  not bit-identical to an uninterrupted run (noted for the ablation report). Queue retries used: 2 of 5.

## Resume commands (in this order; run from the main checkout, branch lite2d-ablations)

```bash
cd "/d/fiinal year project/s8 work/kira_net/code"
# 1. Ablation training queue (finished steps are skipped via logs/queue_abl_rest_status.json; abl_heads3 resumes from epoch_0005)
python jobs.py "D:/fiinal year project/s8 work/kira_net/configs/queues/abl_rest.json"
# 2. In a second shell: Q1/Q2 evals + shared timing, starts when abl_rest is complete
python jobs.py "D:/fiinal year project/s8 work/kira_net/configs/queues/abl_evals.json" --after abl_rest
```

Remaining after resume: abl_heads3 (rest), heads4, heads6, noattn, b0, b1, b2, b4, b5, k3, k5, k9 (~9.5 h awake), then 13 evals +
timing (~25 min), then compare_abl.py q1/q2, finalist seeds, Stage 4 real data, Stage 5 report.
