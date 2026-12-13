# KIRA-Net v2 — how to run

All commands run from `kira_net\code\` with the system Python 3.10.11 (torch 2.5.1+cu121). The project path contains spaces, so quote it.

```powershell
Set-Location "D:\fiinal year project\s8 work\kira_net\code"
```

Every entry script imports `envguard.py` first. It redirects these to D: for that process only:
- TEMP, TMP, TMPDIR, pycache → `kira_net\tmp`;
- the torch, HF, XDG, CUDA, matplotlib and pip caches → `s8 work\cache`.

No user or system environment variable is changed. `diskguard.py` stops a job cleanly if C: drops below 3 GB or D: below 10 GB after cleanup.

## 0. Checks and fixed choices
| Step | Command | Output |
|---|---|---|
| Startup report (free space, cache paths, temp-on-D test) | `python startup_report.py` | console |
| Physics tests | `python tests\test_physics.py` | `results\physics_curves.png` |
| LM solver tests | `python tests\test_lm.py` | console |
| Model tests | `python tests\test_model.py` | console |
| Metric tests (CCC hand example, TOST) | `python tests\test_metrics.py` | console |
| PLD3 choice (frozen; re-running only regenerates the doc) | `python pld_choice.py` | `docs\pld_choice.md`, `configs\physics.yaml` |

## 1. Data
| Step | Command | Notes |
|---|---|---|
| Vessel-tree bank | `python build_tree_bank.py` | about 1.7 h on a GTX 1650; resumable; `data\tree_bank\bank.pt` (393 MB) |
| Residual basis | `python residual_basis.py` | `data\residual_basis.pt`, `results\residual_basis.{png,json}` |
| Simulator checks | `python sim_checks.py` | `results\phantom_examples\`, `results\sim_histograms.png`, `results\sim_checks.json` |
| Frozen evaluation sets | `python eval_sets.py` (or name one set: `val`, `test_main`, `test_shift`, `calib`) | `data\eval\<set>\` + SHA-256 `manifest.json` |

The evaluation sets are frozen. `eval_sets.py` refuses to overwrite an existing set. To regenerate a set deliberately, delete its folder first. The same seeds reproduce it exactly.

Training data is never written to disk: every training patch is generated on the GPU from a fresh seed.

## 2. Training
`python train.py <config>`. Configs live in `configs\`; ablations are in `configs\ablations\`.

| Run | Config | Minimum budget |
|---|---|---|
| KIRA-6 | `kira6.yaml` | 150,000 patches |
| KIRA-3 | `kira3.yaml` | 150,000 |
| KIRA-3-D (distillation from KIRA-6) | `kira3_distill.yaml` | 50,000 |
| Baselines | `kim3/kim6/luciw3/luciw6/qtmnet3/qtmnet6.yaml` | 60,000 each |
| Ablations | `ablations\abl_*.yaml` | 60,000 each |

Options:
- `--smoke`: one short epoch.
- `--overfit`: 4 fixed patches.
- `--max-epochs N`: stop after N epochs.

**Resume.** Re-run the same command. It loads the latest `checkpoints\<run>\epoch_NNNN.pt`, plus the fp32 master weights and optimizer state in `epoch_NNNN_opt.pt`, and continues with the same seed stream.

**Checkpoints.**
- Each epoch writes fp16 weights. Only the last 2 epochs and `best.pt` are kept.
- Optimizer files are deleted when a run finishes, which writes `FINISHED`.

**Background queues.** `python jobs.py <queue.json>` runs steps in order:
- a crashed step is restarted up to 5 times, and training resumes from its last checkpoint;
- a disk-guard stop (exit code 3) halts the queue.

Status is written to `logs\queue_<name>_status.json`; each step's output goes to `logs\<step>.out`. Re-launching the same queue skips steps already done.

## 3. Calibration
`python calibrate.py` uses the calib set only. It writes `checkpoints\<run>\conformal.json` for each KIRA model.

## 4. Evaluation
- `python evaluate.py test_main test_shift` runs every method whose checkpoint exists, plus NLLS-3/6. It writes per-patch sufficient statistics to `results\eval\`.
- `python report_tables.py` writes:
  - `results\main_table.md/.csv`;
  - in `results\eval\`: stratified tables, paired differences, `equivalence.md` (pre-registered TOST), secondary metrics and figures.

## 5. Report
`results\report.md`.
