# KIRA-Net — multi-PLD pCASL CBF/ATT estimation (simulation study)

Final-year project. Learned estimation of cerebral blood flow (CBF) and arterial transit time (ATT) from multi-delay
pCASL, comparing a 3-PLD protocol (CRLB-chosen, [1.525, 2.025, 3.025] s) with a 6-PLD protocol
([0.525 … 3.025] s). Everything is simulated (single-T1 Buxton model, fixed constants: τ 1.8 s, T1b 1.65 s, α 0.85, λ 0.9).

Two experiments:

| Experiment | Models | Code | Results |
|---|---|---|---|
| Spatial (3D slabs, 24×64×64 test patches) | KIRA-3, KIRA-6 vs NLLS-3/6; pre-registered TOST equivalence | `code/` | `results/report.md`, `results/main_table.md`, `results/eval/`, `results/unseen_comparison.md`, preliminary run in `results/preliminary_fast/` |
| Voxel-wise (signals) | KIRA-S3/S6, MLP-3/6, NLLS-3/6, plus spatial KIRA-3/6 on identical voxels; SNR sweep | `code/signal/` | `results/signal/` (`signal_table.md`, `snr_sweep_table.md`, `snr_3v6_comparison.md`, plots, `diagnosis/`) |

## Layout
- `code/` — simulator (`kira_sim.py`, `phantoms.py`, `vessel_tree.py`), physics (`physics.py`), model (`model.py`), training
  (`train.py`), NLLS (`lm.py`), evaluation (`evaluate.py`, `report_tables.py`, `metrics.py`), job queue (`jobs.py`),
  environment/disk guards (`envguard.py`, `diskguard.py`), tests in `code/tests/`.
- `code/signal/` — voxel-wise experiment (`sig_data.py`, `sig_model.py`, `sig_train.py`, `sig_eval.py`, `sig_report.py`,
  `sig_tests.py`, `sig_diag.py`).
- `configs/` — YAML configs and job queues (`configs/queues/`).
- `checkpoints/` — best weights (fp16) and run metadata for every trained model; archived runs are prefixed `_`.
- `data/` — only manifests (SHA-256) and small files are versioned; see below.
- `docs/` — how to run (`docs/README.md`), PLD choice (`docs/pld_choice.md`), running log (`docs/progress.md`).
- `logs/` — training/evaluation logs.

## Data
The simulated data sets (≈2.5 GB) and the vessel-tree bank are not in the repository. They are rebuilt deterministically:
`python build_tree_bank.py`, `python eval_sets.py` and `python signal/sig_data.py` (from `code/`); compare against the
committed `manifest.json` hashes. See `docs/README.md` for the full run order.

## Requirements
Python 3.10, PyTorch 2.5 (CUDA), NumPy, SciPy, PyYAML, matplotlib, psutil. No compiled extensions or `torch.compile`.

## Caveats
Simulation only; single-T1 model; one training seed per model; reduced training budgets. See `results/report.md`.
