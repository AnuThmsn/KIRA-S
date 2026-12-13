# Step 0 — Inventory (brief v2)

Date: 2026-12-13.

## The existing code is not on this machine

The brief names existing code in the project root. A full search of `D:\` and of the user profile on `C:\` (read only) found none of it:

| Expected | Found? |
|---|---|
| `code\asl_sim_v2.py`, `asl_datasets.py`, `ia_sap_v2.py`, `iasap_inference.py` | No |
| IL-NPE code, checkpoints and priors | No |
| `nap_asl\` (including `nap_asl\code\phantoms.py`) | No |
| Existing NLLS code; `evaluate.py`, `analyse.py` | No |
| `env_setup\activate_asl.ps1`, `envs\asl` venv | No |
| Existing frozen test sets | No |

The project root holds only `papers\` (21 PDFs) and `.github\`.

**Decision (confirmed by the user, 2026-12-13): build from the brief alone.**
- The section 1 constants and model are used as written (they override existing code in any case).
- `phantoms.py` (fractal GM/WM/CSF on a 4× finer grid, averaged down) and `vessel_tree.py` are written from scratch.
- NLLS is written from scratch: `lm.py`, a batched Levenberg–Marquardt solver on the GPU.
- The system Python 3.10.11 (`C:\Users\...\Python310`) is used in place of `envs\asl`. It already has torch 2.5.1+cu121, numpy 2.2.5, scipy 1.15.3, psutil 7.2.1, PyYAML and matplotlib 3.10.8, so nothing is installed. `envguard.py` redirects every cache and temp path to D:.
- The activate-script check reports "not found".

## 1. Kinetic model and constants
`asl_sim_v2.py` is unavailable, so there are no differences to list. `configs/physics.yaml` holds:

| Constant | Value |
|---|---|
| τ | 1.8 s |
| T1b | 1.65 s (R1a = 1/T1b) |
| α | 0.85 |
| λ | 0.9 mL/g |
| eps | 1e-12 |
| PLD base grid | 1.525, 2.025, 2.525, 3.025 s |
| PLD6 | 0.525, 1.025, 1.525, 2.025, 2.525, 3.025 s |
| PLD3 | chosen by CRLB (see `pld_choice.md`) |

The model is single-T1: there is no T1t and no flow term in the decay.

## 2. Noise model and SNR
Implemented as in section 4f:
- complex Gaussian noise on control and label;
- PWI = |C + n₁| − |L + n₂|;
- SNR = mean GM ΔM at PLD 1.525 s / σ of one PWI.

σ of one PWI is taken as √2·σₙ, where σₙ is the per-channel noise SD of each image. 1.525 s is in both protocols, so the noise per average is identical for KIRA-3 and KIRA-6.

## 3. Phantom generator (NAP-ASL)
Unavailable. New implementation following section 4c.

## 4. NLLS code
None. New batched LM solver.

## 5. IL-NPE CBF/ATT priors
Unavailable. The section 4d prior is used.

## Literature PLD schedules (papers\, for baseline context only)

| Paper | PLDs (s) | τ (s) |
|---|---|---|
| Kim et al. 2023 (H-CNN) | 0, 0.6, 1.2, 1.8, 2.4, 3.0; best 3-subset (0, 1.2, 1.8) | 1.8 |
| Li & Wang | 0.2, 0.7, 1.2, 1.7, 2.2 | 1.5 |
| Luciw et al. 2022 (3D U-Net) | 0.1, 0.5, 0.9, 1.3, 1.7, 2.1 | 1.5 |

Our baselines are retrained on PLD3 and PLD6 with the section 1 constants.

## Decisions and deviations
1. **Macrovascular timing.** The arterial bolus is in the voxel for t ∈ [ATT_a, ATT_a + τ] after labelling starts, so the boxcar is sampled at readout time TI = τ + w (Chappell et al. 2010).
2. **Dispersion implementations.**
   - The brief's numerical model (10 ms grid, conv1d) is implemented and serves as the test reference.
   - The simulator uses its exact closed form (regularised incomplete gamma) for speed. The closed form also matches quadrature to about 1e-12.
   - The conv1d grid runs backwards from each readout time, so no cell straddles TI.
   - The kernel's CDF masses are not renormalised after truncation at 5 s, because longer lags cannot reach any readout.
   - The two implementations agree to 7e-5 of peak signal. In the θ → 0 limit they match the plain model to 9e-6 (conv1d) and 3e-6 (closed form).
3. **Partial-volume truth.** The signal is pGM·S(CBF_GM, ATT_GM) + pWM·S(CBF_WM, ATT_WM); CSF contributes nothing. The ground truth is:
   - CBF = pGM·CBF_GM + pWM·CBF_WM;
   - ATT = flow-weighted mean of ATT_GM and ATT_WM.

   Metrics use voxels with GM or WM fraction ≥ 0.5, as the brief specifies.
4. **M0 normalisation.** ȳ and σ̂ are divided by the brain-median M0 before the model, with no weights. The M5 head also subtracts log(M0/median M0), because ΔM scales with voxel M0. Joint scale equivariance is unaffected.
5. **PLD3 CRLB regularisation.** See `pld_choice.md`. The plain mean CRLB is infinite for every subset, because ATT ≤ w₁ is unidentifiable. The prior's information is added (a Bayesian CRLB).
