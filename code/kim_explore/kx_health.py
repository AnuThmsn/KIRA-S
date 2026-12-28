"""kim-explore (EXPLORATORY): training-health checks for the new runs (PREREG_EXPLORE.md 3), with the unchanged probes of
code/kim_compare/health.py (val, val_shift, val_ood, val_snr; M0 x 10 invariance; noise-free physics probes; pure-noise
no-signal test; loss-mask report) at the run's setting PLDs. Validation data only. Output: results/kim_explore/health/<setting>/<run>.json
Usage: python code/kim_explore/kx_health.py <run> [...]"""
import sys

import kx_common as KX  # noqa: I001  (envguard first)

if __name__ == "__main__":
    for run in sys.argv[1:]:
        setting = KX.setting_of_run(run)
        assert run not in KX.FROZEN, f"{run} is frozen (kim_compare); its health record is read from results/kim_compare/health"
        HH = KX.patch_health(setting)
        print(f"health {run}: setting {setting}, plds {HH.PLD3}", flush=True)
        HH.evaluate_run(run)
