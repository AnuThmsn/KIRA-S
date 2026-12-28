"""kim-explore (EXPLORATORY): freeze new checkpoints by SHA-256 after their health check, before any test-set evaluation
(PREREG_EXPLORE.md 3). Adds entries to results/kim_explore/freeze.json; never changes an existing entry (refuses on mismatch).
Usage: python code/kim_explore/kx_freeze.py <run> [...]"""
import kx_common as KX  # noqa: I001

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import common  # noqa: E402

if __name__ == "__main__":
    f = KX.RES / "freeze.json"
    fz = json.loads(f.read_text()) if f.exists() else {}
    for run in sys.argv[1:]:
        s = KX.setting_of_run(run)
        assert run not in KX.FROZEN
        if not (KX.CK / run / "FINISHED").exists():
            raise SystemExit(f"{run}: not finished")
        if not (KX.RES / "health" / s / f"{run}.json").exists():
            raise SystemExit(f"{run}: no health record (health check must come first)")
        sha = common.sha256_file(KX.CK / run / "best.pt")
        if run in fz and fz[run] != sha:
            raise SystemExit(f"{run}: frozen SHA-256 differs from the checkpoint now ({fz[run]} vs {sha})")
        fz[run] = sha
        fz.setdefault("_times", {})[run] = time.strftime("%Y-%m-%d %H:%M:%S")
        print(run, sha)
    f.write_text(json.dumps(fz, indent=1))
