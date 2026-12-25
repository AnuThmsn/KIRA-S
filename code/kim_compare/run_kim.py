"""Driver for kim-compare Step C (results/kim_compare/README.md), one GPU job at a time, resumable (re-run continues where it stopped):
1. kim_paper3_s1 and kim_paper3_scaled_s1, each trained to epoch 1 -> stall check -> epoch 3 -> stall check -> complete -> final
   check; a stalled run is restarted once as <run>_bias (final-layer biases = training-target means), a diverged run once as
   <run>_lrhalf (LR halved); the original run is kept, not tested.
2. Variant choice on the validation set (kim_check.py select) -> seeds 4321 / 5678 of the chosen variant (same rules).
3. Each final run tested once (eval_kim.py).
A failed subprocess (e.g. CUDA error after Windows sleep) is retried up to 5 times; train.py resumes from the last epoch checkpoint.
State: results/kim_compare/driver_state.json (worktree). Log: kira_net/logs/kim_driver.log.
Usage: python code/kim_compare/run_kim.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401  (must be first)

import datetime as dt  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
CFGD = WT / "configs" / "kim_compare"
RES = WT / "results" / "kim_compare"
STATE = RES / "driver_state.json"
LOG = envguard.KIRA_ROOT / "logs" / "kim_driver.log"
CK = envguard.KIRA_ROOT / "checkpoints"
LOGS = envguard.KIRA_ROOT / "logs"
RETRIES = 5


def log(msg):
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(s):
    STATE.write_text(json.dumps(s, indent=1))


def call(args, out_name):
    for k in range(RETRIES + 1):
        with open(LOGS / f"{out_name}.out", "a", encoding="utf-8") as f:
            rc = subprocess.call([sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, cwd=str(WT / "code"))
        if rc == 0:
            return
        if rc == 3:
            log(f"{out_name}: disk guard stop (exit 3): driver halted")
            raise SystemExit(3)
        log(f"{out_name}: exit {rc} (attempt {k + 1}); retry in 30 s")
        time.sleep(30)
    log(f"{out_name}: failed {RETRIES + 1} times: driver halted")
    raise SystemExit(1)


def check(run):
    call([HERE / "kim_check.py", "stall", run], f"{run}_check")
    files = sorted((RES / "checks").glob(f"{run}_e*.json"), key=lambda p: int(p.stem.rsplit("_e", 1)[1]))
    r = json.loads(files[-1].read_text())
    log(f"{run} check at epoch {r['epoch']}: {r['verdict']} {r['reasons']} zero CBF {r['zero_cbf']:.4f} ATT {r['zero_att']:.4f}")
    return r["verdict"]


def derive(run, suffix, change):
    """Config for a restart: copy of <run>.yaml with a new name and one change."""
    src = (CFGD / f"{run}.yaml").read_text()
    d = yaml.safe_load(src)
    new = f"{run}_{suffix}"
    d["train"]["name"] = new
    if suffix == "bias":
        st = json.loads((RES / "train_stats.json").read_text())
        d["arch"]["kim_bias_init"] = st["target_means"][d["arch"]["kim_target"]]
    else:
        d["train"]["lr"] = d["train"]["lr"] / 2
    head = f"# {new}: restart of {run} under the pre-registered {change} rule (results/kim_compare/README.md); only that change.\n"
    (CFGD / f"{new}.yaml").write_text(head + yaml.safe_dump(d, sort_keys=False))
    return new


def train_checked(run, restart_allowed=True):
    """Train with the epoch-1 / epoch-3 checks; returns the final run name (run, run_bias or run_lrhalf)."""
    s = state()
    if s.get("final", {}).get(run):
        return s["final"][run]
    cfgp = CFGD / f"{run}.yaml"
    tk = HERE / "train_kim.py"
    verdict = "ok"
    if not (CK / run / "FINISHED").exists():
        for cap in (1, 3):
            if not (RES / "checks" / f"{run}_e{cap}.json").exists():
                call([tk, cfgp, "--max-epochs", str(cap)], f"{run}_train")
                verdict = check(run)
            else:
                verdict = json.loads((RES / "checks" / f"{run}_e{cap}.json").read_text())["verdict"]
            if verdict != "ok":
                break
        if verdict == "ok":
            call([tk, cfgp], f"{run}_train")
            verdict = check(run)
    final = run
    if verdict == "stalled" and restart_allowed:
        log(f"{run} stalled: restart once with bias init")
        final = train_checked(derive(run, "bias", "dead-ReLU"), restart_allowed=False)
    elif verdict == "diverged" and restart_allowed:
        log(f"{run} diverged: retrain once with LR halved")
        final = train_checked(derive(run, "lrhalf", "divergence"), restart_allowed=False)
    elif verdict != "ok":
        log(f"{run}: {verdict} after its one restart; kept as final and reported as such")
    s = state()
    s.setdefault("final", {})[run] = final
    s.setdefault("verdicts", {})[run] = verdict
    save(s)
    return final


def main():
    log("driver start")
    f1 = train_checked("kim_paper3_s1")
    f2 = train_checked("kim_paper3_scaled_s1")
    s = state()
    if "chosen" not in s:
        call([HERE / "kim_check.py", "select", f1, f2], "kim_select")
        sel = json.loads((RES / "checks" / "select.json").read_text())
        s = state()
        s["chosen_run_s1"] = sel["chosen"]
        s["chosen"] = "kim_paper3_scaled" if sel["chosen"] == f2 else "kim_paper3"
        save(s)
        log(f"variant choice (validation): {s['chosen']} ({ {r: round(v['norm_rmse'], 5) for r, v in sel['runs'].items()} })")
    base = s["chosen"]
    finals = [f1, f2] + [train_checked(f"{base}_s{k}") for k in (2, 3)]
    for r in finals:
        if not (RES / "eval" / r / "eval.json").exists():
            call([HERE / "eval_kim.py", r], f"{r}_eval")
            log(f"{r} tested")
    s = state()
    s["finals"], s["done"] = finals, True
    save(s)
    log(f"driver done: finals {finals}")


if __name__ == "__main__":
    main()
