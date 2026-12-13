"""Background job supervisor: runs a queue of steps in order, restarting crashed steps.

Usage: python jobs.py <queue.json>
queue.json: {"name": "...", "steps": [{"name": "...", "args": ["train.py", "kira6.yaml"]}, ...]}
A step that exits 0 is marked done (skipped on re-launch); exit 3 (disk guard) stops the queue;
any other exit is retried up to MAX_RETRIES times (training resumes from its last checkpoint).
"""
import envguard  # noqa: F401  (must be first)

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LOGS = envguard.KIRA_ROOT / "logs"
CODE = envguard.KIRA_ROOT / "code"
MAX_RETRIES = 5


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def wait_for(queue_name: str) -> None:
    """Block until another queue has finished (complete, stopped or failed)."""
    st = LOGS / f"queue_{queue_name}_status.json"
    while True:
        if st.exists():
            d = json.loads(st.read_text())
            if d.get("queue_state"):
                return
        time.sleep(60)


def main() -> None:
    if len(sys.argv) > 3 and sys.argv[2] == "--after":
        wait_for(sys.argv[3])
    qpath = Path(sys.argv[1])
    q = json.loads(qpath.read_text())
    status_p = LOGS / f"queue_{q['name']}_status.json"
    status = json.loads(status_p.read_text()) if status_p.exists() else {}
    status["supervisor_pid"] = os.getpid()
    status["started"] = now()
    sup_log = open(LOGS / f"queue_{q['name']}.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        sup_log.write(f"{now()} {msg}\n")
        sup_log.flush()

    def save() -> None:
        status_p.write_text(json.dumps(status, indent=2))

    for step in q["steps"]:
        st = status.setdefault(step["name"], {"state": "pending", "retries": 0})
        if st["state"] == "done":
            continue
        while True:
            st.update(state="running", started=now())
            save()
            log(f"start {step['name']}: {step['args']}")
            out = open(LOGS / f"{step['name']}.out", "a", encoding="utf-8")
            env = os.environ.copy()
            env.update(step.get("env", {}))
            rc = subprocess.call([sys.executable, *step["args"]], cwd=CODE, stdout=out, stderr=subprocess.STDOUT, env=env)
            out.close()
            log(f"exit {step['name']}: code {rc}")
            if rc == 0:
                st.update(state="done", ended=now())
                save()
                break
            if rc == 3:
                st.update(state="disk_guard_stop", ended=now())
                status["queue_state"] = "stopped_disk_guard"
                save()
                log("disk guard stop: queue halted")
                return
            st["retries"] += 1
            if st["retries"] > MAX_RETRIES:
                st.update(state="failed", ended=now())
                status["queue_state"] = f"failed at {step['name']}"
                save()
                log(f"{step['name']} failed {MAX_RETRIES} times: queue halted")
                return
            save()
            time.sleep(30)
    status["queue_state"] = "complete"
    status["ended"] = now()
    save()
    log("queue complete")


if __name__ == "__main__":
    main()
