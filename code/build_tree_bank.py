"""Build the vessel-tree bank (background job; resumable)."""
import envguard  # noqa: F401  (must be first)

import logging
import sys

import config
import diskguard
import vessel_tree as vt

LOG = envguard.KIRA_ROOT / "logs" / "tree_bank.log"


def main() -> None:
    logging.basicConfig(filename=LOG, level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("bank").info
    cfg = config.load()
    tc = cfg["sim"]["tree"]
    fs = diskguard.check("tree bank start")
    log(f"start; free {fs}")
    out = envguard.KIRA_ROOT / tc["bank_dir"] / "bank.pt"
    if out.exists():
        log("bank exists; nothing to do")
        return
    vt.build_bank(tuple(cfg["sim"]["patch"]), tc, out, seed=cfg["seed"] * 1000, log=log)
    log(f"done; free {diskguard.check('tree bank end')}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("tree bank failed")
        sys.exit(1)
