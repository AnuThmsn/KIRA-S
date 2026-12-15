"""Copy the current results (main_table + results/eval) to results/<name>/ (e.g. the preliminary fast run)."""
import envguard  # noqa: F401  (must be first)

import shutil
import sys

import diskguard

RES = envguard.KIRA_ROOT / "results"


def main() -> None:
    name = sys.argv[1]
    dst = RES / name
    if dst.exists():
        print(f"{dst} exists; leaving it unchanged")
        return
    diskguard.check("archive")
    dst.mkdir(parents=True)
    for f in ("main_table.md", "main_table.csv", "report.md", "unseen_comparison.md", "unseen_comparison.json"):
        if (RES / f).exists():
            shutil.copy2(RES / f, dst / f)
    if (RES / "eval").exists():
        shutil.copytree(RES / "eval", dst / "eval")
    print(f"archived to {dst}")


if __name__ == "__main__":
    main()
