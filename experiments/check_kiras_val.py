"""Regression gate for the signal-experiments rule: after any code change, the existing kiras3/kiras6 best checkpoints
(default flags) must still give the validation numbers logged at their best epoch. Usage: python experiments/check_kiras_val.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "signal"))
import sig_common as sc  # noqa: E402  (envguard first)

import json  # noqa: E402
import re  # noqa: E402

import torch  # noqa: E402

import common  # noqa: E402
import physics as ph  # noqa: E402
import sig_model as SM  # noqa: E402
import sig_train as ST  # noqa: E402


def logged(run):
    meta = json.loads((sc.CKPT / run / "meta.json").read_text())
    be = meta.get("best_epoch") or meta.get("end", {}).get("best_epoch")
    for line in (sc.LOGS / f"signal_{run}.log").read_text().splitlines():
        if f"EPOCH epoch={be} " in line:
            return be, {k: float(v) for k, v in re.findall(r"(val_loss|val_mae_cbf|val_mae_att)=([-\d.e]+)", line)}
    raise SystemExit(f"best epoch {be} not in log for {run}")


def main():
    scfg = sc.cfg_signal()
    ST.RS["clip"] = float(scfg["resynth_clip_sigma"])
    ST.RS["w"] = {k: torch.tensor(ST.resynth_plds(k), device="cuda") for k in (3, 6)}
    val = sc.load_signal_set("val", "cuda")
    ref = sc.snr_ref()
    wd = torch.tensor(ph.PHYS["dense_plds"], device="cuda")
    ok = True
    for run, k in (("kiras3", 3), ("kiras6", 6)):
        net = SM.KiraS().cuda()
        common.load_weights(net, sc.CKPT / run / "best.pt")
        plds = torch.tensor(sc.plds_of(k), device="cuda")
        vl, vc, va = ST.validate(net, "kiras", val, plds, k, scfg["lam"], wd, ref)
        be, lg = logged(run)
        d = dict(val_loss=vl, val_mae_cbf=vc, val_mae_att=va)
        # log prints 5 / 4 significant digits; fp16 weights reloaded -> allow rounding-level differences only
        good = all(abs(d[x] - lg[x]) <= 2e-3 * max(1.0, abs(lg[x])) for x in lg)
        ok &= good
        print(json.dumps(dict(run=run, best_epoch=be, logged=lg, now={x: round(v, 5) for x, v in d.items()}, match=good)))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
