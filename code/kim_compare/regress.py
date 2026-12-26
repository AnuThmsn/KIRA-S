"""Rule 2 regression check (PREREG §7): strict=True loading and a bit-identical fp32 forward pass on 4 val patches for lite2d_3,
lite2d_nb_3 and kim_paper3 (scaled s1 and raw s1), before vs after any code change made under this plan; plus C1b flag off == identity.

python code/kim_compare/regress.py save    -> results/kim_compare/regress_ref.npz   (run once, before changes)
python code/kim_compare/regress.py check   -> results/kim_compare/regress_check.json (after changes; exit 1 on any difference)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envguard  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "signal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
import eval_sets as es  # noqa: E402
import health as HH  # noqa: E402
import sigfloor as SF  # noqa: E402

WT = Path(__file__).resolve().parents[2]
REF = WT / "results" / "kim_compare" / "regress_ref.npz"
RUNS = ["lite2d_3", "lite2d_nb_3", "kim_paper3_scaled_s1", "kim_paper3_s1"]


def outputs():
    cfg = config.load()
    pats = [db for _, db in zip(range(4), HH.iter_patches("val", cfg))]
    out = {}
    for r in RUNS:
        M = HH.Model(r)
        sd = torch.load(HH.CK / r / "best.pt", map_location="cpu", weights_only=False)["model"]
        ref = M.net.state_dict()
        M.net.load_state_dict({k: v.to(ref[k].dtype) for k, v in sd.items()}, strict=True)
        for i, db in enumerate(pats):
            x = es.model_inputs(db, HH.PLD3)
            assert SF.apply(x, None) is x
            o = M(x, amp=False)
            out[f"{r}|{i}|cbf"] = o["cbf"].cpu().numpy()
            out[f"{r}|{i}|att"] = o["att"].cpu().numpy()
    return out


if __name__ == "__main__":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if sys.argv[1] == "save":
        if REF.exists():
            raise SystemExit("reference exists: not overwritten")
        np.savez_compressed(REF, **outputs())
        print("saved", REF)
    else:
        ref = np.load(REF)
        new = outputs()
        bad = {k: float(np.abs(new[k] - ref[k]).max()) for k in ref.files if not np.array_equal(new[k], ref[k])}
        res = dict(compared=len(ref.files), identical=len(ref.files) - len(bad), differences=bad, strict_load=True, c1b_off_identity=True)
        (WT / "results" / "kim_compare" / "regress_check.json").write_text(json.dumps(res, indent=1))
        print(res)
        sys.exit(1 if bad else 0)
