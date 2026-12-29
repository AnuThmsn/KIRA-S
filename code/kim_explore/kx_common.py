"""kim-explore (EXPLORATORY, post-hoc; PREREG_EXPLORE.md): shared settings, paths and model wrappers.

Setting ALL = 1.525 / 2.025 / 2.525 / 3.025 s (physics.yaml key plds_base); P3 = 1.525 / 2.025 / 3.025 s (pld3).
The kim_compare modules are imported and re-pointed in this process only (no file under code/kim_compare is edited, nothing
under results/kim_compare is written):
  health.PLD3 -> the setting's PLDs, health.cfg_path -> configs/kim_explore first, health.OUT -> results/kim_explore/health/<setting>,
  health.Model -> also builds DNN-H (dnnh_*) and published-weights H-CNN (official_pt{a,b,c}[_cal]) models.
"""
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT / "code"))
import envguard  # noqa: E402,F401,I001  (must be first)

sys.path.insert(0, str(WT / "code" / "kim_compare"))
sys.path.insert(0, str(WT / "code" / "bench_h"))
sys.path.insert(0, str(WT / "code" / "signal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json  # noqa: E402

import torch  # noqa: E402

import physics as ph  # noqa: E402

ROOT = envguard.KIRA_ROOT
CK = ROOT / "checkpoints"
RES = WT / "results" / "kim_explore"
PLD6 = list(ph.PHYS["pld6"])
SETTINGS = {"ALL": list(ph.PHYS["plds_base"]), "P3": list(ph.PHYS["pld3"])}
assert SETTINGS["ALL"] == [1.525, 2.025, 2.525, 3.025] and SETTINGS["P3"] == [1.525, 2.025, 3.025]
IDX = {s: [PLD6.index(p) for p in v] for s, v in SETTINGS.items()}
SEEDS = {1: 1234, 2: 4321, 3: 5678}

# frozen (read-only) P3 runs and the new runs, per family and setting
RUNS = {
    "ALL": {"KIRA-NB-min": [f"kira_nbmin_all_s{k}" for k in (1, 2, 3)], "H-CNN": [f"kim_all_s{k}" for k in (1, 2, 3)],
            "DNN-H": [f"dnnh_all_s{k}" for k in (1, 2, 3)]},
    "P3": {"KIRA-NB-min": [f"kira_nbmin_f20_s{k}" for k in (1, 2, 3)], "H-CNN": [f"kim_f20_s{k}" for k in (1, 2, 3)],
           "DNN-H": [f"dnnh_p3_s{k}" for k in (1, 2, 3)]},
}
FROZEN = set(RUNS["P3"]["KIRA-NB-min"] + RUNS["P3"]["H-CNN"] + ["kim_long_s1"])
DNNH_CITE = ("voxel-wise two-MLP baseline (own implementation, s7 Experiment H) following the separate CBF/ATT network design of "
             "Ishida et al. (JMRI 2023; NMR Biomed 2024); standardised targets after Mastropietro et al. (2022)")


def setting_of_run(run):
    if run in FROZEN or "_p3_" in run or run.endswith("_p3"):
        return "P3"
    if "_all_" in run or run.endswith("_all"):
        return "ALL"
    raise ValueError(run)


# ------------------------------------------------------------------------------------------------ DNN-H
class DNNHModel:
    """DNN-H run (checkpoints/<run>/best.pt = {cbf, att state dicts, norm, plds}); health.Model-compatible call:
    x = eval_sets.model_inputs(db, plds) -> dict(cbf, att) full-size maps (0 outside the brain)."""

    def __init__(self, run):
        import dnnh_train as DT
        self.run, self.kind = run, "dnnh"
        ck = torch.load(CK / run / "best.pt", map_location="cuda", weights_only=False)
        self.norm, self.plds = ck["norm"], ck["plds"]
        self.nets = {}
        for t, (nl, w) in DT.ARCH.items():
            net = DT.mlp(nl, w, k=len(self.plds))
            net.load_state_dict(ck[t])
            self.nets[t] = net.cuda().eval()
        self.xm = torch.tensor(self.norm["X_mean"], device="cuda")
        self.xs = torch.tensor(self.norm["X_sd"], device="cuda")
        self.params = sum(p.numel() for n in self.nets.values() for p in n.parameters())
        import config
        self.cfg = config.load(str(WT / "configs" / "kim_compare" / "kira_nbmin_f20_s1.yaml"))   # its data generator's config
        self.cfg["train"]["plds"] = "plds_base" if len(self.plds) == 4 else "pld3"

    @torch.no_grad()
    def voxels(self, X):
        out = {}
        for t, net in self.nets.items():
            nm = self.norm[t]
            z = torch.cat([net((X[i:i + 500_000] - self.xm) / self.xs).squeeze(-1) for i in range(0, X.shape[0], 500_000)])
            out[t] = (z * nm["sd"] + nm["mean"]).clamp(nm["min"], nm["max"])
        return out["cbf"], out["att"]

    @torch.no_grad()
    def __call__(self, x, amp=True):
        y = x["ybar"].float()
        assert y.shape[1] == len(self.plds), (y.shape, self.plds)
        m0 = x["m0rel"].float().clamp(min=1e-8)
        br = x["brain"].bool()
        B = y.shape[0]
        cbf = torch.zeros(br.shape, device=y.device)
        att = torch.zeros(br.shape, device=y.device)
        for b in range(B):
            m = br[b]
            X = (y[b][:, m] / m0[b][m][None]).t().contiguous()
            if X.shape[0]:
                c, a = self.voxels(X)
                cbf[b][m], att[b][m] = c, a
        return dict(cbf=cbf, att=att)


# ------------------------------------------------------------------------------------------------ published H-CNN
OFFICIAL_PLDS = [0.0, 0.6, 1.2, 1.8, 2.4, 3.0]
SLOT = {"ALL": {1.525: 2, 2.025: 3, 2.525: 4, 3.025: 5}, "P3": {1.525: 2, 2.025: 3, 3.025: 5}}   # PREREG_EXPLORE 2.4
PTC_MS = {"ALL": (325 + 225 + 125 + 25) / 4.0, "P3": (325 + 225 + 25) / 3.0}
PTC_SCALE = 1500.0


def official_stack(dm, brain, setting, variant):
    """dm [B, K, Z, Y, X] (dM in the setting's PLD order, not divided by voxel M0), brain [B, Z, Y, X] ->
    normalised 7-channel input [B, 7, Z, Y, X] exactly as their test code: data / data[mask > 0].mean() - 1 (one scalar
    per volume over brain voxels and all 7 channels as fed)."""
    plds = SETTINGS[setting]
    B, K = dm.shape[:2]
    full = torch.zeros((B, 7) + dm.shape[2:], device=dm.device, dtype=torch.float64)
    have = {SLOT[setting][p]: dm[:, i].double() for i, p in enumerate(plds)}
    for s, v in have.items():
        full[:, s] = v
    if variant == "ptb":                                   # linear in PLD between our PLDs, nearest value beyond the ends
        ours = torch.tensor(plds, dtype=torch.float64)
        for s in range(6):
            if s in have:
                continue
            t = OFFICIAL_PLDS[s]
            if t <= plds[0]:
                full[:, s] = dm[:, 0].double()
            elif t >= plds[-1]:
                full[:, s] = dm[:, -1].double()
            else:
                j = int(torch.searchsorted(ours, torch.tensor(t, dtype=torch.float64)))
                w = (t - plds[j - 1]) / (plds[j] - plds[j - 1])
                full[:, s] = (1 - w) * dm[:, j - 1].double() + w * dm[:, j].double()
    if variant == "ptc":
        full[:, :6] *= PTC_SCALE
        full[:, 6] = PTC_MS[setting]
    out = torch.empty_like(full)
    for b in range(B):
        m = brain[b].bool()
        c = full[b][:, m].mean()
        out[b] = full[b] / c - 1.0
    return out.float()


class OfficialModel:
    """Published-weights H-CNN on our signals. run = official_<variant>[_cal]_<setting> e.g. official_pta_ALL, official_ptb_cal_P3.
    Simulation input dM = ybar (dM / the slab's brain-median M0); PT-C uses ybar x 1500 (PREREG_EXPLORE 2.4)."""

    def __init__(self, run):
        import exp1_official as E1
        parts = run.split("_")
        self.run, self.kind = run, "official"
        self.variant, self.setting, self.cal = parts[1], parts[-1], "cal" in parts
        self.net = E1.official_model("cuda")
        self.params = sum(p.numel() for p in self.net.parameters())
        self.ab = None
        if self.cal:
            f = RES / "exp1" / f"cal_{self.variant}_{self.setting}.json"
            self.ab = json.loads(f.read_text())
        self.cfg = {"train": {"plds": "plds_base" if self.setting == "ALL" else "pld3"}}

    @torch.no_grad()
    def raw(self, x):
        p = official_stack(x["ybar"].float(), x["brain"], self.setting, self.variant)
        a, c = self.net.trunk(p, pad=True)
        return c[:, 0].float(), a[:, 0].float() / 1000.0            # CBF (their constants), ATT ms -> s

    @torch.no_grad()
    def __call__(self, x, amp=True):
        c, a = self.raw(x)
        if self.ab is not None:
            c = self.ab["cbf"][0] * c + self.ab["cbf"][1]
            a = self.ab["att"][0] * a + self.ab["att"][1]
        br = x["brain"].bool()
        return dict(cbf=torch.where(br, c, torch.zeros_like(c)), att=torch.where(br, a, torch.zeros_like(a)))


# ------------------------------------------------------------------------------------------------ patching kim_compare modules
def patch_health(setting):
    import health as HH
    HH.PLD3 = SETTINGS[setting]
    HH.OUT = RES / "health" / setting
    _orig_cfg_path, _orig_model = HH.cfg_path, HH.Model

    def cfg_path(run):
        p = WT / "configs" / "kim_explore" / f"{run}.yaml"
        return p if p.exists() else _orig_cfg_path(run)

    def Model(run, sigfloor=None):
        if run.startswith("dnnh_"):
            return DNNHModel(run)
        if run.startswith("official_"):
            return OfficialModel(run)
        return _orig_model(run, sigfloor=sigfloor)

    _orig_rec, _orig_lmr, _orig_family = HH.Recorder, HH.loss_mask_report, HH.family

    class _NoRec:                                   # DNN-H / published weights: no attention / FiLM / Kim-unit hooks
        def __init__(self, M):
            self.h, self.ent, self.film, self.kim_active, self.brain_flat = [], None, [], {}, None

        def set_brain(self, brain):
            pass

        def off(self):
            pass

    def Recorder(M):
        return _NoRec(M) if M.kind in ("dnnh", "official") else _orig_rec(M)

    def loss_mask_report(M):
        if M.kind == "dnnh":
            return dict(mask="DNN-H: MSE on randomly chosen brain voxels of the KIRA-NB-min training stream (all ATT)")
        return _orig_lmr(M)

    def family(run):
        for fam, runs in list(RUNS["ALL"].items()) + list(RUNS["P3"].items()):
            if run in runs:
                return fam
        return _orig_family(run)

    _orig_ks = HH.kira_specific

    def kira_specific(o, db, acc):                  # KIRA-only outputs (pi / logvar): skipped for DNN-H and published weights
        if "pi" in o:
            _orig_ks(o, db, acc)

    HH.kira_specific = kira_specific

    import itertools as _it
    import types as _types

    def _perms(it, *a):                             # PLD-permutation probe: permute all of the setting's PLDs
        it = list(it)                               # (health.py hard-codes range(3), the P3 count)
        if it == [0, 1, 2] and not a:
            return _it.permutations(range(len(HH.PLD3)))
        return _it.permutations(it, *a)

    HH.itertools = _types.SimpleNamespace(permutations=_perms)
    HH.cfg_path, HH.Model, HH.Recorder, HH.loss_mask_report, HH.family = cfg_path, Model, Recorder, loss_mask_report, family
    return HH
