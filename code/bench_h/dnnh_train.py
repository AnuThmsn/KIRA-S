"""Bench-H: train DNN-H (s7 Experiment-H DNN-G recipe) on results/bench_h/dnnh/data (README "DNN-H").
StandardizedNet as the s7 notebook: ELU MLP, kaiming-normal (relu) weights, zero bias; CBF 5 x 128, ATT 4 x 64.
Inputs: dM/M0 at the 3 PLDs, standardised per channel with the training mean / SD. Targets standardised with the training
mean / SD; MSE; Adam 1e-3; batch 512 (shuffled each epoch); gradient-norm clipping 1.0; max 200 epochs; early stopping,
patience 10 on validation MSE (batch-averaged, as the notebook); best weights kept. ATT net trained first, then CBF (as s7).
Predictions: de-standardised and clamped to the training-target range. torch seed 42.
Output: results/bench_h/dnnh/{cbf.pt, att.pt, norm.json, train.json}; log logs/bench_h_dnnh_train.log.
Usage: python code/bench_h/dnnh_train.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import envguard  # noqa: E402,F401,I001

import copy  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

D = ROOT / "results" / "bench_h" / "dnnh"
ARCH = dict(cbf=(5, 128), att=(4, 64))


def mlp(n_layers, width, k=3):
    layers = [nn.Linear(k, width), nn.ELU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(width, width), nn.ELU()]
    layers.append(nn.Linear(width, 1))
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net


class DNNH:
    """Loaded DNN-H: f(X [n, 3] dM/M0, torch or numpy) -> (cbf, att) numpy float64."""

    def __init__(self, dev="cuda"):
        self.norm = json.loads((D / "norm.json").read_text())
        self.dev = dev
        self.nets = {}
        for t, (nl, w) in ARCH.items():
            net = mlp(nl, w)
            net.load_state_dict(torch.load(D / f"{t}.pt", map_location=dev, weights_only=True))
            self.nets[t] = net.to(dev).eval()
        self.xm = torch.tensor(self.norm["X_mean"], device=dev)
        self.xs = torch.tensor(self.norm["X_sd"], device=dev)
        self.params = sum(p.numel() for n in self.nets.values() for p in n.parameters())

    @torch.no_grad()
    def __call__(self, X, chunk=500_000):
        X = torch.as_tensor(X, device=self.dev, dtype=torch.float32)
        out = {}
        for t, net in self.nets.items():
            nm = self.norm[t]
            ps = []
            for i in range(0, X.shape[0], chunk):
                z = net((X[i:i + chunk] - self.xm) / self.xs).squeeze(-1)
                ps.append((z * nm["sd"] + nm["mean"]).clamp(nm["min"], nm["max"]))
            out[t] = torch.cat(ps).double().cpu().numpy()
        return out["cbf"], out["att"]


def train_one(net, Xtr, ytr, Xva, yva, log, bs=512, max_epochs=200, patience=10, lr=1e-3):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    crit = nn.MSELoss()
    best, best_state, no_imp, hist = float("inf"), copy.deepcopy(net.state_dict()), 0, []
    n = Xtr.shape[0]
    for ep in range(max_epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(n, device=Xtr.device)
        tr, nb = 0.0, 0
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            loss = crit(net(Xtr[j]), ytr[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tr += loss.item()
            nb += 1
        net.eval()
        with torch.no_grad():
            vl = [crit(net(Xva[i:i + bs]), yva[i:i + bs]).item() for i in range(0, Xva.shape[0], bs)]
        vl = float(np.mean(vl))
        hist.append(dict(epoch=ep + 1, train=tr / nb, val=vl, s=time.time() - t0))
        log(f"  epoch {ep + 1:3d}: train={tr / nb:.6f} val={vl:.6f} ({time.time() - t0:.1f} s)")
        if vl < best:
            best, best_state, no_imp = vl, copy.deepcopy(net.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= patience:
                log(f"  early stop at epoch {ep + 1} (no val improvement for {patience} epochs)")
                break
    net.load_state_dict(best_state)
    return net, dict(best_val=best, epochs=len(hist), best_epoch=int(np.argmin([h["val"] for h in hist])) + 1, history=hist)


def main():
    if (D / "cbf.pt").exists():
        raise SystemExit("DNN-H already trained")
    lf = open(ROOT / "logs" / "bench_h_dnnh_train.log", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()
    torch.manual_seed(42)
    dev = "cuda"
    tr, va = np.load(D / "data" / "train.npz"), np.load(D / "data" / "val.npz")
    xm, xs = tr["X"].mean(0), tr["X"].std(0)
    norm = dict(X_mean=xm.tolist(), X_sd=xs.tolist())
    Xtr = torch.tensor((tr["X"] - xm) / xs, dtype=torch.float32, device=dev)
    Xva = torch.tensor((va["X"] - xm) / xs, dtype=torch.float32, device=dev)
    res, t_all = {}, time.time()
    for t in ("att", "cbf"):
        y, yv = tr[t].astype(np.float64), va[t].astype(np.float64)
        norm[t] = dict(mean=float(y.mean()), sd=float(y.std()), min=float(y.min()), max=float(y.max()))
        ytr = torch.tensor((y - y.mean()) / y.std(), dtype=torch.float32, device=dev)[:, None]
        yva = torch.tensor((yv - y.mean()) / y.std(), dtype=torch.float32, device=dev)[:, None]
        net = mlp(*ARCH[t]).to(dev)
        log(f"training {t.upper()} net {ARCH[t]}, params {sum(p.numel() for p in net.parameters())}")
        t0 = time.time()
        net, r = train_one(net, Xtr, ytr, Xva, yva, log)
        r["seconds"] = time.time() - t0
        r["params"] = sum(p.numel() for p in net.parameters())
        torch.save(net.state_dict(), D / f"{t}.pt")
        res[t] = r
    (D / "norm.json").write_text(json.dumps(norm, indent=1))
    m = DNNH(dev)
    pc, pa = m(va["X"])
    val = {t: dict(rmse=float(np.sqrt(np.mean((p - va[t]) ** 2))), mae=float(np.mean(np.abs(p - va[t]))))
           for t, p in (("cbf", pc), ("att", pa))}
    out = dict(train_seconds=time.time() - t_all, params=m.params, val_metrics=val,
               **{f"{t}_net": {k: v for k, v in r.items() if k != "history"} for t, r in res.items()},
               history={t: r["history"] for t, r in res.items()})
    (D / "train.json").write_text(json.dumps(out, indent=1))
    log(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
