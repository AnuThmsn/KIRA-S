"""Diagnose the KIRA-S divergence: original settings (peak LR 1e-3, 10-epoch warm-up, lambda_s 0.5, dense re-synthesis),
same seeds and data order as the diverged run, eager mode, N epochs (default 8).
Per step: each loss term, per-sample max normalised re-synthesis residual, pre-clip gradient norm per module, and
activation ranges (rho, s, log CBF, expert log-variances, ATT variance). Non-finite steps are skipped (counted) and the
first one is re-run under torch.autograd.detect_anomaly to name the failing op.
Writes results/signal/diagnosis/diag_<run>.npz, .json and .md.
Usage: python signal/sig_diag.py kiras3 [epochs]"""
import sig_common as sc  # noqa: I001

import json
import math
import sys
import time
import traceback

import numpy as np
import torch

import common
import losses as L
import physics as ph
import sig_model as SM
import sig_train as T

COLS = ["loss", "att_nll", "cbf_nll", "router", "resynth", "resynth_sample_max", "resid_over_sigma_max",
        "gn_total", "gn_M1", "gn_trunk", "gn_M4", "gn_M5_g", "gn_M5_r", "gn_cbf_var",
        "rho_min", "rho_max", "s_min", "s_max", "logcbf_min", "logcbf_max", "explv_min", "explv_max",
        "attvar_min", "varlogcbf_min", "lr", "finite"]


def gnorm(mods):
    gs = [p.grad.detach().float().norm() for m in mods for p in m.parameters() if p.grad is not None]
    return torch.stack(gs).norm() if gs else torch.zeros((), device="cuda")


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "kiras3"
    n_ep = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    out = sc.RES / "diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    log = common.get_logger(f"diag_{run}", sc.LOGS / f"signal_diag_{run}.log").info
    scfg = sc.cfg_signal()
    rc = scfg["runs"][run]
    k = rc["k"]
    torch.manual_seed(scfg["seed"])                     # same order as sig_train: seed, data, model
    tr = T.load_train()
    val = sc.load_signal_set("val")
    ref = sc.snr_ref()
    plds = torch.tensor(sc.plds_of(k), device="cuda")
    wd = torch.tensor(ph.PHYS["dense_plds"], device="cuda")
    net = SM.KiraS().cuda()
    mods = dict(M1=[net.m1], trunk=[net.trunk_in, net.trunk], M4=[net.m4], M5_g=[net.g], M5_r=[net.r], cbf_var=[net.cbf_var])
    B, M = scfg["batch"], tr["cbf"].numel()
    spe, E = M // B, scfg["epochs"]
    total, warm = E * spe, max(1, round(scfg["warmup_frac"] * E * spe))
    opt = torch.optim.AdamW(net.parameters(), lr=scfg["lr"], weight_decay=scfg["weight_decay"], fused=True)
    lr_at = lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (st - warm) / max(1, total - warm))))  # noqa: E731
    sched = T.Sched(opt, lr_at, scfg["lr"])
    lam = scfg["lam"]
    rec = torch.zeros((n_ep * spe, len(COLS)), device="cuda")
    events, epochs = [], []
    t0 = time.time()
    for ep in range(n_ep):
        g = torch.Generator(device="cuda").manual_seed(scfg["seed"] * 1000 + ep)
        perm = torch.randperm(M, generator=g, device="cuda")
        for st in range(spe):
            i = ep * spe + st
            idx = perm[st * B:(st + 1) * B]
            cbf, att = tr["cbf"][idx], tr["att"][idx]
            y, s, sp = T.draw_noise(cbf, att, plds, scfg, ref, g)
            o = net(y, s, plds)
            mask = torch.ones_like(att, dtype=torch.bool)
            reg = sc.regime(att, sc.plds_of(k))
            te = dict(att_nll=L.att_nll(o, att, mask), cbf_nll=L.cbf_nll(o, cbf, mask), router=L.router_ce(o, reg, mask))
            yhat = net.resynth(o, wd)
            yc = ph.buxton(cbf[:, None], att[:, None], wd[None])
            per = ((yhat.float() - yc) ** 2 / (sp[:, None] ** 2)).sum(1)
            te["resynth"] = per.mean()
            loss = te["att_nll"] + te["cbf_nll"] + lam["router"] * te["router"] + lam["resynth"] * te["resynth"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = {n: gnorm(m) for n, m in mods.items()}
            tn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            with torch.no_grad():
                rho = torch.log(s / o["norm"][:, None])
                vals = [loss, te["att_nll"], te["cbf_nll"], te["router"], te["resynth"], per.max(),
                        ((yhat.float() - yc).abs() / sp[:, None]).max(), tn, *gn.values(),
                        rho.min(), rho.max(), o["s"].min(), o["s"].max(), o["log_cbf"].min(), o["log_cbf"].max(),
                        o["logvar"].min(), o["logvar"].max(), o["att_var"].min(), o["var_log_cbf"].min(),
                        torch.tensor(sched.get_last_lr()[0], device="cuda")]
                fin = torch.isfinite(loss) & torch.isfinite(tn)
                rec[i, :-1] = torch.stack([v.float().reshape(()) for v in vals])
                rec[i, -1] = fin.float()
            if not bool(fin):
                ev = dict(epoch=ep + 1, step=st, global_step=i, row={c: float(v) for c, v in zip(COLS, rec[i].tolist())},
                          terms_finite={kk: bool(torch.isfinite(v)) for kk, v in te.items()},
                          grad_finite={kk: bool(torch.isfinite(v)) for kk, v in gn.items()})
                if not events:            # name the failing op once
                    try:
                        with torch.autograd.detect_anomaly(check_nan=True):
                            o2 = net(y, s, plds)
                            l2 = (L.att_nll(o2, att, mask) + L.cbf_nll(o2, cbf, mask) + lam["router"] * L.router_ce(o2, reg, mask)
                                  + lam["resynth"] * ((net.resynth(o2, wd) - yc) ** 2 / sp[:, None] ** 2).sum(1).mean())
                            opt.zero_grad(set_to_none=True)
                            l2.backward()
                        ev["anomaly"] = "not reproduced"
                    except Exception as e:      # noqa: BLE001
                        ev["anomaly"] = f"{type(e).__name__}: {str(e)[:600]}"
                        ev["anomaly_trace"] = traceback.format_exc()[-1500:]
                    opt.zero_grad(set_to_none=True)
                events.append(ev)
                log(f"NON-FINITE at epoch {ep + 1} step {st}: {json.dumps({kk: ev[kk] for kk in ('terms_finite', 'grad_finite')})}")
            else:
                opt.step()
            sched.step()
        r = rec[ep * spe:(ep + 1) * spe].cpu().numpy()
        f = r[:, -1] > 0
        summ = dict(epoch=ep + 1, skipped=int((~f).sum()), time_s=time.time() - t0)
        for c_i, c in enumerate(COLS[:-1]):
            x = r[f, c_i]
            summ[c] = dict(mean=float(x.mean()), p99=float(np.percentile(x, 99)), max=float(x.max()), min=float(x.min()))
        vl, vc, va = T.validate(net, "kiras", val, plds, k, lam, wd, ref)
        summ.update(val_loss=vl, val_mae_cbf=vc, val_mae_att=va)
        epochs.append(summ)
        log(f"epoch {ep + 1}: skipped {summ['skipped']} | loss mean {summ['loss']['mean']:.3g} max {summ['loss']['max']:.3g} | "
            f"resynth mean {summ['resynth']['mean']:.3g} max {summ['resynth']['max']:.3g} | att_nll max {summ['att_nll']['max']:.3g} | "
            f"cbf_nll max {summ['cbf_nll']['max']:.3g} | gn max " +
            " ".join(f"{n}={summ['gn_' + n]['max']:.3g}" for n in mods) +
            f" | rho [{summ['rho_min']['min']:.2f}, {summ['rho_max']['max']:.2f}] explv [{summ['explv_min']['min']:.2f}, "
            f"{summ['explv_max']['max']:.2f}] | val {vl:.4g}")
    np.savez_compressed(out / f"diag_{run}.npz", rec=rec.cpu().numpy(), cols=np.array(COLS))
    (out / f"diag_{run}.json").write_text(json.dumps(dict(run=run, epochs=epochs, events=events), indent=1, default=float))
    log(f"done: {len(events)} non-finite steps in {n_ep} epochs, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
