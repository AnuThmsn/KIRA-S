"""KIRA-Lite L2 training (docs/KIRA-Lite_L2_Prompt.md): lite_train.py (unchanged) with the L2 options plugged in at run
time. With none of the options set it is exactly lite_train. Usage: python experiments/litecode/lite2_train.py EXP_DIR [--smoke]

config options (all off by default):
  model: {cbf_space: log1p}     [E124] log(CBF + 1) mixture (lite2_model.KiraLite2); NLL target log(CBF + 1), no floor
  point_lambda: 0.2             [E123] + lambda * Huber_delta((cbf_hat - c) / (point_kappa * exp(s))), delta = point_delta (1),
  point_kappa: 3101.66                   cbf_hat = the reported mixture mean, s = M2 scale; kappa = training CBF SD (18.12) /
                                         median noise-free ||y|| of the training truths (0.005842), fixed before training, so the
                                         standardised error of a median-norm signal is in CBF-SD units; scale-equivariant
  distill_gate: {snr_full: 8, snr_zero: 15, min_cbf_sd_steps: 2}
                                [E122] distillation weight per distillation-set sample: 1 below SNR 8, linear to 0 at SNR 15, 0
                                above and for noise-free signals, and 0 where the Bayes CBF posterior SD < 2 grid steps (0.5);
                                distill term = sum(w * term) / n_distill (gated-out samples contribute nothing)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite_train as LT  # noqa: I001  (envguard first via sig_common)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import lite2_model as L2M  # noqa: E402
import lite_losses as LL  # noqa: E402
import physics as ph  # noqa: E402
import sig_common as sc  # noqa: E402

CBF_STEP = 0.25
_orig_load_distill = LT.load_distill


def gate_weights(snr, cbf_var, gate):
    """E122 distillation weights (snr 0 = noise-free)."""
    w = ((gate["snr_zero"] - snr) / (gate["snr_zero"] - gate["snr_full"])).clamp(0.0, 1.0)
    w = torch.where(snr <= 0, torch.zeros_like(w), w)
    return torch.where(cbf_var.sqrt() < gate["min_cbf_sd_steps"] * CBF_STEP, torch.zeros_like(w), w)


def load_distill(dev):
    dz, man = _orig_load_distill(dev)
    gate = LT.CFG.get("distill_gate")
    dz["dw"] = gate_weights(dz["snr"], dz["cbf_var"], gate) if gate else torch.ones_like(dz["snr"])
    LT.G["distill_active"] = float((dz["dw"] > 0).float().mean())
    LT.G["distill_mean_w"] = float(dz["dw"].mean())
    print(f"distillation weights: active share {LT.G['distill_active']:.4f}, mean weight {LT.G['distill_mean_w']:.4f}")
    return dz, man


def make_net(cfg):
    return L2M.KiraLite2(**cfg.get("model", {}))


def point_term(o, cbf):
    """[E123] per-sample Huber on the standardised linear-CBF error of the reported point estimate."""
    z = (o["cbf"] - cbf) / (LT.CFG["point_kappa"] * torch.exp(o["s"]))
    return F.huber_loss(z, torch.zeros_like(z), reduction="none", delta=LT.CFG.get("point_delta", 1.0))


def lcbf1p_nll(o, cbf):
    return LL.mix_nll(torch.log1p(cbf.float().clamp(min=0)), o["mix_logit"], o["mix_m"], o["mix_v"])


def lite_loss(net, y, s, plds, cbf, att, sp, sig_true, lam, n_d=0, b=None):
    """lite_train.lite_loss + the L2 options (identical when none is set)."""
    CFG, G = LT.CFG, LT.G
    o = net(y, sc.floor_sig(y, s, CFG["sig_med_floor"]), plds, n_avg=4.0)
    ot = {k: v[n_d:] for k, v in o.items()} if n_d else o
    ct, at_ = cbf[n_d:], att[n_d:]
    reg = sc.regime(at_, G["plds_list"])
    if CFG.get("model", {}).get("cbf_space") == "log1p":
        beta = CFG["beta_nll"]
        tt = dict(att_nll=LL.att_nll(ot, at_) * LL.beta_w(ot["att_var"], beta),
                  cbf_nll=lcbf1p_nll(ot, ct) * LL.beta_w(LL.mix_var(ot["mix_logit"], ot["mix_m"], ot["mix_v"]), beta),
                  regime=F.cross_entropy(ot["router_logits"], reg.long(), reduction="none"))
    else:
        tt = LL.truth_terms(ot, ct, at_, reg, CFG["beta_nll"])
    terms = dict(att_nll=tt["att_nll"].mean(), cbf_nll=tt["cbf_nll"].mean(), regime=tt["regime"].mean())
    e2, m = LL.aux_term(ot, sig_true[n_d:])
    terms["aux"] = (e2 * m).sum() / m.sum().clamp(min=1.0)
    yhat = net.resynth(ot, G["wr"])
    yc = ph.buxton(ct[:, None], at_[:, None], G["wr"][None])
    r = ((yhat - yc) / sp[n_d:, None]).clamp(-G["clip"], G["clip"])
    terms["resynth"] = (r ** 2).sum(1).mean()
    loss = terms["att_nll"] + terms["cbf_nll"] + lam["regime"] * terms["regime"] + lam["aux"] * terms["aux"] \
        + lam["resynth"] * terms["resynth"]
    if CFG.get("point_lambda", 0) > 0:
        terms["point"] = point_term(ot, ct).mean()
        loss = loss + CFG["point_lambda"] * terms["point"]
    if n_d:
        od = {k: v[:n_d] for k, v in o.items()}
        dt = LL.distill_terms(od, b, G["sd_lc"], G["sd_att"])
        if "dw" in b:
            dt = dt * b["dw"]
        terms["distill"] = dt.mean()
        loss = loss + lam["distill"] * terms["distill"]
    return loss, terms, o


def install():
    LT.make_net = make_net
    LT.lite_loss = lite_loss
    LT.load_distill = load_distill
    LT.BKEYS = (*LT.BKEYS, "dw") if "dw" not in LT.BKEYS else LT.BKEYS


if __name__ == "__main__":
    install()
    LT.main()
