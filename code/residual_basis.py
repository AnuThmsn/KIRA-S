"""Step 2: residual basis for robustness (dispersion + macrovascular) samples.

200,000 dense 12-PLD curves (chunks of 20,000 on the GPU) -> plain-model LM fit -> residual / ||y||
-> PCA (J = 4). Each component becomes a smooth function of w: 8 Gaussian RBFs or a cubic spline
through the 12 nodes, whichever better matches the component evaluated on a fine 0.05 s grid.
"""
import envguard  # noqa: F401  (must be first)

import json
import math

import matplotlib
import numpy as np
import torch
from scipy.interpolate import CubicSpline

import diskguard
import lm
import physics as ph

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N, CHUNK, J, SEED = 200_000, 20_000, 4, 777
OUT = envguard.KIRA_ROOT / "data" / "residual_basis.pt"
FIG = envguard.KIRA_ROOT / "results" / "residual_basis.png"
DEV = "cuda"


def draw(n: int, g: torch.Generator) -> dict:
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g, device=DEV, dtype=torch.float64)  # noqa: E731
    band = torch.multinomial(torch.tensor([0.4, 0.4, 0.2], device=DEV), n, replacement=True, generator=g)
    lo = torch.tensor([0.3, 1.525, 2.525], device=DEV, dtype=torch.float64)[band]
    hi = torch.tensor([1.525, 2.525, 3.8], device=DEV, dtype=torch.float64)[band]
    att = lo + (hi - lo) * torch.rand(n, generator=g, device=DEV, dtype=torch.float64)
    gm = torch.rand(n, generator=g, device=DEV) < 0.5
    cbf = torch.where(gm, r(40, 90), r(15, 35)) * r(0.85, 1.15)
    return dict(cbf=cbf, att=att, k=r(1, 5), theta=r(0.05, 0.3), abv=r(0, 0.015), frac=r(0.5, 0.8))


def curves(p: dict, w: torch.Tensor) -> torch.Tensor:
    c = lambda k: p[k][:, None]  # noqa: E731
    return (ph.buxton_dispersed(c("cbf"), c("att"), w, c("k"), c("theta"))
            + ph.macro(c("abv"), c("frac") * c("att"), w, c("k"), c("theta")))


def rbf_design(w: np.ndarray, centres: np.ndarray, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((w[:, None] - centres[None]) / width) ** 2)


def main() -> None:
    diskguard.check("residual basis start")
    g = torch.Generator(device=DEV).manual_seed(SEED)
    wd = torch.tensor(ph.PHYS["dense_plds"], device=DEV, dtype=torch.float64)
    wf = torch.arange(0.2, 2.951, 0.05, device=DEV, dtype=torch.float64)
    res_d, res_f = [], []
    for _ in range(N // CHUNK):
        p = draw(CHUNK, g)
        y = curves(p, wd)
        yf = curves(p, wf)
        c, a, _ = lm.fit(y, wd)
        nrm = y.norm(dim=1, keepdim=True).clamp(min=ph.EPS)
        res_d.append((y - ph.buxton(c[:, None], a[:, None], wd)) / nrm)
        res_f.append((yf - ph.buxton(c[:, None], a[:, None], wf)) / nrm)
    R, Rf = torch.cat(res_d), torch.cat(res_f)
    U, S, Vh = torch.linalg.svd(R, full_matrices=False)          # uncentred PCA of residual shapes
    var = (S ** 2) / (S ** 2).sum()
    comps = Vh[:J]                                                # [J, 12], unit norm
    scores = R @ comps.t()                                        # [N, J]
    # continuous components on the fine grid: least-squares regression of fine residuals on scores
    comp_f = torch.linalg.lstsq(scores, Rf).solution              # [J, F]
    wd_np, wf_np, comps_np, comp_f_np = wd.cpu().numpy(), wf.cpu().numpy(), comps.cpu().numpy(), comp_f.cpu().numpy()
    centres = np.linspace(wd_np[0], wd_np[-1], 8)
    width = float(centres[1] - centres[0])
    Phi_d = rbf_design(wd_np, centres, width)
    weights = np.linalg.lstsq(Phi_d, comps_np.T, rcond=None)[0].T          # fit to the 12 nodes
    rbf_f = weights @ rbf_design(wf_np, centres, width).T
    spl_f = np.stack([CubicSpline(wd_np, comps_np[j])(wf_np) for j in range(J)])
    err_rbf = float(np.sqrt(((rbf_f - comp_f_np) ** 2).mean()))
    err_spl = float(np.sqrt(((spl_f - comp_f_np) ** 2).mean()))
    kind = "rbf" if err_rbf <= err_spl else "spline"
    grid = np.arange(0.0, 3.501, 0.01)
    if kind == "rbf":
        table = weights @ rbf_design(grid, centres, width).T
    else:
        table = np.stack([CubicSpline(wd_np, comps_np[j], extrapolate=True)(grid) for j in range(J)])
    # projection quality: share of residual energy captured by J components
    cap = float(((R @ comps.t() @ comps) ** 2).sum() / (R ** 2).sum())
    raw_rel = float((R.norm(dim=1)).median())
    diskguard.check("residual basis write")
    torch.save(dict(kind=kind, centres=torch.tensor(centres), width=width, weights=torch.tensor(weights),
                    grid=torch.tensor(grid), table=torch.tensor(table), nodes=wd.cpu(), comps=comps.cpu()), OUT)
    rep = dict(n_curves=N, variance_explained_cumulative={k + 1: float(var[:k + 1].sum()) for k in range(8)},
               chosen=kind, rmse_fine_rbf=err_rbf, rmse_fine_spline=err_spl, energy_captured_J4=cap,
               median_residual_norm_rel=raw_rel)
    (envguard.KIRA_ROOT / "results" / "residual_basis.json").write_text(json.dumps(rep, indent=2))
    plot(wd_np, wf_np, comps_np, table, grid, R[:6].cpu().numpy())
    print(json.dumps(rep, indent=2))


def plot(wd, wf, comps, table, grid, examples) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j in range(comps.shape[0]):
        ax[0].plot(grid, table[j], f"C{j}", label=f"b{j + 1}(w)")
        ax[0].plot(wd, comps[j], f"C{j}o", ms=4)
    ax[0].set_title("Residual basis (dots: PCA nodes)")
    ax[0].set_xlabel("PLD w (s)")
    ax[0].legend()
    for e in examples:
        ax[1].plot(wd, e, "o-", ms=3)
    ax[1].set_title("Example normalised residuals (dispersed + macro - plain fit)")
    ax[1].set_xlabel("PLD w (s)")
    fig.tight_layout()
    diskguard.check("figure")
    fig.savefig(FIG, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
