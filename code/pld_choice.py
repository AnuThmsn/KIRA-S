"""Step 0: pick PLD3 = the 3-subset of the base PLDs with the lowest mean CRLB score (brief v2, 1b).

Writes docs/pld_choice.md and freezes `pld3` in configs/physics.yaml. Refuses to run twice.
"""
import envguard  # noqa: F401  (must be first)

import itertools
import re

import numpy as np
import torch

import physics as ph

ATT_RANGE, CBF_RANGE = (0.3, 3.8), (0.0, 150.0)
SPAN_ATT, SPAN_CBF = 3.5, 150.0
N_DRAWS, N_AVG, SEED = 10_000, 4, 20261213
SNRS = (3, 5, 10, 15, 20, 30)
SNR_MAIN = 10
PHYS_YAML = envguard.KIRA_ROOT / "configs" / "physics.yaml"
DOC = envguard.KIRA_ROOT / "docs" / "pld_choice.md"


def prior_draws(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-voxel approximation of the section 4d prior: bands A/B/C 40/40/20 %, GM/WM 50/50."""
    band = rng.choice(3, n, p=[0.4, 0.4, 0.2])
    lo = np.array([ATT_RANGE[0], 1.525, 2.525])[band]
    hi = np.array([1.525, 2.525, ATT_RANGE[1]])[band]
    att = rng.uniform(lo, hi)
    gm = rng.random(n) < 0.5
    cbf = np.where(gm, rng.uniform(40, 90, n), rng.uniform(15, 35, n)) * rng.uniform(0.85, 1.15, n)
    return np.clip(cbf, *CBF_RANGE), att, gm


def jacobian(cbf: torch.Tensor, att: torch.Tensor, plds: list[float]) -> torch.Tensor:
    """d signal / d(CBF, ATT) at each PLD: [n, K, 2]."""
    cbf, att = cbf.clone().requires_grad_(True), att.clone().requires_grad_(True)
    cols = []
    for p in plds:
        y = ph.buxton(cbf, att, torch.tensor(p, dtype=cbf.dtype)).sum()
        gc, ga = torch.autograd.grad(y, (cbf, att))
        cols.append(torch.stack([gc, ga], -1))
    return torch.stack(cols, 1)


def crlb(J: torch.Tensor, sigma2: float, prior: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """CRLB diagonals (CBF, ATT). With prior=True adds uniform-prior information diag(12/span^2)."""
    fim = J.transpose(1, 2) @ J / sigma2
    if prior:
        fim = fim + torch.diag(torch.tensor([12 / SPAN_CBF**2, 12 / SPAN_ATT**2], dtype=fim.dtype))
    det = fim[:, 0, 0] * fim[:, 1, 1] - fim[:, 0, 1] ** 2
    inf = torch.full_like(det, float("inf"))
    ok = det > 1e-12 * (fim[:, 0, 0] * fim[:, 1, 1]).clamp(min=1e-300)
    c_cbf = torch.where(ok, fim[:, 1, 1] / det, inf)
    c_att = torch.where(ok, fim[:, 0, 0] / det, inf)
    return c_cbf, c_att


def main() -> None:
    phys_text = PHYS_YAML.read_text()
    frozen = re.search(r"^pld3:\s*(\[[^\]]*\])", phys_text, re.M)
    rng = np.random.default_rng(SEED)
    cbf_np, att_np, gm = prior_draws(N_DRAWS, rng)
    cbf, att = torch.tensor(cbf_np, dtype=torch.float64), torch.tensor(att_np, dtype=torch.float64)
    ref_gm = ph.buxton(cbf[gm], att[gm], torch.tensor(ph.PHYS["snr_ref_pld"], dtype=torch.float64)).mean().item()
    subsets = list(itertools.combinations(ph.PHYS["plds_base"], 3))
    rows, by_snr = [], {s: [] for s in SNRS}
    for sub in subsets:
        J = jacobian(cbf, att, list(sub))
        for snr in SNRS:
            sigma2 = (ref_gm / snr) ** 2 / N_AVG
            cc, ca = crlb(J, sigma2, prior=True)
            by_snr[snr].append((ca / SPAN_ATT**2 + cc / SPAN_CBF**2).mean().item())
        sigma2 = (ref_gm / SNR_MAIN) ** 2 / N_AVG
        cc, ca = crlb(J, sigma2, prior=True)
        cc0, ca0 = crlb(J, sigma2, prior=False)
        ident = (att > sub[0]) & (att < sub[-1] + ph.TAU)   # exact: dM/dATT != 0 at some PLD
        rows.append(dict(sub=sub, score=(ca / SPAN_ATT**2 + cc / SPAN_CBF**2).mean().item(),
                         sd_att=ca.sqrt().mean().item(), sd_cbf=cc.sqrt().mean().item(),
                         ident=ident.double().mean().item(),
                         raw_att_sd=ca0[ident].sqrt().median().item() if ident.any() else float("nan")))
    best = min(rows, key=lambda r: r["score"])
    pld3 = list(best["sub"])
    stable = all(min(range(4), key=lambda i: by_snr[s][i]) == rows.index(best) for s in SNRS)
    if frozen:
        assert eval(frozen.group(1)) == pld3, "recomputed choice differs from frozen pld3"
        write_doc(rows, by_snr, best, stable, ref_gm)
        print(f"pld3 already frozen as {pld3}; doc regenerated only")
        return
    write_doc(rows, by_snr, best, stable, ref_gm)
    PHYS_YAML.write_text(re.sub(r"^pld3:.*$", f"pld3: {pld3}   # frozen by pld_choice.py; never change",
                                phys_text, count=1, flags=re.M))
    print(f"PLD3 = {pld3}; score {best['score']:.5f}; choice stable across SNR: {stable}")


def write_doc(rows, by_snr, best, stable, ref_gm) -> None:
    lines = [
        "# PLD3 choice (pre-registered, frozen)", "",
        f"Chosen 3-PLD set: **{list(best['sub'])} s** (lowest mean score). Frozen in `configs/physics.yaml`.", "",
        "## Procedure",
        f"- {N_DRAWS:,} single-voxel draws from the section 4d prior, approximated per voxel:",
        "  - ATT bands A/B/C sampled at 40/40/20 %, uniform within each band over 0.3–3.8 s;",
        "  - tissue GM/WM 50/50;",
        "  - CBF uniform 40–90 (GM) or 15–35 (WM), times a ±15 % texture factor.",
        f"- Fisher information of (CBF, ATT) under Gaussian noise with equal σ per PLD:",
        f"  - σ set by SNR {SNR_MAIN}, defined as mean GM ΔM/M0 at 1.525 s ({ref_gm:.3e}) / σ of one PWI;",
        f"  - N = {N_AVG} averages per PLD.",
        "- score = CRLB(ATT)/3.5² + CRLB(CBF)/150², averaged over the draws.", "",
        "**Regularisation (a necessary deviation).** Every 3-subset starts at or after 1.525 s.",
        "With the single-T1 model, ∂ΔM/∂ATT = 0 whenever ATT ≤ w₁ (section 1c), so the Fisher matrix is",
        "singular there and the plain mean CRLB is infinite for all four subsets. To make the scores finite",
        "and comparable, the prior's information diag(12/150², 12/3.5²) is added to the Fisher matrix",
        "(a Bayesian CRLB, using the variance of a uniform prior over each range). An unidentifiable",
        "parameter then scores at most its prior variance. The unregularised quantities are listed too.", "",
        "## Scores",
        "| Subset (s) | Score (SNR 10) | mean SD ATT (s) | mean SD CBF | draws with ATT identifiable (w1 < ATT < wK + tau) | median unregularised SD ATT where identifiable (s) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = " **(chosen)**" if r is best else ""
        lines.append(f"| {list(r['sub'])}{mark} | {r['score']:.5f} | {r['sd_att']:.3f} | {r['sd_cbf']:.2f} | "
                     f"{100 * r['ident']:.1f} % | {r['raw_att_sd']:.3f} |")
    lines += ["", "Score by SNR (regularised):", "",
              "| Subset | " + " | ".join(f"SNR {s}" for s in SNRS) + " |",
              "|---|" + "---|" * len(SNRS)]
    for i, r in enumerate(rows):
        lines.append(f"| {list(r['sub'])} | " + " | ".join(f"{by_snr[s][i]:.5f}" for s in SNRS) + " |")
    lines += ["", f"Same subset chosen at every SNR level: **{stable}**.", "",
              "PLD6 = [0.525, 1.025, 1.525, 2.025, 2.525, 3.025] s. Both protocols use the same number of",
              "averages per PLD, so the 3-PLD scan takes half the time of the 6-PLD scan.", ""]
    DOC.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
