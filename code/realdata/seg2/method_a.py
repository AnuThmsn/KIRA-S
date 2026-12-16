"""Method A (results/realdata/seg2/README.md 1b): ANTsPy. Structural -> 1 mm iso -> N4 -> rigid (Mattes MI) to mean M0,
initialised from the header affines (explicit identity) -> brain extraction (Otsu inside the registered ASL brain mask, erode
3 mm, largest component, dilate 3 mm, fill holes, close 4 mm; no perfusion data) -> Atropos 3-class (kmeans[3], MRF [0.1,1x1x1],
channels N4 Structural + M0 in Structural space) -> probabilities to a 2 x 2 x 4 super-sampled ASL grid (linear) -> averaged per
ASL voxel = pv. Classes named by mean M0 (CSF highest, then GM > WM).
Output: results/realdata/seg2/<sub>/pv_A.nii.gz, extracted-brain mask (ASL), method_a.json; qc/qc_A_<sub>.png, qc/reg_<sub>.png.
Usage: python code/realdata/seg2/method_a.py [sub-15 ...]   (ITK threads: env ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS, process-local)"""
from __future__ import annotations

import json
import os
import sys
import time

import s2common as S  # noqa: I001

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "6")       # this process only
import ants  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

R = S.R
FS = (2, 2, 4)                       # super-sampling of the ASL grid


def ants_like(arr, ref):
    return ants.from_numpy(np.ascontiguousarray(arr, dtype=np.float32), origin=ref.origin, spacing=ref.spacing, direction=ref.direction)


def supergrid(ref):
    """ASL grid sub-divided by FS: voxel centres at the centres of the sub-voxels of each ASL voxel."""
    sp = np.array(ref.spacing)
    nsp = sp / np.array(FS)
    off = sp * (-0.5 + 0.5 / np.array(FS))
    org = np.array(ref.origin) + np.array(ref.direction) @ off
    shape = tuple(int(n * f) for n, f in zip(ref.shape, FS))
    return ants.from_numpy(np.zeros(shape, np.float32), origin=tuple(org), spacing=tuple(nsp), direction=ref.direction)


def block_mean(a):
    x, y, z = (n // f for n, f in zip(a.shape, FS))
    return a.reshape(x, FS[0], y, FS[1], z, FS[2]).mean((1, 3, 5))


def ball(r_mm, sp):
    r = [int(np.ceil(r_mm / s)) for s in sp]
    g = np.mgrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1].astype(float)
    return ((g[0] * sp[0]) ** 2 + (g[1] * sp[1]) ** 2 + (g[2] * sp[2]) ** 2) <= r_mm ** 2


def otsu(v):
    h, e = np.histogram(v, 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def otsu3_low(v, nb=128):
    """Lower threshold of a 3-class Otsu (maximal between-class variance over all threshold pairs)."""
    h, e = np.histogram(v, nb)
    c = (e[:-1] + e[1:]) / 2
    p = h / h.sum()
    w, mu = np.cumsum(p), np.cumsum(p * c)
    best, arg = -1.0, (0, 0)
    for i in range(1, nb - 1):
        for j in range(i + 1, nb):
            w0, w1, w2 = w[i - 1], w[j - 1] - w[i - 1], 1 - w[j - 1]
            if min(w0, w1, w2) <= 0:
                continue
            m0, m1, m2 = mu[i - 1] / w0, (mu[j - 1] - mu[i - 1]) / w1, (mu[-1] - mu[j - 1]) / w2
            b = w0 * m0 ** 2 + w1 * m1 ** 2 + w2 * m2 ** 2
            if b > best:
                best, arg = b, (i, j)
    return float(e[arg[0]])


def extract_brain(n4, mask_s):
    """n4, mask_s: numpy on the 1 mm Structural grid (isotropic). Returns the boolean extracted brain.
    Amendment 2: threshold = lower 3-class Otsu threshold (dark CSF / bone / air vs all tissue)."""
    t = otsu3_low(n4[mask_s])
    tis = mask_s & (n4 > t)
    b3 = ball(3.0, (1, 1, 1))
    e = ndimage.binary_erosion(tis, b3)
    lab, n = ndimage.label(e)
    if n == 0:
        raise RuntimeError("brain extraction: no component")
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    d = ndimage.binary_dilation(big, b3) & tis
    for k in range(d.shape[2]):                                # holes per axial slice (ventricles), then 3-D
        d[:, :, k] = ndimage.binary_fill_holes(d[:, :, k])
    d = ndimage.binary_fill_holes(d)
    d = ndimage.binary_closing(d, ball(4.0, (1, 1, 1)))
    return d & mask_s, t


def mi_inside(fixed, moving_on_fixed, mask):
    """Mattes MI from ANTs (more negative = more shared information) inside the mask, plus a histogram MI (nats, 64 bins)."""
    m = ants.image_mutual_information(fixed * mask, moving_on_fixed * mask)
    a, b = fixed.numpy()[mask.numpy() > 0], moving_on_fixed.numpy()[mask.numpy() > 0]
    h, _, _ = np.histogram2d(a, b, 64)
    p = h / h.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float(m), float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def header_te(path) -> float:
    """TE (ms) from the NIfTI descrip field ('TE=1.1e+02;Time=...'); nan if absent."""
    import re
    d = nib.load(str(path)).header["descrip"].tobytes().decode("latin-1")
    m = re.search(r"TE=([0-9.eE+-]+)", d)
    return float(m.group(1)) if m else float("nan")


def run(sid: str) -> dict:
    t0 = time.time()
    od = S.OUT2 / sid
    od.mkdir(parents=True, exist_ok=True)
    tmpd = R.ROOT / "tmp" / "seg2" / sid
    tmpd.mkdir(parents=True, exist_ok=True)
    sub = R.load_subject(sid)
    ref = ants.image_read(str(R._find(R.subjects()[sid], "brain_mask")))            # ASL grid
    m0 = ants_like(sub["m0"], ref)
    mask = ants_like(sub["mask"].astype(np.float32), ref)
    brain = ants_like(sub["brain"].astype(np.float32), ref)
    st = ants.image_read(str(sub["structural_path"]))
    st1 = ants.resample_image(st, (1.0, 1.0, 1.0), False, 0)
    t_rs = time.time()
    n4 = ants.n4_bias_field_correction(st1)
    t_n4 = time.time()
    # rigid, initialised from the header affines (identity in scanner space)
    ident = ants.create_ants_transform(transform_type="AffineTransform", dimension=3)
    init = str(tmpd / "identity.mat")
    ants.write_transform(ident, init)
    reg = ants.registration(fixed=m0, moving=n4, type_of_transform="Rigid", initial_transform=init, aff_metric="mattes",
                            mask=mask, outprefix=str(tmpd / "reg_"))
    t_reg = time.time()
    on_m0_hdr = ants.apply_transforms(m0, n4, [init])
    on_m0_reg = ants.apply_transforms(m0, n4, reg["fwdtransforms"])
    mi_hdr, mi_reg = mi_inside(m0, on_m0_hdr, brain), mi_inside(m0, on_m0_reg, brain)
    rig = ants.read_transform(reg["fwdtransforms"][0])
    # ASL mask and M0 into Structural (1 mm) space
    inv = dict(transformlist=reg["fwdtransforms"], whichtoinvert=[True])
    mask_s = ants.apply_transforms(n4, mask, interpolator="nearestNeighbor", **inv).numpy() > 0.5
    m0_s = ants.apply_transforms(n4, m0, interpolator="linear", **inv)
    n4a = n4.numpy()
    bx, thr = extract_brain(n4a, mask_s)
    bx_img = ants_like(bx.astype(np.float32), n4)
    t_bx = time.time()
    seg = ants.atropos(a=[n4, m0_s], x=bx_img, i="kmeans[3]", m="[0.1,1x1x1]", c="[5,0]", v=0)
    probs = seg["probabilityimages"]
    t_at = time.time()
    lab = seg["segmentation"].numpy()
    m0n, stn = m0_s.numpy(), n4a
    cm = [float(np.mean(m0n[lab == k + 1])) for k in range(3)]
    cs = [float(np.mean(stn[lab == k + 1])) for k in range(3)]
    cmed = [float(np.median(stn[lab == k + 1])) for k in range(3)]
    # amendment 1: GM = largest share of the outer 3 mm shell; contrast from GM's Structural rank (+ header TE)
    shell = bx & ~ndimage.binary_erosion(bx, ball(3.0, (1, 1, 1)))
    share = [float((lab[shell] == k + 1).mean()) for k in range(3)]
    g = int(np.argmax(share))
    rest = [k for k in range(3) if k != g]
    rank = sorted(range(3), key=lambda k: -cmed[k]).index(g)  # 0 = brightest
    te = header_te(sub["structural_path"])
    if rank == 0:
        contrast = "FLAIR"
        c_, w_ = sorted(rest, key=lambda k: cmed[k])          # darkest = CSF
    elif rank == 1 and te < 30:
        contrast = "T1"
        c_, w_ = sorted(rest, key=lambda k: cmed[k])
    elif rank == 1:
        contrast = "T2"
        w_, c_ = sorted(rest, key=lambda k: cmed[k])          # brightest = CSF
    else:
        contrast = "GM darkest (fails QC)"
        c_, w_ = sorted(rest, key=lambda k: cmed[k])
    names = {"GM": g, "WM": w_, "CSF": c_}
    om = [names["CSF"], names["GM"], names["WM"]]
    st_order = [k for k, _ in sorted(names.items(), key=lambda kv: -cmed[kv[1]])]
    # probabilities -> ASL (super-sampled, linear), averaged per ASL voxel
    sg = supergrid(ref)
    pv = np.zeros((3,) + sub["shape"], np.float32)
    for c, nm in enumerate(S.PV_ORDER):
        p = ants.apply_transforms(sg, probs[names[nm]], reg["fwdtransforms"], interpolator="linear").numpy()
        pv[c] = block_mean(p)
    inb = block_mean(ants.apply_transforms(sg, bx_img, reg["fwdtransforms"], interpolator="linear").numpy())
    tot = pv.sum(0)
    # extracted-brain part of each ASL voxel: tissue probabilities; the rest of the voxel (outside the extracted brain) = non-brain
    pv[2] += np.clip(1.0 - tot, 0, 1)
    pv *= sub["mask"][None]
    pv[2][sub["mask"] & (pv.sum(0) == 0)] = 1.0
    xb = sub["mask"] & (inb >= 0.5)                            # ASL voxels mostly inside the extracted brain
    S.save_pv(pv, sub, od / "pv_A.nii.gz")
    R.save_nii(xb.astype(np.float32), sub, od / "brain_extracted_A.nii.gz")
    res = dict(sid=sid, seconds=dict(resample=t_rs - t0, n4=t_n4 - t_rs, registration=t_reg - t_n4, extraction=t_bx - t_reg,
                                     atropos=t_at - t_bx, to_asl=time.time() - t_at, total=time.time() - t0),
               structural_1mm_shape=list(st1.shape), itk_threads=os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"],
               mi_header=dict(mattes=mi_hdr[0], hist_nats=mi_hdr[1]), mi_registered=dict(mattes=mi_reg[0], hist_nats=mi_reg[1]),
               mi_improved=bool(mi_reg[0] < mi_hdr[0] and mi_reg[1] > mi_hdr[1]),
               rigid_parameters=[float(x) for x in rig.parameters], otsu_threshold=thr,
               extracted_brain_ml=float(bx.sum() / 1000.0), asl_mask_in_structural_ml=float(mask_s.sum() / 1000.0),
               class_mean_m0={k: cm[v] for k, v in names.items()}, class_mean_structural={k: cs[v] for k, v in names.items()},
               class_median_structural={k: cmed[v] for k, v in names.items()}, shell_share={k: share[v] for k, v in names.items()},
               header_te_ms=te, contrast=contrast, structural_order_desc=st_order,
               class_volume_ml={k: float((lab == v + 1).sum() / 1000.0) for k, v in names.items()}, n_extracted_asl=int(xb.sum()),
               fractions_extracted=S.fractions(pv, xb), fractions_brain=S.fractions(pv, sub["brain"]),
               n_gm07=int((sub["brain"] & (pv[0] > 0.7)).sum()), n_wm07=int((sub["brain"] & (pv[1] > 0.7)).sum()))
    res["plausible"] = S.plausible(res["fractions_extracted"])
    (od / "method_a.json").write_text(json.dumps(res, indent=1))
    qc(sub, pv, xb, on_m0_hdr.numpy(), on_m0_reg.numpy(), sid)
    return res


def qc(sub, pv, xb, hdr, regd, sid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = (15, 20, 25)
    fig, ax = plt.subplots(len(zs), 3, figsize=(13, 13))
    for i, z in enumerate(zs):
        m0 = np.rot90(sub["m0"][:, :, z])
        ax[i, 0].imshow(m0, cmap="gray")
        ax[i, 0].contour(np.rot90(pv[0][:, :, z]), [0.5], colors="r", linewidths=0.6)
        ax[i, 0].contour(np.rot90(pv[1][:, :, z]), [0.5], colors="c", linewidths=0.6)
        ax[i, 0].contour(np.rot90(xb[:, :, z]).astype(float), [0.5], colors="y", linewidths=0.6)
        ax[i, 0].set_title(f"M0 slice {z}: GM 0.5 (red), WM 0.5 (cyan), extracted brain (yellow)", fontsize=8)
        ax[i, 1].imshow(np.rot90(regd[:, :, z]), cmap="gray")
        ax[i, 1].contour(np.rot90(pv[0][:, :, z]), [0.5], colors="r", linewidths=0.5)
        ax[i, 1].set_title("Structural (N4) registered to M0; GM 0.5 (red)", fontsize=8)
        ax[i, 2].imshow(np.clip(np.stack([np.rot90(pv[2][:, :, z]), np.rot90(pv[0][:, :, z]), np.rot90(pv[1][:, :, z])], -1), 0, 1))
        ax[i, 2].set_title("pv: R = CSF / non-brain, G = GM, B = WM", fontsize=8)
        for a in ax[i]:
            a.axis("off")
    fig.suptitle(f"{sid} - Method A (ANTsPy: N4, rigid MI, Atropos 3-class)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p = S.OUT2 / "qc" / f"qc_A_{sid}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=110)
    plt.close(fig)
    # registration check: M0 with Structural tissue contours (Otsu level), header-only (orange) vs registered (green)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
    lv = otsu(regd[sub["brain"]])
    for j, z in enumerate(zs):
        ax[j].imshow(np.rot90(sub["m0"][:, :, z]), cmap="gray")
        ax[j].contour(np.rot90(hdr[:, :, z]), [lv], colors="orange", linewidths=0.6)
        ax[j].contour(np.rot90(regd[:, :, z]), [lv], colors="lime", linewidths=0.6)
        ax[j].set_title(f"M0 slice {z}: Structural contours, header-only (orange) vs registered (green)", fontsize=8)
        ax[j].axis("off")
    fig.suptitle(f"{sid} - registration QC", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(S.OUT2 / "qc" / f"reg_{sid}.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    for sid in (sys.argv[1:] or list(R.subjects())):
        r = run(sid)
        print(sid, "s", {k: round(v) for k, v in r["seconds"].items()}, "MI hdr", round(r["mi_header"]["mattes"], 4), "reg",
              round(r["mi_registered"]["mattes"], 4), "improved", r["mi_improved"], "brain ml %.0f (mask %.0f)" % (r["extracted_brain_ml"], r["asl_mask_in_structural_ml"]),
              "fractions", {k: round(v, 3) for k, v in r["fractions_extracted"].items()}, "plausible", r["plausible"]["all"],
              "contrast", r["contrast"], "TE", r["header_te_ms"], "shell", {k: round(v, 2) for k, v in r["shell_share"].items()},
              "struct median", {k: round(v) for k, v in r["class_median_structural"].items()}, flush=True)
