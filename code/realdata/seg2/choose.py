"""1a + 1c (results/realdata/seg2/README.md): Structural header and contrast (from method_a.json, amendment 1), one axial
Structural slice PNG per subject, both methods' fractions, Dice A vs B (GM > 0.7, WM > 0.7 inside brain), the pre-registered
choice, and the chosen pv copied to results/realdata/seg2/<sub>/pv.nii.gz. Uses no CBF / ATT / perfusion data.
Usage: python code/realdata/seg2/choose.py"""
from __future__ import annotations

import json
import shutil

import s2common as S  # noqa: I001

import nibabel as nib
import numpy as np

R = S.R


def struct_png(sid, sub):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = nib.as_closest_canonical(nib.load(str(sub["structural_path"])))
    a = np.asarray(img.dataobj, dtype=np.float32)
    z = a.shape[2] // 2
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.rot90(a[:, :, z]), cmap="gray", vmax=np.percentile(a, 99.5))
    ax.set_title(f"{sid} Structural, axial slice {z} (RAS, header TE in json)", fontsize=9)
    ax.axis("off")
    p = S.OUT2 / "inspect" / f"{sid}_structural_axial.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    h = img.header
    return dict(shape=list(img.shape), zooms=[float(x) for x in h.get_zooms()[:3]], orientation="".join(nib.aff2axcodes(nib.load(str(sub["structural_path"])).affine)),
                descrip=nib.load(str(sub["structural_path"])).header["descrip"].tobytes().rstrip(b"\0").decode("latin-1"),
                series_description="not present (no JSON sidecar; NIfTI header has only 'descrip')", png=str(p.relative_to(R.ROOT)))


def main():
    res, allA = {}, True
    for sid in R.subjects():
        sub = R.load_subject(sid)
        a = json.loads((S.OUT2 / sid / "method_a.json").read_text())
        b = json.loads((S.OUT2 / sid / "method_b.json").read_text())
        pa, pb = S.load_pv(S.OUT2 / sid / "pv_A.nii.gz"), S.load_pv(S.OUT2 / sid / "pv_B.nii.gz")
        br = sub["brain"]
        d = dict(GM=S.dice(br & (pa[0] > 0.7), br & (pb[0] > 0.7)), WM=S.dice(br & (pa[1] > 0.7), br & (pb[1] > 0.7)))
        r = dict(header=struct_png(sid, sub), contrast=a["contrast"], header_te_ms=a["header_te_ms"],
                 structural_median_by_class=a["class_median_structural"], shell_share=a["shell_share"],
                 A=dict(fractions_extracted=a["fractions_extracted"], fractions_brain=a["fractions_brain"], plausible=a["plausible"],
                        mi_header=a["mi_header"], mi_registered=a["mi_registered"], mi_improved=a["mi_improved"],
                        extracted_brain_ml=a["extracted_brain_ml"], n_gm07=a["n_gm07"], n_wm07=a["n_wm07"]),
                 B=dict(fractions_brain=b["fractions_brain"], plausible=b["plausible"], class_means_m0=b["class_means_m0"],
                        n_gm07=b["n_gm07"], n_wm07=b["n_wm07"]),
                 dice_A_vs_B=d)
        # registration QC by eye (README 1c): judged from qc/qc_A_<sub>.png and qc/reg_<sub>.png before any CBF statistic
        r["A"]["overlay_aligned_by_eye"] = True
        r["A"]["passes"] = bool(r["A"]["overlay_aligned_by_eye"] and a["mi_improved"] and a["plausible"]["all"])
        allA &= r["A"]["passes"]
        res[sid] = r
    choice = "A" if allA else "B"
    for sid in res:
        shutil.copyfile(S.OUT2 / sid / f"pv_{choice}.nii.gz", S.OUT2 / sid / "pv.nii.gz")
    out = dict(choice=choice, rule="A if (overlay aligned by eye & MI improved & fractions plausible) for every subject, else B",
               subjects=res)
    (S.OUT2 / "choice.json").write_text(json.dumps(out, indent=1))
    for sid, r in res.items():
        print(sid, r["contrast"], "TE", r["header_te_ms"], "median", {k: round(v) for k, v in r["structural_median_by_class"].items()},
              "A", {k: round(v, 3) for k, v in r["A"]["fractions_extracted"].items()}, "B", {k: round(v, 3) for k, v in r["B"]["fractions_brain"].items()},
              "MI", round(r["A"]["mi_header"]["mattes"], 4), "->", round(r["A"]["mi_registered"]["mattes"], 4),
              "Dice", {k: round(v, 3) for k, v in r["dice_A_vs_B"].items()}, "A passes", r["A"]["passes"])
    print("CHOICE", choice)


if __name__ == "__main__":
    main()
