"""Real-data inspection (read only; changes nothing in the data folder). Section 0 of the real-data brief.
For every NIfTI of every subject: shape / ndim, voxel size, affine, orientation, match with the subject's brain mask,
dtype, value range, median inside the brain mask; perfusion scale (dM vs dM/M0) from the perfusion / M0 ratio; M0
differences between PLDs; header fields that could carry tau, readout, slice timing, averages, background suppression or
M0 scaling (descrip, intent, slice_duration, slice_code, toffset, pixdim[4], extensions); any JSON sidecars.
Subjects are reported by ID only (sub-15, sub-16, sub-17): folder names never appear in the output files.
Output: results/realdata/inspect/data_table.md + data_table.json (local, git-ignored).
Usage: python code/realdata/inspect_data.py"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import envguard  # noqa: E402,F401  (D: only)

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

ROOT = envguard.KIRA_ROOT
DATA = ROOT.parent / "newdata"
OUT = ROOT / "results" / "realdata" / "inspect"
PLDS = ("1525", "2025", "2525", "3025")


def subjects() -> dict[str, Path]:
    """sub-XX -> folder, from the leading number of the folder name (the name itself is never written out)."""
    out = {}
    for d in sorted(DATA.iterdir()):
        m = re.match(r"^(\d+)\s", d.name)
        if d.is_dir() and m:
            out[f"sub-{m.group(1)}"] = d
    return out


def find(d: Path, stem: str) -> Path | None:
    for f in d.iterdir():
        if f.is_file() and f.name.lower() == f"{stem.lower()}.nii.gz":
            return f
    return None


def header_info(img) -> dict:
    h = img.header
    ext = [(e.get_code(), len(e.get_content())) for e in h.extensions] if hasattr(h, "extensions") else []
    return dict(descrip=h["descrip"].tobytes().decode("latin1", "ignore").strip("\x00 "), intent=str(h.get_intent()[0]),
                slice_duration=float(h["slice_duration"]), slice_code=int(h["slice_code"]), slice_start=int(h["slice_start"]),
                slice_end=int(h["slice_end"]), toffset=float(h["toffset"]), pixdim4=float(h["pixdim"][4]),
                xyzt_units=int(h["xyzt_units"]), scl_slope=float(h["scl_slope"]) if np.isfinite(h["scl_slope"]) else None,
                scl_inter=float(h["scl_inter"]) if np.isfinite(h["scl_inter"]) else None, extensions=ext,
                qform_code=int(h["qform_code"]), sform_code=int(h["sform_code"]), dim_info=int(h["dim_info"]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, summ = [], {}
    for sid, d in subjects().items():
        mask_img = nib.load(str(find(d, "brain_mask")))
        mask = np.asarray(mask_img.dataobj) > 0
        s = dict(files={}, json_sidecars=sorted(f.name for f in d.rglob("*.json")),
                 other=sorted(f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file() and not re.match(
                     r"^(brain_mask|m0_\d+|perfusion_\d+|structural)\.nii\.gz$", f.name.lower()) or (f.is_file() and f.parent != d)))
        m0s, perf = {}, {}
        for stem in ["brain_mask"] + [f"M0_{p}" for p in PLDS] + [f"Perfusion_{p}" for p in PLDS] + ["Structural"]:
            f = find(d, stem)
            if f is None:
                s["files"][stem] = dict(missing=True)
                continue
            img = nib.load(str(f))
            a = np.asarray(img.dataobj, dtype=np.float64)
            same_grid = img.shape[:3] == mask_img.shape and np.allclose(img.affine, mask_img.affine, atol=1e-3)
            vol = a if a.ndim == 3 else a.reshape(*a.shape[:3], -1).mean(-1)
            med = float(np.median(vol[mask])) if same_grid else None
            info = dict(file_case=("as listed" if f.name == f"{stem}.nii.gz" else "lower-case name"), shape=list(img.shape), ndim=img.ndim,
                        voxel_mm=[round(float(v), 4) for v in img.header.get_zooms()[:3]], affine=np.round(img.affine, 4).tolist(),
                        orientation="".join(nib.aff2axcodes(img.affine)), same_grid_as_mask=bool(same_grid),
                        dtype=str(img.get_data_dtype()), min=float(np.nanmin(a)), max=float(np.nanmax(a)), median_in_mask=med,
                        n_nan=int(np.isnan(a).sum()), header=header_info(img))
            if stem.startswith("Perfusion") and same_grid:
                info["neg_frac_in_mask"] = float((vol[mask] < 0).mean())
                info["p01_p99_in_mask"] = [float(np.percentile(vol[mask], 1)), float(np.percentile(vol[mask], 99))]
                outside = vol[~mask]
                info["mad_outside_sd"] = float(1.4826 * np.median(np.abs(outside - np.median(outside))))
                perf[stem[-4:]] = vol
            if stem.startswith("M0") and same_grid:
                m0s[stem[-4:]] = vol
            s["files"][stem] = info
            rows.append((sid, stem, info))
        # M0 differences between PLDs
        if m0s:
            ref = np.mean(list(m0s.values()), 0)
            s["m0_between_plds"] = {k: dict(median_ratio_to_mean=float(np.median(v[mask] / np.maximum(ref[mask], 1e-6))),
                                            rel_rms_diff_to_mean=float(np.sqrt(np.mean((v[mask] - ref[mask]) ** 2)) / np.mean(ref[mask])),
                                            corr_with_mean=float(np.corrcoef(v[mask], ref[mask])[0, 1]))
                                    for k, v in m0s.items()}
            s["m0_identical_between_plds"] = bool(all(np.array_equal(v, next(iter(m0s.values()))) for v in m0s.values()))
            s["perf_over_m0_median_in_mask"] = {k: float(np.median(perf[k][mask] / np.maximum(m0s.get(k, ref)[mask], 1e-6)))
                                                for k in perf}
        s["mask_voxels"] = int(mask.sum())
        summ[sid] = s
    L = ["# Real-data inspection (local only; subjects by ID)", "",
         "| Subject | File | shape (ndim) | voxel mm | orient. | same grid as mask | dtype | min | max | median in mask |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, stem, i in rows:
        med = f"{i['median_in_mask']:.4g}" if i["median_in_mask"] is not None else "—"
        L.append(f"| {sid} | {stem} ({i['file_case']}) | {tuple(i['shape'])} ({i['ndim']}D) | {i['voxel_mm']} | {i['orientation']} | "
                 f"{i['same_grid_as_mask']} | {i['dtype']} | {i['min']:.4g} | {i['max']:.4g} | {med} |")
    (OUT / "data_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "data_table.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("\n".join(L))
    for sid, s in summ.items():
        print(sid, "mask voxels", s["mask_voxels"], "json", s["json_sidecars"], "other files", len(s["other"]))
        print("  M0 identical between PLDs:", s.get("m0_identical_between_plds"), {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in s.get("m0_between_plds", {}).items()})
        print("  perf/M0 median in mask:", {k: round(v, 5) for k, v in s.get("perf_over_m0_median_in_mask", {}).items()})
        for stem in ("Perfusion_2025", "M0_2025", "Structural"):
            i = s["files"].get(stem, {})
            if "header" in i:
                print("  ", stem, "header:", {k: v for k, v in i["header"].items() if k not in ("extensions",)}, "ext", i["header"]["extensions"])
        for stem in [f"Perfusion_{p}" for p in PLDS]:
            i = s["files"].get(stem, {})
            if "neg_frac_in_mask" in i:
                print("  ", stem, "neg frac %.3f p1/p99 %s mad_out %.4g" % (i["neg_frac_in_mask"], [round(x, 4) for x in i["p01_p99_in_mask"]], i["mad_outside_sd"]))


if __name__ == "__main__":
    main()
