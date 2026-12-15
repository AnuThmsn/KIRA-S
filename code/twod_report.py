"""KIRA-6-2D reports (user, 2026-12-14).

  python twod_report.py bench   -> results/kira6_2d/benchmark.md (200-step benchmarks, KIRA-3 epoch profile)
  python twod_report.py train   -> results/kira6_2d/training.md (per-epoch wall time, time-to-target)
Each mode also appends a short summary to docs/progress.md.
"""
import envguard  # noqa: F401  (must be first)

import datetime as dt
import json
import re
import sys

from envguard import KIRA_ROOT

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RES = KIRA_ROOT / "results" / "kira6_2d"
BENCH = RES / "bench"
LOGS = KIRA_ROOT / "logs"
PROGRESS = KIRA_ROOT / "docs" / "progress.md"
PARTS = (("sim", "simulation"), ("prep", "input prep"), ("fwd", "forward + loss"), ("bwd", "backward"),
         ("opt", "optimiser"))


def jload(tag: str) -> dict | None:
    p = BENCH / f"{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def progress(lines: list[str]) -> None:
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write("\n" + "\n".join(lines) + "\n")


def bench() -> None:
    runs = [(tag, jload(tag)) for tag in ("kira6_final", "kira6_2d", "kira3_final_epoch")]
    R = {k: v for k, v in runs if v}
    if "kira6_final" in R and "kira3_final_epoch" in R:   # op profiles are stored in these two runs
        R["kira6_final_prof"], R["kira3_final_prof"] = R["kira6_final"], R["kira3_final_epoch"]
    L = ["# KIRA-6-2D: training benchmark and KIRA-3 epoch profile", "",
         f"Generated {dt.datetime.now().isoformat(timespec='seconds')}. Phase-B training steps (re-synthesis on), batch 8 "
         "slabs of 6 x 48 x 48, AMP fp16, GPU otherwise idle. Component times use torch.cuda.synchronize() between "
         "components (so they add up to the synchronised step time); 'unsynced' = real throughput without the "
         "extra syncs. Validation = one full pass over the 64-patch val set (24 x 64 x 64).", "",
         "## 200 training steps: kira6_final vs kira6_2d", "",
         "| Component (s/step, mean) | " + " | ".join(t for t in ("kira6_final", "kira6_2d") if t in R) + " |",
         "|---|" + "---|" * sum(t in R for t in ("kira6_final", "kira6_2d"))]
    cols = [t for t in ("kira6_final", "kira6_2d") if t in R]
    for k, lab in PARTS + (("fwd+bwd", "forward + backward"),):
        L.append(f"| {lab} | " + " | ".join(f"{R[t]['mean_s'][k]:.4f}" for t in cols) + " |")
    rows = (("step, synced (s)", lambda r: f"{r['step_s_synced']:.4f}"),
            ("step, unsynced (s)", lambda r: f"{r.get('step_s_unsynced', float('nan')):.4f}"),
            ("validation pass (s)", lambda r: f"{r['val_s']:.1f}"),
            ("peak VRAM, training (GB)", lambda r: f"{r['peak_vram_train_gb']:.2f}"),
            ("peak VRAM, validation (GB)", lambda r: f"{r['peak_vram_val_gb']:.2f}"),
            ("estimated epoch (562 steps + val, min)", lambda r: f"{r['epoch_est_s'] / 60:.1f}"),
            ("parameters", lambda r: f"{r['params']:,}"))
    for lab, f in rows:
        L.append(f"| {lab} | " + " | ".join(f(R[t]) for t in cols) + " |")
    if "kira6_final" in R and "kira6_2d" in R:
        a, b = R["kira6_final"], R["kira6_2d"]
        L += ["", f"kira6_2d / kira6_final: forward+backward x{b['mean_s']['fwd+bwd'] / a['mean_s']['fwd+bwd']:.3f}, "
              f"step x{b.get('step_s_unsynced', b['step_s_synced']) / a.get('step_s_unsynced', a['step_s_synced']):.3f}, "
              f"validation x{b['val_s'] / a['val_s']:.3f}, peak training VRAM x{b['peak_vram_train_gb'] / a['peak_vram_train_gb']:.3f}."]
    if "kira3_final_epoch" in R:
        e = R["kira3_final_epoch"]
        L += ["", f"## One KIRA-3 epoch ({e['n_steps']} steps + validation), component profile", "",
              "| Component | KIRA-3 total (s) | KIRA-3 s/step | KIRA-6 s/step (200-step run) | KIRA-3 / KIRA-6 |", "|---|---|---|---|---|"]
        k6 = R.get("kira6_final")
        for k, lab in PARTS:
            r6 = k6["mean_s"][k] if k6 else float("nan")
            L.append(f"| {lab} | {e['total_s'][k]:.1f} | {e['mean_s'][k]:.4f} | {r6:.4f} | {e['mean_s'][k] / r6:.2f} |")
        L.append(f"| validation | {e['val_s']:.1f} | | {k6['val_s'] if k6 else float('nan'):.1f} (per pass) | "
                 f"{e['val_s'] / k6['val_s'] if k6 else float('nan'):.2f} |")
        tot = sum(e["total_s"].values()) + e["val_s"]
        L.append(f"| **epoch total** | **{tot:.0f} s = {tot / 60:.1f} min** | | | |")
        L.append(f"\nLogged kira3_final epochs: ~1,370 s; kira6_final epochs 2-8: ~820 s (logs/kira{{3,6}}_final.log).")
    if "profile_ops" in R.get("kira3_final_prof", {}) and "profile_ops" in R.get("kira6_final_prof", {}):
        o3 = {r[0]: r for r in R["kira3_final_prof"]["profile_ops"]}
        o6 = {r[0]: r for r in R["kira6_final_prof"]["profile_ops"]}
        keys = sorted(set(o3) | set(o6), key=lambda k: -abs(o3.get(k, [k, 0, 0, 0])[1] - o6.get(k, [k, 0, 0, 0])[1]))
        L += ["", "## torch.profiler: largest per-step differences in self CUDA time (KIRA-3 − KIRA-6)", "",
              "| op | KIRA-3 CUDA s/step | KIRA-6 CUDA s/step | diff | KIRA-3 calls/step | KIRA-6 calls/step |", "|---|---|---|---|---|---|"]
        for k in [k for k in keys if k != "train_step"][:15]:
            a, b = o3.get(k, [k, 0, 0, 0]), o6.get(k, [k, 0, 0, 0])
            L.append(f"| {k} | {a[1]:.4f} | {b[1]:.4f} | {a[1] - b[1]:+.4f} | {a[3]:.0f} | {b[3]:.0f} |")
        L += ["", "Full op tables: results/kira6_2d/bench/*_profile.txt."]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "benchmark.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    s = ["### " + dt.date.today().isoformat() + " — KIRA-6-2D benchmark (auto, twod_report.py bench)",
         "- Full report: results/kira6_2d/benchmark.md."]
    if "kira6_final" in R and "kira6_2d" in R:
        a, b = R["kira6_final"], R["kira6_2d"]
        s.append(f"- 200 phase-B steps, fwd+bwd s/step: kira6_final {a['mean_s']['fwd+bwd']:.3f}, kira6_2d {b['mean_s']['fwd+bwd']:.3f}; "
                 f"sim {a['mean_s']['sim']:.3f} / {b['mean_s']['sim']:.3f}; val pass {a['val_s']:.0f} / {b['val_s']:.0f} s; "
                 f"peak VRAM {a['peak_vram_train_gb']:.2f} / {b['peak_vram_train_gb']:.2f} GB.")
    if "kira3_final_epoch" in R:
        e = R["kira3_final_epoch"]
        s.append("- KIRA-3 epoch profile (s total): " + ", ".join(f"{lab} {e['total_s'][k]:.0f}" for k, lab in PARTS)
                 + f", validation {e['val_s']:.0f}.")
    progress(s)


def epochs(name: str) -> list[dict]:
    p = LOGS / f"{name}.log"
    if not p.exists():
        return []
    ep = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if " EPOCH " in line:
            d = dict(kv.split("=", 1) for kv in line.split(" EPOCH ", 1)[1].split())
            ep[int(d["epoch"])] = {k: (float(v) if re.fullmatch(r"[-+0-9.eE]+|nan|inf", v) else v) for k, v in d.items()}
    return [ep[k] for k in sorted(ep)]


def train() -> None:
    ref, new = epochs("kira6_final"), epochs("kira6_2d")
    tgt_c, tgt_a = ref[-1]["val_mae_cbf"], ref[-1]["val_mae_att"]
    L = ["# KIRA-6-2D training: per-epoch wall time and time-to-target", "",
         f"Target = within 5 % of kira6_final's final val MAE (epoch {int(ref[-1]['epoch'])}): CBF <= {1.05 * tgt_c:.4f} "
         f"(final {tgt_c:.4f}), ATT <= {1.05 * tgt_a:.5f} s (final {tgt_a:.5f}). Val = 64 frozen patches, voxels with GM or WM >= 0.5.",
         "Epoch wall time includes validation (val_time_s where logged). kira6_final's wall times are from its own run "
         "(2026-12-13), not a re-run.", ""]
    out = {}
    for name, E in (("kira6_final", ref), ("kira6_2d", new)):
        L += [f"## {name}", "", "| epoch | phase | wall (s) | of which val (s) | cumulative (min) | val MAE CBF | val MAE ATT (s) |",
              "|---|---|---|---|---|---|---|"]
        cum, hit = 0.0, {}
        for e in E:
            cum += e["time_s"]
            vt = e.get("val_time_s")
            L.append(f"| {int(e['epoch'])} | {e['phase']} | {e['time_s']:.0f} | {f'{vt:.0f}' if isinstance(vt, float) else '—'} | "
                     f"{cum / 60:.1f} | {e['val_mae_cbf']:.4f} | {e['val_mae_att']:.5f} |")
            for k, v, tg in (("cbf", e["val_mae_cbf"], tgt_c), ("att", e["val_mae_att"], tgt_a)):
                if k not in hit and v <= 1.05 * tg:
                    hit[k] = (int(e["epoch"]), cum / 60)
        out[name] = hit
        L += ["", "Time-to-target: " + "; ".join(
            f"{k.upper()} epoch {hit[k][0]} ({hit[k][1]:.1f} min)" if k in hit else f"{k.upper()} not reached"
            for k in ("cbf", "att")), ""]
    if new:
        L += [f"kira6_2d final val MAE: CBF {new[-1]['val_mae_cbf']:.4f} vs {tgt_c:.4f}, ATT {new[-1]['val_mae_att']:.5f} vs {tgt_a:.5f} "
              f"(kira6_final); mean epoch wall {sum(e['time_s'] for e in new) / len(new):.0f} s vs "
              f"{sum(e['time_s'] for e in ref) / len(ref):.0f} s."]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "training.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    h2, h6 = out.get("kira6_2d", {}), out.get("kira6_final", {})
    fmt = lambda h, k: f"epoch {h[k][0]} ({h[k][1]:.0f} min)" if k in h else "not reached"  # noqa: E731
    progress(["### " + dt.date.today().isoformat() + " — KIRA-6-2D training summary (auto, twod_report.py train)",
              f"- Epochs: {len(new)}; mean wall/epoch {sum(e['time_s'] for e in new) / max(len(new), 1):.0f} s "
              f"(kira6_final {sum(e['time_s'] for e in ref) / len(ref):.0f} s).",
              f"- Time-to-target (val MAE within 5 % of kira6_final final): CBF {fmt(h2, 'cbf')} vs kira6_final {fmt(h6, 'cbf')}; "
              f"ATT {fmt(h2, 'att')} vs {fmt(h6, 'att')}.",
              (f"- Final val MAE: CBF {new[-1]['val_mae_cbf']:.4f} (kira6_final {tgt_c:.4f}), ATT {new[-1]['val_mae_att']:.5f} "
               f"({tgt_a:.5f})." if new else "- kira6_2d log missing."),
              "- Details: results/kira6_2d/training.md."])


def repro() -> None:
    """Existing methods must be unchanged by the re-evaluation that adds KIRA-6-2D (compare with the archived copy)."""
    import numpy as np
    old_dir = KIRA_ROOT / "results" / "pre_kira6_2d" / "eval"
    s = ["### " + dt.date.today().isoformat() + " — KIRA-6-2D re-evaluation: reproducibility of existing rows (auto)"]
    for st in ("test_main", "test_unseen"):
        po, pn = old_dir / f"{st}_stats.npz", KIRA_ROOT / "results" / "eval" / f"{st}_stats.npz"
        if not (po.exists() and pn.exists()):
            s.append(f"- {st}: missing archive or new stats")
            continue
        zo, zn = np.load(po), np.load(pn)
        names = [str(n) for n in zo["names"]]
        diffs = {n: float(np.abs(zo[f"stats_{n}"] - zn[f"stats_{n}"]).max()) for n in names if f"stats_{n}" in zn.files}
        rel = {n: float(np.abs(zo[f"stats_{n}"] - zn[f"stats_{n}"]).max() / max(np.abs(zo[f"stats_{n}"]).max(), 1e-12))
               for n in diffs}
        s.append(f"- {st}: max |new − archived| of the per-patch sufficient statistics: "
                 + ", ".join(f"{n} {diffs[n]:.3g} (rel {rel[n]:.1e})" for n in diffs)
                 + f"; new rows: {[str(n) for n in zn['names'] if str(n) not in names]}")
    print("\n".join(s))
    progress(s)


if __name__ == "__main__":
    {"bench": bench, "train": train, "repro": repro}[sys.argv[1]]()
