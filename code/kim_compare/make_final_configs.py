"""Write the frozen S3 / Amendment-1 configs (PREREG §2, Amendments 1-3) into configs/kim_compare/.

python code/kim_compare/make_final_configs.py <data_changes_json>
  data_changes_json: e.g. '{"robust_share": 0.2, "snr": [2.0, 30.0]}' ({} = none). Applied identically to every model (fairness rule).
--kim-pv-seeds (Amendment 4): writes only kim_pv_f20_s{2,3}.
Writes kira_nb_f20_s{1,2,3}, kira_sig_f20_s{1,2,3}, kim_f20_s{1,2,3}, kim_pv_f20_s1, kim_long_s1 (refuses to overwrite).
Schedule = configs/lite2d_3_e20.yaml: budget 90,000, early_stop_after 56,250, patience 3 (Kim-long: 179,840 / 112,500).
"""
import json
import sys
from pathlib import Path

import yaml

WT = Path(__file__).resolve().parents[2]
CD = WT / "configs" / "kim_compare"
SEEDS = {1: 1234, 2: 4321, 3: 5678}


def base(src):
    return yaml.safe_load((WT / "configs" / src).read_text())


def apply_data(c, dc):
    if "robust_share" in dc:
        c["train"]["robust_share"] = dc["robust_share"]
    if "snr" in dc:
        c.setdefault("sim", {}).setdefault("noise", {})["snr"] = list(dc["snr"])
    if "noise_free_share" in dc:
        raise SystemExit("noise-free share needs a code flag; not supported here")


def write(name, c, note):
    p = CD / f"{name}.yaml"
    if p.exists():
        raise SystemExit(f"{p} exists: not overwritten")
    c["train"]["name"] = name
    p.write_text(f"# {name} (PREREG, frozen final configuration): {note}\n" + yaml.safe_dump(c, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("wrote", p.name)


def main(dc):
    note_dc = f"data changes {json.dumps(dc)}" if dc else "no data changes"
    for k, sd in SEEDS.items():
        c = base("lite2d_nb_3.yaml")
        c["train"].update(budget=90000, early_stop_after=56250)
        apply_data(c, dc)
        c["seed"] = sd
        write(f"kira_nb_f20_s{k}", c, f"KIRA-NB = lite2d_nb_3 + lite2d_3_e20 schedule, seed {sd}, {note_dc}")
        c = base("lite2d_3_e20.yaml")
        apply_data(c, dc)
        c["seed"] = sd
        write(f"kira_sig_f20_s{k}", c, f"KIRA-σ = lite2d_3_e20 schedule, seed {sd}, {note_dc}")
        c = base("kim_compare/kim_paper3_scaled_s1.yaml")
        c["train"].update(budget=90000, early_stop_after=56250)
        apply_data(c, dc)
        c["seed"] = sd
        write(f"kim_f20_s{k}", c, f"Kim H-CNN (scaled, faithful) + lite2d_3_e20 schedule, seed {sd}, {note_dc}")
    c = base("kim_compare/kim_paper3_scaled_s1.yaml")
    c["train"].update(budget=90000, early_stop_after=56250)
    apply_data(c, dc)
    c["arch"]["kim_pv_input"] = True
    c["seed"] = 1234
    write("kim_pv_f20_s1", c, f"Kim-pv (Amendment 1 A2): kim_f20_s1 + pv input channels, seed 1234, {note_dc}")
    c = base("kim_compare/kim_paper3_scaled_s1.yaml")
    c["train"].update(budget=179840, early_stop_after=112500)
    apply_data(c, dc)
    c["seed"] = 1234
    write("kim_long_s1", c, f"Kim-long (Amendment 1 B): kim_f20_s1 with 40 epochs (179,840 slabs, early stop after 112,500), seed 1234, {note_dc}")


def kim_pv_seeds(dc):
    """Amendment 4 (A2 triggered): Kim-pv seeds 4321 / 5678 = kim_f20_s{2,3} + pv input channels."""
    note_dc = f"data changes {json.dumps(dc)}" if dc else "no data changes"
    for k in (2, 3):
        c = base("kim_compare/kim_paper3_scaled_s1.yaml")
        c["train"].update(budget=90000, early_stop_after=56250)
        apply_data(c, dc)
        c["arch"]["kim_pv_input"] = True
        c["seed"] = SEEDS[k]
        write(f"kim_pv_f20_s{k}", c, f"Kim-pv (Amendment 4, primary comparator): kim_f20_s{k} + pv input channels, seed {SEEDS[k]}, {note_dc}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--kim-pv-seeds":   # python make_final_configs.py <data_changes_json> --kim-pv-seeds
        kim_pv_seeds(json.loads(sys.argv[1]))
    else:
        main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
