#!/usr/bin/env python3
"""
make_all.py — One-click reproduce.

Runs steps 01 → 04 in sequence, then 05 if the LFP dataset is present.
Each step writes its outputs into ../results/. Outputs are checked in to
the repo so that running this is optional — but doing so re-derives every
number cited in the paper from raw code.

Usage:
    python3 make_all.py

Estimated runtime on a laptop:
    01_simulate_v2.py             ~5–10 min
    02_supplementary_simulation   ~1–3 min
    03_fix_kcit                   ~2–5 min  (1000 permutations × 72 conditions)
    04_final_pipeline             ~1 min
    05_verify_lfp                 ~5 sec
"""
import subprocess, sys, os
from pathlib import Path

CODE = Path(__file__).parent.resolve()
os.chdir(CODE)

STEPS = [
    ("01_simulate_v2.py", "Main 72-condition × 6-method ECM simulation",
     ["../results/simulation/simulation_72cond_kappa_family.csv"]),
    ("02_supplementary_simulation.py", "Detector-feature collection",
     ["../results/detectors/supplementary_features.csv"]),
    ("03_fix_kcit.py", "Calibrated KCIT (replaces broken v2 KCIT)",
     ["../results/detectors/kcit_per_condition.csv"]),
    ("04_final_pipeline.py", "LOO-GP + soundness checks",
     ["../results/detectors/simulation_72cond_pipeline.csv"]),
]

LFP_STEP = ("05_verify_lfp.py", "§V-C verification on LIN 2021 LFP+NMC dataset",
            ["../results/lfp_verification/verify_summary.json"])
LFP_DATA = "../data/lfp_real/LIN2021_LFP_NMC_battery_data.csv"

def run(script, desc):
    print()
    print("=" * 72)
    print(f"  {desc}")
    print(f"  → python3 {script}")
    print("=" * 72)
    r = subprocess.run([sys.executable, script])
    if r.returncode != 0:
        print(f"\n[FAIL] {script} returned {r.returncode}", file=sys.stderr)
        sys.exit(r.returncode)

def main():
    for script, desc, _ in STEPS:
        if not (CODE / script).exists():
            print(f"[skip] {script} not found"); continue
        run(script, desc)

    # 05 only runs if the LFP dataset is present
    if (CODE / LFP_DATA).exists():
        run(LFP_STEP[0], LFP_STEP[1])
    else:
        print()
        print(f"[skip] {LFP_STEP[0]} — LFP dataset not present at {LFP_DATA}")

    print()
    print("=" * 72)
    print("  ALL STEPS COMPLETE")
    print("=" * 72)
    print("  Outputs written to ../results/")
    print("  See ../docs/CLAIMS_VS_EVIDENCE.md for paper-claim mapping")

if __name__ == "__main__":
    main()
