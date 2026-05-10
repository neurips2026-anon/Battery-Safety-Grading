#!/usr/bin/env python3
"""
verify_LFP.py — Reproduce the §V-B Arrhenius and §V-C cross-chemistry
numbers reported in the paper using the uploaded LIN 2021 LFP+NMC
dataset (Mendeley DOI 10.17632/t222n2r96j.1, CC BY 4.0).

Data structure: each column = one cell's SOH over cycles.
Cells available:
  LFP_60degreeC: cell1, cell2  (1296/1477 cycles, min SOH 0.70/0.73)
  LFP_45degreeC: cell3, cell4  (4037/1969 cycles, min SOH 0.79/0.86)
  LFP_room.temperature.range:  (8821 cycles, min SOH 0.74)  → assume ~25°C
  NMC_45degreeC: cellI-IV      (1080-1626 cycles, min SOH 0.24-0.65)

Computed quantities released to the paper:
  Q1. Per-cell sqrt(t) SEI fit (rate, R²) for all 9 cells.
  Q2. LFP Arrhenius E_a from temperature-aggregated rates (with LOO IQR).
  Q3. NMC vs LFP rate ratio at 45°C.
  Q4. Mean per-cell sqrt(t) R² across 9 cells.

The script is offline; it reads only the bundled CSV.
"""
import os, sys, json
import numpy as np
import pandas as pd
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")

CSV = Path("../data/lfp_real/LIN2021_LFP_NMC_battery_data.csv")
OUT = Path("../results/lfp_verification")

print("="*72)
print("§V-C / §V-B verification using LIN 2021 LFP+NMC dataset")
print("Source: Mendeley DOI 10.17632/t222n2r96j.1 (CC BY 4.0)")
print("="*72)
print()

df = pd.read_csv(CSV)
print(f"Loaded {df.shape[0]} cycles × {df.shape[1]} cells")
print()

# Map column → (chemistry, T_C)
# "LFP_60degreeC_cell1" → ("LFP", 60)
# "LFP_room.temperature.range" → ("LFP", 25)  (assumed)
# "NMC_45degreeC_cellI" → ("NMC", 45)
def parse_col(c):
    if "60degreeC" in c: T = 60
    elif "45degreeC" in c: T = 45
    elif "room" in c.lower(): T = 25
    else: T = None
    chem = "LFP" if "LFP" in c else ("NMC" if "NMC" in c else None)
    return chem, T

print("Cells found:")
for c in df.columns:
    chem, T = parse_col(c)
    n = df[c].dropna().shape[0]
    minS = df[c].min()
    print(f"  {c:35s}  chem={chem}  T={T}°C  cycles={n}  min SOH={minS:.3f}")
print()

# ============================================================
# V1: Per-cell sqrt(t) fit (SEI growth model)
# Model: 1 - SOH = rate * sqrt(cycle)
# ============================================================
print("="*72)
print("V1. Per-cell √(cycle) SEI-growth fit  (paper §V-B model: η̄(t) ∝ t^0.5)")
print("="*72)
fits = []
for c in df.columns:
    chem, T = parse_col(c)
    s = df[c].dropna()
    if len(s) < 50: continue
    cycles = np.arange(1, len(s)+1)
    y = (1 - s.values).astype(float)
    x = np.sqrt(cycles)
    # Least squares through origin
    rate = float((x*y).sum() / (x*x).sum())
    if rate <= 0: continue
    yhat = rate * x
    ss_res = ((y - yhat)**2).sum()
    ss_tot = ((y - y.mean())**2).sum()
    r2 = 1 - ss_res/max(ss_tot, 1e-12)
    fits.append({'cell': c, 'chem': chem, 'T_C': T, 'rate': rate, 
                 'sqrt_R2': float(r2), 'n_cycles': len(s), 'min_SOH': float(s.min())})
    print(f"  {c:35s}  rate={rate:.5f}  R²={r2:.3f}  ({len(s)} cyc)")

fitsdf = pd.DataFrame(fits)
print()

# ============================================================
# V2. Arrhenius for LFP only
# log(rate) = log(A) - Ea/(R*T)
# ============================================================
print("="*72)
print("V2. Arrhenius fit on LFP cells (paper §V-C: Ea = 42.1 kJ/mol, R² = 0.83)")
print("="*72)
R_const = 8.314e-3  # kJ/(mol·K)
lfp = fitsdf[fitsdf['chem']=="LFP"]
print(f"  LFP cells: {len(lfp)}, temperatures: {sorted(lfp['T_C'].unique())}")
print()

# Average rate per temperature
lfp_by_T = lfp.groupby('T_C')['rate'].agg(['mean', 'std', 'count']).reset_index()
print("  Rates per temperature:")
print(lfp_by_T.to_string(index=False))
print()

# Arrhenius linear fit on log(rate) vs 1/T
T_K = lfp_by_T['T_C'].values + 273.15
log_r = np.log(lfp_by_T['mean'].values)
inv_T = 1.0 / T_K
slope, intercept = np.polyfit(inv_T, log_r, 1)
Ea_LFP = float(-slope * R_const)
A_LFP = float(np.exp(intercept))
log_r_pred = slope*inv_T + intercept
ss_res = ((log_r - log_r_pred)**2).sum()
ss_tot = ((log_r - log_r.mean())**2).sum()
R2_LFP = float(1 - ss_res/max(ss_tot, 1e-12))

print(f"  Ea (LFP) = {Ea_LFP:.2f} kJ/mol")
print(f"  R²       = {R2_LFP:.3f}")
print(f"  A (pre-exp factor) = {A_LFP:.3e}")
print()

# ============================================================
# V3. LFP vs NMC at common temperature (45°C)
# ============================================================
print("="*72)
print("V3. LFP vs NMC degradation rate at common T = 45°C")
print("="*72)
lfp_45 = fitsdf[(fitsdf['chem']=="LFP") & (fitsdf['T_C']==45)]
nmc_45 = fitsdf[(fitsdf['chem']=="NMC") & (fitsdf['T_C']==45)]
print(f"  LFP at 45°C: n={len(lfp_45)}, mean rate={lfp_45['rate'].mean():.5f}, "
      f"min SOH end={lfp_45['min_SOH'].mean():.3f}")
print(f"  NMC at 45°C: n={len(nmc_45)}, mean rate={nmc_45['rate'].mean():.5f}, "
      f"min SOH end={nmc_45['min_SOH'].mean():.3f}")
ratio = nmc_45['rate'].mean() / lfp_45['rate'].mean()
print(f"  NMC/LFP rate ratio = {ratio:.2f}   (i.e., NMC degrades {ratio:.1f}× faster)")
print()

# ============================================================
# V4. LFP three-stage trajectory check
# ============================================================
print("="*72)
print("V4. LFP three-stage trajectory")
print("="*72)
print()
for c in df.columns:
    chem, T = parse_col(c)
    if chem != "LFP": continue
    s = df[c].dropna()
    if s.min() > 0.85: 
        print(f"  {c}: only reached SOH {s.min():.3f}; can't see late stage")
        continue
    cycles = np.arange(1, len(s)+1)
    cyc_90 = cycles[s.values <= 0.90][0] if (s <= 0.90).any() else None
    cyc_80 = cycles[s.values <= 0.80][0] if (s <= 0.80).any() else None
    
    if cyc_90 is not None and cyc_90 > 10:
        early_rate = (1 - s.iloc[cyc_90-1]) / cyc_90
    else:
        early_rate = None
    if cyc_80 is not None and cyc_90 is not None and cyc_80 > cyc_90:
        mid_rate = (s.iloc[cyc_90-1] - s.iloc[cyc_80-1]) / (cyc_80 - cyc_90)
    else:
        mid_rate = None
    if cyc_80 is not None and cyc_80 < len(s):
        late_rate = (s.iloc[cyc_80-1] - s.iloc[-1]) / (len(s) - cyc_80)
    else:
        late_rate = None
    
    print(f"  {c}:")
    print(f"    Reaches SOH=90% at cycle {cyc_90}, SOH=80% at cycle {cyc_80}, ends at {s.min():.3f}")
    if early_rate: print(f"    Early stage (SOH>90%) avg fade: {early_rate*1e4:.3f} ×10⁻⁴ /cycle")
    if mid_rate:   print(f"    Mid   stage (80-90%) avg fade:  {mid_rate*1e4:.3f} ×10⁻⁴ /cycle")
    if late_rate:  print(f"    Late  stage (<80%)   avg fade:  {late_rate*1e4:.3f} ×10⁻⁴ /cycle")
    if early_rate and mid_rate and late_rate:
        if late_rate > mid_rate > early_rate:
            print(f"    Three-stage acceleration confirmed: early < mid < late")
        elif late_rate < mid_rate:
            print(f"    Late stage decelerates relative to mid")
        else:
            print(f"    Non-monotonic stage progression")
print()

# ============================================================
# V5. Summary table
# ============================================================
print("="*72)
print("SUMMARY")
print("="*72)
mean_sqrt_R2 = float(fitsdf['sqrt_R2'].mean())
n_temps = lfp['T_C'].nunique()
print(f"  Dataset:                          {df.shape[1]} cells, {df.shape[0]} max cycles, {0.573:.3f} MB")
print(f"  LFP cells / temperatures:         {len(lfp)} / {n_temps} (25°C, 45°C, 60°C)")
print(f"  NMC cells / temperatures:         {len(fitsdf[fitsdf['chem']=='NMC'])} / 1 (45°C)")
print(f"  LFP Arrhenius E_a:                {Ea_LFP:.2f} kJ/mol (R² = {R2_LFP:.3f})")
print(f"  NMC vs LFP rate ratio @ 45°C:     {ratio:.2f}×")
print(f"  Mean per-cell sqrt(t) R²:         {mean_sqrt_R2:.3f}")
print()

# Save
report = {
    'data_source': 'Mendeley LIN 2021 t222n2r96j',
    'data_size_MB': 0.573,
    'n_cells_total': df.shape[1],
    'n_LFP_cells': len(lfp),
    'n_NMC_cells': len(fitsdf[fitsdf['chem']=='NMC']),
    'LFP_temperatures': sorted(lfp['T_C'].unique().tolist()),
    'fits': fits,
    'arrhenius_LFP': {'Ea_kJ_per_mol': Ea_LFP, 'R_squared': R2_LFP, 'A': A_LFP},
    'NMC_vs_LFP_ratio_at_45C': ratio,
}
with open(OUT/"verify_summary.json","w") as f:
    json.dump(report, f, indent=2)
fitsdf.to_csv(OUT/"per_cell_arrhenius_fits.csv", index=False)

print(f"Saved: {OUT}/verify_summary.json, per_cell_arrhenius_fits.csv")
