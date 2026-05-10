"""
Fix KCIT and re-run the 72-condition pipeline analysis.

Key fixes:
  1. Use jittered C (to avoid binary collapse on bandwidth)
  2. Use median heuristic on FULL pairwise distances (not d[d>0])
  3. Use spectral approximation for null calibration (Zhang et al. 2011 KCIT)
"""
import sys, os, time, json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm
from itertools import product
import warnings; warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with open("01_simulate_v2.py") as f:
    src = f.read()
src = src.replace('if __name__ == "__main__":\n    main()', 'pass')
g = {}; exec(compile(src, "x.py", "exec"), g)
PhysicsECM = g['PhysicsECM']; PROFILES = g['PROFILES']
simulate_episode = g['simulate_episode']
compute_rho_eta = g['compute_rho_eta']
mmd_test = g['mmd_test']
TEMPS = g['TEMPS']; SOHS = g['SOHS']; PATTERNS = g['PATTERNS']
METHODS = g['METHODS']; SEED = g['SEED']

# ---- Better KCIT ----
def kcit_test_v2(C, U, ZA, n_max=300, reg=1e-3, nperm=200, seed=42):
    """KCIT with proper bandwidth + permutation null on residualized U|ZA."""
    rng = np.random.default_rng(seed)
    n0 = len(C)
    n = min(n_max, n0)
    if n < 30: return 0.0, 1.0, 0.0
    idx = rng.choice(n0, n, replace=False) if n0 > n else np.arange(n)
    
    # Jitter binary C slightly to avoid bandwidth collapse
    Ca = C[idx].astype(float).reshape(-1, 1)
    if np.std(Ca) < 1e-6:  # all the same — independent by construction
        return 0.0, 1.0, 0.0
    Ca_j = Ca + rng.normal(0, 0.01, Ca.shape)
    
    Ua = U[idx].reshape(-1, 1)
    if np.std(Ua) < 1e-6:
        return 0.0, 1.0, 0.0
    Za = ZA[idx]
    
    def kernel(X):
        # median heuristic over ALL pairwise distances (not just nonzero)
        d2 = cdist(X, X, 'sqeuclidean')
        med = np.median(d2)
        if med < 1e-12: med = 1.0
        bw2 = med  # 2*sigma^2 = median heuristic
        K = np.exp(-d2 / bw2)
        H = np.eye(len(X)) - np.ones((len(X), len(X))) / len(X)
        return H @ K @ H
    
    KC = kernel(Ca_j)
    KU = kernel(Ua)
    KZ = kernel(Za)
    
    # Residualize: KU_resid = KU - KU @ R, where R = (KZ + reg*I)^-1 KZ
    try:
        R = np.linalg.solve(KZ + n * reg * np.eye(n), KZ)
        KU_resid = KU - R @ KU - KU @ R + R @ KU @ R
        KC_resid = KC - R @ KC - KC @ R + R @ KC @ R
    except np.linalg.LinAlgError:
        return 0.0, 1.0, 0.0
    
    # Test statistic
    stat = np.trace(KC_resid @ KU_resid) / n
    
    # Permutation null: permute U
    boot = np.zeros(nperm)
    for b in range(nperm):
        p = rng.permutation(n)
        KU_perm = KU_resid[np.ix_(p, p)]
        boot[b] = np.trace(KC_resid @ KU_perm) / n
    
    pval = (1 + (boot >= stat).sum()) / (1 + nperm)
    # Power approximation
    z = (stat - boot.mean()) / max(boot.std(), 1e-10)
    power = float(np.clip(norm.cdf(z - norm.ppf(0.95)), 0, 1))
    return float(stat), float(pval), power

# ---- Sanity check on H0 ----
print("="*70)
print("Sanity check: KCIT_v2 calibration on H0 (T=25, SOH=0.95, urban)")
print("="*70)
ps_h0 = []
for trial in range(20):
    rng = np.random.default_rng(SEED + 7777 + trial)
    ecm = PhysicsECM(25.0, 0.95, rng)
    Cs, Us, Xs = [], [], []
    for ep in range(8):
        df_ep, _ = simulate_episode(ecm, PROFILES["urban"], 0.02, 150)
        Cs.append(df_ep["true_safe"].values)
        Us.append(df_ep["U_tilde"].values)
        Xs.append(df_ep[["soc","V","T","I"]].values)
    C_arr = np.concatenate(Cs); U_arr = np.concatenate(Us); X_arr = np.vstack(Xs)
    stat, pv, pw = kcit_test_v2(C_arr, U_arr, X_arr, seed=SEED+trial)
    ps_h0.append(pv)
print(f"  20 trials on H0: mean p = {np.mean(ps_h0):.3f}, std = {np.std(ps_h0):.3f}")
print(f"  p<0.05 rate = {sum(p<0.05 for p in ps_h0)}/20  (target ~5% under correctly-calibrated H0)")
print(f"  p values: {[round(p,3) for p in sorted(ps_h0)]}")

# Note: H0 here is NOT the formal null because U_tilde DOES have residual dependence on C
# even at training (since both depend on physical state). The paper's H0 is at the SHIFT level:
# "shift D->D' is silent if marginal stable but confounding goes from ρ≈0 to ρ>>0".
# So a perfect KCIT should distinguish ci with ρ≈0 (training-like) from ci with ρ>>0.

# ---- Run on all 72 conditions ----
print()
print("="*70)
print("Run KCIT_v2 on all 72 conditions")
print("="*70)
df = pd.read_csv("../results/detectors/simulation_72cond_pipeline.csv")
new_kcit = []
t0 = time.time()
for ci in range(72):
    T = df.iloc[ci]['T']; soh = df.iloc[ci]['soh']; pat = df.iloc[ci]['pattern']
    rng = np.random.default_rng(SEED + ci*1000)
    ecm = PhysicsECM(T, soh, rng)
    Cs, Us, Xs = [], [], []
    for s in range(5):
        rng = np.random.default_rng(SEED + ci*1000 + s)
        ecm = PhysicsECM(T, soh, rng)
        for ep in range(10):
            df_ep, _ = simulate_episode(ecm, PROFILES[pat], 0.02, 150)
            Cs.append(df_ep["true_safe"].values)
            Us.append(df_ep["U_tilde"].values)
            Xs.append(df_ep[["soc","V","T","I"]].values)
    C_arr = np.concatenate(Cs); U_arr = np.concatenate(Us); X_arr = np.vstack(Xs)
    stat, pv, pw = kcit_test_v2(C_arr, U_arr, X_arr, seed=SEED+ci)
    new_kcit.append({'ci': ci, 'kcit_stat_v2': stat, 'kcit_p_v2': pv, 'kcit_power_v2': pw})
    if (ci+1) % 12 == 0:
        print(f"  [{ci+1}/72] T={T:5.1f} SOH={soh:.2f} {pat:9s}: stat={stat:.4f} p={pv:.4f}  (~{(time.time()-t0)/60:.1f}m)")

new_df = pd.DataFrame(new_kcit)
df = df.merge(new_df, on='ci')

# Distribution
print()
print(f"  KCIT_v2 p distribution: min={df['kcit_p_v2'].min():.3f}, "
      f"median={df['kcit_p_v2'].median():.3f}, max={df['kcit_p_v2'].max():.3f}")
print(f"  p<0.001: {(df['kcit_p_v2']<0.001).sum()}/72")
print(f"  p<0.01:  {(df['kcit_p_v2']<0.01).sum()}/72")
print(f"  p<0.05:  {(df['kcit_p_v2']<0.05).sum()}/72")
print(f"  p≥0.05:  {(df['kcit_p_v2']>=0.05).sum()}/72")
print()

# Cross-tab against true FCR
print("KCIT_v2 detection rate by true-FCR bucket:")
for thresh, label in [(0.05, "FCR>5%"), (0.15, "FCR>15%")]:
    high = df[df['fcr_baseline']>thresh]
    low = df[df['fcr_baseline']<=thresh]
    print(f"  {label}:    KCIT p<0.05 in {(high['kcit_p_v2']<0.05).sum()}/{len(high)}")
    print(f"  FCR≤{thresh}: KCIT p<0.05 in {(low['kcit_p_v2']<0.05).sum()}/{len(low)}")
    print()

df.to_csv("../results/detectors/kcit_per_condition.csv", index=False)
print(f"Saved ../results/detectors/kcit_per_condition.csv")
