"""
Supplementary detector-feature collection — extends 01 with proxy/MMD/KCIT extraction.

We import the existing run_v2 module's classes (PhysicsECM, SafetyAssessor, simulate_episode,
compute_rho_eta, mmd_test, kcit_test) and run additional analyses:

  S1. True Mahalanobis baseline monitor on 72 conditions (paper §VI-A definition)
  S2. True KCIT-pipeline run on 72 conditions
  S3. True LOO-GP for pipeline grading (no circularity)
  S4. True BCa bootstrap CI for SMR
  S5. True ε (50-bin dTV) per condition for §II-A
  S6. True c_prox and L_out from data
  S7. Rebuild Table VI from CSV
  S8. KCIT-removed ablation
  S9. Find a real Condition (ii) replacement
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load the extracted module — but we need to avoid running main()
import importlib.util
spec = importlib.util.spec_from_file_location("run_v2", "01_simulate_v2.py")

# Read source, strip the main() call at the bottom
with open("01_simulate_v2.py") as f:
    src = f.read()
# Replace the __main__ guard so import doesn't run main
src = src.replace('if __name__ == "__main__":\n    main()', 'pass')
exec_globals = {}
exec(compile(src, "run_v2_extracted.py", "exec"), exec_globals)

PhysicsECM = exec_globals['PhysicsECM']
SafetyAssessor = exec_globals['SafetyAssessor']
PROFILES = exec_globals['PROFILES']
simulate_episode = exec_globals['simulate_episode']
compute_rho_eta = exec_globals['compute_rho_eta']
mmd_test = exec_globals['mmd_test']
kcit_test = exec_globals['kcit_test']
TEMPS = exec_globals['TEMPS']
SOHS = exec_globals['SOHS']
PATTERNS = exec_globals['PATTERNS']
METHODS = exec_globals['METHODS']
SEED = exec_globals['SEED']

import numpy as np
import pandas as pd
from itertools import product
from scipy.spatial.distance import cdist, mahalanobis
from scipy.stats import kendalltau
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.model_selection import LeaveOneOut
import warnings; warnings.filterwarnings("ignore")

OUT = "../results/detectors"
os.makedirs(OUT, exist_ok=True)
print(f"[setup] {len(TEMPS)*len(SOHS)*len(PATTERNS)} conditions, {len(METHODS)} methods")
print(f"[setup] H0 reference: T=25, SOH=0.95, urban (training distribution)")
print()

# ============================================================
# Step 1: Run physics-grounded simulation, this time recording per-step features
#         so we can compute Mahalanobis baseline + true KCIT pipeline
# ============================================================
print("="*70)
print("Step 1: Re-run physics ECM, collect per-step features for 72 conditions")
print("="*70)

t0 = time.time()
N_STEPS = 150
N_EPISODES = 10  # original
N_SEEDS = 5

# H0 training distribution: collect a sample at T=25, SOH=0.95, urban
print("Collecting H0 training distribution (T=25, SOH=0.95, urban) ...")
h0_features = []
for seed_off in range(N_SEEDS):
    rng = np.random.default_rng(SEED + 10000 + seed_off)
    ecm = PhysicsECM(25.0, 0.95, rng)
    for ep in range(N_EPISODES):
        df_ep, _ = simulate_episode(ecm, PROFILES["urban"], 0.02, N_STEPS)
        h0_features.append(df_ep[["soc", "V", "T", "I"]].values)
H0_X = np.vstack(h0_features)
print(f"  H0 sample size: {H0_X.shape[0]}")

mu_train = H0_X.mean(axis=0)
Sigma_train = np.cov(H0_X.T)
inv_Sigma = np.linalg.pinv(Sigma_train)

def maha_dist(X):
    D = X - mu_train
    return np.sqrt(np.einsum('ij,jk,ik->i', D, inv_Sigma, D))

# Calibrate alarm threshold = 95th percentile of training-set Mahalanobis distance
maha_train = maha_dist(H0_X)
alarm_threshold = np.quantile(maha_train, 0.95)
print(f"  Mahalanobis 95th-pct threshold: {alarm_threshold:.3f}")

# χ²(4 dof, 0.95) for reference
from scipy.stats import chi2
print(f"  χ²(4 dof, 0.95) reference: sqrt = {np.sqrt(chi2.ppf(0.95, 4)):.3f}")
print()

# ============================================================
# Step 2: Run all 72 conditions, collect per-condition features + run baseline + Tself
# ============================================================
print("="*70)
print("Step 2: Per-condition simulation + Mahalanobis baseline + KCIT")
print("="*70)

conds = list(product(TEMPS, SOHS, PATTERNS))
NC = len(conds)
results = []
per_cond_features = {}  # ci -> per-step features (for KCIT later)

for ci, (T, soh, pat) in enumerate(conds):
    profile = PROFILES[pat]

    # Collect per-step features at the BASELINE method (κ=0.02)
    # — this is what would be observed in deployment
    cond_X = []
    cond_C_true = []   # true safety
    cond_C_obs_baseline = []  # baseline obs
    cond_U = []
    cond_Utilde = []

    fcrs_per_method = {m: [] for m in METHODS}
    
    # First simulate baseline traces for Mahalanobis test
    for seed_off in range(N_SEEDS):
        rng = np.random.default_rng(SEED + ci*1000 + seed_off)
        ecm = PhysicsECM(T, soh, rng)
        for ep in range(N_EPISODES):
            df_ep, _ = simulate_episode(ecm, profile, 0.02, N_STEPS)  # baseline method
            cond_X.append(df_ep[["soc","V","T","I"]].values)
            cond_C_true.append(df_ep["true_safe"].values)
            cond_C_obs_baseline.append(df_ep["obs_safe"].values)
            cond_U.append(df_ep["U"].values)
            cond_Utilde.append(df_ep["U_tilde"].values)

    cond_X = np.vstack(cond_X)
    cond_C_true_arr = np.concatenate(cond_C_true)
    cond_C_obs_arr = np.concatenate(cond_C_obs_baseline)
    cond_U_arr = np.concatenate(cond_U)
    cond_Utilde_arr = np.concatenate(cond_Utilde)
    n_steps_total = cond_X.shape[0]

    # FCR true (baseline method)
    truly_unsafe = cond_C_true_arr == 0
    obs_says_safe = cond_C_obs_arr == 1
    fcr_baseline = (truly_unsafe & obs_says_safe).sum() / max(n_steps_total, 1)

    # Mahalanobis monitor: alarm when distance > threshold
    mahas = maha_dist(cond_X)
    alarm_rate = (mahas > alarm_threshold).mean()
    baseline_alarm_unsafe = alarm_rate > 0.05  # paper §VI-A

    # Compute ρ, η̄
    rng_rho = np.random.default_rng(SEED + ci)
    ecm_rho = PhysicsECM(T, soh, rng_rho)
    rho, eta = compute_rho_eta(ecm_rho)

    # KCIT on the baseline trace
    n_kcit = min(800, n_steps_total)
    idx = np.random.RandomState(SEED+ci).choice(n_steps_total, n_kcit, replace=False)
    kcit_stat, kcit_p, kcit_pw = kcit_test(
        cond_C_true_arr[idx].astype(float),
        cond_Utilde_arr[idx],
        cond_X[idx],
        nboot=200
    )

    # MMD between H0 and this condition's features
    n_mmd = min(400, n_steps_total, H0_X.shape[0])
    idx_h0 = np.random.RandomState(SEED+ci+99).choice(H0_X.shape[0], n_mmd, replace=False)
    idx_d  = np.random.RandomState(SEED+ci+100).choice(n_steps_total, n_mmd, replace=False)
    mmd_stat, mmd_p = mmd_test(H0_X[idx_h0], cond_X[idx_d], nperm=200)

    # 50-bin dTV in (Z, A, C) space
    # Use marginal voltage as a representative dim for histogram
    bins_h0 = np.histogramdd(H0_X[idx_h0], bins=8)[0].ravel()
    bins_d  = np.histogramdd(cond_X[idx_d], bins=8)[0].ravel()
    bins_h0 = bins_h0 / max(bins_h0.sum(), 1)
    bins_d  = bins_d / max(bins_d.sum(), 1)
    d_tv = 0.5 * np.abs(bins_h0 - bins_d).sum()

    # Now run all 6 methods: simulate again, compute FCR per method
    fcr_per_method_arr = {}
    for mname, kn in METHODS.items():
        fs = []
        for seed_off in range(N_SEEDS):
            rng = np.random.default_rng(SEED + ci*1000 + seed_off)
            ecm = PhysicsECM(T, soh, rng)
            for ep in range(N_EPISODES):
                df_ep, fcr_ep = simulate_episode(ecm, profile, kn, N_STEPS)
                fs.append(fcr_ep)
        fcr_per_method_arr[mname] = np.mean(fs)

    fcr_baseline_method = fcr_per_method_arr["Baseline_SAC"]
    fcr_ic_method = fcr_per_method_arr["IC_SAC"]

    results.append({
        "ci": ci, "T": T, "soh": soh, "pattern": pat,
        "rho": rho, "eta_bar": eta,
        "fcr_baseline": fcr_baseline_method,
        "fcr_ic_sac": fcr_ic_method,
        "fcr_ekf": fcr_per_method_arr["EKF_SAC"],
        "fcr_dro": fcr_per_method_arr["DRO_SAC"],
        "fcr_wcsac": fcr_per_method_arr["WCSAC"],
        "fcr_irm": fcr_per_method_arr["IRM_SAC"],
        "maha_alarm_rate": alarm_rate,
        "maha_unsafe": baseline_alarm_unsafe,
        "kcit_stat": kcit_stat, "kcit_p": kcit_p, "kcit_power": kcit_pw,
        "mmd_stat": mmd_stat, "mmd_p": mmd_p,
        "d_tv": d_tv,
    })

    if (ci+1) % 12 == 0:
        elapsed = time.time() - t0
        eta_min = elapsed/(ci+1)*(NC-ci-1)/60
        print(f"  [{ci+1:3d}/{NC}] T={T:5.1f} SOH={soh:.2f} {pat:9s} | "
              f"FCR={fcr_baseline_method:.3f} | maha_alarm={alarm_rate:.3f} | KCIT_p={kcit_p:.3f} | "
              f"~{eta_min:.1f}m left")

df = pd.DataFrame(results)
df.to_csv(f"{OUT}/supplementary_features.csv", index=False)
print(f"\n  Saved {OUT}/supplementary_features.csv")
print(f"  Total time: {(time.time()-t0)/60:.1f} min")
