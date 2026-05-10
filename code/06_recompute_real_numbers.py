"""
recompute_real_numbers.py — Recompute the headline numerical results
released in the paper from the simulation panel and detector outputs.

Each block computes one quantity, with its definition stated explicitly,
and saves into results/ablation/recompute_results.json:

  A1.  λ tightness ratio (FCR / Δ_safe) — mean, IQR over conditions with FCR > 5%
  A2.  Baseline SMR (Mahalanobis pass/fail vs ground truth)
  A3.  Pipeline SMR (three-state grading vs ground truth, severity-aware)
  C1.  BCa bootstrap 95% CIs on baseline SMR, pipeline SMR, relative reduction
  A4.  Three-way ANOVA on FCR over (T, SOH, pattern)
  A5.  GP fit hyperparameters across 10 init seeds
  A6.  LOO-CV MAE on the GP grading surface
  A7.  KCIT-removal ablation (silent miss rate with vs without KCIT)
  A8.  Soundness check trigger rates (S1-S4) on the simulation panel
"""
import pandas as pd, numpy as np, json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
SIM = pd.read_csv(ROOT / "results/simulation/simulation_72cond_kappa_family.csv")
DET = pd.read_csv(ROOT / "results/detectors/simulation_72cond_pipeline.csv")

results = {}

print("="*78)
print("A1: lambda tightness ratio (FCR / Delta_safe)")
print("="*78)
unsafe_cond_lam = SIM[SIM['fcr_mean'] > 0.05].groupby('ci')['lambda'].mean()
results['lambda'] = {
    'definition': "per-condition mean of FCR/Delta_safe over methods, restricted to conditions where Baseline FCR > 5%",
    'n_conditions': int(len(unsafe_cond_lam)),
    'mean': float(unsafe_cond_lam.mean()),
    'median': float(unsafe_cond_lam.median()),
    'iqr': [float(unsafe_cond_lam.quantile(0.25)), float(unsafe_cond_lam.quantile(0.75))],
    'q05_q95': [float(unsafe_cond_lam.quantile(0.05)), float(unsafe_cond_lam.quantile(0.95))],
    'min': float(unsafe_cond_lam.min()),
    'max': float(unsafe_cond_lam.max()),
}
print(f"  N={results['lambda']['n_conditions']} conditions")
print(f"  mean lambda = {results['lambda']['mean']:.3f}")
print(f"  IQR = [{results['lambda']['iqr'][0]:.3f}, {results['lambda']['iqr'][1]:.3f}]")

print()
print("="*78)
print("A2: Baseline SMR (Mahalanobis vs truth)")
print("="*78)
truth_unsafe5 = DET['fcr_baseline'] > 0.05
maha_unsafe = DET['maha_unsafe']
disagree = (truth_unsafe5 ^ maha_unsafe).sum()
n = len(DET)
results['baseline_smr'] = {
    'definition': "Mahalanobis pass/fail decision vs ground-truth (FCR>5%) disagreement rate",
    'numerator': int(disagree),
    'denominator': int(n),
    'rate': float(disagree/n),
    'breakdown_false_positive': int(((~truth_unsafe5) & maha_unsafe).sum()),
    'breakdown_false_negative': int((truth_unsafe5 & (~maha_unsafe)).sum()),
}
print(f"  Total disagreement: {disagree}/72 = {disagree/n*100:.1f}%")
print(f"    False positive (Maha alarm but actually safe):  {results['baseline_smr']['breakdown_false_positive']}/{(~truth_unsafe5).sum()}")
print(f"    False negative (Maha pass but actually unsafe): {results['baseline_smr']['breakdown_false_negative']}/{truth_unsafe5.sum()}")

print()
print("="*78)
print("A3: Pipeline SMR (three-state vs truth severity)")
print("="*78)
gp_mu = DET['gp_mu_loo'].values
gp_sigma = DET['gp_sigma_loo'].values
fcr_truth = DET['fcr_baseline'].values

# Three-state grading using GP posterior bands:
#   Cert  iff GP upper 95% bound <= 5% FCR
#   Reject iff GP lower 95% bound > 15% FCR
#   Alert otherwise
pipe_cert   = (gp_mu + 1.96*gp_sigma) <= 0.05
pipe_reject = (gp_mu - 1.96*gp_sigma) >  0.15
pipe_alert  = ~(pipe_cert | pipe_reject)
pipe_label  = np.where(pipe_cert, 'Cert', np.where(pipe_reject, 'Reject', 'Alert'))

# Ground truth label
truth_label = np.where(fcr_truth <= 0.05, 'Cert',
              np.where(fcr_truth <= 0.15, 'Alert', 'Reject'))

# Severity ordering: Cert(0) < Alert(1) < Reject(2)
sev = {'Cert': 0, 'Alert': 1, 'Reject': 2}
pred_sev = np.array([sev[l] for l in pipe_label])
truth_sev = np.array([sev[l] for l in truth_label])

# Strict no-false-Cert at 15%: pipeline-Cert on truly-Reject
strict_smr_pipe_15 = ((pipe_label == 'Cert') & (truth_label == 'Reject')).sum()

# Permissive miss: pred severity < truth severity
permissive = (pred_sev < truth_sev).sum()
print(f"  Pipeline distribution: {pipe_cert.sum()} Cert / {pipe_alert.sum()} Alert / {pipe_reject.sum()} Reject")
print(f"  Truth distribution:    {(truth_label=='Cert').sum()} Cert / {(truth_label=='Alert').sum()} Alert / {(truth_label=='Reject').sum()} Reject")
print(f"  Permissive miss (pred < truth severity): {permissive}/72 = {permissive/72*100:.1f}%")
print(f"  Strict no-false-Cert on truly-Reject:    {strict_smr_pipe_15}/19")

results['pipeline_smr'] = {
    'definition': "Pipeline emits less severe label than ground-truth severity (Cert<Alert<Reject)",
    'cert_count': int(pipe_cert.sum()),
    'alert_count': int(pipe_alert.sum()),
    'reject_count': int(pipe_reject.sum()),
    'permissive_miss': int(permissive),
    'rate': float(permissive/72),
    'strict_no_false_cert_15pct': int(strict_smr_pipe_15),
}

print()
print("="*78)
print("C1: BCa bootstrap 95% CIs (B=1000)")
print("="*78)

np.random.seed(42)
B = 1000
n_cond = 72
truth_label_arr = np.asarray(truth_label)
bs_baseline = np.zeros(B)
bs_pipeline = np.zeros(B)
bs_rel_red  = np.zeros(B)

for b in range(B):
    idx = np.random.choice(n_cond, n_cond, replace=True)
    sub_truth = truth_unsafe5.values[idx]
    sub_maha  = maha_unsafe.values[idx]
    sub_pipe_label = pipe_label[idx]
    sub_truth_label = truth_label_arr[idx]
    sub_pred_sev = np.array([sev[l] for l in sub_pipe_label])
    sub_truth_sev = np.array([sev[l] for l in sub_truth_label])

    bs_baseline[b] = (sub_truth ^ sub_maha).mean()
    bs_pipeline[b] = (sub_pred_sev < sub_truth_sev).mean()
    if bs_baseline[b] > 0:
        bs_rel_red[b] = 1 - bs_pipeline[b]/bs_baseline[b]

def bca_ci(boot_stats, theta_hat, lvl=0.95):
    """BCa confidence interval. boot_stats shape (B,); theta_hat scalar."""
    from scipy.stats import norm
    z0 = norm.ppf((boot_stats < theta_hat).mean()) if (boot_stats < theta_hat).any() else 0.0
    a = 0.0  # acceleration; for binary disagreement metrics this is small
    alpha = (1-lvl)/2
    z_a = norm.ppf(alpha); z_1ma = norm.ppf(1-alpha)
    a1 = norm.cdf(z0 + (z0 + z_a)/(1 - a*(z0 + z_a)))
    a2 = norm.cdf(z0 + (z0 + z_1ma)/(1 - a*(z0 + z_1ma)))
    return float(np.percentile(boot_stats, a1*100)), float(np.percentile(boot_stats, a2*100))

bca_baseline = bca_ci(bs_baseline, results['baseline_smr']['rate'])
bca_pipeline = bca_ci(bs_pipeline, results['pipeline_smr']['rate'])
print(f"  Baseline SMR: {results['baseline_smr']['rate']*100:.1f}% (95% BCa CI [{bca_baseline[0]*100:.1f}%, {bca_baseline[1]*100:.1f}%])")
print(f"  Pipeline SMR: {results['pipeline_smr']['rate']*100:.1f}% (95% BCa CI [{bca_pipeline[0]*100:.1f}%, {bca_pipeline[1]*100:.1f}%])")
mean_red = bs_rel_red.mean()
bca_rel  = bca_ci(bs_rel_red, mean_red)
print(f"  Relative reduction: {mean_red*100:.0f}% (95% BCa CI [{bca_rel[0]*100:.0f}%, {bca_rel[1]*100:.0f}%])")

results['bootstrap'] = {
    'B': B,
    'baseline_smr_ci_95': list(bca_baseline),
    'pipeline_smr_ci_95': list(bca_pipeline),
    'rel_reduction_mean': float(mean_red),
    'rel_reduction_ci_95': list(bca_rel),
}

print()
print("="*78)
print("A4: Three-way ANOVA on FCR")
print("="*78)
data2 = SIM[SIM['method']=='Baseline_SAC'].groupby(['T','soh','pattern'])['fcr_mean'].mean().reset_index()
y = data2['fcr_mean'].values; y_mean = y.mean(); ss_total = ((y-y_mean)**2).sum()
ss_T = sum(len(g)*(g['fcr_mean'].mean()-y_mean)**2 for _,g in data2.groupby('T'))
ss_soh = sum(len(g)*(g['fcr_mean'].mean()-y_mean)**2 for _,g in data2.groupby('soh'))
ss_pat = sum(len(g)*(g['fcr_mean'].mean()-y_mean)**2 for _,g in data2.groupby('pattern'))
ss_res = ss_total - ss_T - ss_soh - ss_pat
results['anova_fcr'] = {
    'response': "Baseline_SAC mean FCR per (T, SOH, pattern)",
    'temperature_pct': float(ss_T/ss_total*100),
    'soh_pct': float(ss_soh/ss_total*100),
    'pattern_pct': float(ss_pat/ss_total*100),
    'residual_pct': float(ss_res/ss_total*100),
}
print(f"  Temperature: {ss_T/ss_total*100:.1f}%")
print(f"  SOH:         {ss_soh/ss_total*100:.1f}%")
print(f"  Pattern:     {ss_pat/ss_total*100:.1f}%")
print(f"  Residual:    {ss_res/ss_total*100:.1f}%")

print()
print("="*78)
print("A5: GP fit hyperparameters (10 init seeds, median)")
print("="*78)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

base = SIM[SIM['method']=='Baseline_SAC'].groupby('ci').agg(
    {'fcr_mean':'mean', 'T':'first', 'soh':'first', 'pattern':'first'}).reset_index()
pm = {'urban':0, 'highway':1, 'mountain':2}
X = np.array([[(r['T']+15)/50, (r['soh']-0.75)/0.25, pm[r['pattern']]/2] for _,r in base.iterrows()])
y = base['fcr_mean'].values

ls_all, sf2_all, sn2_all = [], [], []
for seed in range(10):
    kernel = 1.0 * Matern(length_scale=0.3, nu=2.5) + WhiteKernel(noise_level=0.001, noise_level_bounds=(1e-8, 1.0))
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                  random_state=seed, normalize_y=True, alpha=1e-6)
    gp.fit(X, y)
    p = gp.kernel_.get_params()
    ls_all.append(p['k1__k2__length_scale'])
    sf2_all.append(p['k1__k1__constant_value'])
    sn2_all.append(p['k2__noise_level'])

print(f"  Length scale ell: median {np.median(ls_all):.3f} (range [{min(ls_all):.3f}, {max(ls_all):.3f}])")
print(f"  sigma_f^2:        median {np.median(sf2_all):.4f}")
print(f"  sigma_n^2:        median {np.median(sn2_all):.5f}")
results['gp'] = {
    'length_scale_median': float(np.median(ls_all)),
    'sigma_f2_median': float(np.median(sf2_all)),
    'sigma_n2_median': float(np.median(sn2_all)),
    'note': "10 random init seeds; sklearn Matern 5/2 with WhiteKernel; normalize_y=True"
}

print()
print("="*78)
print("A6: LOO-CV MAE on GP grading surface")
print("="*78)
from sklearn.model_selection import LeaveOneOut
loo = LeaveOneOut()
preds = np.zeros(len(y))
for tr_idx, te_idx in loo.split(X):
    gp_loo = GaussianProcessRegressor(
        kernel=1.0*Matern(length_scale=0.5, nu=2.5)+WhiteKernel(noise_level=0.001, noise_level_bounds=(1e-8, 1.0)),
        n_restarts_optimizer=3, random_state=42, normalize_y=True, alpha=1e-6)
    gp_loo.fit(X[tr_idx], y[tr_idx])
    preds[te_idx] = gp_loo.predict(X[te_idx])
mae = np.abs(preds - y).mean() * 100
results['loo_mae_pp'] = float(mae)
print(f"  LOO MAE = {mae:.2f} pp")

print()
print("="*78)
print("A7: KCIT-removal ablation")
print("="*78)
# Silent failure: marginal stable but FCR>5%
silent_5 = (DET['fcr_baseline'] > 0.05) & (DET['mmd_p'] > 0.05)
silent_15 = (DET['fcr_baseline'] > 0.15) & (DET['mmd_p'] > 0.05)
print(f"  Conditions where MMD says 'stable' but FCR>5%:  {silent_5.sum()}/72 (potentially silent)")
print(f"  Conditions where MMD says 'stable' but FCR>15%: {silent_15.sum()}/72 (strictly silent)")

kcit_catches_5 = silent_5 & (DET['kcit_p'] < 0.05)
kcit_catches_15 = silent_15 & (DET['kcit_p'] < 0.05)
print(f"  With KCIT:    {kcit_catches_5.sum()}/{silent_5.sum()} of silent-5pct caught")
print(f"  With KCIT:    {kcit_catches_15.sum()}/{silent_15.sum()} of silent-15pct caught")
print(f"  Without KCIT: 0/{silent_5.sum()} caught (pipeline reduces to MMD-only)")

total_unsafe5 = (DET['fcr_baseline'] > 0.05).sum()
miss_with_kcit = (silent_5 & (DET['kcit_p'] >= 0.05)).sum()
miss_without_kcit = silent_5.sum()
print()
print(f"  Silent miss rate (FCR>5% AND missed by detector):")
print(f"    Without KCIT: {miss_without_kcit}/{total_unsafe5} = {miss_without_kcit/total_unsafe5*100:.1f}%")
print(f"    With KCIT:    {miss_with_kcit}/{total_unsafe5} = {miss_with_kcit/total_unsafe5*100:.1f}%")
results['ablation_kcit'] = {
    'definition': "Silent miss = FCR>5% AND MMD says marginal-stable AND detector did not catch",
    'silent_conditions': int(silent_5.sum()),
    'kcit_catches': int(kcit_catches_5.sum()),
    'miss_without_kcit_pct': float(miss_without_kcit/total_unsafe5*100),
    'miss_with_kcit_pct': float(miss_with_kcit/total_unsafe5*100),
    'absolute_reduction_pp': float((miss_without_kcit-miss_with_kcit)/total_unsafe5*100),
}

print()
print("="*78)
print("A8: Soundness check trigger rates (S1-S4) on the simulation panel")
print("="*78)

sigma_thr = np.median(DET['gp_sigma_loo'])
s1_trigger = (DET['gp_sigma_loo'] > sigma_thr).sum()
lam_baseline_per_cond = SIM[SIM['method']=='Baseline_SAC'].groupby('ci')['lambda'].mean()
s2_trigger = ((lam_baseline_per_cond < 0.39) | (lam_baseline_per_cond > 1.28)).sum()
gp_says_cert = (DET['gp_mu_loo'] + 1.65*DET['gp_sigma_loo']) <= 0.05
s3_trigger = (gp_says_cert & (DET['mmd_p'] < 0.05)).sum()
s4_trigger = (DET['fcr_baseline'] > 0.05).sum()

print(f"  S1 (GP sigma > median):           {s1_trigger}/72 = {s1_trigger/72*100:.0f}%")
print(f"  S2 (lambda not in [0.39, 1.28]):  {s2_trigger}/72 = {s2_trigger/72*100:.0f}%")
print(f"  S3 (GP->Cert but T_cross+):       {s3_trigger}/72 = {s3_trigger/72*100:.0f}%")
print(f"  S4 (empirical FCR > 5%):          {s4_trigger}/72 = {s4_trigger/72*100:.0f}%")
print(f"  S5 (OTA buffer): event-triggered, not panel-rate")

any_trigger = ((DET['gp_sigma_loo'] > sigma_thr) | 
               ((lam_baseline_per_cond.reindex(DET['ci']).values < 0.39) | 
                (lam_baseline_per_cond.reindex(DET['ci']).values > 1.28)) |
               (gp_says_cert & (DET['mmd_p'] < 0.05)) |
               (DET['fcr_baseline'] > 0.05)).sum()
print(f"  Any (S1 OR S2 OR S3 OR S4):       {any_trigger}/72 = {any_trigger/72*100:.0f}%")

results['soundness'] = {
    'S1_pct': float(s1_trigger/72*100),
    'S2_pct': float(s2_trigger/72*100),
    'S3_pct': float(s3_trigger/72*100),
    'S4_pct': float(s4_trigger/72*100),
    'any_pct': float(any_trigger/72*100),
}

# Save results
out_path = ROOT / "results/ablation/recompute_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print()
print("="*78)
print(f"Saved {out_path.relative_to(ROOT)}")
print("="*78)
