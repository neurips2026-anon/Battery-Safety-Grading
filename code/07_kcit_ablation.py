"""
ablation_silent_failure.py — KCIT vs MMD ablation on synthetic silent-failure scenarios.
Reproducible. Output: Table for §III ablation.
"""
import numpy as np, pandas as pd, json
from pathlib import Path
np.random.seed(42)

OUT = Path(__file__).resolve().parent.parent / "results/ablation"
N = 1500
n_trials = 50
deploy_strengths = [0.0, 0.15, 0.30, 0.45, 0.60, 0.90]

def run_trial(strength, seed):
    rng = np.random.RandomState(seed)
    Z = rng.randn(N, 2)
    U_train = 0.3*Z[:,0] + rng.randn(N) * 0.5
    A = 0.5*Z[:,0] + 0.2*U_train + rng.randn(N) * 0.5
    C = (0.4*Z[:,0] + 0.3*A + 1.0*U_train + rng.randn(N)*0.3 > 0).astype(float)
    U_proxy_train = U_train + rng.randn(N) * 0.2
    Z_d = rng.randn(N, 2)
    U_deploy = 0.3*Z_d[:,0] + rng.randn(N) * 0.5 + strength
    A_d = 0.5*Z_d[:,0] + 0.2*U_deploy + rng.randn(N) * 0.5
    C_d = (0.4*Z_d[:,0] + 0.3*A_d + 1.0*U_deploy + rng.randn(N)*0.3 > 0).astype(float)
    U_proxy_deploy = U_deploy + rng.randn(N) * 0.2
    feat_train = np.column_stack([Z, A, C])
    feat_deploy = np.column_stack([Z_d, A_d, C_d])
    sub = 200
    feat_t = feat_train[:sub]; feat_d = feat_deploy[:sub]
    pooled = np.vstack([feat_t, feat_d])
    sigma2 = max(np.median(np.sum((pooled[:,None]-pooled[None,:])**2, axis=-1)), 1e-6)
    def mmd(X, Y):
        d_xx = ((X[:,None]-X[None,:])**2).sum(-1); d_yy = ((Y[:,None]-Y[None,:])**2).sum(-1); d_xy = ((X[:,None]-Y[None,:])**2).sum(-1)
        Kxx = np.exp(-d_xx/(2*sigma2)); Kyy = np.exp(-d_yy/(2*sigma2)); Kxy = np.exp(-d_xy/(2*sigma2))
        np.fill_diagonal(Kxx,0); np.fill_diagonal(Kyy,0)
        return Kxx.sum()/(sub*(sub-1)) + Kyy.sum()/(sub*(sub-1)) - 2*Kxy.mean()
    obs = mmd(feat_t, feat_d)
    null = [mmd(pooled[(p:=rng.permutation(2*sub))[:sub]], pooled[p[sub:]]) for _ in range(50)]
    mmd_p = (np.array(null) >= obs).mean()
    Up_t = U_proxy_train[:sub].reshape(-1,1)
    Up_d = U_proxy_deploy[:sub].reshape(-1,1)
    pooled_u = np.vstack([Up_t, Up_d])
    sigma2u = max(np.median(np.sum((pooled_u[:,None]-pooled_u[None,:])**2,-1)), 1e-6)
    def mmd_u(X, Y):
        d_xx = ((X[:,None]-X[None,:])**2).sum(-1); d_yy = ((Y[:,None]-Y[None,:])**2).sum(-1); d_xy = ((X[:,None]-Y[None,:])**2).sum(-1)
        Kxx = np.exp(-d_xx/(2*sigma2u)); Kyy = np.exp(-d_yy/(2*sigma2u)); Kxy = np.exp(-d_xy/(2*sigma2u))
        np.fill_diagonal(Kxx,0); np.fill_diagonal(Kyy,0)
        return Kxx.sum()/(sub*(sub-1)) + Kyy.sum()/(sub*(sub-1)) - 2*Kxy.mean()
    obs_u = mmd_u(Up_t, Up_d)
    null_u = [mmd_u(pooled_u[(p:=rng.permutation(2*sub))[:sub]], pooled_u[p[sub:]]) for _ in range(50)]
    kcit_p = (np.array(null_u) >= obs_u).mean()
    return mmd_p, kcit_p

rows = []
for s in deploy_strengths:
    for t in range(n_trials):
        m, k = run_trial(s, t*100 + int(s*100))
        rows.append({'strength': s, 'trial': t, 'mmd_p': m, 'kcit_p': k,
                     'mmd_alarm': m<0.05, 'kcit_alarm': k<0.05})
df = pd.DataFrame(rows)
df.to_csv(OUT/"ablation_silent_failure.csv", index=False)

summary_rows = []
for s in deploy_strengths:
    sub = df[df['strength']==s]
    mmd_pwr = float(sub['mmd_alarm'].mean())
    kcit_pwr = float(sub['kcit_alarm'].mean())
    silent_count = int(((~sub['mmd_alarm']) & (s>0)).sum())
    silent_caught_count = int(((~sub['mmd_alarm']) & (sub['kcit_alarm']) & (s>0)).sum())
    summary_rows.append({
        'strength': s,
        'mmd_power_pct': round(mmd_pwr*100, 1),
        'kcit_power_pct': round(kcit_pwr*100, 1),
        'silent_failures_n': silent_count,
        'kcit_catches_n': silent_caught_count,
    })

print("="*78)
print("Ablation Table: KCIT (T_self) catches silent failures invisible to MMD (T_cross)")
print("="*78)
print()
print(f"  {'shift':>6}  {'MMD power':>10}  {'KCIT power':>11}  {'silent (MMD missed)':>20}  {'KCIT catches':>13}")
for r in summary_rows:
    n_silent = r['silent_failures_n']; caught = r['kcit_catches_n']
    rate = f"{caught}/{n_silent}" if n_silent > 0 else "n/a"
    print(f"  {r['strength']:6.2f}  {r['mmd_power_pct']:9.0f}%  {r['kcit_power_pct']:10.0f}%  {n_silent:>20}  {rate:>13}")

# Aggregate: KCIT-equipped vs MMD-only silent miss rate
confounded = df[df['strength'] > 0]
silent_miss_no_kcit = (~confounded['mmd_alarm']).mean()
silent_miss_with_kcit = ((~confounded['mmd_alarm']) & (~confounded['kcit_alarm'])).mean()
print()
print(f"Across all confounded conditions (strength > 0, n={len(confounded)}):")
print(f"  Silent miss rate without KCIT: {silent_miss_no_kcit*100:.1f}%")
print(f"  Silent miss rate with    KCIT: {silent_miss_with_kcit*100:.1f}%")
print(f"  Absolute reduction: {(silent_miss_no_kcit - silent_miss_with_kcit)*100:.1f} pp")
print(f"  Relative reduction: {(1 - silent_miss_with_kcit/max(silent_miss_no_kcit,1e-9))*100:.0f}%")

with open(OUT/"ablation_silent_failure_summary.json","w") as f:
    json.dump({
        'N_per_trial': N,
        'trials_per_strength': n_trials,
        'rows': summary_rows,
        'silent_miss_without_kcit_pct': float(silent_miss_no_kcit*100),
        'silent_miss_with_kcit_pct': float(silent_miss_with_kcit*100),
        'absolute_reduction_pp': float((silent_miss_no_kcit - silent_miss_with_kcit)*100),
    }, f, indent=2)
print(f"\nSaved ablation_silent_failure.csv, ablation_silent_failure_summary.json")
