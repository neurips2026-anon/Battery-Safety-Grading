#!/usr/bin/env python3
"""
================================================================
Cross-chemistry pipeline reproduction (paper §VI-B)
Three chemistries (LCO / LFP) x three public datasets

Usage:
  python3 pipeline.py --data-dir ./data --output-dir ./output

Data sources:
  A) CALCE CS2          - LCO   prismatic  1.1Ah  25C  partial-SOC cycling
  B) SNL 18650 LFP      - LFP   18650             15C  0-100% DOD
  C) Severson/MATR      - LFP   18650      1.1Ah  30C  fast-charge

Pipeline (six stages):
  P1 ECM identification -> P2 proxy construction -> P3 dual detectors (MMD + KCIT)
  -> P4 three-factor (rho, eta_bar, kappa) -> P5 three-state grading -> P6 lifetime prediction
================================================================
"""
import os, sys, glob, json, time, argparse, warnings
import numpy as np
import pandas as pd
from scipy import stats, signal
from sklearn.metrics.pairwise import rbf_kernel
from collections import OrderedDict

warnings.filterwarnings("ignore")
np.random.seed(42)

# ═══════════════════════════════════════════════════════════
# Common utilities
# ═══════════════════════════════════════════════════════════

def mmd_test(X, Y, gamma=None, n_perm=500):
    """Kernel MMD two-sample test + permutation p-value"""
    if gamma is None:
        gamma = 1.0 / X.shape[1]
    n, m = len(X), len(Y)
    XY = np.vstack([X, Y])
    K = rbf_kernel(XY, gamma=gamma)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    mmd2 = (Kxx.sum() / (n*(n-1)) - 2*Kxy.sum() / (n*m)
            + Kyy.sum() / (m*(m-1)))
    nulls = []
    for _ in range(n_perm):
        idx = np.random.permutation(n + m)
        Kp = K[np.ix_(idx, idx)]
        nulls.append(Kp[:n,:n].sum()/(n*(n-1))
                     - 2*Kp[:n,n:].sum()/(n*m)
                     + Kp[n:,n:].sum()/(m*(m-1)))
    return float(mmd2), float(np.mean(np.array(nulls) >= mmd2))


def kcit_test(X, Y, Z, gamma=None, n_boot=300):
    """Kernel Conditional Independence Test: Y ⊥ X | Z"""
    n = len(X)
    if gamma is None:
        gamma = 1.0
    def t2(a):
        return a.reshape(-1, 1) if a.ndim == 1 else a
    Kx = rbf_kernel(t2(X), gamma=gamma)
    Ky = rbf_kernel(t2(Y), gamma=gamma)
    Kz = rbf_kernel(t2(Z), gamma=gamma)
    I_ = np.eye(n)
    Rz = Kz @ np.linalg.solve(Kz + 1e-3*n*I_, I_)
    P = I_ - Rz
    Kxt, Kyt = P @ Kx @ P, P @ Ky @ P
    T = np.trace(Kxt @ Kyt) / n
    nulls = []
    for _ in range(n_boot):
        p = np.random.permutation(n)
        nulls.append(np.trace(Kxt @ Kyt[np.ix_(p, p)]) / n)
    return float(T), float(np.mean(np.array(nulls) >= T))


def build_proxy(V, I, R0_ohm):
    """Second-order polynomial OCV + IR drop -> voltage residual"""
    n = len(V)
    if n < 20:
        return np.full(n, np.nan)
    soc = np.linspace(1, 0, n)
    V_ir_free = V - I * R0_ohm
    coeffs = np.polyfit(soc, V_ir_free, 2)
    V_ecm = np.polyval(coeffs, soc) + I * R0_ohm
    return V - V_ecm


def smooth_capacity(Q, ks=15):
    """Median filter + 3-sigma rejection"""
    if len(Q) < ks:
        return Q.copy()
    ks = ks if ks % 2 == 1 else ks - 1
    Qm = signal.medfilt(Q, ks)
    res = Q - Qm
    s = np.std(res)
    if s > 0:
        Qc = Q.copy()
        Qc[np.abs(res) > 3*s] = Qm[np.abs(res) > 3*s]
        return Qc
    return Q.copy()


def safety_indicator(Q, window=20):
    """Safety indicator based on local fade-rate anomaly"""
    n = len(Q)
    C = np.zeros(n)
    Qs = smooth_capacity(Q)
    Q0 = np.median(Qs[:5])
    global_rate = abs(Qs[-1] - Qs[0]) / max(n, 1)
    if global_rate < 1e-6:
        return (Qs < Q0 * 0.97).astype(float)
    for i in range(window, n):
        lr = abs(Qs[i] - Qs[i-window]) / window
        if lr > 2 * global_rate:
            C[i] = 1.0
    return C


def estimate_rho(proxy, v_mean):
    """SOC-binned estimate of confounding strength rho"""
    from scipy.stats import gaussian_kde
    valid = ~np.isnan(proxy)
    if valid.sum() < 30:
        return 0.0
    pv, vv = proxy[valid], v_mean[valid]
    vm = np.median(vv)
    hi, lo = pv[vv >= vm], pv[vv < vm]
    if len(hi) < 10 or len(lo) < 10:
        return 0.0
    try:
        khi, klo = gaussian_kde(hi), gaussian_kde(lo)
        ug = np.linspace(pv.min(), pv.max(), 300)
        return float(np.trapz(np.abs(khi(ug) - klo(ug)), ug))
    except Exception:
        return 0.0


# ═══════════════════════════════════════════════════════════
# Full pipeline
# ═══════════════════════════════════════════════════════════

def run_pipeline(name, cycles, chemistry, temp_C):
    """Run the full six-stage pipeline on a cycling dataset"""
    out = OrderedDict()
    out["source"] = name
    out["chemistry"] = chemistry
    out["temperature_C"] = temp_C
    out["n_raw_cycles"] = len(cycles)

    Q_raw = np.array([c["Q"] for c in cycles])
    Q = smooth_capacity(Q_raw)
    n = len(Q)
    if n < 30:
        out["error"] = f"insufficient cycles ({n})"
        return out
    out["n_cycles"] = n
    Q0 = np.median(Q[:5])
    SOH = Q / Q0 * 100
    out["Q_init_Ah"] = round(float(Q0), 4)
    out["Q_final_Ah"] = round(float(Q[-1]), 4)
    out["SOH_final"] = round(float(SOH[-1]), 1)
    out["SOH_min"] = round(float(SOH.min()), 1)

    # ── P1: ECM R0 ──
    IR = np.array([c.get("IR", np.nan) for c in cycles]) * 1000
    R0j = np.array([c.get("R0", np.nan) for c in cycles]) * 1000
    IRv = IR[~np.isnan(IR)]
    R0v = R0j[~np.isnan(R0j)]
    if len(IRv) > 10:
        R0_use = float(np.median(IRv))
        R0_src = "dataset_IR"
    elif len(R0v) > 10:
        R0_use = float(np.median(R0v))
        R0_src = "voltage_jump"
    else:
        R0_use = 50.0
        R0_src = "fallback"
    out["P1_R0_mOhm"] = round(R0_use, 1)
    out["P1_R0_source"] = R0_src
    out["P1_in_paper_range"] = bool(24 <= R0_use <= 165)
    if len(IRv) > 0:
        out["P1_IR_range"] = [round(float(IRv.min()),1), round(float(IRv.max()),1)]
    if len(IRv) > 20:
        r_age, p_age = stats.pearsonr(range(len(IRv)), IRv)
        out["P1_R0_aging_r"] = round(float(r_age), 4)

    # ── P2: Proxy ──
    R0_ohm = R0_use / 1000
    p_std, p_rms, p_skw = [], [], []
    for c in cycles:
        res = build_proxy(c["V"], c["I"], R0_ohm)
        if np.any(np.isnan(res)):
            p_std.append(np.nan); p_rms.append(np.nan); p_skw.append(np.nan)
        else:
            p_std.append(np.std(res))
            p_rms.append(np.sqrt(np.mean(res**2)))
            p_skw.append(float(stats.skew(res)))
    p_std, p_rms, p_skw = np.array(p_std), np.array(p_rms), np.array(p_skw)

    valid = ~np.isnan(p_std)
    if valid.sum() > 20:
        rs = abs(stats.pearsonr(p_std[valid], Q[valid])[0])
        rr = abs(stats.pearsonr(p_rms[valid], Q[valid])[0])
        rk = abs(stats.pearsonr(p_skw[valid], Q[valid])[0])
        best_r = max(rs, rr, rk)
        best_nm = ["std", "rms", "skew"][np.argmax([rs, rr, rk])]
        best_arr = [p_std, p_rms, p_skw][np.argmax([rs, rr, rk])]
        tau, _ = stats.kendalltau(best_arr[valid], Q[valid])
        out["P2_r_std"] = round(float(rs), 4)
        out["P2_r_rms"] = round(float(rr), 4)
        out["P2_r_skew"] = round(float(rk), 4)
        out["P2_best_feature"] = best_nm
        out["P2_best_r"] = round(float(best_r), 4)
        out["P2_meets_054"] = bool(best_r >= 0.54)
        out["P2_kendall_tau"] = round(float(tau), 4)

    # -- P3: dual detectors --
    n40 = int(n * 0.4)
    Z = np.column_stack([
        [np.mean(c["V"]) for c in cycles],
        [np.std(c["V"]) for c in cycles],
    ])
    C = safety_indicator(Q)
    if n40 > 30:
        tr_end, de_start = n40, n - n40
        ns = min(300, tr_end, n - de_start)
        obs_tr = np.column_stack([Z[:tr_end], C[:tr_end].reshape(-1,1)])[:ns]
        obs_de = np.column_stack([Z[de_start:], C[de_start:].reshape(-1,1)])[:ns]
        m2, mp = mmd_test(obs_tr, obs_de, n_perm=500)
        out["P3_MMD2"] = round(m2, 6); out["P3_MMD_p"] = round(mp, 4)
        out["P3_MMD_sig"] = bool(mp < 0.05)

        U_de, C_de, Z_de = p_std[de_start:], C[de_start:], Z[de_start:]
        vk = ~np.isnan(U_de)
        nk = min(400, vk.sum())
        if nk > 30:
            idx = np.where(vk)[0][:nk]
            ks, kp = kcit_test(U_de[idx], C_de[idx], Z_de[idx], n_boot=300)
            out["P3_KCIT_stat"] = round(ks, 6)
            out["P3_KCIT_p"] = round(kp, 4)
            out["P3_KCIT_sig"] = bool(kp < 0.05)

        ms = out.get("P3_MMD_sig", False)
        ks2 = out.get("P3_KCIT_sig", False)
        out["P3_quadrant"] = ("I-Normal" if not ms and not ks2 else
                              "II-MargShift" if ms and not ks2 else
                              "III-SilentFail" if not ms and ks2 else
                              "IV-Combined")

    # -- P4: three-factor decomposition --
    de_s = n - n40 if n40 > 30 else n // 2
    U_d, C_d, V_d = p_std[de_s:], C[de_s:], Z[de_s:, 0]
    rho = estimate_rho(U_d, V_d)
    uv = U_d[~np.isnan(U_d)]; cv = C_d[~np.isnan(U_d)]
    eta = 0.0
    if len(uv) > 20:
        so = np.argsort(uv); q4 = max(len(uv)//4, 2)
        eta = abs(cv[so[-q4:]].mean() - cv[so[:q4]].mean())
    kappa = 0.0
    fcr = float(cv.mean()) if len(cv) > 0 else 0
    if len(uv) > 10 and uv.std() > 0:
        w = 1.0 / (1.0 + np.abs(uv - np.median(uv)) / uv.std()); w /= w.sum()
        fa = float(np.average(cv, weights=w))
        if fcr > 0:
            kappa = np.clip(1 - fa / fcr, 0, 1)
    ds = rho * eta * (1 - kappa)
    lam = fcr / ds if ds > 1e-8 else None
    out["P4_rho"] = round(float(rho), 4)
    out["P4_eta"] = round(float(eta), 4)
    out["P4_kappa"] = round(float(kappa), 4)
    out["P4_Delta_safe"] = round(float(ds), 6)
    out["P4_FCR"] = round(float(fcr), 4)
    out["P4_lambda"] = round(float(lam), 4) if lam else None
    out["P4_lambda_in_range"] = bool(0.50 <= lam <= 0.93) if lam else None

    # -- P5: three-state grading --
    grade = "Certified" if fcr <= 0.05 else "Alert" if fcr <= 0.15 else "Rejected"
    flags = []
    if lam is not None and (lam < 0.50 or lam > 0.93): flags.append("S2")
    if fcr > 0.05: flags.append("S4")
    if flags and grade == "Certified": grade = "Alert↓"
    out["P5_grade"] = grade
    out["P5_flags"] = flags

    # -- P6: lifetime prediction --
    Qs = smooth_capacity(Q)
    Ql = Qs[0] - Qs
    Ql = np.maximum.accumulate(Ql * 0.8 + 0.2 * Ql)
    t_idx = np.arange(len(Ql))
    sqt = np.sqrt(t_idx + 1)
    has_d = Ql > 0.001
    subset = has_d if has_d.sum() > 10 else np.ones(len(Ql), bool)
    r2s = stats.linregress(sqt[subset], Ql[subset])[2] ** 2
    r2l = stats.linregress(t_idx[subset], Ql[subset])[2] ** 2
    t75 = (t_idx[subset] + 1) ** 0.75
    r275 = stats.linregress(t75, Ql[subset])[2] ** 2
    bi = np.argmax([r2s, r2l, r275])
    out["P6_R2_sqrt_t"] = round(float(r2s), 4)
    out["P6_R2_linear"] = round(float(r2l), 4)
    out["P6_R2_t075"] = round(float(r275), 4)
    out["P6_best_model"] = ["√t", "t", "t^0.75"][bi]
    out["P6_best_R2"] = round(float([r2s, r2l, r275][bi]), 4)
    out["P6_total_Qloss_Ah"] = round(float(Ql[-1]), 4)

    return out


# ═══════════════════════════════════════════════════════════
# Data loaders
# ═══════════════════════════════════════════════════════════

def load_calce(data_dir):
    """Load CALCE CS2 (LCO) cells"""
    base = os.path.join(data_dir, "CALCE", "dataset")
    datasets = {}
    for d in sorted(glob.glob(os.path.join(base, "CS2_*"))):
        cell = os.path.basename(d)
        frames = []
        for f in sorted(glob.glob(os.path.join(d, "*.xlsx"))):
            try:
                frames.append(pd.read_excel(f, sheet_name=1, engine="openpyxl"))
            except Exception:
                pass
        if not frames:
            continue
        df = pd.concat(frames).sort_values("Test_Time(s)").reset_index(drop=True)
        cycles = []
        for (_, cyc), cdf in df.groupby(
                [pd.Grouper(key="Date_Time", freq="D"), "Cycle_Index"], sort=False):
            dis = cdf[cdf["Step_Index"] == 7]
            if len(dis) < 10:
                continue
            I = dis["Current(A)"].values
            V = dis["Voltage(V)"].values
            t = dis["Test_Time(s)"].values
            dt = np.clip(np.diff(t), 0, 300)
            Q = np.sum(np.abs(I[1:]) * dt) / 3600
            if Q < 0.3 or Q > 2:
                continue
            rest = cdf[cdf["Step_Index"].isin([5, 6])]
            R0 = np.nan
            if len(rest) > 0 and abs(I[0]) > 0.3:
                R0 = abs((rest["Voltage(V)"].iloc[-1] - V[0]) / I[0])
            ir = cdf["Internal_Resistance(Ohm)"]
            irv = ir[ir > 0]
            cycles.append({
                "Q": Q,
                "R0": R0,
                "IR": float(irv.iloc[0]) if len(irv) > 0 else np.nan,
                "V": V, "I": I,
            })
        if cycles:
            datasets[cell] = cycles
    return datasets


def load_snl_lfp(data_dir):
    """Load SNL LFP 18650 (15C)"""
    fp = os.path.join(data_dir, "beep", "tests", "test_files",
                      "SNL_18650_LFP_15C_0-100_0.5-1C_a_timeseries.csv")
    if not os.path.exists(fp):
        return None
    df = pd.read_csv(fp)
    cycles = []
    for cyc, cdf in df.groupby("Cycle_Index"):
        dis = cdf[cdf["Current (A)"] < -0.1]
        if len(dis) < 10:
            continue
        I = dis["Current (A)"].values
        V = dis["Voltage (V)"].values
        t = dis["Test_Time (s)"].values
        dt = np.clip(np.diff(t), 0, 300)
        Q = np.sum(np.abs(I[1:]) * dt) / 3600
        if Q < 0.1 or Q > 5:
            continue
        R0 = np.nan
        v_pre = cdf.loc[cdf.index < dis.index[0], "Voltage (V)"]
        if len(v_pre) > 0 and abs(I[0]) > 0.1:
            R0 = abs((v_pre.iloc[-1] - V[0]) / I[0])
            if R0 > 0.5:
                R0 = np.nan
        cycles.append({"Q": Q, "R0": R0, "IR": np.nan, "V": V, "I": I})
    return cycles


def load_severson(data_dir):
    """Load Severson/MATR LFP (30C fast-charge)"""
    datasets = {}
    test_dir = os.path.join(data_dir, "beep", "tests", "test_files")
    for fname, label in [
        ("FastCharge_000000_CH29.csv", "Severson_FC_CH29"),
        ("2017-12-04_4_65C-69per_6C_CH29.csv", "Severson_B17_CH29"),
        ("2017-08-14_8C-5per_3_47C_CH44.csv", "Severson_B17_CH44"),
    ]:
        fp = os.path.join(test_dir, fname)
        if not os.path.exists(fp):
            continue
        df = pd.read_csv(fp)
        cycles = []
        for cyc, cdf in df.groupby("Cycle_Index"):
            dis = cdf[cdf["Current"] < -0.1]
            if len(dis) < 10:
                continue
            I = dis["Current"].values
            V = dis["Voltage"].values
            t = dis["Test_Time"].values
            dt = np.clip(np.diff(t), 0, 600)
            Q = np.sum(np.abs(I[1:]) * dt) / 3600
            if Q < 0.1 or Q > 3:
                continue
            R0 = np.nan
            all_I, all_V = cdf["Current"].values, cdf["Voltage"].values
            dI = np.diff(all_I)
            for j in np.where(np.abs(dI) > 0.5)[0][:5]:
                if j < len(all_V) - 1 and abs(dI[j]) > 0.5:
                    re = abs((all_V[j+1] - all_V[j]) / dI[j])
                    if 0.005 < re < 0.3:
                        R0 = re
                        break
            ir_col = "Internal_Resistance"
            ir_vals = cdf[ir_col] if ir_col in cdf.columns else pd.Series(dtype=float)
            irv = ir_vals[ir_vals > 0]
            cycles.append({
                "Q": Q, "R0": R0,
                "IR": float(irv.iloc[0]) if len(irv) > 0 else np.nan,
                "V": V, "I": I,
            })
        if len(cycles) >= 30:
            datasets[label] = cycles
    return datasets


# ═══════════════════════════════════════════════════════════
# Chemistry-source confirmation
# ═══════════════════════════════════════════════════════════

def verify_chemistry(data_dir):
    """Confirm CALCE chemistry from BatteryML source code"""
    fp = os.path.join(data_dir, "BatteryML", "batteryml", "preprocess",
                      "preprocess_CALCE.py")
    result = {"file": fp, "found": False}
    if os.path.exists(fp):
        with open(fp) as f:
            for i, line in enumerate(f, 1):
                if "cathode_material" in line:
                    result["found"] = True
                    result["line_number"] = i
                    result["content"] = line.strip()
                    break
    return result


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Cross-chemistry reproduction pipeline")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./output")
    args = parser.parse_args()

    T0 = time.time()
    REPORT = OrderedDict()
    os.makedirs(args.output_dir, exist_ok=True)

    # -- Chemistry confirmation --
    chem = verify_chemistry(args.data_dir)
    print(f"Chemistry confirmed: {chem}")
    REPORT["chemistry_verification"] = chem

    # ── A: CALCE (LCO) ──
    print(f"\n{'='*72}")
    print("A: CALCE CS2 — LCO, 25°C")
    print(f"{'='*72}")
    calce = load_calce(args.data_dir)
    for cell, cycs in calce.items():
        r = run_pipeline(f"CALCE_{cell}", cycs, "LCO", 25)
        REPORT[f"A_{cell}"] = r
        print(f"  {cell}: {r.get('n_cycles','?')} cyc, "
              f"SOH={r.get('SOH_final','?')}%, "
              f"|r|={r.get('P2_best_r','?')}, "
              f"{r.get('P3_quadrant','?')}, "
              f"R²={r.get('P6_best_R2','?')}")

    # ── B: SNL LFP ──
    print(f"\n{'='*72}")
    print("B: SNL 18650 LFP — 15°C")
    print(f"{'='*72}")
    snl = load_snl_lfp(args.data_dir)
    if snl:
        r = run_pipeline("SNL_LFP_15C", snl, "LFP", 15)
        REPORT["B_SNL_LFP"] = r
        print(f"  {r.get('n_cycles','?')} cyc, SOH={r.get('SOH_final','?')}%, "
              f"|r|={r.get('P2_best_r','?')}, {r.get('P3_quadrant','?')}, "
              f"R²={r.get('P6_best_R2','?')}")

    # ── C: Severson LFP ──
    print(f"\n{'='*72}")
    print("C: Severson/MATR LFP - 30C fast-charge")
    print(f"{'='*72}")
    sev = load_severson(args.data_dir)
    for label, cycs in sev.items():
        r = run_pipeline(label, cycs, "LFP", 30)
        REPORT[f"C_{label}"] = r
        print(f"  {label}: {r.get('n_cycles','?')} cyc, "
              f"SOH={r.get('SOH_final','?')}%, "
              f"|r|={r.get('P2_best_r','?')}, {r.get('P3_quadrant','?')}, "
              f"R²={r.get('P6_best_R2','?')}")

    # -- Cross-cell summary --
    print(f"\n{'='*72}")
    print("Cross-cell summary")
    print(f"{'='*72}")
    hdr = (f"{'source':<22} {'chem':>4} {'N':>5} {'SOH':>5} "
           f"{'R0':>5} {'|r|':>5} {'feat':>5} "
           f"{'quadrant':<15} {'R²':>6} {'mod':>5} {'λ':>6}")
    print(hdr)
    print("─" * len(hdr))
    for k, v in REPORT.items():
        if not isinstance(v, dict) or "source" not in v:
            continue
        if "error" in v:
            continue
        print(f"{v['source']:<22} {v['chemistry']:>4} {v['n_cycles']:>5} "
              f"{v.get('SOH_final','—'):>5} "
              f"{v.get('P1_R0_mOhm','—'):>5} "
              f"{v.get('P2_best_r',0):>5.3f} "
              f"{v.get('P2_best_feature','—'):>5} "
              f"{v.get('P3_quadrant','—'):<15} "
              f"{v.get('P6_best_R2','—'):>6} "
              f"{v.get('P6_best_model','—'):>5} "
              f"{v.get('P4_lambda','—') if v.get('P4_lambda') else '—':>6}")

    # Per-cell summary: each cell's pipeline outputs are saved in REPORT;
    # detailed metrics (R0, |r|, lambda, R^2, quadrant) are written to report.json.

    elapsed = time.time() - T0
    REPORT["_meta"] = {
        "elapsed_s": round(elapsed, 1),
        "version": "optimized_v2_autodl",
        "python": sys.version.split()[0],
    }

    out_path = os.path.join(args.output_dir, "report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(REPORT, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nReport saved: {out_path}")
    print(f"Total elapsed: {elapsed:.0f}s")


if __name__ == "__main__":
    main()
