# Claims vs Evidence

Per-claim mapping from numerical and theoretical statements in `paper_v50.pdf` to the specific result file or computation that produced them.

## §I Introduction

| Paper claim | Source |
|---|---|
| OTA recall examples (Tesla / Xiaomi SU7) | citations [1], [2] |
| ISO 24089 / GB/T 40857-2021 references | citations [4], [21] |

## §II Theoretical Foundation

| Paper claim | Source |
|---|---|
| Proposition 1 (silent-failure characterization under OF) | proof in paper §II |
| **Lemma 1 (Proxy-to-CI bridge)** — D1+D2+OF imply C ⊥̸ Ũ \| (Z,A) | proof in paper §II (new in v50) |
| **Assumption SS** (silent-failure subfamily Θ_sf ⊂ Θ non-empty) | stated before Theorem 1 (new in v50) |
| Theorem 1(a) (Blackwell garbling chain on Θ) | proof in paper §II |
| Theorem 1(b) (task-strict separation **on Θ_sf** under SS) | proof in paper §II — uses SS witness + Lemma 1 + Blackwell–Sherman–Stein |
| Cor. 1.1 (impossibility on E_marg at ε=0) | proof in paper §II |
| Cor. 1.2 (Neyman–Pearson achievability) | Chernoff–Stein proof in paper §II |
| Cor. 1.3 (KCIT instantiation, polynomial rate) | proof sketch in paper §III-B |
| **Theorem 2 (calibrated multiplicative surrogate bound)** — explicitly *not* an interventional identification result | proof in paper §II (renamed in v49–v50) |
| Proposition 2 (repair attainability + minimax floor under (R)) | proof in paper §II |
| **Proposition 3 (first-order interior allocation rule)** — explicitly *not* a global-optimality theorem; ρη̄(1−κ) is neither convex nor concave | proof in paper §II (demoted in v50) |
| Cor. 2.1: λ ∈ [0.39, 1.28] IQR (FCR > 5% conditions) | `results/simulation/simulation_72cond_kappa_family.csv` |
| Cor. 2.1: empirical 95th-percentile factor λ^(95) = 1.77, distinct from analytic worst-case c_2 ~ 3.6 | same file (clarified in v49) |

## §III Dual-Detector Diagnostic Framework

| Paper claim | Source |
|---|---|
| KCIT empirical power 0.55–0.75 | `results/detectors/kcit_per_condition.csv` |
| KCIT calibration via permutation null | `code/03_fix_kcit.py` |
| MMD: Gaussian kernel, median bandwidth, 1000 permutations | `code/01_simulate_v2.py` |
| KCIT silent miss 43.2% → 7.2% (synthetic ablation, fixed-by-construction failure mechanism) | `results/ablation/ablation_silent_failure.csv` (300 trials) |
| Per-shift detector power table (s = 0.15–0.90) | `results/ablation/ablation_silent_failure_summary.json` |

## §IV Three-State Online Grading

| Paper claim | Source |
|---|---|
| Pipeline grading 30 / 24 / 18 (Cert / Alert / Reject) on 72 conditions | `results/detectors/simulation_72cond_pipeline.csv` (`final_stage`) |
| Ground-truth distribution 44 / 9 / 19 | same (`gt_label`) |
| 0/19 truly-Rejected → Cert (verified by `strict_no_false_cert_15pct: 0`); 17–18/19 directly Rejected, 1–2 conservatively downgraded to Alert | `recompute_results.json` `pipeline_smr.permissive_miss: 2` |
| LUT: 20 × 8 × 15 grid, 24 bytes/point, 56 KB | `results/e4_hardware/lut_export.c`, `stm32_calibrated.json` (`grading.flash_KB`) |
| STM32F407 system latency 0.45 ms | `stm32_calibrated.json` (`grading.query_ms` + CAN) |
| Total flash 107 KB (LUT + RFF weights) | `stm32_calibrated.json` (`calibrated_SIL_table.flash_total_KB`) |
| Total RAM 11.4 KB (LUT + detector state) | `stm32_calibrated.json` (`calibrated_SIL_table.ram_total_KB`) |
| Linear-time MMD: 0.02 ms / 50-step update | `stm32_calibrated.json` (`T_cross_MMD.update_ms`) |
| RFF-PCor T_self: 1.30 ms / 50-step update | `stm32_calibrated.json` (`T_self_KCIT.per_step_update_ms` × 50 + `per_50step_test_ms`) |
| RFF power 0.97 on CALCE LCO (D=16, n=50) | `stm32_calibrated.json` (`power_comparison.CS2_*_power_mc`) |
| RFF power 0.25–0.35 on LFP standalone, 0.45–0.55 with S4 | `stm32_calibrated.json` (`calibrated_SIL_table.T_self_power_*`) |
| Stress test (sensor noise + CAN delay + thermal ramp) | `stm32_calibrated.json` (`design_notes.honest_limitation`) |
| **Backend–edge arbitration**: backend KCIT authoritative for OTA cycle decisions; on-vehicle RFF-PCor downgrade-only authority | architectural rule stated in paper §IV-B (added in v49) |

## §V Safety Lifetime Prediction

| Paper claim | Source |
|---|---|
| t^α decay law fit per cell | `results/chem_reproduce/autodl_report.json` (`P6_R2_*`, `P6_best_model`) |
| LFP α = 0.75 / 1.0, R² ∈ [0.99, 1.00] | `autodl_report.json` (B_SNL_LFP, C_Severson_*) |
| LCO α = 0.5, R² ∈ [0.25, 0.73] | `autodl_report.json` (A_CS2_*) |
| LIN 2021 LFP cohort: mean √t R² = 0.88 | `results/lfp_verification/per_cell_arrhenius_fits.csv` (5 LFP rows) |
| LIN 2021 NMC cohort: mean √t R² = 0.72 | same (4 NMC rows) |
| E_a = 23.7 kJ/mol, R² = 0.71 (full Arrhenius fit) | `results/e5_arrhenius/E5_arrhenius_loo.json` |
| LOO IQR [23.4, 25.8] kJ/mol | same (`loo_iqr`) |
| **E_a "of the same order as" LFP/graphite SEI literature 18.8–19.7 kJ/mol (~25% offset)** — softened from prior "good agreement" | citation [38]; phrasing tightened in v49 |
| NMC degrades 3.5× faster than LFP @ 45°C | `results/lfp_verification/verify_summary.json` |

## §VI Experimental Validation

### §VI-A Simulation panel

| Paper claim | Source |
|---|---|
| 72 × 6 × 5 panel (432 rows) | `results/simulation/simulation_72cond_kappa_family.csv` |
| Baseline SMR 38.9% [26.4, 48.6] BCa | `results/ablation/recompute_results.json` |
| Pipeline SMR 2.8% [0, 5.6] | same |
| 0/72 false-Certified | `results/detectors/simulation_72cond_pipeline.csv` |
| 14/44 = 31.8% over-Alert; A_op = 68.2% | same |
| **Scope of SMR comparison: ≥19/72 (= 26.4% = BCa lower CI) of the 38.9% gap is metric-structure-driven (binary baseline cannot emit "Rejected")** | `results/detectors/simulation_72cond_pipeline.csv`: confusion matrix verification — see Note A below |
| Kendall τ < −0.6 in 34/72 (47.2%) | `results/simulation/kendall_tau_per_condition.csv` |
| Soundness trigger rates (S1–S5) | `results/ablation/soundness_check_trigger_rates.json` |
| LOO-GP MAE 1.02 pp | `results/detectors/simulation_72cond_pipeline.csv` (`gp_mu_loo`, `gp_sigma_loo`) |

**Note A (SMR scope verification, added in v49).** The headline 38.9%→2.8% gap conflates detection capability with metric structure. Because the binary Mahalanobis baseline cannot emit "Rejected" (only safe / unsafe), every truly-Rejected condition is at most labeled "Alert" by the binary→three-state mapping, automatically counting as a silent miss. There are 19 truly-Rejected conditions in the 72-panel ground truth (FCR > 15%), giving a structural lower bound of 19/72 ≈ 26.4% — which exactly matches the BCa lower CI reported in the paper. The framework's true detection-capability contribution is isolated by the synthetic ablation in §III-C (43.2%→7.2%, fixed-by-construction failure mechanism).

### §VI-B Cross-chemistry premise test

| Paper claim | Source |
|---|---|
| 7 cells full pipeline | `results/chem_reproduce/autodl_report.json` |
| LCO \|r\| ∈ [0.76, 0.90] | `autodl_report.json` `A_CS2_*.P2_best_r` |
| LFP \|r\| ∈ [0.39, 0.49] | `B_SNL_LFP.P2_best_r`, `C_Severson_*.P2_best_r` |
| 0 / 7 cells in quadrant III | `*.P3_quadrant` |
| R₀: LCO ≈ 90 mΩ; LFP@30 ≈ 17 mΩ; LFP@15 ≈ 247 mΩ | `*.P1_R0_mOhm` |
| **ρ̂_proxy ∈ [0.18, 1.00]** (proxy-side, not latent ρ; see Table VI footnote) | `*.P4_rho` (relabeled in paper v49) |
| **λ̂: 1.65 (SNL, magnitude regime); 59–165 (LCO, attribution regime); undefined (Severson, η̂̄=0)** | `*.P4_lambda`; LCO interpretation added in v49 — see Note B below |
| Per-cell flat CSV mirror | `results/chem_reproduce/per_cell_summary.csv` |

**Note B (Reading LCO λ̂ values, added in v49).** The LCO entries report λ̂ ∈ [59, 165], an order of magnitude above the simulation IQR [0.39, 1.28]. This is the predicted consequence of operating near the dual-mode boundary η̂̄_min = 0.05: 3 of 4 LCO cells have η̂̄ < 0.05, placing them in the *attribution regime* of §IV-A where the multiplicative magnitude prediction is replaced by direct conservative grading. The LCO λ̂ values therefore characterize proxy-side contrast in single-protocol cycling, not the deployable grading factor; the magnitude branch's empirical anchor remains the SNL LFP cell (λ̂=1.65, η̂̄=0.20, in the magnitude regime).

### Attribution–Repair Ladder (Table VII, renamed in v50)

| Row | Source |
|---|---|
| E_marg: Attribute? **no (at ε=0)**; Repair? no; SMR 38.9% | from `simulation_72cond_pipeline.csv` |
| E_aug: Attribute? **yes, if proxy-valid (chemistry-conditional, see §VI-B)**; Repair? no; SMR 2.8%, 30 / 24 / 18 grading | same |
| E_int: Attribute? yes; Repair? yes; κ=0.95 mean FCR 0.14% | `simulation_72cond_kappa_family.csv` (mean over κ=0.95 rows) |

## §VII Discussion and Scope

| Statement | Source |
|---|---|
| Proposition 4 (Discarded-channel Blackwell degradation) | proof in paper §VII-A — generalizes Theorem 1 |
| ICA proxy as LFP alternative (theoretical motivation) | citation [25] |
| Random-Fourier-feature route to MCU KCIT (theoretical) | citation [42] |
| κ identifiability + fleet validation = open future work | stated in §VII-B |

---

## Version notes

- **v48 → v49** (template alignment + content): Theorem 1(b) restructured to parameter-pair existence argument; Theorem 2 renamed "calibrated surrogate bound"; Cor 2.1 separated empirical λ from analytic c_2; SMR scope statement added; LCO λ̂ explanation added; ρ̂ → ρ̂_proxy in Table VI; backend–edge arbitration paragraph; Arrhenius "good agreement" softened.
- **v49 → v50** (audit + expert hard issues): Assumption SS (Θ_sf non-emptiness) added; Lemma 1 (Proxy-to-CI bridge) added (and original ordinal-sufficiency lemma renumbered to Lemma 2); Proposition 3 demoted from "global optimum" to "first-order interior allocation rule"; Table VII columns rewritten (Attribute? + footnote markers); various editing scars cleaned.
