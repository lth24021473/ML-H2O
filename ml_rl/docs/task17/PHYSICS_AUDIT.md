# TASK 17 / 18.0 — Independent First-Principles Physics Audit (`PHYSICS_AUDIT.md`, Corrected & Archived)

**Branch:** `ML_RL` | **Baseline:** `v_13_physics` (`source_sha256_lf = 3eabc07cac2f3ef11a4c66d16fa4aa7395db3dd1d7432f8a05883b5bc8f899e4`, Kaggle Public LB **`0.00941`**, Fast Dev 4×2016 **`0.00786257`**)  
**Reproducible Archive:** Script [`ml_rl/eval/task17_audit_archive.py`](../../eval/task17_audit_archive.py) · Evidence JSON [`ml_rl/eval/evidence/task17_physics_audit_archive.json`](../../eval/evidence/task17_physics_audit_archive.json)  
**Scope:** Strictly read-only first-principles audit of the competition simulator (`smart_buildings/smart_control/`), official reward, V1–V13 evolution, and reproducible 7-scenario diagnostics on `training_set` (`strict_final_ood` untouched).

---

## 1. Current Baseline Standing & Evolution Audit (V1–V13, Tasks 4–16)

### 1.1 Confirmed Leaderboard & Fast Dev Reference

| Policy | Method | Fast Dev 4×2016 (7d, ↓) | Confirmed Kaggle Public LB (30d, ↓) | Source Evidence |
|---|---|---:|---:|---|
| `v_7` | Graph 2R2C RLS + vectorized EMPC | `0.00794016` | — | `task02_fast_dev_baselines.json` |
| `v_9` | Causal EMPC + OA thermal banking | `0.00793339` | `0.00944`* | `task02_fast_dev_baselines.json` |
| `v_9_plus` | 3R3C coupled wall + dense low-P + thaw | `0.00788883` | `0.00943` | `kaggle_public_leaderboard_2026-12-12.json` |
| `hybrid_v9_plus_res_v1` | `v_9_plus` + OAT Ridge + 4-D Residual RL | `0.00788368` | `0.00943` | `task40_hybrid_v9_plus_res_v1_eval.json` |
| `ml_bc_v3` | Pure ML DeepSets BC (78,377 params) | `0.01254945` | `0.74668` | `kaggle_public_leaderboard_2026-12-12.json` |
| `v_11_physics` | `v_9_plus` + per-AHU `force_cold` + all-OAT `pre_tau_gate` | `0.00788454` | `0.00942` | `task50_v11_physics_fast_dev.json` |
| `v_12_physics` | `v_11` + single-buffer Newsvendor (Experimental) | `0.00789341` | — | `task60_v12_physics_fast_dev.json` |
| **`v_13_physics`** | **`v_11` + `causal_internal_gains=1`** | **`0.00786257`** | **`0.00941`** | `task73_v13_fast_dev.json`, `kaggle_public_leaderboard_2026-12-12.json` |

### 1.2 Accurate Diagnosis of V13's Switching Behavior & Why Tasks 5–16 Saturated

**Important Correction (Task 18.0 #3 & #4):** `v_13_physics` is **NOT** a naive "Always-ON" controller. Directly in `v_13_physics.py`:
- V13 already evaluates an explicit **`OFF` candidate** (`ta_roll[0] = ta_free`, line 3299) with a fast-cut idle rule (line 2932), an artificial switching hysteresis `switch_pen = 5e-5` (line 3321), and an `any_act` OFF branch inside `_rollout_future_closed_loop` (line 2548). Measured across 720 steps, V13 actively switches AHUs (`161` switches on `b2/fairbanks_2`, `128` on `b1/denver_7`, `138` on `b1/atlanta_2`).
- **What V13 lacks** is **proactive multi-step pre-charging for coordinated multi-step OFF cycles**: in default V13 (`partload_duty = 0`), every ON candidate targets just inside the comfort edge (`t_goal_heat = t_lo + 0.01..0.03 K`, line 3031). Consequently, whenever at least one perimeter zone is cold, it immediately drops below `t_lo` on the next step, preventing multi-step OFF coasting during active heating.
- **Why V13's disabled `partload_duty = 1` (`v_13_physics.py:2971-2988, 3168-3259`) and Task 5's `make_burst_coast_hook` failed:**
  1. V13 `partload_duty` only activates when `mean(need_heat | need_cool) <= 0.50` AND `any_heat ^ any_cool` (excluding `b1/fairbanks_1` where `34/39` zones are perimeter and excluding mixed-mode shoulder), and tests only two arbitrary uniform offsets (`+0.35 K`, `+0.70 K`) without zone-specific free-drift inversion — so fast-cooling corner zones still dip below `t_lo` on the next step, wasting the extra pulse energy without achieving OFF steps.
  2. Task 5 `make_burst_coast_hook` (`+4.88%` Denver, `+16.31%` Atlanta) was a blind stateful offset forcing `target_lo = lo + heat_pulse_k` across **all** zones in an AHU (including warm core zones) with **no** multi-step economic comparison against V13's baseline.

---

## 2. First-Principles Audit of Simulator Physics & Official Reward

1. **Building Thermal Network (`building.py`, `finite_difference_solver.py`):** Implicit backward-Euler finite-difference solver (`Δt = 300 s`, CV `20 cm × 20 cm × 3.0 m`). Every interior air CV couples to an interior mass node ($\tau_m = \rho_m c_m z^2 / k_m \in [1.91, 5.95]\text{ h}$ across `training_scenarios`). Core zones have $U_{\text{ext}} = 0$ and internal gains $Q_{\text{int},i} = A_i \cdot (10\text{ comfort} / 2\text{ eco}) + 70 N_i\text{ W}$.
2. **HVAC Ventilation Floors & OFF Asymmetry (`air_handler.py`, `vav.py`, `config.gin:155-165`):**
   - When $u_k = 1$: $P_k \ge 200\text{ Pa}$, $r_k \le 0.70$ ($\ge 30\%$ OA), $d_i \ge 0.10 \implies f_{i,\min} \ge 0.06325\text{ m}^3/\text{s}$ per zone; discharge cap $T_{\text{dis}} \le 308.15\text{ K}$; hydraulic cap $Q_{\text{hyd},i} \le 560.8\,(T_w - T_{\text{sup},k})\text{ W}$.
   - When $u_k = 0$: $f_i \approx 0$, $P_{\text{fan}} = P_{\text{chill}} = 0$, OA thermal burden drops to zero, and official reward (`setpoint_energy_carbon_regret.py`) has **zero switching penalty** and **zero IAQ/CO$_2$ penalty**.
3. **Exact Billing & Reward Timing (`simulator_flexible_floor_plan.py`, `setpoint_energy_carbon_regret.py`):**
   - Thermal delivery uses start-of-step flow-weighted $T_{\text{ret}}$ and $T_{\text{out}}(t)$; chiller power and TOU/carbon tariffs are billed at end-of-step $(T_a(t+1), T_{\text{out}}(t+1))$; comfort regret is piecewise linear/quadratic around $[294, 297\text{ K}]$ weighted by $N_i / \sum_j N_j$ (zero when $\sum_j N_j = 0$).

---

## 3. Reproducible Quantitative Audit on `training_set` (All 7 Scenarios, 720 Steps)

Source: [`ml_rl/eval/evidence/task17_physics_audit_archive.json`](../../eval/evidence/task17_physics_audit_archive.json) (`seed=42, occ_seed=17321, workers=1`).

### 3.1 Verified Building Geometry & V13 720-Step Forensics (Separating Useful vs. Avoidable Negative HVAC Heat)

| Scenario | Zones (`Core/Perim`, `K` AHU) | Area (`Core / Total` m²) | V13 Score (720b) | `C / E / G` % | Unocc % (`Mon Pre` %) | `Mon 06–08 C` % | AHU ON % (`Sw`) | Reheat / $+Q_{\text{net}}$ (kWh) | Neg. HVAC Heat: **Avoidable (`<296.5 K`) / Useful (`>=296.5 K`)** (kWh) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `b1/fairbanks_1` | `39 (5/34)`, `4` | `822.4 / 5,668.3` (`14.5%`) | `0.018985` | `0.98 / 27.71 / 71.31` | `11.64%` (`3.75%`) | `0.00%`* | `22.22%` (`34`) | `3,932.7 / 2,102.5` | **`79.4`** / `6.3` (tot `85.7`; `100%` of avoid at $d_{\min}$) |
| `b2/fairbanks_2` | `85 (40/45)`, `9` | `4,331.3 / 9,232.4` (`46.9%`) | `0.021658` | `6.20 / 26.32 / 67.48` | `18.29%` (`12.99%`) | `2.85%` | `45.46%` (`161`) | `9,456.7 / 5,358.1` | **`918.6`** / `135.2` (tot `1,053.8`; `100%` of avoid at $d_{\min}$) |
| `b1/phoenix_5` | `39 (5/34)`, `4` | `822.4 / 5,668.3` (`14.5%`) | `0.012529` | `0.22 / 81.04 / 18.74` | `1.22%` (`1.30%`) | `0.17%` | `42.19%` (`12`) | `0.0 / 0.0` | `0.0` / `0.0` |
| `b2/phoenix_6` | `85 (40/45)`, `9` | `4,331.3 / 9,232.4` (`46.9%`) | `0.008795` | `0.78 / 80.63 / 18.59` | `1.61%` (`1.77%`) | `0.49%` | `42.24%` (`27`) | `0.0 / 0.0` | `0.0` / `0.0` |
| `b1/singapore_8` | `39 (5/34)`, `4` | `822.4 / 5,668.3` (`14.5%`) | `0.006094` | `0.14 / 80.42 / 19.44` | `0.58%` (`0.31%`) | `0.00%` | `42.08%` (`14`) | `0.0 / 0.0` | `0.0` / `0.0` |
| `b1/denver_7` | `39 (5/34)`, `4` | `822.4 / 5,668.3` (`14.5%`) | `0.000738` | `4.13 / 53.91 / 41.96` | `0.00%` (`0.14%`) | `1.56%` | `36.91%` (`128`) | `93.9 / 75.0` | **`51.7`** / **`51.5`** (tot `103.2`; **`49.9%` IS useful cooling!**) |
| `b1/atlanta_2` | `39 (5/34)`, `4` | `822.4 / 5,668.3` (`14.5%`) | `0.000366` | `7.10 / 74.88 / 18.02` | `0.33%` (`0.39%`) | `3.57%` | `33.58%` (`138`) | `19.3 / 16.9` | **`9.0`** / `0.2` (tot `9.2`) |

*\*Note: `b1/fairbanks_1` starts `2023-01-01` (Sun), so Monday `2023-01-02` is a zero-occupancy holiday shut down by V13's `fast_holiday_bayes` (`ahu_on_pct = 22.22%`).*

**Key Forensic Takeaways (Corrected per Task 18.0 #5 & #6):**
1. **Negative HVAC heat during heating is NOT 100% waste:** On `b1/denver_7`, `51.5 kWh` (`49.9%`) of the `103.2 kWh` negative HVAC heat entered zones at `T_z >= 296.5 K` — genuinely useful free cooling offsetting internal gains! Only `51.7 kWh` (`50.1%`) was avoidable overcooling (`T_z < 296.5 K`). On `b2/fairbanks_2`, however, **`918.6 kWh` (`87.2%` of negative HVAC heat, `17.14%` of useful positive heat, 100% at `d_min`)** truly overcooled zones below `296.5 K`!
2. **Monday preheat/comfort recoverability is strictly partial:** On `b2/fairbanks_2`, `6.20%` total Comfort (`2.85%` in `06:00–08:00` Monday) and `18.29%` unoccupied loss (`12.99%` Monday pre-`06:00`) are **NOT** 100% recoverable — warming cold air, slab, and facade walls still requires conserved thermal energy, and starting earlier to prevent hydraulic saturation trades some extra preheat gas against reduced comfort regret. Nor can a single 720-step Monday crash be linearly extrapolated to an entire 30-day episode without testing multi-week schedules.

---

### 3.2 Simplified Mathematical Models vs. True Simulator Physics (Mandatory Disclosure, Task 18.0 #2)

The HiGHS MILP and LP studies archived in `task17_physics_audit_archive.json` are **simplified linearized scoping models** — **NOT** exact simulator equivalents:

1. **Simplified 12-Step Periodic Single-AHU MILP (`simplified_duty_cycle_milp`):**
   - *Simplifications vs. simulator:* (i) fixes $T_{\text{ret}} = 295\text{ K}$ in mixing (omits bilinear flow-weighted $T_{\text{ret}}$); (ii) fixes $T_{\text{ref},p} = 294.5\text{ K}, T_{\text{ref},c} = 296.0\text{ K}$ in convective transfer (eliminates bilinear $f_i T_{a,i}$); (iii) fixes $P_k = 200\text{ Pa}$ (ignores cubic higher-$P$ fan power when higher airflow is required); (iv) omits shared boiler tank thermal dynamics, standing losses, and hydronic pump $\Delta P$ power; (v) models homogeneous synthetic `50 m²` zones.
   - *Verified HiGHS Solver Metrics:* All 6 pairs terminated with `Status 7: Optimal`, `mip_gap <= 0.00199`, `max_eq_residual <= 1.30e-7`, `max_ineq_violation <= 1.30e-7`, giving simplified-model savings of **`-13.13%`** (`-25°C, 5p/5c`, `50%` duty), **`0.00%`** (`-25°C, 8p/2c`, `100%` duty), **`-24.87%`** (`-15°C, 5p/5c`), **`-34.63%`** (`-10°C, 5p/5c`), **`-62.08%`** (`0°C, 5p/5c`, `16.7%` duty), **`-100.0%`** (`+5°C, 3p/7c`, `0%` duty).
   - *Interpretation:* These numbers establish a **directional mechanism proof** under linearized single-AHU assumptions; real closed-loop simulator savings will be strictly smaller once nonlinear flow-weighted $T_{\text{ret}}$, higher-$P$ fan power, shared pump $\Delta P$, boiler standing losses, and observer/forecast uncertainty are enforced!
2. **Calibrated 72-Hour 2-Zone Diurnal Storage LP (`calibrated_72h_diurnal_lp`):**
   - *Simplifications vs. simulator:* Aggregates building into 2 lumped zones (core + perimeter) at 15-min steps with linearized cost coefficients, omitting `d_min` floor, boiler/pump dynamics, and stochastic occupancy, while using exact `FiniteDifferenceSolver` `UA_ext`, `C_ext`, `C_mass`, `G_cp` and perfect 72h weather foresight with terminal parity.
   - *Verified HiGHS Solver Metrics:* All feasible hot runs terminated with `Status 7: Optimal`, `max_eq_residual <= 2.93e-5`, `max_bound_violation = 0.0`, yielding idealized foresight ceilings of **`0.18%`** (`b1/phoenix_5`), **`0.31%`** (`b1/singapore_8`), and **`1.10%`** (`b2/phoenix_6`, `0.78%` daytime + `0.32%` overnight) — confirming diurnal core precooling has low standalone headroom across mixed portfolios.

---

## 4. References

1. Simulator & Reward: `smart_buildings/smart_control/simulator/{air_handler,vav,boiler,hot_water_system,pump,building,finite_difference_solver,simulator_flexible_floor_plan}.py`; `smart_buildings/smart_control/reward/{setpoint_energy_carbon_regret,electricity_energy_cost,natural_gas_energy_cost,energy_scale}.py`.
2. Reproducible Audit Archive: `ml_rl/eval/task17_audit_archive.py`, `ml_rl/eval/evidence/task17_physics_audit_archive.json`.
3. Literature: Braun (1990) *ASHRAE Trans.* 96(2); Ma et al. (2012) *Chem. Eng. Sci.* 67(1); Risbeck et al. (2017) *Energy & Buildings* 142; Rawlings et al. (2018) *Comp. & Chem. Eng.* 114; Drgoňa et al. (2020) *Annual Reviews in Control* 50.
