# TASK 17 — Independent First-Principles Physics Audit (`PHYSICS_AUDIT.md`)

**Branch:** `ML_RL` | **Baseline Checkpoint:** `054e7e24ab6d8446e8ba12060622dad04c94ab86` (Task 16 complete) | **Current Best Controller:** `v_13_physics` (Kaggle Public LB **`0.00941`**, Fast Dev 4×2016 **`0.00786257`**)  
**Scope:** Strictly read-only first-principles physics audit of the competition simulator (`smart_buildings/smart_control/`), reward function, V1–V13 evolution, and quantitative thermodynamic diagnostics on `training_set` (`strict_final_ood` untouched; no controller implemented).

---

## 1. Current Baseline Standing & Evolution Audit (V1–V13, Tasks 4–16)

### 1.1 Confirmed Leaderboard & Fast Dev Reference

| Policy | Method | Fast Dev 4×2016 (7d, ↓) | Confirmed Kaggle Public LB (30d, ↓) | Source Evidence |
|---|---|---:|---:|---|
| `v_1` | 2R2C Kalman + short-horizon MPC | — | — | `submissions/registry.json` |
| `v_7` | Graph 2R2C RLS + vectorized EMPC | `0.00794016` | — | `ml_rl/eval/evidence/task02_fast_dev_baselines.json` |
| `v_9` | Causal EMPC + OA thermal banking | `0.00793339` | `0.00944`* | `task02_fast_dev_baselines.json` |
| `v_9_plus` | 3R3C coupled wall + dense low-P + thaw | `0.00788883` | `0.00943` | `kaggle_public_leaderboard_2026-12-12.json` |
| `hybrid_v9_plus_res_v1` | `v_9_plus` + OAT Ridge + 4-D Residual RL | `0.00788368` | `0.00943` | `task40_hybrid_v9_plus_res_v1_eval.json` |
| `ml_bc_v3` | Pure ML DeepSets BC (78,377 params) | `0.01254945` | `0.74668` | `kaggle_public_leaderboard_2026-12-12.json` |
| `v_11_physics` | `v_9_plus` + per-AHU `force_cold` + all-OAT `pre_tau_gate` | `0.00788454` | `0.00942` | `task50_v11_physics_fast_dev.json` |
| `v_12_physics` | `v_11` + single-buffer Newsvendor (Experimental) | `0.00789341` | — | `task60_v12_physics_fast_dev.json` |
| **`v_13_physics`** | **`v_11` + `causal_internal_gains=1`** | **`0.00786257`** | **`0.00941`** | `task73_v13_fast_dev.json`, `kaggle_public_leaderboard_2026-12-12.json` |

*\*Historical user-reported Public LB for `v_9` prior to the 2026-12-12 five-submission table.*

### 1.2 Why Tasks 8–16 Plateaud Inside V13's Architecture

Reviewing commits `7f84879..054e7e2` and `ml_rl/docs/DECISIONS.md` (`D-21` through `D-30`) reveals a striking structural pattern: **every task from Task 6 to Task 16 attempted incremental local refinements inside V13's continuous-ON per-AHU quasi-steady-state framework**:

| Task | Direction Investigated | Measured Result | Root Cause of Saturation |
|---|---|---|---|
| Task 5 (`D-20`) | Multi-AHU Pass-2 $\Delta P$, early thaw, naive pulse-coast | Rejected (`+0.18%..+16.3%`); only per-AHU `force_cold` kept (`-0.054%`) | Naive pulse-coast did not optimize multi-step periodic OFF schedules |
| Task 6 (`D-21`) | Audit pruning/grid; tighten Newsvendor margin (`v_12`) | Pruning drop = `0.000%`; `v_12` regressed `+0.113%` on Fast Dev | Smaller buildings ($V=30,36$) have $2.8\times$ steeper $\lambda_c = 0.12/V$ |
| Task 7 (`D-22`) | Causal internal heat gains (`v_13`), OFF rollout, storage gas | `causal_internal_gains` won **`-0.279%`** Fast Dev (`C: -31.5%`) | Fixed genuine forcing bias in observer (`10 W/m² + 70 N/V`) |
| Task 8 (`D-23`) | End-step chiller, tariff sync, wall state, linear OAT (`v_14`) | `-0.001%` Fast Dev, **`+0.019%`** validation regression | Model fidelity is already `28–60 mK`; continuous tweaks saturate |
| Task 9 (`D-24`) | Boiler relaxation + 3h occupied-only Phoenix precooler | Boiler ceiling `<0.96%`; Phoenix planner `0/240` changes (`0.000%`) | Restricted to 3h horizon during occupied hours, lumping perimeter+core |
| Task 10 (`D-25`) | 18-step (90-min) local L-BFGS-B direct shooting oracle | `-3.91%` in 18 steps, **`-0.261%`** over 90 steps | 90 min $<\tau_m/2$; initialized at V13's **continuous-ON** binary schedule |
| Task 12 (`D-26`) | Implicit inter-zone coupling A; geometry wall capacity B | B closed-loop **`-0.018%`** over 36 steps | Geometry alone cannot recover unknown facade material ($\rho c$ varies $4.6\times$) |
| Task 13 (`D-27`) | Multi-horizon constrained RLS/Jacobian ID (`C_m, G_am, U_e`) | `-1.39%` 36-step MAE (98.7% from 1 Fairbanks window) | Low excitation + slow `Q_bias` absorbs mismatch |
| Task 14 (`D-28`) | 3×3 Kalman covariance A; augmented bias observer B | Degraded 1-step & mode-transition MAE (`0.053 K` vs `0.024 K`) | `Q_bias` acts as multi-source lumped compensator |
| Task 15 (`D-29`) | Self-consistent SAT/damper/reheat inversion | `0/727` AHU flow caps hit; net loss `+0.0019%` post-terminal | V13 already near-exact on SAT/flow in Phoenix/Singapore/Fairbanks |
| Task 16 (`D-30`) | Candidate-independent terminal free-cooling valuation | `0/19,099` row flips, `0/216` shadow action changes | Bug existed in unit test but never triggered on V13 trajectories |

**Critical Insight:** Tasks 8–16 proved conclusively that **incremental accuracy refinements to V13's continuous-ON policy yield `< 0.05%–0.3%`**. Breaking past `1%` (toward `2–5%`) requires questioning the **structural assumptions** that V13 (and even Task 10's local oracle) held fixed.

---

## 2. First-Principles Audit of the Simulator Physics & Competition Objective

Reading the exact simulator implementation (`smart_buildings/smart_control/simulator/` and `reward/`) establishes the exact governing physics:

### 2.1 Building Thermal Network (`building.py`, `finite_difference_solver.py`, `simulator_flexible_floor_plan.py`)

1. **Spatial Discretization:** Backward-Euler sparse linear solve `(C / Δt + K) T^{n+1} = (C / Δt) T^n + Q + boundary` (`Δt = 300 s`, CV size `20 cm × 20 cm × 3.0 m`).
2. **Interior Thermal Mass (`building.py:33-54`, `finite_difference_solver.py:779-800`):** Every occupied air CV carries a lumped interior mass node (floor slab + furnishings) coupled exclusively to its own air CV across height $z = 3.0\text{ m}$:
   $$C_{m,i} = \rho_m c_m A_i z, \qquad G_{am,i} = \frac{k_m}{z} A_i, \qquad \tau_m = \frac{C_{m,i}}{G_{am,i}} = \frac{\rho_m c_m z^2}{k_m}$$
   Across `training_scenarios/` (`config.gin` census), $k_m = 15.0\text{ W/(m·K)}$ ($G_{am}/A = 5.0\text{ W/(m}^2\text{·K)}$) while $\rho_m \in [11.47, 35.68]\text{ kg/m}^3$, giving $\tau_m \in [1.91, 5.95]\text{ hours}$ (`b1`: `5.38 h`, `b2`: `2.39 h`).
3. **Envelope Heterogeneity (`scenario_generator.py:238-275`):** Across `training_scenarios`, facade $U$ spans `1.18–2.08 W/(m²·K)` and envelope volumetric capacity spans `0.40–1.87 MJ/(m³·K)` (a **$4.68\times$ variation**).
4. **Core vs. Perimeter Topological Dichotomy:** Interior ("core") zones have **$U_{\text{ext},i} = 0$** (zero exterior heat transfer) and only exchange heat with adjacent zones through interior partitions ($k \approx 0.5\text{ W/(m·K)}$, effective $U_{\text{int}} \approx 2.5\text{ W/(m}^2\text{·K)}$). In large buildings (`building_train_2`), **40 of 85 zones (47.1% of floor area)** are zero-envelope core zones!
5. **Internal Heat Gains (`simulator_flexible_floor_plan.py:429-465`):**
   $$Q_{\text{int},i}(t) = A_i \cdot 10.0 \cdot \begin{cases} 1.0 & \text{comfort mode} \\ 0.2 & \text{eco mode} \end{cases} + 70.0 \cdot N_i(t)\;[\text{W}]$$
   During occupied hours, core zones are **net heat generators** ($\sim 500–800\text{ W/zone}$) even in `-25°C` Arctic weather.

### 2.2 HVAC Actuation, Ventilation Floors & Binary Switching Asymmetry (`air_handler.py`, `vav.py`, `boiler.py`, `pump.py`)

This is the **most consequential physical structure in the entire simulator**:

1. **Three Simultaneous Ventilation Floors WHEN AN AHU IS ON (`air_handler.py:59-67`, `vav.py:65-80`, `config.gin:155-165`):**
   - Static pressure floor: $P_k \ge P_{\min} = 200\text{ Pa}$ (design $P_{\text{design}} = 2000\text{ Pa}$).
   - Recirculation cap: $r_k \le r_{\max} = 0.70 \implies$ **at least $30\%$ outside air** whenever $u_k = 1$.
   - VAV damper floor: $d_i \ge d_{\min} = 0.10 \implies$ every zone $i \in \mathcal{Z}_k$ receives at least:
     $$f_{i,\min}(P_k) = d_{\min} f_{i,\max} \sqrt{\frac{P_k}{P_{\text{design}}}} \ge 0.06325\;\text{m}^3/\text{s}\quad (\text{at } P_k = 200\text{ Pa}, f_{\max} = 2.0)$$
   - VAV reheat discharge cap: $T_{\text{dis},i} \le T_{\text{dis,max}} = 308.15\text{ K}$ ($35^\circ\text{C}$), and hydraulic coil cap $Q_{\text{hyd},i} \le \rho_w c_{p,w} \frac{K_v \sqrt{\Delta P_{\max}}}{3600}(T_w - T_{\text{sup},k}) \approx 560.8\,(T_w - T_{\text{sup},k})\;\text{W}$.
2. **Exact Zero-Ventilation Regime WHEN AN AHU IS OFF (`air_handler.py:206-231`, `vav.py:279-290`, `config.gin:159-161`):**
   - Official simulator comment (`config.gin:159-161`): *"Turning an air handler off is still allowed and still stops its ventilation; these bound what a running unit may be told to do, not whether it runs."*
   - When $u_k = 0$: $P_k = 0\text{ Pa}$, $f_i = 10^{-5}\text{ m}^3/\text{s}$ ($\approx 0$), $P_{\text{fan},k} = 0\text{ W}$, $P_{\text{chill},k} = 0\text{ W}$, and **outside-air thermal infiltration drops identically to zero** ($\sim 0.01\text{ W/K}$).
3. **Zero Switching Penalty in the Official Reward (`setpoint_energy_carbon_regret.py:185-346`):**
   - The official per-step loss is purely:
     $$\ell_t = 0.6\,\mathcal{R}_{\text{comfort},t} + 0.2\,\frac{C_{\text{cost},t}}{C_{\text{cost},\max,t}} + 0.2\,\frac{C_{\text{carb},t}}{C_{\text{carb},\max,t}}$$
   - There is **NO equipment switching penalty**, **NO minimum on/off dwell time**, and **NO CO$_2$/IAQ penalty** when an AHU cycles OFF while keeping zone temperatures inside $[294, 297\text{ K}]$.
   - V13's `switch_pen = 5e-5` (`v_13_physics.py:3321`) is a purely self-imposed heuristic.
4. **Steep Size-Dependent Comfort Regret & Zero-Occupancy Discontinuity (`setpoint_energy_carbon_regret.py:69-83, 216-221`):**
   - For occupied zone $i$ with deviation $\delta_i = \max(0, T_{\text{lo}} - T_i, T_i - T_{\text{hi}})$:
     $$\phi(\delta_i) = \begin{cases} \delta_i / 5.0 & \delta_i \le 5.0\text{ K} \\ 1 + ((\delta_i - 5.0)/5.0)^2 & \delta_i > 5.0\text{ K} \end{cases}$$
   - Weighted by $N_i / \sum_j N_j$: at `06:00–06:05` when only $\sim 2$ occupants have arrived across the building, **a single cold occupied room can carry $30\%–100\%$ of the entire $0.60$ comfort weight** (`c_step = 0.1342` in a single 5-minute step on `b2/fairbanks_2`!). Conversely, when $\sum_j N_j = 0$ (before `06:00`), comfort regret is identically `0.0`.
5. **Exact Energy Normalization & Fuel Weights (`energy_scale.py`, `electricity_energy_cost.py`, `natural_gas_energy_cost.py`):**
   - $P_{e,\max} = 80{,}000\,K\;\text{W}$, $P_{g,\max} = 205{,}000\,K\;\text{W}$.
   - Electricity tariff steps: `16¢/kWh` (`00–05, 19–23` and weekends), `18¢/kWh` (`06–11`), `20¢/kWh` (`12–18` weekdays); grid carbon varies from `87.8 kg/MWh` (`01:00`) to `104.7 kg/MWh` (`15:00`).
   - Natural gas is billed at monthly price (`\$6.69–\$9.02/kft³`, $\approx 3.08\text{¢/kWh}$) and high carbon (`181.25 kg/MWh`), making **boiler gas account for `90%–96.5%` of total score in Fairbanks** (`task90_v13_energy_headroom.json`).

---

## 3. Quantitative First-Principles Diagnostics of V13 on `training_set`

We executed three independent read-only audits on `training_set` (`seed=42, occ_seed=17321, workers=1`):
1. **Thermodynamic Efficiency & Comfort Forensics of V13** across 6 scenarios × 720 steps (`Sun 06:00 -> Tue 18:00`, covering weekend cool-down, Monday cold start, and 2 full workdays).
2. **Calibrated 72-Hour Periodic-Parity LP Global Lower Bound** (HiGHS solver, exact `FiniteDifferenceSolver` `UA_ext`, `C_ext`, `C_mass`, `G_am`, `G_cp`, and true 30% OA enthalpy).
3. **Exact Single-AHU Periodic Switched MILP Lower Bound** (HiGHS solver, 12-step exact periodic block with `d_min=0.10`, `P_min=200 Pa`, `r_max=0.70`, `T_dis<=308.15 K`, strict `[294, 297 K]` comfort).

### 3.1 Audit Table 1 — V13 Energy Waste & Comfort Failure Breakdown (720 steps, `training_set`)

| Scenario (`K` AHU, `Core/Perim`) | V13 Score (720b) | `C` % | Unocc. Loss % | Total Reheat (kWh) | Useful $+Q_{\text{net}}$ (kWh) | **Parasitic $-Q_{\text{net}}$ Dumped into Warm Zones (kWh)** | **Parasitic % of $+Q_{\text{net}}$** | Zones at $d_{\min}$ (Heat) | Chiller Peak `12–18h` % | Peak/Min Cool Cost Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b1/fairbanks_1` (`4`, `5/34`) | `0.018985` | `0.98%` | `11.64%` | `3,932.7` | `2,102.5` | **`85.7`** (`84.5` at $d_{\min}$) | **`4.08%`** | `25.4%` | `0.0%` | — |
| `b2/fairbanks_2` (`9`, `40/45`) | `0.021658` | **`6.20%`** | **`18.29%`** | `9,456.7` | `5,358.1` | **`1,053.8`** (`958.1` at $d_{\min}$) | **`19.67%`** | **`57.2%`** | `0.0%` | — |
| `b1/phoenix_5` (`4`, `5/34`) | `0.012529` | `0.22%` | `1.22%` | `0.0` | `0.0` | `0.0` | `0.00%` | `1.4%` (cool) | `47.6%` | `1.338×` |
| `b2/phoenix_6` (`9`, `40/45`) | `0.008795` | `0.78%` | `1.61%` | `0.0` | `0.0` | `0.0` | `0.00%` | — | `47.4%` | `1.334×` |
| `b1/singapore_8` (`4`, `5/34`) | `0.006094` | `0.14%` | `0.58%` | `0.0` | `0.0` | `0.0` | `0.00%` | `6.1%` (cool) | `52.8%` | `1.247×` |
| `b1/denver_7` (`4`, `5/34`) | `0.000738` | `4.13%` | `0.00%` | `93.9` | `75.0` | **`103.2`** (`60.6` at $d_{\min}$) | **`137.60%`** | **`85.4%`** | `95.9%` | `1.846×` |
| `b1/atlanta_2` (`4`, `5/34`) | `0.000366` | `7.10%` | `0.33%` | `19.3` | `16.9` | — (`73.9%` zones net-neg) | — | **`95.1%`** | — | — |

### 3.2 Three Major First-Principles Findings

#### Finding 1 — Massive Parasitic Cold-Air Dumping in Continuous-ON Multi-Zone Heating (Unexploited by V1–V13!)
- In `b2/fairbanks_2`, V13 achieves near-optimal discharge temperature on actively heated zones (`avg_useful_tdis = 34.82°C` vs `35.00°C` max). **Yet because V13 runs AHUs continuously (`u_k = 1`), `57.2%` of heating zone-steps sit pinned at $d_{\min} = 0.10$, and `45.5%` receive NET NEGATIVE heat (`T_dis < T_z`).**
- That dumps **`1,053.8 kWh` of freezing mixed air** directly into warm interior/core zones (`19.67%` of all useful heat delivered!), holding core rooms down at `21.92°C` instead of letting free internal gains warm them to `23.85°C` (`297.0 K`), destroying passive core-to-perimeter conduction, and depressing return-air temperature $T_{\text{ret}}$.
- On `b1/denver_7`, parasitic cold-air dumping (`103.2 kWh`) **exceeds** total useful heating delivered (`75.0 kWh`, **`137.6%`**!).
- **Exact HiGHS Periodic MILP Confirmation (`10`-zone AHU, `5`-min steps, strict `[294, 297 K]` comfort, strict periodic thermal return, exact simulator `d_min=0.10, P_min=200 Pa, r_max=0.70, T_dis<=308.15 K`):**

| AHU Composition & OAT | Always-ON (V13-like) Gas+Fan Obj | Optimal Switched MILP Obj | Optimal Duty Cycle | **Exact Periodic Saving** | Optimal Pattern (`1`=ON, `0`=OFF) |
|---|---:|---:|---:|---:|---|
| `-25°C`, `5 perim / 5 core` | `0.220843` (`16.35 kWh` gas) | **`0.191868`** (`14.23 kWh` gas) | **`50.0%`** | **`-13.12%`** | `101010101010` |
| `-25°C`, `8 perim / 2 core` | `0.293287` (`21.83 kWh` gas) | `0.293287` (`21.83 kWh` gas) | `100.0%` | `0.00%` | `111111111111` |
| `-15°C`, `5 perim / 5 core` | `0.144984` (`10.64 kWh` gas) | **`0.109017`** (`8.02 kWh` gas) | **`50.0%`** | **`-24.81%`** | `010101010101` |
| `-10°C`, `5 perim / 5 core` | `0.115084` (`8.37 kWh` gas) | **`0.075297`** (`5.51 kWh` gas) | **`50.0%`** | **`-34.57%`** | `101010101010` |
| `0°C`, `5 perim / 5 core` | `0.055284` (`3.83 kWh` gas) | **`0.020992`** (`1.52 kWh` gas) | **`16.7%`** | **`-62.03%`** | `001000001000` |
| `+5°C`, `3 perim / 7 core` | `0.017147` (`0.94 kWh` gas) | **`0.000000`** (`0.00 kWh` gas) | **`0.0%`** | **`-100.00%`** | `000000000000` |

#### Finding 2 — Hydraulic-Saturation Monday Cold-Start Comfort Crash in V13's Heuristic Preheat
- On `b2/fairbanks_2` (`U = 1.68 W/m²K`, light envelope `0.52 MJ/m³K`), V13 lost **`6.20%` of the entire 720-step score to Comfort (`C = 0.0013425`)** while simultaneously spending **`18.29%` of total score (`19.0%` of gas) during zero-occupancy preheat**.
- Forensic trace of bottleneck `room_26` on Monday `2023-02-13`:
  - `00:00–04:00`: `room_26` cooled from `3.72°C` to **`1.75°C`** (`19.1 K` below `294 K`), yet V13's `thaw_v9` (`thaw_tau = 240 min`) **failed to activate** (`ahu_on = 0`).
  - `04:45–05:00`: Boiler was already hot (`76.9°C`), yet `PRE_ACTIVE` waited until `05:00` and started gently (`ahu_P = 200 Pa`, `v26_d = 0.74`, `v26_rh = 0.43`).
  - `05:30–07:15`: Both damper (`1.0`) and reheat valve (`1.0`) hit **100% hydraulic saturation** (`q_hyd_cap ≈ 39 kW`, `ahu_P ≈ 710 Pa` due to `g_coil_hyd_cap = q_hyd_cap / (308.15 - T_sup)`), leaving `room_26` at **`15.57°C` (`-5.28 K`, quadratic regret `c_step = 0.1342`) at `06:00`** and below `20.85°C` for **75+ minutes**.
- In a **30-day (8,640-step) Kaggle episode**, this exact weekend-to-Monday cold-start failure repeats **4–5 times per episode** on leaky/lightweight cold buildings!

#### Finding 3 — Calibrated Ceiling of Diurnal Thermal-Mass Precooling in Hot Climates (Honest Negative Bound!)
- In `b1/phoenix_5` and `b1/singapore_8`, V13 already operates at `T_sat = 285 K` (`100% / 95.8%` of cooling steps) with almost zero `d_min` waste (`1.4% / 6.1%` zone-steps).
- Solving the **exact calibrated 72-hour LP with terminal thermal-stock parity** (using exact `FiniteDifferenceSolver` `UA_ext = 7,194 / 8,479 / 7,058 W/K` and `C_ext = 410 / 94 MJ/K`) establishes a **hard theoretical upper bound** even with **perfect 72-hour weather foresight**:

| Hot Scenario | Core Area Share | Reactive Boundary LP | Global 72h Optimal LP | Core-Only Storage LP | **Max Possible Diurnal Storage Saving** |
|---|---:|---:|---:|---:|---:|
| `b1/phoenix_5` | `12.8%` | `0.018125` | `0.018097` | `0.018097` | **`0.15%`** (100% from core!) |
| `b1/singapore_8` | `12.8%` | `0.007825` | `0.007809` | `0.007809` | **`0.20%`** (100% from core!) |
| `b2/phoenix_6` | `47.1%` | `0.010222` | `0.010144` | `0.010144` | **`0.76%`** (100% from core!) |

- **Physical Explanation:** Precooling *perimeter* zones increases envelope heat gain $U_{\text{ext}}(T_{\text{out}} - T_z)$ and lowers $\Delta T_{\text{cool}} = T_z - 285\text{ K}$ (forcing extra `30%` hot OA), completely erasing the `+25%..+34%` TOU+OAT arbitrage. Only **zero-envelope core zones** (`U_ext = 0`) profit from diurnal storage — and even at `47%` core share with perfect foresight, the absolute ceiling is **`0.76%`** (below our `1%` target).

---

## 4. Summary of Verified Physical Headroom Map

| Physical Mechanism | Quantified Ceiling (Training Diagnostics / Exact LP-MILP) | Exploited by V13? | Potential on Equal-Weight Portfolio |
|---|---|---|---|
| **1. Synchronized AHU ON/OFF Duty-Cycling (Zero-OA Periodic Switching)** | **`13.1%–34.6%`** (cold balanced AHU), **`62%`** (0°C), **`0%`** (hot / heavy-perim `-25°C`) | **NO** (always-ON + artificial `switch_pen` + no multi-step OFF rollout) | **HIGH (`~1.5%–4.0%+`)** |
| **2. 3R3C Backward-Reachability & Pontryagin Preheat/Thaw** | Up to **`4%–6%`** on Monday-crash cold/light buildings (`b2/fairbanks_2` `C=6.2%` + `18.3%` unocc) | **NO** (heuristic `thaw_tau=240`, `75 min` cap) | **MEDIUM-HIGH (`~0.5%–1.5%`)** |
| **3. Core-Only Diurnal TOU/OAT Precooling** | **`0.15%–0.76%`** (perfect 72h foresight) | No (`tou_precool=0, htc_plan=0`) | **LOW (`<0.3%`)** |
| **4. Continuous Multi-AHU / Boiler Scheduling (Fixed Service)** | **`<0.26%–0.96%`** (Tasks 9 & 10) | Mostly yes | **LOW (`<0.3%`)** |
| **5. Pure Thermal Parameter ID / Observer Refinement** | **`0.018%`** closed-loop (Tasks 12–14) | Already `28–60 mK` 1-step MAE | **LOW standalone** (enabler for #2) |

---

## 5. References

1. **Simulator & Reward Codebase:** `smart_buildings/smart_control/simulator/{air_handler,vav,boiler,hot_water_system,pump,building,finite_difference_solver,simulator_flexible_floor_plan,setpoint_schedule,randomized_arrival_departure_occupancy}.py`; `smart_buildings/smart_control/reward/{setpoint_energy_carbon_regret,electricity_energy_cost,natural_gas_energy_cost,energy_scale}.py`.
2. **Project Evidence Archive:** `ml_rl/eval/evidence/{kaggle_public_leaderboard_2026-12-12,task73_v13_fast_dev,task90_v13_energy_headroom,task100_oracle_screen,task122_wall_control,task130_identification_replay,task140_observer_replay,task151_hvac_inverse_short,task160_terminal_valuation_audit}.json`; `ml_rl/docs/DECISIONS.md` (`D-20..D-30`).
3. **Peer-Reviewed Literature:**
   - Braun, J. E. (1990). *Reducing Energy Costs and Peak Electrical Demand Through Optimal Control of Building Thermal Storage.* ASHRAE Transactions, 96(2), 876–888.
   - Ma, J., Qin, J., Salsbury, T., & Xu, P. (2012). *Demand reduction in building energy systems based on economic model predictive control.* Chemical Engineering Science, 67(1), 92–100.
   - Risbeck, M. J., Maravelias, C. T., Rawlings, J. B., & Turney, R. D. (2017). *A mixed-integer linear programming model for real-time cost optimization of building heating, ventilation, and air conditioning equipment.* Energy and Buildings, 142, 220–235.
   - Rawlings, J. B., Patel, N. R., Risbeck, M. J., Maravelias, C. T., Wenzel, M. J., & Turney, R. D. (2018). *Economic MPC and real-time decision making with application to large-scale HVAC energy systems.* Computers & Chemical Engineering, 114, 89–98.
   - Drgoňa, J., Arroyo, J., Cupeiro Figueroa, I., Blum, D., et al. (2020). *All you need to know about model predictive control for buildings.* Annual Reviews in Control, 50, 190–232. DOI: `10.1016/j.arcontrol.2020.09.001`.
