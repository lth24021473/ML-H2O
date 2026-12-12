# TASK 17 / 18.0 — Independent Pure-Physics Hypotheses & Critical Review (`RESEARCH_HYPOTHESES.md`, Corrected for V22 SHE-MPC)

**Branch:** `ML_RL` | **Baseline:** `v_13_physics` (`0.00941` Kaggle Public LB; `0.00786257` Fast Dev 4×2016)  
**Target Candidate Name:** **`V22 SHE-MPC`** (`v_22_physics.py`, packaged only if all evaluation gates P0–P3 pass).  
**Evidence Archive:** [`ml_rl/eval/evidence/task17_physics_audit_archive.json`](../../eval/evidence/task17_physics_audit_archive.json).

---

## Hypothesis H1 — Switched Hybrid Economic MPC (`V22 SHE-MPC` Pillar 1: Multi-Step Pre-Charge & OFF Duty-Cycling)

### 1. Problem & Accurate Distinction vs. V13, `partload_duty` and Task 5 Pulse-and-Coast
- **V13 already has an `OFF` candidate and `switch_pen = 5e-5`** (`v_13_physics.py:3299, 3321`) and switches `128–161` times per 720 steps on shoulder/cold scenarios (`PHYSICS_AUDIT.md §3.1`).
- **Remaining physical gap:** In default V13 (`partload_duty = 0`), ON actions target just inside the comfort band (`t_lo + 0.01..0.03 K`), so whenever any perimeter zone needs heat, the AHU cannot enter multi-step `OFF` coasting and forces `d_min = 0.10`, `P_min = 200 Pa`, `r_max = 0.70` ($\ge 30\%$ OA) onto all zones. Audited 720-step forensics separating useful cooling (`T_z >= 296.5 K`) from avoidable overcooling (`T_z < 296.5 K`) show **`918.6 kWh`** of avoidable overcooling on `b2/fairbanks_2` (`17.14%` of useful heating, `100%` at `d_min`), **`79.4 kWh`** on `b1/fairbanks_1`, and **`51.7 kWh`** on `b1/denver_7` (while `51.5 kWh` on `denver_7` was useful free cooling for internal gains).
- **Structural novelty vs. prior failed approaches:**
  1. Unlike V13's disabled `partload_duty` (gated to `<=50%` active zones, uniform `+0.35/+0.70 K` offsets without zone-specific drift inversion), H1 computes exact per-zone post-ON column sensitivities through coupled 3R3C air–slab–wall dynamics and constructs physically executable ON actions respecting start-of-step $T_w$, $C_{\text{hyd}}$, $T_{\text{dis,max}}$, $d_{\min}$, $P_{\min}$, $r_{\max}$, and $F_{k,\max}$.
  2. Unlike Task 5's `make_burst_coast_hook` (blind fixed offset across all zones with no economic comparison), H1 compares switched cycles $M \in \{1, 2, 3, 5\}$ against **V13's full baseline (including V13's OFF candidate and `switch_pen`) on the EXACT same horizon $L = 1 + M$, same initial state, forcing, tariff, boiler standing loss, and asymmetric non-canceling terminal valuation**, falling back strictly to `v13_sol` whenever infeasible or non-dominant.
  3. **Optional Anti-Phase Staggering (Task 18.3):** Kept **OFF** during H1-only testing; only considered if H1 proves positive gain AND audit shows simultaneous pulses materially increase shared pump/boiler costs.

### 2. Quantified Evidence (Distinguishing Simplified Model vs. Real Simulator)
- **Measured on V13 simulator (`720` steps):** Avoidable overcooling `< 296.5 K` at `d_min`: `918.6 kWh` (`b2/fairbanks_2`), `79.4 kWh` (`b1/fairbanks_1`), `51.7 kWh` (`b1/denver_7`), `9.0 kWh` (`b1/atlanta_2`), `0.0 kWh` (hot climates).
- **Simplified 12-step linearized single-AHU MILP (HiGHS Status 7 Optimal, `mip_gap <= 0.002`, NOT exact simulator):** `-13.13%` (`-25°C, 5p/5c`), `0.00%` (`-25°C, 8p/2c`), `-24.87%` (`-15°C`), `-34.63%` (`-10°C`), `-62.08%` (`0°C`). Real simulator gains will be strictly smaller due to bilinear flow-weighted $T_{\text{ret}}$, higher-$P$ fan power, shared boiler/pump losses, and forecast uncertainty.
- **Unverified Closed-Loop Target:** Must prove $\ge 1.0\%$ paired mean reduction on `training_set` (both official and terminal-adjusted) without material regression on ANY scenario.
- **Verdict:** **SELECTED (#1 — PRIMARY, Task 18.1).**

---

## Hypothesis H2 — Capacity-Constrained 3R3C Reachability Preheat (`V22 SHE-MPC` Pillar 2)

### 1. Problem & Honest Scientific Scope
- On `b2/fairbanks_2`, V13's heuristic `thaw_v9` (`thaw_tau = 240 min`) and linear preheat ramp (`frac = 1 / steps_to_6am`) allowed a cold perimeter zone to hit 100% hydraulic saturation (`d=1.0, rh=1.0`) and miss `06:00` comfort (`-5.28 K`), contributing `2.85%` of 720-step loss in Monday `06:00–08:00` comfort (`6.20%` total Comfort) alongside `12.99%` Monday pre-`06:00` loss (`18.29%` total unoccupied loss).
- **Honest Qualification (Task 18.0 #6 & Task 18.2):** Only a **fraction** of this comfort + preheat loss is physically recoverable (heating cold thermal mass obeys energy conservation, and a single Monday event cannot be linearly extrapolated to 30-day episodes). Furthermore, H2 is a **capacity-constrained reachability heuristic motivated by dissipative optimal control**, NOT a proven exact Pontryagin minimum-energy optimum for the coupled nonlinear multi-AHU/boiler system.
- **Key Design Requirements:**
  - Compare `wait-1-step` vs. `start-now` by rolling **all the way to the comfort deadline** (never breaking early when a zone transiently touches target), using **start-of-step tank temperature $T_w(s)$** for coil capacity and consistent boiler tank ramp/draw/standing-loss equations.
  - Compute true `N_req` via feasibility search at the deadline; handle the infeasible-even-on-start-now case gracefully; support weekday, Sunday evening, holiday, custom schedules, and midnight wrap-around with zero hardcoding of `room_26`/building/weather IDs.
  - Tested strictly with **`she_pooled_id = 0` first**; evaluate both `06:00` comfort AND `>= 2 hours` post-`06:00` continuation loss.
- **Verdict:** **SELECTED (#2 — COMPLEMENTARY, Task 18.2).**

---

## Rejected / Subsumed Hypotheses (H3–H6)

| Hypothesis | Key Quantitative Finding & Adversarial Rejection | Decision |
|---|---|---|
| **H3: Core-Only Diurnal TOU/OAT Thermal Banking** | Calibrated 72h 2-zone LP (HiGHS Status 7 Optimal, perfect 72h foresight, terminal parity, exact `FiniteDifferenceSolver` `UA_ext/C_ext/C_mass`) gives idealized ceilings of only **`0.18%`** (`b1/phoenix_5`), **`0.31%`** (`b1/singapore_8`), and **`1.10%`** (`b2/phoenix_6`, `0.78%` daytime). Portfolio-wide causal gain is `< 0.3%`. | **REJECTED** |
| **H4: Monolithic Coupled Whole-Building MILP** | Continuous coupling headroom already measured `< 0.5%` (Tasks 9, 10, 15); solving 216+ binaries + 10k variables per step requires `0.5–15 s/step`, risking Kaggle timeout. | **REJECTED** |
| **H5: Standalone Pooled MHE ID & Spatial Occupancy Filter** | Standalone closed-loop leverage `< 0.2%` (Tasks 12–14); 70 W/person is unobservable against stochastic convection noise. Lightweight pooled free-drift ID is demoted to a strictly gated **Optional Task 18.3** module (separate scaling for facade vs. mass, identifiability + fit/check split, only if H2 shows verified reachability error). | **REJECTED standalone** (strictly gated optional Task 18.3) |
| **H6: Shoulder TDM & Return-Plenum Steering** | High local % only on tiny-score shoulder scenarios (`0.00037–0.00074`); `< 0.6%` standalone portfolio impact and naturally subsumed by H1. | **SUBSUMED INTO H1** |
