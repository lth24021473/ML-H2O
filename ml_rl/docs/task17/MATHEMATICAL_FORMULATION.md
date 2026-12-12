# TASK 17 / 18 — Complete Mathematical Formulation (`MATHEMATICAL_FORMULATION.md`, Corrected for V22 SHE-MPC)

**Architecture Name:** **`V22 SHE-MPC`** — *Switched Hybrid Economic MPC with Capacity-Constrained Reachability Preheat*  
**Selected Pillars:**  
- **H1 (Primary, Task 18.1):** Switched AHU ON/OFF Duty-Cycling (`M ∈ {0, 1, 2, 3, 5}`) compared on identical horizon & terminal value against full V13 baseline (including V13's `OFF` candidate and `switch_pen`).  
- **H2 (Complementary, Task 18.2):** Capacity-Constrained 3R3C Reachability Preheat (tested independently with `she_pooled_id = 0`; NOT claimed to be exact Pontryagin minimum-energy optimal for the full coupled nonlinear hybrid system).  
- **Optional Modules (Task 18.3, OFF by default):** Anti-Phase Multi-AHU Staggering (only if H1 wins and plant audit confirms simultaneous pulse spikes) and Pooled Free-Drift ID (only if H2 exhibits verified reachability error).  
**Constraints:** 100% pure physics, causal, scale-free in $(K, V)$, zero ML/DL/RL, pure NumPy, zero modification to frozen `v_13_physics.py`, simulator, or official reward.

---

## 1. Unified 3R3C Multi-Zone Thermal & Hybrid HVAC Model

For a building with $V$ zones partitioned across $K$ Air Handling Units ($\mathcal{Z}_1, \dots, \mathcal{Z}_K$, with $\bigsqcup_{k=1}^K \mathcal{Z}_k = \{1, \dots, V\}$), each zone $i$ carries three physical temperatures at discrete step $t$ ($\Delta t = 300\text{ s}$):
$$x_i(t) = \begin{bmatrix} T_{a,i}(t) \\ T_{m,i}(t) \\ T_{e,i}(t) \end{bmatrix} \in \mathbb{R}^3$$
representing zone air ($T_{a,i}$), interior slab/furnishings thermal mass ($T_{m,i}$), and exterior facade wall ($T_{e,i}$, active where exposed facade area $A_{\text{ext},i} > 0$).

### 1.1 Implicit Backward-Euler 3R3C Step (Consistent with `v_13_physics`)
Given air-side conductance $g_{a,i}(t) = \rho_a c_{p,a} f_i(t)$, supply air temperature $T_{\text{sup},k}(t)$, reheat duty $Q_{\text{rh},i}(t)$, causal internal gain $Q_{\text{int},i}(t)$, lumped disturbance $Q_{\text{bias},i}(t)$, and outdoor temperature $T_{\text{out}}(t)$:

1. **Slab elimination** ($\gamma_{m,i} = \frac{G_{am,i}}{C_{m,i}/\Delta t + G_{am,i}}$, $G_{m,i}^{\text{eff}} = (1 - \gamma_{m,i}) G_{am,i}$):
   $$T_{m,i}(t+1) = (1 - \gamma_{m,i}) T_{m,i}(t) + \gamma_{m,i} T_{a,i}(t+1)$$
2. **Exterior wall elimination** ($G_{ae,i} = G_{eo,i} = 2 U_{\text{ext},i}$, $D_{e,i} = C_{e,i}/\Delta t + G_{ae,i} + G_{eo,i}$, $\alpha_{e,i} = G_{ae,i}/D_{e,i}$, $\beta_{e,i} = (C_{e,i}/\Delta t)/D_{e,i}$, $\gamma_{eo,i} = G_{eo,i}/D_{e,i}$):
   $$T_{e,i}(t+1) = \alpha_{e,i} T_{a,i}(t+1) + \beta_{e,i} T_{e,i}(t) + \gamma_{eo,i} T_{\text{out}}(t)$$
   with $G_{e,i}^{\text{eff}} = G_{ae,i}(1 - \alpha_{e,i})$ and $Q_{e,i}(t) = G_{ae,i}\beta_{e,i} T_{e,i}(t) + G_{ae,i}\gamma_{eo,i} T_{\text{out}}(t)$ (zero for core zones where $A_{\text{ext},i} = 0$).
3. **Zone air implicit update:**
   $$K_{\text{base},i} = \frac{C_{a,i}}{\Delta t} + G_{m,i}^{\text{eff}} + G_{e,i}^{\text{eff}} + \sum_{j \ne i} G_{ij}$$
   $$N_i(t) = \frac{C_{a,i}}{\Delta t} T_{a,i}(t) + G_{m,i}^{\text{eff}} T_{m,i}(t) + Q_{e,i}(t) + \sum_{j \ne i} G_{ij} T_{a,j}(t) + Q_{\text{int},i}(t) + Q_{\text{bias},i}(t)$$
   $$T_{a,i}(t+1) = \frac{N_i(t) + Q_{\text{rh},i}(t) + g_{a,i}(t)\,T_{\text{sup},k}(t)}{K_{\text{base},i} + g_{a,i}(t)}$$

### 1.2 Exact Hybrid HVAC Actuator Physics & Timing Conventions
For AHU $k$ with $u_k(t) \in \{0, 1\}$, $P_k(t) \in [200, 2000]\text{ Pa}$, $r_k(t) \in [0, 0.70]$, $T_{\text{cmd},k}(t) \in [285, 305]\text{ K}$, and VAV dampers $d_i(t) \in [0.10, 1.0]$:
- **Airflow with total AHU cap ($F_{k,\max} = 20\text{ m}^3/\text{s}$):**
  $$f_i(t) = u_k(t) \cdot d_i(t) f_{i,\max} \sqrt{\frac{P_k(t)}{P_{\text{design}}}} \cdot \min\!\left(1,\, \frac{F_{k,\max}}{\sum_{j \in \mathcal{Z}_k} d_j(t) f_{j,\max}\sqrt{P_k(t)/P_{\text{design}}}}\right)$$
- **Thermal delivery timing vs. chiller billing timing (Simulator exact alignment):**
  - *Thermal delivery during step $t$* uses start-of-step flow-weighted mixing:
    $$T_{\text{ret},k}(t) = \frac{\sum_{i \in \mathcal{Z}_k} f_i(t) T_{a,i}(t)}{\sum_{i \in \mathcal{Z}_k} f_i(t)}, \quad T_{\text{mix},k}(t) = r_k(t) T_{\text{ret},k}(t) + (1 - r_k(t)) T_{\text{out}}(t), \quad T_{\text{sup},k}(t) = \min\!\big(T_{\text{mix},k}(t),\, T_{\text{cmd},k}(t)\big)$$
  - *Chiller electricity billing* is evaluated at end-of-step temperatures $(T_a(t+1), T_{\text{out}}(t+1))$ with the held flow $f_i(t)$ and setpoint $T_{\text{cmd},k}(t)$:
    $$T_{\text{ret},k}^{+}(t) = \frac{\sum_{i \in \mathcal{Z}_k} f_i(t) T_{a,i}(t+1)}{\sum_{i \in \mathcal{Z}_k} f_i(t)}, \quad T_{\text{mix},k}^{+}(t) = r_k(t) T_{\text{ret},k}^{+}(t) + (1 - r_k(t)) T_{\text{out}}(t+1)$$
    $$P_{\text{chill},k}(t) = \frac{\rho_a c_{p,a} F_k(t)\,[T_{\text{mix},k}^{+}(t) - \min(T_{\text{mix},k}^{+}(t), T_{\text{cmd},k}(t))]_+}{\text{COP}}$$
- **Fan power:** $P_{\text{fan},k}(t) = F_k(t) P_k(t)(2 - r_k(t))/\eta_f$.
- **Reheat coil saturation (using START-OF-STEP tank temperature $T_w(t)$!):**
  $$0 \le Q_{\text{rh},i}(t) \le \min\!\Big(\rho_a c_{p,a} f_i(t)\,[T_{\text{dis,max}} - T_{\text{sup},k}(t)]_+,\; C_{\text{hyd}}\,[T_w(t) - T_{\text{sup},k}(t)]_+\Big)$$
  where $T_{\text{dis,max}} = 308.15\text{ K}$ and $C_{\text{hyd}} = \rho_w c_{p,w} \frac{K_v \sqrt{\Delta P_{\max}}}{3600} \approx 560.8\text{ W/K}$.
- **Shared boiler tank & pump dynamics (including standing loss during OFF):**
  $$f_{w,i}(t) = \frac{Q_{\text{rh},i}(t)}{\rho_w c_{p,w} \max(2.0,\, T_w(t) - T_{\text{sup},k}(t))}, \quad \Delta P(t) = \operatorname{clip}\!\left(\left(\frac{3600 \max_i f_{w,i}(t)}{0.99 K_v}\right)^2,\; \Delta P_{\min},\; \Delta P_{\max}\right)$$
  $$P_{\text{pump}}(t) = \frac{10^5\,\Delta P(t) \sum_{i} f_{w,i}(t)}{\eta_p}, \quad Q_{\text{loss},w}(t) = UA_w [T_w(t) - T_{\text{out}}(t)]_+$$
  $$C_w \frac{T_w(t+1) - T_w(t)}{\Delta t} = Q_{\text{burn}}(t) - \sum_i Q_{\text{rh},i}(t) - Q_{\text{loss},w}(t), \quad T_w(t+1) \le \min(T_{w,\max},\; T_w(t) + 2.5\text{ K})$$

---

## 2. Pillar 1 (H1 — Task 18.1): Switched Hybrid Economic MPC

### 2.1 Equal-Horizon Comparison vs. Full V13 Baseline
During occupied `COMFORT` mode ($R_{\text{occ}} \ge 2$), AHU $k$ evaluates switched cycles $M \in \{1, 2, 3, 5\}$ (1 ON pulse step followed by $M$ OFF steps, subject to $L = 1 + M \le R_{\text{occ}}$).

**Crucial Equal-Horizon Principle (Task 18.1 Correction):**
We **never** compare a 1-step Always-ON cost against an amortized multi-step cycle cost with mismatched terminal assumptions. Instead, for every candidate cycle length $L = 1 + M$:
1. Roll forward the **full V13 baseline policy** over steps $s = 0, \dots, L-1$ starting from the exact same state $x_k(t), T_w(t)$, using the exact same OAT forecast $\hat{T}_{\text{out}}(0..L)$, internal gains $\hat{Q}_{\text{int}}(0..L-1)$, tariffs $(w_{e,s}, w_{h,s})$, and **including V13's valid OFF candidate and `switch_pen`** (without erasing `switch_pen` globally!). This yields cumulative baseline cost $J_{\text{base}}(L)$ and terminal state $x_{\text{base}}(L), T_{w,\text{base}}(L)$.
2. Roll forward the **actual executable switched action** $(u_0 = 1, u_1 = \dots = u_M = 0)$ over the exact same steps $s = 0, \dots, L-1$, accumulating exact C/E/G (including boiler gas burn AND boiler standing loss during OFF steps!). This yields $J_{\text{sw}}(L)$ and terminal state $x_{\text{sw}}(L), T_{w,\text{sw}}(L)$.

### 2.2 Exact Post-ON Column-by-Column 3R3C Sensitivity (Corrected Jacobian)
Let $x_k^{(0)}(t+1) = \big(T_a^{(0)}, T_m^{(0)}, T_e^{(0)}\big)$ be the post-ON state after a baseline step, and let $\Phi_{\text{OFF}}^{(s)}\big(x_k(t+1)\big)$ denote the $s$-step coupled 3R3C free-drift rollout ($s = 1, \dots, M$, $u_k = 0$) with full air–slab–wall–interzone coupling.

Perturbing all zones simultaneously yields row sums $\sum_l \frac{\partial T_{a,j}(t+1+s)}{\partial T_{a,l}(t+1)}$ rather than the true individual diagonal sensitivity! Instead, for each zone $j \in \mathcal{Z}_k$ ($|\mathcal{Z}_k| \approx 8\text{–}10$, fast in NumPy), we compute the exact **individual post-ON column perturbation**:
$$\delta x_{k,j} = \big(\delta T_{a,j} = \epsilon,\; \delta T_{m,j} = \gamma_{m,j}\epsilon,\; \delta T_{e,j} = \alpha_{e,j}\epsilon\big) \quad (\epsilon = 0.5\text{ K},\;\text{zero on all } l \ne j)$$
and evaluate the exact diagonal sensitivity:
$$S_{s,j} = \frac{\Phi_{\text{OFF},j}^{(s)}\!\big(x_k^{(0)}(t+1) + \delta x_{k,j}\big) - \Phi_{\text{OFF},j}^{(s)}\!\big(x_k^{(0)}(t+1)\big)}{\epsilon}$$
- **Strict Feasibility (NO floor/clipping to fake feasibility!):** If any zone requires heating or cooling where $S_{s,j} \le 10^{-4}$, or requires a post-ON temperature violating $[T_{\text{lo},j} + m_{\text{coast},j},\; T_{\text{hi},j} - m_{\text{coast},j}]$, or demands simultaneous heating and cooling over $1..M$, cycle $M$ is immediately **rejected as infeasible**.
- **Full-Cycle Verification After Real Action Construction:** Using $T_{a,j}^{\text{req}}(M)$ to generate a physically executable ON command (respecting $T_w(t)$, $C_{\text{hyd}}$, $T_{\text{dis,max}}$, $d_{\min}$, $P_{\min}$, $r_{\max}$, $F_{k,\max}$), we roll forward all $L = 1 + M$ steps and reject $M$ if **any** zone violates either lower ($T_{\text{lo},j}$) or upper ($T_{\text{hi},j}$) comfort bounds on any OFF step.

### 2.3 Non-Canceling Asymmetric Terminal Valuation ($\Delta\Psi$)
Comparing terminal states $x_{\text{sw}}(L)$ vs. $x_{\text{base}}(L)$ at horizon end $L = 1 + M$, we **never** allow excess heat in one zone to cancel a deficit in another zone, and we distinguish heating vs. cooling regimes across air, slab, exterior wall, and boiler tank:
$$\Delta\Psi(x_{\text{sw}}(L), x_{\text{base}}(L)) = \sum_{i \in \mathcal{Z}_k} \Big[ c_{h,i}^{\text{term}}\big(\Delta E_{a,i}^{-} + \eta_{m,i}\Delta E_{m,i}^{-} + \eta_{e,i}\Delta E_{e,i}^{-}\big) + c_{c,i}^{\text{term}}\big(\Delta E_{a,i}^{+} + \eta_{m,i}\Delta E_{m,i}^{+} + \eta_{e,i}\Delta E_{e,i}^{+}\big) \Big] + \Delta\Psi_{\text{tank}}$$
where for zones drifting cold ($\dot{T}_{a,i}^{\text{free}} < 0$), $\Delta E_{\cdot,i}^{-} = \frac{C_{\cdot,i}}{\Delta t}[T_{\cdot,i}^{\text{base}}(L) - T_{\cdot,i}^{\text{sw}}(L)]_+$ penalizes stored-heat deficit (with partial credit capped to recoverable band headroom), symmetrically for zones drifting warm ($\dot{T}_{a,i}^{\text{free}} > 0$), and $\Delta\Psi_{\text{tank}} = w_{h,L}\frac{C_w}{\Delta t}[T_{w,\text{base}}(L) - T_{w,\text{sw}}(L)]_+$ (for non-ASHP boilers) penalizes extra tank depletion.

### 2.4 Selection & Fallback Guarantee
Select switched cycle $M^* \in \{1, 2, 3, 5\}$ only if strictly feasible and:
$$J_{\text{sw}}(L) + \Delta\Psi(L) < (1 - \epsilon_{\text{sw}})\,J_{\text{base}}(L) \qquad (\epsilon_{\text{sw}} = 0.015)$$
Otherwise, **return the exact V13 action `v13_sol` untouched** (preserving V13's `OFF` choice and `switch_pen`). During an active coast (`coast_rem[k] > 0`), every 5-min step checks live `ta_free` against BOTH `[t_lo, t_hi]` and aborts immediately on boundary approach, holiday, occupancy change, or EOD.

---

## 3. Pillar 2 (H2 — Task 18.2): Capacity-Constrained Reachability Preheat

> **Scientific Qualification:** For a multi-zone coupled 3R3C network with shared nonlinear boiler tank dynamics, cubic fan/pump power, and discrete AHU switching, a late full-capacity sprint is a **capacity-constrained reachability heuristic motivated by linear-dissipative optimal control**, NOT a proven exact Pontryagin minimum-energy optimum.

### 3.1 General Pre-Comfort Window & Horizon to Deadline
At any non-comfort step, compute $t_{\text{rem}} > 0$ (minutes until next scheduled comfort start, up to `360 min` = `72` steps), handling:
- Weekdays before `morning_start_hour` (respecting `comfort_mode_soon` when $t_{\text{rem}} \le 60\text{ min}$ and `empty_holiday` / `early_departed`),
- Sunday evening / weekday late-night wrap-around across midnight (`hour_f >= 24 - (6 - morning_start_hour)` when next day is a weekday),
- Custom `morning_start_hour` and `comfort_temp_window` from `building_meta_data`.

### 3.2 Full-Horizon Deadline Rollout (No Early Break, Start-of-Step $T_w(s)$)
Let $N_{\text{rem}} = \lceil t_{\text{rem}} / 5 \rceil$ and pre-compute the full-building free-drift background trajectory $T_a^{\text{bg}}(0..N_{\text{rem}})$ for consistent inter-AHU boundary temperatures (note: inter-AHU boundary heating by neighboring AHUs during preheat is conservatively approximated as free-drift, which slightly overestimates required preheat time and is conservative for comfort).

For each AHU $k$ and wait length $w \in \{0, 1, \dots, N_{\text{rem}}\}$, roll forward **every step $s = 0, \dots, N_{\text{rem}} - 1$ all the way to the comfort deadline** (never breaking early when a zone transiently touches `goal_lo`!):
- For $s < w$: AHU $k$ is `OFF` ($u_k = 0$); boiler tank either ramps toward $T_{w,\max}$ (if prewarming) or cools via $Q_{\text{loss},w}(s)$.
- For $s \ge w$: AHU $k$ applies maximum feasible heating to zones with $T_{a,i}(s) < T_{\text{goal},i}$ using **START-OF-STEP tank temperature $T_w(s)$** for coil hydraulic cap $Q_{\text{hyd}}(s) = 0.90\,C_{\text{hyd}}[T_w(s) - T_{\text{sup},k}(s)]_+$, exact discharge cap $T_{\text{dis}} \le 308.15\text{ K}$, AHU flow cap $F_{k,\max}$, and damper floor $d_{\min} = 0.10$, capped to avoid overshooting $T_{\text{goal},i}$.
- Then update $T_w(s+1)$ consistently with simulator tank heat balance (`min(T_w_max, T_w(s) + 2.5 K)` when firing; standing loss + draw cooldown when idle; instant `T_w_max` if ASHP).

### 3.3 Exact `N_req`, Infeasible-Start Handling & Just-in-Time Boiler Prewarm
- Define deadline deficit $D_k(w) = \sum_{i \in \mathcal{Z}_k} [T_{\text{goal},i} - T_{a,i}^{(w)}(N_{\text{rem}})]_+$ and feasibility $\text{Feas}_k(w) \iff D_k(w) \le 10^{-3}\text{ K}$.
- **Wakeup rule (handles both feasible and infeasible start-now cases!):**
  - Compare `wait-1-step` ($w = 1$) vs. `start-now` ($w = 0$).
  - Activate `PRE_ACTIVE` for AHU $k$ iff $\neg\text{Feas}_k(1)$ AND $\big(\text{Feas}_k(0) \lor D_k(0) < D_k(1) - 10^{-4}\big)$ (so if even starting now cannot fully reach `goal_lo` by `06:00`, it starts immediately at full feasible capacity to minimize comfort regret at `06:00` and the following 2 hours!).
- **True `N_req` via Binary Search:** Find the largest feasible wait $w_{\max,k} \in [0, N_{\text{rem}}]$ starting from hot water $T_{w,\max}$ such that $\text{Feas}_k(w_{\max,k})$ holds; set $N_{\text{req},k} = N_{\text{rem}} - w_{\max,k}$ (or $N_{\text{req},k} = N_{\text{rem}}$ if even $w = 0$ is infeasible).
- **Just-in-Time Boiler Prewarm:** With $N_{\text{blr}} = \lceil (T_{w,\max} - T_w(t)) / 2.5 \rceil$ (0 for ASHP), command boiler prewarm when $\max_k N_{\text{req},k} > 0$ and $N_{\text{rem}} \le \max_k N_{\text{req},k} + N_{\text{blr}} + 1$.

---

## 4. Optional Modules (Task 18.3 — Strictly Gated, OFF by Default)

1. **Optional Anti-Phase Staggering (`she_antiphase`):** Enabled ONLY if H1 proves positive gain AND audit shows simultaneous ON pulses materially increase shared pump/boiler cost. Defers an AHU's ON pulse by 1 step only if (a) BOTH lower and upper thermal margins stay strictly safe during the extra OFF step, AND (b) actual marginal shared pump + boiler cost reduction exceeds the deferred cycle cost penalty.
2. **Optional Pooled Free-Drift ID (`she_pooled_id`):** Enabled ONLY if H2 (`she_pooled_id = 0`) suffers verified reachability error at deadline. Requires: continuous zero-HVAC window check, causal sensor/action lag alignment, internal fit/check split validation, identifiability gating, **independent scaling for facade conductance vs. thermal mass** (never sharing one multiplier between $C_{\text{mass}}$ and $C_{\text{ext}}$), and zero double-correction against V13's RLS/observer.
