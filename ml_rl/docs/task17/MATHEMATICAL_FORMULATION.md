# TASK 17 — Complete Mathematical Formulation (`MATHEMATICAL_FORMULATION.md`)

**Architecture Name:** **Switched Hybrid Economic MPC with Reachability-Optimal Preheat (`SHE-MPC`)**  
**Selected Pillars:** **H1** (Synchronized Anti-Phase AHU ON/OFF Duty-Cycling) + **H2** (Exact 3R3C Backward-Reachability & Pontryagin Bang-Bang Preheat, aided by Extended Free-Drift Pooled Thermal Identification).  
**Constraints:** 100% pure physics, causal, scale-free in $(K, V)$, zero ML/DL/RL, pure NumPy, zero modification to simulator or reward.

---

## 1. Unified 3R3C Multi-Zone Thermal State-Space Model

For a building with $V$ zones partitioned across $K$ Air Handling Units ($\mathcal{Z}_1, \dots, \mathcal{Z}_K$, with $\bigsqcup_{k=1}^K \mathcal{Z}_k = \{1, \dots, V\}$), each zone $i$ carries three physical temperatures at discrete step $t$ ($\Delta t = 300\text{ s}$):
$$x_i(t) = \begin{bmatrix} T_{a,i}(t) \\ T_{m,i}(t) \\ T_{e,i}(t) \end{bmatrix} \in \mathbb{R}^3$$
representing zone air ($T_{a,i}$), interior slab/furnishings thermal mass ($T_{m,i}$), and exterior facade wall ($T_{e,i}$, active where exposed facade area $A_{\text{ext},i} > 0$).

### 1.1 Exact Implicit Backward-Euler Step (Matching `FiniteDifferenceSolver`)
Given HVAC air-side conductance $g_{a,i}(t) = \rho_a c_{p,a} f_i(t)$, AHU supply air temperature $T_{\text{sup},k}(t)$, VAV reheat duty $Q_{\text{rh},i}(t)$, causal internal gain $Q_{\text{int},i}(t)$ (`10 W/m²` comfort / `2 W/m²` eco + `70 N_obs / V`), lumped disturbance $Q_{\text{bias},i}(t)$, and outdoor temperature $T_{\text{out}}(t)$:

1. **Slab elimination** ($\gamma_{m,i} = \frac{G_{am,i}}{C_{m,i}/\Delta t + G_{am,i}}$, $G_{m,i}^{\text{eff}} = (1 - \gamma_{m,i}) G_{am,i}$):
   $$T_{m,i}(t+1) = (1 - \gamma_{m,i}) T_{m,i}(t) + \gamma_{m,i} T_{a,i}(t+1)$$
2. **Exterior wall elimination** ($G_{ae,i} = G_{eo,i} = 2 U_{\text{ext},i}$, $D_{e,i} = C_{e,i}/\Delta t + G_{ae,i} + G_{eo,i}$, $\alpha_{e,i} = G_{ae,i}/D_{e,i}$, $\beta_{e,i} = (C_{e,i}/\Delta t)/D_{e,i}$, $\gamma_{eo,i} = G_{eo,i}/D_{e,i}$):
   $$T_{e,i}(t+1) = \alpha_{e,i} T_{a,i}(t+1) + \beta_{e,i} T_{e,i}(t) + \gamma_{eo,i} T_{\text{out}}(t)$$
   with effective wall-to-air conductance $G_{e,i}^{\text{eff}} = G_{ae,i}(1 - \alpha_{e,i})$ and forcing $Q_{e,i}(t) = G_{ae,i}\beta_{e,i} T_{e,i}(t) + G_{ae,i}\gamma_{eo,i} T_{\text{out}}(t)$ (for core zones with $A_{\text{ext},i} = 0$, $G_{e,i}^{\text{eff}} = 0$, $Q_{e,i} = 0$).
3. **Zone air implicit update:**
   $$K_{\text{base},i} = \frac{C_{a,i}}{\Delta t} + G_{m,i}^{\text{eff}} + G_{e,i}^{\text{eff}} + \sum_{j \ne i} G_{ij}$$
   $$N_i(t) = \frac{C_{a,i}}{\Delta t} T_{a,i}(t) + G_{m,i}^{\text{eff}} T_{m,i}(t) + Q_{e,i}(t) + \sum_{j \ne i} G_{ij} T_{a,j}(t) + Q_{\text{int},i}(t) + Q_{\text{bias},i}(t)$$
   $$T_{a,i}(t+1) = \frac{N_i(t) + Q_{\text{rh},i}(t) + g_{a,i}(t)\,T_{\text{sup},k}(t)}{K_{\text{base},i} + g_{a,i}(t)}$$

### 1.2 Exact Hybrid HVAC Actuator Physics
For AHU $k$ with binary command $u_k(t) \in \{0, 1\}$, static pressure $P_k(t) \in [P_{\min}, P_{\max}] = [200, 2000]\text{ Pa}$, recirculation $r_k(t) \in [0, 0.70]$, SAT setpoint $T_{\text{cmd},k}(t) \in [285, 305]\text{ K}$, and VAV dampers $d_i(t) \in [0.10, 1.0]$:
- **Airflow:**
  $$f_i(t) = u_k(t) \cdot d_i(t) f_{i,\max} \sqrt{\frac{P_k(t)}{P_{\text{design}}}} \cdot \min\!\left(1,\, \frac{F_{k,\max}}{\sum_{j \in \mathcal{Z}_k} d_j(t) f_{j,\max}\sqrt{P_k(t)/P_{\text{design}}}}\right)$$
  When $u_k(t) = 0$, $f_i(t) = 0$, $P_{\text{fan},k} = 0$, $P_{\text{chill},k} = 0$, $Q_{\text{rh},i} = 0$.
- **Flow-weighted mixing & cooling coil:**
  $$T_{\text{ret},k}(t) = \frac{\sum_{i \in \mathcal{Z}_k} f_i(t) T_{a,i}(t)}{\sum_{i \in \mathcal{Z}_k} f_i(t)}, \quad T_{\text{mix},k}(t) = r_k(t) T_{\text{ret},k}(t) + (1 - r_k(t)) T_{\text{out}}(t)$$
  $$T_{\text{sup},k}(t) = \min\!\big(T_{\text{mix},k}(t),\, T_{\text{cmd},k}(t)\big), \quad P_{\text{chill},k}(t) = \frac{\rho_a c_{p,a} F_k(t)\,[T_{\text{mix},k}(t) - T_{\text{sup},k}(t)]_+}{\text{COP}}$$
- **Fan power:**
  $$P_{\text{fan},k}(t) = \frac{F_k(t)\,P_k(t)\,(2 - r_k(t))}{\eta_f}$$
- **Reheat coil saturation (air discharge & hydronic valve):**
  $$0 \le Q_{\text{rh},i}(t) \le \min\!\Big(\rho_a c_{p,a} f_i(t)\,[T_{\text{dis,max}} - T_{\text{sup},k}(t)]_+,\; C_{\text{hyd}}\,[T_w(t) - T_{\text{sup},k}(t)]_+\Big)$$
  where $T_{\text{dis,max}} = 308.15\text{ K}$ and $C_{\text{hyd}} = \rho_w c_{p,w} \frac{K_v \sqrt{\Delta P_{\max}}}{3600} \approx 560.8\text{ W/K}$.
- **Shared boiler tank & pump dynamics:**
  $$f_{w,i}(t) = \frac{Q_{\text{rh},i}(t)}{\rho_w c_{p,w} \max(2.0,\, T_w(t) - T_{\text{sup},k}(t))}, \quad \Delta P(t) = \text{clip}\!\left(\left(\frac{3600 \max_i f_{w,i}(t)}{0.99 K_v}\right)^2,\; \Delta P_{\min},\, \Delta P_{\max}\right)$$
  $$P_{\text{pump}}(t) = \frac{10^5\,\Delta P(t) \sum_{i=1}^V f_{w,i}(t)}{\eta_p}, \quad C_w \frac{T_w(t+1) - T_w(t)}{\Delta t} = Q_{\text{burn}}(t) - \sum_{i=1}^V Q_{\text{rh},i}(t) - UA_w [T_w(t) - T_{\text{out}}(t)]_+$$

---

## 2. Pillar 1 (H1) — Switched Hybrid Economic MPC with Anti-Phase Duty-Cycling

### 2.1 Candidate Cycle Space $\mathcal{M}_k$ per AHU
During occupied `COMFORT` mode (when remaining occupied steps $R_{\text{occ}} \ge 2$), instead of forcing $u_k = 1$ continuously with an artificial switching penalty, AHU $k$ optimizes over a discrete-continuous **Switched Cycle Family**:
$$\mathcal{M}_k = \big\{\text{OFF},\; (1, 0)\text{ [Always-ON]},\; (1, 1)\text{ [50\%]},\; (1, 2)\text{ [33\%]},\; (1, 3)\text{ [25\%]},\; (1, 5)\text{ [17\%]}\big\}$$
where each candidate $M \in \{0, 1, 2, 3, 5\}$ represents **1 ON pulse step followed by $M$ OFF coasting steps** (total cycle length $L_M = 1 + M$, clipped to $L_M \le R_{\text{occ}}$).

### 2.2 Exact Free-Drift Inversion for Pulse Target Temperatures
For a given coast horizon $M \ge 1$ and each zone $i \in \mathcal{Z}_k$, we must compute the **minimum post-pulse air temperature** $T_{a,i}^{\text{pulse}}(M) \in [T_{\text{lo},i} + m_{\text{lo},i},\; T_{\text{hi},i} - m_{\text{hi},i}]$ such that the zone's 3R3C free-drift trajectory over $M$ consecutive OFF steps ($u_k = 0$) never drops below the comfort safety floor $T_{\text{floor},i} = T_{\text{lo},i} + m_{\text{coast},i}$ (heating regime) or rises above $T_{\text{ceil},i} = T_{\text{hi},i} - m_{\text{coast},i}$ (cooling regime).

Define the linear free-drift step operator $\mathcal{F}_{\text{OFF}}$ over $M$ steps with forecasted OAT $\hat{T}_{\text{out}}(t+1..t+M)$ and causal internal gains $\hat{Q}_{\text{int}}$:
$$T_a^{\text{coast}}(t+1+M) = \mathbf{A}_M T_a(t+1) + \mathbf{b}_M\big(T_m(t+1), T_e(t+1), \hat{T}_{\text{out}}, \hat{Q}_{\text{int}}, Q_{\text{bias}}\big)$$
Because each step is implicit linear with slab coupling $\gamma_{m,i}$, the diagonal sensitivity of step-$(t+1+M)$ air temperature to post-pulse air temperature $T_{a,i}(t+1)$ is strictly positive and computable in closed form via one baseline free-drift rollout (`ta_0`) and one unit-perturbed rollout (`ta_1 = ta_0 + 1 K` on active zones):
$$s_{i,M} = \min_{s \in \{1,\dots,M\}} \frac{\partial T_{a,i}(t+1+s)}{\partial T_{a,i}(t+1)} \in (0, 1]$$
Thus, the **exact required post-pulse temperature** for heating zone $i$ is:
$$T_{a,i}^{\text{req}}(M) = \text{clip}\!\left( T_{a,i}^{\text{free}}(t+1) + \frac{\max_{s=1..M}\big[T_{\text{floor},i} - T_{a,i}^{\text{free}}(t+1+s)\big]_+}{\max(s_{i,M},\; 0.25)},\;\; T_{\text{lo},i} + m_{\text{lo},i},\;\; T_{\text{hi},i} - m_{\text{hi},i} - 0.15 \right)$$
*Key Physical Property:*
- Zones that remain naturally warm during the $M$ OFF steps (e.g., **core zones** with $U_{\text{ext}}=0$ and internal gains $+600\text{ W}$) have $\max_s [T_{\text{floor},i} - T_{a,i}^{\text{free}}(t+1+s)]_+ = 0$, so their damper stays at $d_{\min} = 0.10$ during the 1 ON step and receives **ZERO** airflow during all $M$ OFF steps — allowing them to float up to $296.9\text{ K}$ and passively conduct free heat into adjacent perimeter zones!
- If $T_{a,i}^{\text{req}}(M)$ exceeds either the upper comfort band $T_{\text{hi},i} - m_{\text{hi},i} - 0.15$ or the 1-step hydraulic/air heating capacity $T_{a,i}^{\max,\text{ON}}$ (using $Q_{\text{rh},i} \le 0.85\,Q_{\text{hyd,cap},i}$), then coast length $M$ is automatically penalized by exact comfort regret in the rollout (making infeasible long coasts self-rejecting!).

### 2.3 Exact Size-Aware Newsvendor Coast Safety Margin (Task 6 Safeguard!)
To prevent the Task 6 small-building comfort regression ($\lambda_c = 0.12 / V$ is $2.8\times$ steeper on $V=30$ than $V=85$), the coasting floor margin explicitly preserves the building-size-dependent Newsvendor quantile plus multi-step forecast error growth $\sqrt{1 + 0.35 M}$:
$$m_{\text{coast},i}(M, V) = \text{clip}\!\left( z_q(\rho_i(V)) \cdot \hat{\sigma}_{i} \cdot \sqrt{1 + 0.35 M},\;\; m_{\min}(V),\;\; 0.45\text{ K} \right)$$
where $\rho_i(V) = c_{e,i} / (0.12 / V)$ and $\hat{\sigma}_i = \max(\text{err\_ema}_i, 1.25\,\text{err\_neg\_ema}_i)$.

### 2.4 Exact Amortized Cycle Objective with Periodic Thermal-Stock Parity
For every candidate $M \in \{0, 1, 2, 3, 5\}$:
1. Solve the ON step ($s = 0$) over the analytical critical-zone pressure anchors $P_k \in \{P_{\min}, P_1(M), P_2(M), P_{\text{mid}}\}$ and exact flow-weighted $T_{\text{ret},k} = \frac{\sum f_i T_{a,i}}{\sum f_i}$, exact reheat $Q_{\text{rh},i}$, exact fan power $P_{\text{fan},k}$, exact chiller power $P_{\text{chill},k}$, and exact marginal pump power $P_{\text{pump},k}$.
2. Roll forward the exact 3R3C dynamics for $M$ consecutive OFF steps ($u_k = 0 \implies f_i = 0, Q_{\text{rh}} = 0, P_{\text{fan}} = 0, P_{\text{chill}} = 0$), accumulating any exact comfort regret $\mathcal{R}_s$ on each OFF step.
3. Evaluate the **exact periodic thermal-stock valuation** comparing the cycle-end state $(T_a(t+1+M), T_m(t+1+M))$ against the pre-step reference state $(T_a(t), T_m(t))$ (zero cross-candidate pooling!):
   $$\Psi_{\text{periodic}}(M) = c_{\text{th},k} \sum_{i \in \mathcal{Z}_k} \left[ \frac{C_{a,i}}{\Delta t} \big(T_{a,i}(t) - T_{a,i}(t+1+M)\big) + \eta_{m,i}\frac{C_{m,i}}{\Delta t} \big(T_{m,i}(t) - T_{m,i}(t+1+M)\big) \right]$$
   where $c_{\text{th},k}$ is the effective marginal heating/cooling score per Watt (including the exact $(1-r)$ outdoor-air enthalpy multiplier $\frac{T_{\text{dis,max}} - T_{\text{mix}}}{T_{\text{dis,max}} - T_a}$ in heating or $\frac{T_{\text{mix}} - 285}{\text{COP}(T_a - 285)}$ in cooling!) and $\eta_{m,i} = \frac{G_{am,i}}{G_{am,i} + U_{\text{ext},i}}(1 - e^{-t_{\text{rem}}/\tau_{m,i}})$ is the recoverable slab fraction.
4. Compute the **per-step amortized economic cost**:
   $$\bar{J}_k(M) = \frac{1}{1 + M} \left[ J_{\text{ON},k}(M) + \sum_{s=1}^{M} \mathcal{R}_{\text{OFF},k}(s) + \Psi_{\text{periodic}}(M) \right]$$
5. **Strict Dominance & Anti-Chatter Hysteresis:**
   - Select switched cycle $M^* \ge 1$ over Always-ON ($M = 0$) **only if**:
     $$\bar{J}_k(M^*) < (1 - \epsilon_{\text{sw}}) \bar{J}_k(0) \qquad (\epsilon_{\text{sw}} = 0.015,\text{ i.e., at least 1.5\% verified cycle gain})$$
   - Remove V13's artificial `switch_pen = 5e-5` whenever operating in switched coast/pulse mode.
   - **Closed-Loop Coast Execution & Instant Abort:** When an AHU enters an OFF coast of remaining length $r_{\text{coast}} \in [1, M^*]$, at EVERY subsequent 5-minute step it recomputes `ta_free` from live measured `t_meas`:
     - If $\forall i \in \mathcal{Z}_k:\; T_{a,i}^{\text{free}}(t+1) \in [T_{\text{lo},i} + m_{\text{lo},i},\; T_{\text{hi},i} - m_{\text{hi},i}]$, it stays `OFF` ($u_k = 0$, saving 100% OA + fan!).
     - If **any** zone approaches its boundary ($T_{a,i}^{\text{free}}(t+1) < T_{\text{lo},i} + m_{\text{lo},i}$ or $> T_{\text{hi},i} - m_{\text{hi},i}$), coast **immediately aborts** and fires the next ON pulse!

### 2.5 Anti-Phase Multi-AHU Staggering (Hydronic Peak Flattening)
When multiple AHUs $k \in \mathcal{K}_{\text{sw}}$ choose switched duty-cycling ($M_k^* \ge 1$) simultaneously, synchronizing their ON steps would spike total boiler flow $\sum_i f_{w,i}$ and pump pressure $\Delta P \propto (\max_i f_{w,i})^2$.
We enforce **causal anti-phase staggering**:
- Maintain a lightweight phase counter per AHU. When AHU $k$ is ready to fire an ON pulse AND has at least 1 step of safe coasting headroom ($\forall i \in \mathcal{Z}_k:\; T_{a,i}^{\text{free}}(t+1) \ge T_{\text{lo},i} + m_{\text{lo},i}$), if more than $\lceil |\mathcal{K}_{\text{sw}}| / 2 \rceil$ AHUs are already scheduled ON at step $t$, AHU $k$ defers its ON pulse by 1 step (`u_k(t) = 0`), naturally locking AHUs into anti-phase (`101010...` vs `010101...`) with zero communication overhead and zero comfort risk!

---

## 3. Pillar 2 (H2) — Exact 3R3C Backward-Reachability & Pontryagin Bang-Bang Preheat

### 3.1 Extended Weekend/Night Free-Drift Pooled Material Identification (Enabler for H2)
Before the first Monday cold start (`Sun 06:00 -> Mon 04:00`), the building spends 18–22 hours in zero-HVAC free drift. V13 only uses steps `0..12` (1 hour) to estimate `u_ext`. We extend this into a **building-wide pooled 2-parameter free-drift estimator** $(\alpha_U, \alpha_C)$ multiplying the geometric priors $(U_{\text{ext},i}^{(0)}, C_{m,i}^{(0)})$ across all exposed zones using all zero-HVAC steps up to `step 200` (2 scalar degrees of freedom fitted to $200 \times V \approx 7{,}800–17{,}000$ observations — strongly identifiable!):
$$(\hat{\alpha}_U, \hat{\alpha}_C) = \arg\min_{\alpha_U \in [0.4, 2.5],\; \alpha_C \in [0.3, 2.5]} \sum_{s \in \mathcal{S}_{\text{FD}}} \sum_{i : A_{\text{ext},i}>0} \big(T_{a,i}^{\text{meas}}(s) - \hat{T}_{a,i}(s;\, \alpha_U, \alpha_C)\big)^2 + \lambda_{\text{reg}}\big((\log\alpha_U)^2 + (\log\alpha_C)^2\big)$$
solved on a tiny 15-point coarse-to-fine 2D grid (`< 2 ms`, run once every 24 steps during idle free-drift!). This immediately distinguishes `curtain_wall` (`U=2.08, ρ_m=11`) from `heavy_masonry` (`U=1.18, ρ_m=36`) **before Monday morning arrives**.

### 3.2 Exact Coupled 3R3C + Hydraulic-Coil Forward-Reachability Test
During pre-morning hours (`00:00 <= hour < morning_start_hour` on weekdays, or `Sun >= 22:00`, with $N_{\text{rem}} = \lceil (\text{morning\_start\_hour} - \text{hour}) \times 12 \rceil \le 72$ steps to `06:00`), we replace V13's `thaw_v9` (`thaw_tau=240`, `cold_def>16`, `thaw_p=250`) and `PRE_MAX_WINDOW_MIN=75` with ONE exact physical test per AHU $k$:

1. **Wait-1-Step Free Drift:** Advance AHU $k$'s 3R3C state $(T_a, T_m, T_e)$ by 1 step with $u_k(t) = 0$ (and boiler tank $T_w$ either idling or pre-ramping).
2. **Full-Capacity Sprint Rollout ($s = 1, \dots, N_{\text{rem}} - 1$):** From $t+1$ to `06:00`, simulate maximum feasible heating for every cold zone $i \in \mathcal{Z}_k$ under:
   - Exact boiler tank ramp: $T_w(s+1) = \min\!\big(T_{w,\max},\; T_w(s) + 2.5\text{ K}\big)$ (instant $T_{w,\max}$ if ASHP),
   - Exact AHU mixed air: $T_{\text{mix},k}(s) = 0.70 \bar{T}_{a,k}(s) + 0.30 \hat{T}_{\text{out}}(s)$,
   - Exact hydraulic-limited & discharge-limited coil power:
     $$Q_{i,\text{cap}}(s) = \min\!\Big( \rho_a c_{p,a} f_{i,\text{sprint}} [308.15 - T_{\text{mix},k}(s)]_+,\;\; 0.90\,C_{\text{hyd}} [T_w(s) - T_{\text{mix},k}(s)]_+ \Big)$$
     with $f_{i,\text{sprint}}$ computed at the exact hydraulic-matching static pressure $P_{\text{sprint},k} = \min(P_{\max},\; P_{\text{design}} (f_{\text{hyd}} / f_{\max})^2)$ (typically `650–900 Pa`, NOT artificially capped at `250 Pa`!), and stopped once $T_{a,i}(s) \ge T_{\text{lo},i} + m_{\text{pre},i}$.
3. **Exact Pontryagin Wakeup Law:**
   - Let $\mathcal{B}_k = \{ i \in \mathcal{Z}_k : T_{a,i}^{\text{wait}}(t_f) < T_{\text{lo},i} + m_{\text{pre},i} \}$ be the set of **reachability-critical zones** that would miss `06:00` comfort if AHU $k$ waited one more step.
   - **If $\mathcal{B}_k = \emptyset$:** AHU $k$ stays **OFF** (`PRE_WAIT`) — zero preheat gas, zero parasitic OA!
   - **If $\mathcal{B}_k \neq \emptyset$:** AHU $k$ switches to **`PRE_SPRINT`**, heating **ONLY zones in $\mathcal{B}_k$** at $T_{\text{dis}} = 308.15\text{ K}$ and optimal hydraulic pressure $P_{\text{sprint},k}$ (while non-critical zones in $\mathcal{Z}_k \setminus \mathcal{B}_k$ stay at $d_{\min}$ with `reheat = 0`).
4. **Just-in-Time Boiler Tank Prewarm:**
   - Compute $N_{\text{req},k}$ = exact minimum sprint steps needed by AHU $k$ assuming hot water $T_{w,\max}$.
   - Let $N_{\text{blr}} = \lceil (T_{w,\max} - T_w(t)) / 2.5 \rceil$ be the exact steps needed to warm the boiler tank.
   - Start warming the boiler tank (`hws_run = 0, water_sp = T_w_max`) when $N_{\text{rem}} \le \max_k N_{\text{req},k} + N_{\text{blr}} + 2$ — guaranteeing $T_w = 350\text{ K}$ right when the first bottleneck AHU wakes up, with zero hours of unnecessary tank standing loss!

---

## 4. Compatibility, Causality & Safety Guarantees

| Competition / Physics Requirement | Mathematical Guarantee in `SHE-MPC` |
|---|---|
| **Zero Data Leakage / Pure Physics** | Zero learned weights, zero offline datasets, zero building/weather IDs. All parameters from `building_meta_data`, `obs`, and physical laws. |
| **Strict Causality** | Uses only past/current `obs`, `hod`/`dow` from `obs`, and causal diurnal OAT persistence/trend forecast. |
| **Variable $(K, V)$ Scale-Free** | Every array and operator is indexed dynamically by `ahu_zone_assignments` and `zone_action_indices`; coast safety margin $m_{\text{coast}}(V)$ scales explicitly with $\lambda_c = 0.12/V$. |
| **Zero Regression on Hot Climates** | In Phoenix/Singapore, $\bar{J}_k(M \ge 1) > \bar{J}_k(0)$ automatically selects Always-ON `(1, 0)` (reproducing V13 behavior); reachability preheat never triggers when $T_a > T_{\text{lo}}$. |
| **Exact Zero-Flag Parity with V13** | Both pillars gated behind clean flags (`she_duty_cycle=0/1`, `she_reach_preheat=0/1`), giving exact `0.0` bit-for-bit parity with `v_13_physics` when both flags are `0`. |
| **Real-Time Kaggle Budget** | `~10–18 ms/step` (`< 160 s` per 8,640-step episode on 1 CPU core), `< 500 MB` RAM, pure NumPy standalone file with `SmartBuildingsInferenceServer`. |
