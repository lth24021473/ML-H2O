# TASK 17 — Implementation Plan (`IMPLEMENTATION_PLAN.md`)

> **Trạng thái:** **DESIGN ONLY (Chưa triển khai code).** Tài liệu này thiết kế đầy đủ kiến trúc, pseudocode, danh sách file dự kiến, ngân sách tài nguyên và cơ chế checkpoint/resume cho giai đoạn Implementation (Task 18) sau khi người dùng phê duyệt.
> **Mục tiêu:** Triển khai **Switched Hybrid Economic MPC (`SHE-MPC`)** kết hợp **Pillar 1 (H1: Anti-Phase Synchronized AHU ON/OFF Duty-Cycling)** và **Pillar 2 (H2: Exact 3R3C Forward-Reachability & Pontryagin Bang-Bang Preheat với Extended Free-Drift Pooled Thermal ID)** trên một file submission Physics thuần túy độc lập, giữ nguyên 100% byte-for-byte `v_13_physics.py` và mọi baseline đã khóa.

---

## 1. Kiến trúc thuật toán tổng thể (`SHE-MPC` / Dự kiến `v_14_physics.py`)

### 1.1 Nguyên tắc thiết kế cốt lõi
1. **Zero Regression & Exact Parity Switch:** Mọi cấu phần mới được điều khiển qua 4 cờ nhị phân rõ ràng trong bộ tham số khởi tạo / biến môi trường kiểm thử (`SHE_TUNE`):
   - `she_duty_cycle` (`0/1`): Bật/tắt Pillar 1 (Switched Cycle Optimizer $M \in \{0, 1, 2, 3, 5\}$ + Closed-Loop Coast Abort).
   - `she_antiphase` (`0/1`): Bật/tắt Anti-Phase Multi-AHU Staggering (chỉ hoạt động khi `she_duty_cycle=1` và $K \ge 2$).
   - `she_reach_preheat` (`0/1`): Bật/tắt Pillar 2 (3R3C + Hydraulic Forward-Reachability `PRE_SPRINT` + Just-in-Time Boiler Prewarm).
   - `she_pooled_fd_id` (`0/1`): Bật/tắt Extended Weekend/Night Free-Drift Pooled Material Identification $(\alpha_U, \alpha_C)$.
   - **Cam kết bắt buộc:** Khi `(she_duty_cycle, she_antiphase, she_reach_preheat, she_pooled_fd_id) = (0, 0, 0, 0)`, bộ điều khiển **tái tạo chính xác tuyệt đối (`0.0` diff)** mọi hành động của `v_13_physics.py` trên mọi tòa nhà.
2. **Scale-Free & Pure NumPy:** Hoàn toàn không hardcode số lượng AHU $K$ hay số zone $V$, không phụ thuộc PyTorch/SciPy/sklearn tại inference (chỉ dùng `numpy` + Python stdlib), đóng gói 1 file duy nhất tương thích trực tiếp `SmartBuildingsInferenceServer` trên Kaggle.
3. **Zero Leakage & Strict Causality:** Chỉ sử dụng `building_meta_data`, `action_spec` và chuỗi `obs` từ quá khứ đến hiện tại; thời gian (`hod`, `dow`) lấy trực tiếp từ `obs` simulator.

### 1.2 Sơ đồ luồng xử lý mỗi bước 5 phút (`get_action(obs)`)

```text
obs(t) [T_meas(t-1), T_out(t), T_w(t), N_obs(t), hod(t), dow(t)]
  │
  ▼
[Stage 1] Causal State Estimation & Identification (Kế thừa lõi 3R3C + RLS của V13)
  ├─ 1a. Sensor-lag alignment (t-2 → t-1), Kalman/RLS update (T_a, T_m, T_e, Q_bias)
  ├─ 1b. Propagate action(t-1) → (T_a(t), T_m(t), T_e(t)) với causal_internal_gains=1
  └─ 1c. [MỚI - Pillar 2 Enabler] Nếu chuỗi idle free-drift (u_k=0 ∀k, step <= 200):
         Cập nhật Pooled 2-Param Free-Drift ID (α_U, α_C) mỗi 24 bước (< 2 ms)
  │
  ▼
[Stage 2] Mode Classification (COMFORT vs PRE vs IDLE)
  ├─ Xác định t_rem (bước còn lại trong ca COMFORT) và N_rem (bước tới 06:00 sáng)
  └─ Tính dải nhiệt độ [T_lo, T_hi], giá điện/gas/carbon (w_e, w_g), dự báo OAT nhân quả
  │
  ▼
[Stage 3] Regime Dispatch (Hoán đổi 2 trụ cột mới)
  ├─ NHÁNH A — PRE-MORNING (00:00..morning_start hoặc Sun >= 22:00, N_rem <= 72):
  │    └─ [MỚI - Pillar 2] _plan_reachability_preheat():
  │         • Kiểm tra Wait-1-Step + Full-Capacity 3R3C/Hydraulic Sprint Rollout cho từng AHU k
  │         • Xác định tập zone nút thắt B_k và N_req,k
  │         • AHU có B_k = ∅ → PRE_WAIT (u_k = 0); có B_k ≠ ∅ → PRE_SPRINT (chỉ sưởi B_k ở P_sprint,k)
  │         • Boiler Tank: Just-in-Time prewarm khi N_rem <= max_k(N_req,k) + N_blr + 2
  │
  ├─ NHÁNH B — COMFORT (occupied, R_occ >= 2):
  │    └─ [MỚI - Pillar 1] _optimize_ahu_switched(k) cho từng AHU k = 1..K:
  │         • Kiểm tra trạng thái coast đang chạy (r_coast[k] > 0):
  │             - Nếu mọi zone i ∈ Z_k giữ T_a^free(t+1) ∈ [T_lo + m_lo, T_hi - m_hi] → duy trì OFF
  │             - Nếu bất kỳ zone nào chạm biên an toàn → ABORT COAST ngay lập tức!
  │         • Tối ưu trên tập chu kỳ M ∈ {0 (Always-ON), 1 (50%), 2 (33%), 3 (25%), 5 (17%)} + OFF:
  │             - Nghịch đảo free-drift 3R3C chính xác ra T_a^req(M) với biên m_coast(M, V) tỷ lệ theo V
  │             - Giải bước ON (s=0) với T_ret trọng số lưu lượng chính xác + rollout M bước OFF
  │             - Chấm điểm khấu hao trung bình J_bar(M) kèm định giá tồn kho tuần hoàn Ψ_periodic(M)
  │             - Chỉ chọn M* >= 1 khi J_bar(M*) < (1 - 0.015) * J_bar(0) (hysteresis chống nhiễu)
  │         • [MỚI - Pillar 1] _coordinate_antiphase_pulses():
  │             - Khi > ceil(|K_sw|/2) AHU switched cùng muốn bật ON ở bước t và có AHU còn headroom
  │               an toàn thêm 1 bước OFF → trễ pha AHU đó 1 bước để làm phẳng phụ tải boiler/bơm.
  │
  └─ NHÁNH C — IDLE / UNOCCUPIED / END-OF-DAY (R_occ < 2):
       └─ Giữ nguyên logic OFF / chống đóng băng của V13.
  │
  ▼
[Stage 4] Shared Hydronic Plant Dispatch & Action Validation
  ├─ Tính f_w,i thực tế từ Q_rh,i của mọi AHU đang ON → suy ra ΔP tối ưu và T_w_sp
  ├─ Áp dụng Just-in-Time boiler prewarm (nếu đang ở PRE)
  └─ Mã hóa ra (continuous_action float32 [-1, 1], discrete_action int32 {0, 1}), kiểm tra NaN/Inf.
```

---

## 2. Pseudocode chi tiết các thuật toán lõi

### 2.1 Extended Weekend/Night Free-Drift Pooled Thermal ID (`_update_pooled_free_drift_id`)

```python
def _update_pooled_free_drift_id(self, t_meas, oat_k):
    """
    Chỉ chạy khi toàn bộ tòa nhà ở trạng thái free-drift hoàn toàn (u_k == 0 ∀k)
    và step <= 200 (trước sáng Thứ Hai đầu tiên).
    Fit đúng 2 tham số toàn cục (alpha_U, alpha_C) cho toàn bộ perimeter zones.
    """
    if not self.she_pooled_fd_id or self.step_idx > 200:
        return
    if self.prev_any_hvac_on:
        return  # Bỏ qua bước có HVAC kích thích để tránh nhầm lẫn với Q_rh / lưu lượng gió

    # Lưu bản ghi gọn nhẹ (T_meas_perim, oat_k, q_int_perim) vào ring buffer
    self.fd_buffer.append((t_meas[self.perim_idx].copy(), float(oat_k), self.q_int_perim.copy()))

    # Chỉ giải lại mỗi 24 bước (2 giờ) và khi có ít nhất 24 mẫu (2 giờ) với biên độ OAT/T đủ lớn
    if len(self.fd_buffer) < 24 or (len(self.fd_buffer) % 24 != 0):
        return
    if abs(self.fd_buffer[-1][0].mean() - self.fd_buffer[0][0].mean()) < 0.35:
        return  # Không đủ tín hiệu trôi nhiệt để nhận dạng

    # Lưới thô-đến-tinh 2D (3x3 thô + 3x3 tinh quanh nghiệm tốt nhất = 18 lần rollout vectorized)
    # Mỗi rollout chạy trên mảng 1D [N_perim] qua L <= 200 bước (~0.08 ms/rollout bằng NumPy)
    def eval_loss(alpha_u, alpha_c):
        u_vec = self.u_ext_prior[self.perim_idx] * alpha_u
        cm_vec = self.cm_prior[self.perim_idx] * alpha_c
        ce_vec = self.ce_prior[self.perim_idx] * alpha_c  # Tường ngoài & khối nhiệt cùng tỷ lệ vật liệu
        ta, tm, te = self._init_fd_states(self.fd_buffer[0][0], self.fd_buffer[0][1])
        sse = 0.0
        for s in range(1, len(self.fd_buffer)):
            t_obs, oat_s, q_int_s = self.fd_buffer[s]
            ta, tm, te = self._step_3r3c_free_drift_vec(ta, tm, te, oat_s, q_int_s, u_vec, cm_vec, ce_vec)
            diff = ta - t_obs
            sse += float(np.dot(diff, diff))
        reg = 0.05 * len(self.fd_buffer) * len(self.perim_idx) * (math.log(alpha_u)**2 + math.log(alpha_c)**2)
        return sse + reg

    best_u, best_c, best_loss = self.alpha_u, self.alpha_c, eval_loss(self.alpha_u, self.alpha_c)
    for au in (0.55, 0.80, 1.00, 1.35, 1.85):
        for ac in (0.45, 0.75, 1.00, 1.40, 1.95):
            val = eval_loss(au, ac)
            if val < best_loss:
                best_u, best_c, best_loss = au, ac, val
    # Tinh chỉnh cục bộ bước ±15%
    for du in (-0.15, 0.0, 0.15):
        for dc in (-0.15, 0.0, 0.15):
            au = float(np.clip(best_u * (1.0 + du), 0.40, 2.50))
            ac = float(np.clip(best_c * (1.0 + dc), 0.30, 2.50))
            val = eval_loss(au, ac)
            if val < best_loss:
                best_u, best_c, best_loss = au, ac, val

    # Áp dụng nếu cải thiện MSE >= 5% so với prior (1.0, 1.0)
    if best_loss < 0.95 * eval_loss(1.0, 1.0):
        self.alpha_u, self.alpha_c = best_u, best_c
        self._apply_pooled_priors_safely(best_u, best_c)
```

---

### 2.2 Pillar 2 — 3R3C Forward-Reachability & Pontryagin Bang-Bang Preheat (`_plan_reachability_preheat`)

```python
def _plan_reachability_preheat(self, N_rem, T_w_obs, oat_forecast, band_lo):
    """
    Thay thế thaw_v9 + PRE_MAX_WINDOW_MIN bằng phép kiểm tra đạt tới (forward reachability)
    chính xác cho từng AHU k trong tối đa N_rem <= 72 bước trước 06:00.
    Trả về:
      - pre_plan[k]: {"mode": "PRE_WAIT" | "PRE_SPRINT", "bottleneck_mask": bool[|Z_k|],
                      "P_sprint": float, "N_req": int}
      - need_boiler_prewarm: bool (Just-in-Time tank prewarm)
    """
    C_HYD = 560.8  # W/K (rho_w * cp_w * Kv * sqrt(dP_max) / 3600)
    T_DIS_MAX = 308.15
    T_W_MAX = self.t_w_max  # 350.0 K (boiler) hoặc 330.0 K (ASHP)
    ramp_per_step = 40.0 if self.is_ashp else 2.5

    def simulate_sprint(k, ta0, tm0, te0, tw0, start_step, n_steps):
        """Rollout tối đa công suất sưởi có giới hạn thủy lực & xả khí từ start_step đến N_rem."""
        z_idx = self.ahu_zones[k]
        ta, tm, te = ta0[z_idx].copy(), tm0[z_idx].copy(), te0[z_idx].copy()
        tw = float(tw0)
        # Mục tiêu preheat có biên an toàn tỷ lệ theo quy mô tòa nhà V
        m_pre = self._preheat_safety_margin(z_idx)  # ~0.18..0.35 K (dày hơn trên tòa nhà nhỏ V=30)
        target = band_lo + m_pre
        reached_steps = np.zeros(len(z_idx), dtype=np.int32)

        for s in range(n_steps):
            oat_s = oat_forecast[min(start_step + s, len(oat_forecast) - 1)]
            tw = min(T_W_MAX, tw + ramp_per_step)
            cold_mask = ta < target
            if not np.any(cold_mask):
                break
            # Tính áp suất tĩnh khớp công suất thủy lực cho các zone lạnh (không kẹt ở 250 Pa!)
            t_ret = float(np.mean(ta))
            t_mix = 0.70 * t_ret + 0.30 * oat_s
            q_hyd_cap = 0.90 * C_HYD * max(0.0, tw - t_mix)
            # Lưu lượng gió cần thiết để xả hết công suất thủy lực ở T_dis = 308.15 K
            f_req = q_hyd_cap / max(1.0, RHO_CP_AIR * max(1.0, T_DIS_MAX - t_mix))
            p_req = self.p_design * (f_req / np.maximum(self.f_max[z_idx], 1e-3)) ** 2
            P_sprint = float(np.clip(np.max(p_req[cold_mask]), self.p_min, 1200.0))

            # Tính lưu lượng khả thi (có giới hạn tổng lưu lượng AHU F_k,max)
            d = np.where(cold_mask, 1.0, 0.10)
            f = self._compute_ahu_flows(k, d, P_sprint)
            t_ret_f = float(np.dot(f, ta) / max(float(np.sum(f)), 1e-6))
            t_mix_f = 0.70 * t_ret_f + 0.30 * oat_s
            t_sup = min(t_mix_f, self.t_cmd_max)

            q_air_cap = RHO_CP_AIR * f * max(0.0, T_DIS_MAX - t_sup)
            q_cap = np.minimum(q_air_cap, 0.90 * C_HYD * max(0.0, tw - t_sup))
            # Chỉ cấp nhiệt đủ để tới target (không overshoot lãng phí)
            q_need = np.where(cold_mask, self._heat_to_target(z_idx, ta, tm, te, f, t_sup, oat_s, target), 0.0)
            q_rh = np.clip(q_need, 0.0, q_cap)

            ta, tm, te = self._step_3r3c_ahu_vec(z_idx, ta, tm, te, f, t_sup, q_rh, oat_s, eco_mode=True)
            reached_steps += cold_mask.astype(np.int32)

        return ta, target, int(np.max(reached_steps)) if len(reached_steps) else 0

    pre_plan = {}
    max_n_req = 0
    for k in range(self.K):
        z_idx = self.ahu_zones[k]
        # 1) Bước thử chờ thêm 1 bước OFF (Wait-1-Step Free Drift)
        ta1, tm1, te1 = self._step_3r3c_off_full(self.ta, self.tm, self.te, oat_forecast[0], eco_mode=True)
        # Giả sử bồn boiler tự nguội nhẹ 1 bước nếu chưa prewarm
        tw1 = max(295.0, T_w_obs - 0.15)
        ta_wait_end, target, _ = simulate_sprint(k, ta1, tm1, te1, tw1, start_step=1, n_steps=max(0, N_rem - 1))

        # 2) Tập zone nút thắt không thể kịp 06:00 nếu chờ thêm 1 bước
        bottleneck_mask = ta_wait_end < target

        # 3) Tính N_req,k giả sử đã có nước nóng T_W_MAX để lập lịch Boiler Just-in-Time
        _, _, n_req_hot = simulate_sprint(k, self.ta, self.tm, self.te, T_W_MAX, start_step=0, n_steps=N_rem)
        max_n_req = max(max_n_req, n_req_hot)

        if np.any(bottleneck_mask):
            # Chọn P_sprint tức thời chỉ cho tập bottleneck B_k (các zone còn lại giữ d_min, rh=0)
            P_now = self._solve_sprint_pressure(k, bottleneck_mask, T_w_obs, oat_forecast[0])
            pre_plan[k] = {
                "mode": "PRE_SPRINT",
                "bottleneck_mask": bottleneck_mask,
                "P_sprint": P_now,
                "N_req": n_req_hot,
            }
        else:
            pre_plan[k] = {
                "mode": "PRE_WAIT",
                "bottleneck_mask": bottleneck_mask,
                "P_sprint": self.p_min,
                "N_req": n_req_hot,
            }

    # 4) Just-in-Time Boiler Tank Prewarm (chỉ khi boiler thật sự cần đun nước trước khi AHU thức dậy)
    n_blr = int(math.ceil(max(0.0, T_W_MAX - T_w_obs) / ramp_per_step)) if not self.is_ashp else 0
    need_boiler_prewarm = (max_n_req > 0) and (N_rem <= max_n_req + n_blr + 2)
    return pre_plan, need_boiler_prewarm
```

---

### 2.3 Pillar 1 — Switched Hybrid Economic MPC (`_optimize_ahu_switched`) & Closed-Loop Coast Abort

```python
def _optimize_ahu_switched(self, k, R_occ, T_w_obs, oat_forecast, w_e, w_g, band_lo, band_hi):
    """
    Tối ưu chu kỳ bật/tắt tuần hoàn M ∈ {0, 1, 2, 3, 5} + OFF cho AHU k trong chế độ COMFORT.
    - Nếu chế độ làm lạnh nóng cực đoan (phoenix/singapore) không có zone lạnh ở d_min:
      J_bar(M>=1) tự động lớn hơn J_bar(0) do mất khả năng giữ band_hi → tự chọn M=0 (neutral 0%).
    - Nếu ở chế độ sưởi lạnh / chuyển mùa có lõi ấm ở d_min:
      M >= 1 loại bỏ M/(1+M) chi phí OA lạnh + điện quạt mà vẫn giữ 100% comfort.
    """
    z_idx = self.ahu_zones[k]
    m_lo, m_hi = self._newsvendor_margins_v_scaled(z_idx)

    # --- Bước 0: Kiểm tra Coast đang hoạt động (Closed-Loop Instant Abort!) ---
    ta_free_1, tm_free_1, te_free_1 = self._step_3r3c_off_ahu(z_idx, self.ta, self.tm, self.te, oat_forecast[0])
    safe_off_1 = np.all((ta_free_1 >= band_lo + m_lo) & (ta_free_1 <= band_hi - m_hi))

    if self.coast_rem[k] > 0:
        if safe_off_1:
            self.coast_rem[k] -= 1
            return self._build_off_action(k, safe_off_1=True, switched_active=True)
        else:
            # Bất kỳ zone nào tiến sát biên comfort → hủy coast ngay lập tức!
            self.coast_rem[k] = 0

    # --- Bước 1: Giải ứng viên chuẩn Always-ON (M = 0) & Full-OFF bằng lõi EMPC của V13 ---
    cand_off = self._eval_pure_off_v13(k, ta_free_1, tm_free_1, te_free_1, oat_forecast, w_e, w_g)
    cand_m0  = self._eval_always_on_v13(k, T_w_obs, oat_forecast, w_e, w_g)  # J_bar(0) không switch_pen nhân tạo

    # Nếu không bật cờ Pillar 1, hoặc sắp hết ca (R_occ < 2), trả về đúng kết quả V13
    if (not self.she_duty_cycle) or (R_occ < 2):
        return self._select_v13_standard(cand_off, cand_m0)

    # Nếu nhánh pure-OFF đã thắng mạnh Always-ON (ví dụ mọi zone đang thoải mái ở chuyển mùa)
    if safe_off_1 and cand_off["j_bar"] <= cand_m0["j_bar"]:
        return cand_off

    # --- Bước 2: Đánh giá họ chu kỳ Switched M ∈ {1, 2, 3, 5} (giới hạn M <= R_occ - 1) ---
    # Tính trước chuỗi free-drift cơ sở & độ nhạy đường chéo s_{i,M} cho M_max = min(5, R_occ - 1)
    M_max = min(5, R_occ - 1)
    free_traj_0 = self._rollout_free_drift_ahu(z_idx, self.ta, self.tm, self.te, oat_forecast, M_max + 1)
    free_traj_1 = self._rollout_free_drift_ahu(z_idx, self.ta + 1.0, self.tm, self.te, oat_forecast, M_max + 1)
    # Độ nhạy s_{i,s} = dT_a,i(t+1+s) / dT_a,i(t+1)
    sens = np.clip(free_traj_1[1:] - free_traj_0[1:], 0.25, 1.0)  # shape [M_max, |Z_k|]

    best_sw = None
    for M in (1, 2, 3, 5):
        if M > M_max:
            continue
        # Biên an toàn tăng theo sqrt(1 + 0.35*M) và theo quy mô tòa nhà V (ngăn lỗi Task 6!)
        m_coast = self._coast_margin_v_scaled(z_idx, M)
        t_floor = band_lo + m_coast
        t_ceil  = band_hi - m_coast

        # Nghịch đảo free-drift chính xác ra nhiệt độ đích sau bước ON (s=0)
        # Sưởi: chỉ nâng zone sẽ tụt dưới t_floor trong M bước OFF; core zone giữ nguyên (d_min)!
        max_cold_def = np.max(np.maximum(0.0, t_floor - free_traj_0[1:M+1]), axis=0)
        min_sens_M   = np.min(sens[:M], axis=0)
        t_req_heat   = np.clip(free_traj_0[0] + max_cold_def / min_sens_M, band_lo + m_lo, band_hi - m_hi - 0.15)

        # Làm lạnh: tương tự cho các zone sẽ vượt quá t_ceil trong M bước OFF
        max_hot_exc  = np.max(np.maximum(0.0, free_traj_0[1:M+1] - t_ceil), axis=0)
        t_req_cool   = np.clip(free_traj_0[0] - max_hot_exc / min_sens_M, band_lo + m_lo + 0.15, band_hi - m_hi)

        # Chọn mục tiêu theo tải chiếm ưu thế của từng zone (không xung đột sưởi/lạnh cùng zone)
        t_req = np.where(max_cold_def > max_hot_exc, t_req_heat, t_req_cool)

        # Giải bước ON (s=0) trên các neo áp suất tĩnh (P_min, P_crit1, P_crit2, P_mid)
        # với T_ret trọng số lưu lượng chính xác & reheat giới hạn 0.85 * Q_hyd_cap
        on_sol = self._solve_pulse_on_step(k, t_req, T_w_obs, oat_forecast[0], w_e, w_g, band_lo, band_hi)

        # Rollout chính xác M bước OFF (u_k = 0) từ trạng thái sau bước ON
        ta_c, tm_c, te_c = on_sol["ta_next"], on_sol["tm_next"], on_sol["te_next"]
        r_off_sum = 0.0
        for s in range(1, M + 1):
            ta_c, tm_c, te_c = self._step_3r3c_off_ahu_local(z_idx, ta_c, tm_c, te_c, oat_forecast[s])
            r_off_sum += self._exact_comfort_regret(ta_c, band_lo, band_hi)

        # Định giá tồn kho nhiệt tuần hoàn Ψ_periodic(M) so với đầu chu kỳ (T_a(t), T_m(t))
        # (chống tuyệt đối hiện tượng rút nhiệt cuối kỳ!)
        psi_periodic = self._periodic_thermal_stock_cost(
            z_idx, self.ta[z_idx], self.tm[z_idx], ta_c, tm_c, oat_forecast[0], w_e, w_g, R_occ
        )

        j_bar_M = (on_sol["j_step_on"] + r_off_sum + psi_periodic) / float(1 + M)
        if best_sw is None or j_bar_M < best_sw["j_bar"]:
            best_sw = {
                "M": M,
                "j_bar": j_bar_M,
                "action": on_sol["action"],
                "safe_off_1": safe_off_1,
                "switched_active": True,
            }

    # --- Bước 3: Điều kiện thắng nghiêm ngặt (Hysteresis >= 1.5% cải thiện chu kỳ) ---
    if best_sw is not None and best_sw["j_bar"] < (1.0 - 0.015) * cand_m0["j_bar"]:
        self.coast_rem[k] = best_sw["M"]  # Sau bước ON này, vào chu kỳ coast M bước (có instant abort)
        return best_sw

    self.coast_rem[k] = 0
    return cand_m0
```

---

### 2.4 Anti-Phase Multi-AHU Staggering Coordinator (`_coordinate_antiphase_pulses`)

```python
def _coordinate_antiphase_pulses(self, ahu_decisions):
    """
    Làm phẳng đỉnh tải boiler & bơm khi nhiều AHU cùng chọn chu kỳ bật/tắt (M >= 1).
    Chỉ trễ pha 1 bước đối với các AHU:
      (1) Đang ở chế độ switched (M >= 1) và đang muốn bật ON ở bước t,
      (2) Còn headroom an toàn tuyệt đối để chờ thêm 1 bước OFF (safe_off_1 == True),
      (3) Số AHU switched đang muốn bật ON vượt quá ngưỡng ceil(|K_sw| / 2).
    Đảm bảo 0 rủi ro comfort vì chỉ trễ các AHU đã được chứng minh an toàn 100% ở bước t+1.
    """
    if not self.she_antiphase or self.K < 2:
        return ahu_decisions

    sw_on = [k for k, d in enumerate(ahu_decisions) if d.get("switched_active") and d["u_k"] == 1]
    sw_all = [k for k, d in enumerate(ahu_decisions) if d.get("switched_active") or self.coast_rem[k] > 0]
    max_simultaneous = max(1, (len(sw_all) + 1) // 2)

    if len(sw_on) <= max_simultaneous:
        return ahu_decisions

    # Sắp xếp các AHU switched đang bật theo biên an toàn free-drift giảm dần (dư địa lớn nhất trễ trước)
    deferrable = [k for k in sw_on if ahu_decisions[k].get("safe_off_1", False)]
    deferrable.sort(key=lambda k: ahu_decisions[k]["min_free_margin"], reverse=True)

    n_defer = len(sw_on) - max_simultaneous
    for k in deferrable[:n_defer]:
        ahu_decisions[k] = self._build_off_action(k, safe_off_1=True, switched_active=True)
        # Đặt lại coast_rem[k] = 0 để bước t+1 nó tự đánh giá và bật xung ON ngay khi tới lượt
        self.coast_rem[k] = 0

    return ahu_decisions
```

---

## 3. Danh sách File dự kiến trong Giai đoạn Triển khai (Task 18 — CHƯA TẠO TRONG TASK 17)

| File / Thành phần | Hành động (Task 18) | Mục đích & Ràng buộc |
|---|---|---|
| `submissions/physics/adaptive_empc/v_13_physics.py` | **KHÔNG SỬA (FROZEN)** | Giữ nguyên byte-for-byte làm đối chứng chuẩn (`Kaggle Public 0.00941`). |
| `submissions/physics/adaptive_empc/v_14_physics.py` | **TẠO MỚI** | File submission tự chứa (`SHE-MPC`), thuần NumPy, 4 cờ ablation độc lập (`SHE_TUNE`), parity `0.0` với V13 khi tất cả cờ `= 0`. Chỉ lưu vào `submissions/` sau khi qua Stage 1 training gate; trong quá trình thử nghiệm sơ bộ có thể đặt tạm trong `results/` hoặc `ml_rl/eval/`. |
| `ml_rl/tests/test_v14_she_mpc.py` | **TẠO MỚI** | Kiểm thử đơn vị: `0.0` parity với V13, nghịch đảo free-drift 3R3C, biên $V$-scaled Newsvendor, instant coast abort, anti-phase staggering, 3R3C reachability preheat, pooled free-drift ID, variable $(K, V)$ & permutation invariance, action bounds/dtype/NaN, và mock `SmartBuildingsInferenceServer` (`python -I`). |
| `ml_rl/eval/task18_she_mpc_screen.py` | **TẠO MỚI** | Runner sàng lọc ghép cặp có checkpoint + `--resume`, đo đầy đủ `C/E/G`, thiết bị (fan/chiller/pump/boiler), thời gian inference (mean/p95/max), Peak RSS và chênh lệch tồn kho nhiệt cuối kỳ. |
| `ml_rl/eval/evidence/task18_*.json` | **TẠO MỚI** | Bằng chứng JSON nhỏ gọn có checksum (`source_sha256`, `config_sha256`, `simulator_fingerprint`) cho Stage 1 (training), Stage 2 (Fast Dev) và Stage 3 (validation). |
| `submissions/registry.json` & `tools/test_registry.py` | **CẬP NHẬT (CÓ ĐIỀU KIỆN)** | **Chỉ cập nhật** nếu `v_14_physics.py` vượt toàn bộ cổng nghiệm thu (Stage 1 + Stage 2 + Stage 3). |

---

## 4. Kế hoạch sử dụng CPU, RAM và Chi phí tính toán

Dựa trên phép đo thực tế từ các Task 7–16 trên phần cứng hiện tại (16 logical CPU cores, **15.69 GB RAM**, không có GPU rời):

| Thông số | Đo thực tế V13 (Task 7/16) | Dự toán `SHE-MPC` (Task 18) | Giới hạn an toàn bắt buộc |
|---|---:|---:|---:|
| Số worker simulator | `1` | **`1` (tuyệt đối không chạy song song)** | `1` |
| Inference time (mean) | `13.48 ms/step` (Fast Dev) | `~14–18 ms/step` (Pillar 1 chỉ thêm 4 rollout vectorized trên $|Z_k| \approx 8..10$ zone; bước coast OFF chỉ mất `< 2 ms/step`!) | `<= 25 ms/step` (đảm bảo toàn bộ 8.640 bước < 4 phút/episode trên Kaggle) |
| Peak RSS (tòa nhà 30–36 zone) | `458.12 MiB` | `~465–485 MiB` | `< 700 MiB` |
| Peak RSS (tòa nhà 85 zone) | `753.52 MiB` | `~760–785 MiB` | `< 1.100 MiB` |
| Thời gian 1 episode 720 bước | `~75–95 s` | `~85–115 s` | Giải phóng `env.close() + gc.collect()` ngay sau mỗi episode |
| Thời gian 1 episode 2.016 bước | `~210–240 s` | `~220–265 s` | Kiểm tra RAM trống `>= 400 MiB` (small) / `>= 800 MiB` (85-zone) trước mỗi episode |

### Phân tích độ phức tạp thời gian theo từng nhánh
- **Nhánh Coasting OFF (`r_coast[k] > 0` và `safe_off_1 = True`):** Chỉ 1 bước free-drift 3R3C vectorized (`O(|Z_k|)`) $\approx 0.3\text{ ms}$ — **nhanh hơn V13 tới 10×** (bù lại chi phí của bước ON pulse!).
- **Nhánh Switched ON Evaluation (`M ∈ {1, 2, 3, 5}`):** 2 lần rollout free-drift dài 6 bước + 4 lần giải bước ON trên 4 neo áp suất (`O(16 |Z_k|)`) $\approx 2.5–4.0\text{ ms}$/AHU.
- **Nhánh `PRE_SPRINT` (chỉ chạy trong cửa sổ 00:00–06:00):** Tối đa 2 lần rollout vectorized tối đa 72 bước/AHU $\approx 3–6\text{ ms}$ tổng cộng.
- **Nhánh Pooled Free-Drift ID:** Chạy tối đa 8 lần trong cả episode (mỗi 24 bước khi idle trong 200 bước đầu), mỗi lần `< 2 ms` — tổng chi phí cả episode `< 16 ms`.

---

## 5. Kế hoạch Checkpoint & Resume (Tương thích chuyển giao Antigravity ↔ Codex)

Mọi tiến trình sàng lọc và benchmark trong Task 18 bắt buộc tuân thủ quy chuẩn `AGENTS.md` và tái sử dụng cấu trúc `ExperimentLogger` / atomic JSON checkpoint của `ml_rl/eval/`:

1. **Thư mục lưu cục bộ (`.gitignore`d):**
   - `results/ml_rl_experiments/task18_she_mpc_screen/checkpoint.json`
   - `results/ml_rl_experiments/task18_she_mpc_fast_dev/checkpoint.json`
   - `results/ml_rl_experiments/task18_she_mpc_validation/checkpoint.json`
2. **Cơ chế Atomic Write:** Ghi ra `checkpoint.json.tmp`, gọi `flush()` + `os.fsync()`, rồi `os.replace()` sang `checkpoint.json`. Không bao giờ đánh dấu `completed` trước khi lưu xong toàn bộ metrics của episode.
3. **Khóa Provenance khi `--resume`:** Mỗi bản ghi episode lưu đủ 6 khóa kiểm chứng:
   - `policy_source_sha256` (chuẩn hóa LF)
   - `policy_config_sha256` (bao gồm 4 cờ `SHE_TUNE`)
   - `simulator_fingerprint`
   - `split_manifest_sha256`
   - `random_seed` (`42`) và `occupancy_seed` (`17321`)
   - `episode_steps` (`720` / `1152` / `2016`)
   Khi chạy `--resume`, runner chỉ bỏ qua episode khi **tất cả 6 khóa khớp tuyệt đối**; nếu mã nguồn hoặc cấu hình thay đổi, bắt buộc báo lỗi hoặc ghi sang `experiment_id` mới (không trộn kết quả cũ/mới).
4. **Ngưỡng dừng an toàn RAM:** Kiểm tra bộ nhớ trống hệ thống (`psutil` / Win32 `GlobalMemoryStatusEx`) trước mỗi episode; nếu RAM trống dưới ngưỡng an toàn, dừng sạch, giữ nguyên các episode đã hoàn tất trong checkpoint và ghi trạng thái `interrupted_low_ram` để phiên sau chạy lại với `--resume`.
5. **Bàn giao liên agent:** Trước mỗi job dài hơn 15 phút hoặc khi hoàn tất từng Stage, cập nhật ngay `ml_rl/docs/HANDOFF.md` và `ml_rl/docs/PROGRESS.md`, lưu file evidence JSON nhỏ gọn vào `ml_rl/eval/evidence/`, rồi commit + push lên `origin/ML_RL`.

---

## 6. Bảng phân tích rủi ro kỹ thuật & Biện pháp kiểm soát

| Rủi ro | Cơ chế xảy ra | Biện pháp khóa chặt trong thiết kế |
|---|---|---|
| **1. Rút nhiệt tồn kho cuối kỳ (Terminal Cheating)** | AHU tắt sớm ở vài bước cuối episode để tiết kiệm gas giả tạo mà không trả giá. | (a) $\Psi_{\text{periodic}}(M)$ định giá mọi chênh lệch $(T_a, T_m)$ so với đầu chu kỳ; (b) Chạy sàng lọc 720–1.152 bước (trải qua nhiều chu kỳ ngày–đêm hoàn chỉnh) và báo cáo bắt buộc **loss sau quy đổi tồn kho nhiệt cuối kỳ** (`thermal_stock_adjusted_loss`). |
| **2. Hồi quy Comfort trên tòa nhà nhỏ ($V = 30..36$)** | Đã từng xảy ra với `v_12_physics` (Task 6) do $\lambda_c = 0.12 / V$ dốc hơn $2.8\times$. | Biên an toàn $m_{\text{coast}}(M, V)$ và $m_{\text{pre}}(V)$ tính trực tiếp từ hàm Newsvendor theo $V$ (không hardcode theo $V=85$), cộng hệ số khuếch đại $\sqrt{1 + 0.35 M}$ và kiểm tra bắt buộc trên cả $V=39$ lẫn $V=30/36$. |
| **3. Trôi nhiệt đột ngột do tải người không quan sát được khi đang Coast** | Trong khi AHU tắt $M$ bước, đột ngột có thêm người hoặc OAT giảm mạnh. | Cơ chế **Closed-Loop Instant Abort** chạy ở **mọi bước 5 phút**: ngay khi `ta_free_1` tiến sát biên $[T_{\text{lo}}+m_{\text{lo}}, T_{\text{hi}}-m_{\text{hi}}]$, hủy phần còn lại của coast và bật xung ON tức thì. |
| **4. Hồi quy trên khí hậu nóng (`phoenix`, `singapore`)** | Thử duty-cycle trên khí hậu tải lạnh cao nơi $d_{\min}$ chỉ chiếm `1.4%–6.1%`. | Ngưỡng hysteresis thắng nghiêm ngặt `1.5%` ($\epsilon_{\text{sw}} = 0.015$) + mô hình chi phí làm lạnh chính xác ở bước ON khiến `M >= 1` tự động thua `M = 0` trong khí hậu nóng; đặt cổng kiểm soát hồi quy nóng $\le \max(10^{-8}, 0.001 \cdot \text{loss}_{\text{V13}})$. |
| **5. Quá tải công suất bơm nước nóng khi nhiều AHU bật xung đồng thời** | Nếu 4–9 AHU cùng bật xung ở cùng 1 bước, lưu lượng nước $f_w$ tăng vọt làm $\Delta P \propto (\max f_w)^2$ tăng bậc hai. | Pillar 1 giới hạn công suất reheat xung ở `0.85 * Q_hyd_cap` kết hợp **Anti-Phase Multi-AHU Staggering** tách pha các AHU có dư địa an toàn, giữ tải boiler/bơm phẳng theo thời gian. |
| **6. Lỗi đóng gói Kaggle (`python -I`, không có `ml_rl/`)** | Thiếu import cục bộ hoặc phụ thuộc đường dẫn tuyệt đối. | Đóng gói 1 file duy nhất không phụ thuộc `ml_rl/` hay SciPy/PyTorch; bắt buộc vượt qua kiểm thử cách ly `python -I` với mock `SmartBuildingsInferenceServer` (chuẩn Task 3.2/5/7). |
