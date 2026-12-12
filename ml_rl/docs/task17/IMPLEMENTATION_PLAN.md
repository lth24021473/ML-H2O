# TASK 17 / 18 — Implementation Plan (`IMPLEMENTATION_PLAN.md`, Corrected for V22 SHE-MPC)

> **Trạng thái:** Đã cập nhật theo **Task 18.0 Mandatory Research Corrections** (đổi tên ứng viên thành **`V22 SHE-MPC`** / `v_22_physics.py`, sửa phép tính sensitivity, cân bằng horizon so sánh với baseline V13 đầy đủ, sửa boiler/rollout của H2, tách biệt rõ các thành phần tùy chọn Task 18.3).
> **Ràng buộc bất biến:** Giữ nguyên 100% byte-for-byte `submissions/physics/adaptive_empc/v_13_physics.py` (`Kaggle Public 0.00941`), lõi simulator, hàm thưởng chính thức và `strict_final_ood`.

---

## 1. Kiến trúc tổng thể `V22 SHE-MPC`

### 1.1 Cơ chế cờ cô lập & Exact Parity Switch (`V22_TUNE`)
Mọi thành phần mới được điều khiển bằng 4 cờ nhị phân độc lập (mặc định tắt trong quá trình phát triển/ablation, chỉ khóa cấu hình sau Stage 1):
- `she_h1` (`0/1`): Trụ cột **H1** — Switched AHU ON/OFF Duty-Cycling (`M ∈ {0, 1, 2, 3, 5}`).
- `she_h2` (`0/1`): Trụ cột **H2** — Capacity-Constrained Reachability Preheat (chạy độc lập với `she_pooled_id = 0` trước).
- `she_antiphase` (`0/1`): **Tùy chọn (Task 18.3)** — chỉ mở nếu H1 có lợi ích thực sự và audit chứng minh xung đồng thời làm tăng đáng kể chi phí bơm/boiler chung.
- `she_pooled_id` (`0/1`): **Tùy chọn (Task 18.3)** — chỉ mở nếu H2 phát sinh sai số reachability đáng kể do thiếu nhận dạng thông số nhiệt.

**Cam kết P0 bắt buộc:** Khi `(she_h1, she_h2, she_antiphase, she_pooled_id) = (0, 0, 0, 0)`, bộ điều khiển tái tạo **chính xác tuyệt đối (`0.0` diff)** mọi hành động của `v_13_physics.py` (kể cả ứng viên `OFF` sẵn có và `switch_pen` của V13). Không bao giờ xóa `switch_pen` toàn cục làm hỏng khả năng cô lập ablation.

---

## 2. Thiết kế chi tiết Task 18.1 — H1 Independent Implementation

### 2.1 Khác biệt cấu trúc so với V13, `partload_duty` và Task 5 Pulse-and-Coast
1. **V13 không phải là bộ điều khiển Always-ON thuần túy:** V13 đã có ứng viên `OFF` (`ta_roll[0] = ta_free`, dòng 3299) cùng `switch_pen = 5e-5` (dòng 3321), và `_rollout_future_closed_loop` có tắt AHU khi `any_act = False` (dòng 2548). Tuy nhiên ở chế độ mặc định (`partload_duty = 0`), ứng viên ON của V13 luôn nhắm sát biên (`t_goal_heat = t_lo + 0.01..0.03 K`), khiến bước kế tiếp lập tức tụt xuống dưới `t_lo` và không tạo được khoảng nghỉ nhiều bước `OFF`.
2. **Vì sao `partload_duty=1` của V13 thất bại/không bật:** Chỉ kích hoạt khi `mean(need_heat | need_cool) <= 0.50` và `any_heat ^ any_cool` (loại bỏ `b1/fairbanks_1` có `34/39` zone ngoại vi và mọi ca hỗn hợp chuyển mùa), và chỉ thử 2 mức cộng đồng đều `(+0.35, +0.70 K)` bất chấp tốc độ nguội riêng của từng zone — nên zone góc nguội nhanh vẫn chạm `t_lo` ngay bước sau, mất trắng lợi ích OFF.
3. **Vì sao Task 5 `make_burst_coast_hook` thất bại (`+4.88%` Denver, `+16.31%` Atlanta):** Đây là heuristic bang-bang mù ép nâng `target_lo` toàn bộ zone trong AHU (gồm cả lõi ấm) mà không so sánh chi phí đa bước với baseline V13.
4. **Đóng góp cấu trúc của H1:** Chủ động tính biên độ nạp nhiệt riêng từng zone từ ma trận độ nhạy hậu-ON chính xác của hệ 3R3C, tạo hành động thực thi hợp lệ dưới đầy đủ ràng buộc thủy lực/xả khí/lưu lượng, rồi **so sánh trực tiếp quỹ đạo switched $(1\text{ ON} + M\text{ OFF})$ với quỹ đạo đầy đủ của V13 (gồm cả `OFF` candidate và `switch_pen`) trên CÙNG horizon $L = 1 + M$, CÙNG trạng thái đầu, CÙNG forcing/tariff và CÙNG hàm định giá terminal**. Nếu không thắng nghiêm ngặt hoặc không khả thi, **quay về đúng hành động V13** (không thay bằng Always-ON).

### 2.2 Pseudocode chuẩn xác cho H1 (`_evaluate_h1_switched_cycle`)

```python
def _evaluate_h1_switched_cycle(self, ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat, v13_sol):
    """
    Chạy độc lập trong chế độ COMFORT khi she_h1 == 1 và R_occ >= 2.
    Mọi so sánh với baseline V13 đều dùng CÙNG horizon L = 1 + M, CÙNG trạng thái đầu,
    CÙNG chuỗi OAT/tariff/q_int và CÙNG hàm định giá terminal (air/slab/wall/tank).
    Nếu không khả thi hoặc không thắng nghiêm ngặt → trả về nguyên vẹn v13_sol!
    """
    a_idx = ctrl["ahu_idx"]
    z_idx = ctrl["zone_indices"]
    n_z = len(z_idx)
    R_occ = int(ctx["rem_occ_steps"])

    # Bảo vệ holiday, EOD, occupancy transition & không phải COMFORT
    if (not self.she_h1) or ctx["ahu_modes"][a_idx] != "COMFORT" or R_occ < 2 or n_z == 0:
        self.coast_rem[a_idx] = 0
        return v13_sol

    # Bước 0: Kiểm tra Coast đang chạy (Closed-Loop Instant Abort trên CẢ HAI BIÊN)
    ta_free_1, tm_free_1, te_free_1 = self._step_ahu_3r3c_off(ctrl, self.t_air_est, self.t_mass_est, self.te_est, oat_k, ctx)
    lo, hi = ctx["band_lo"][z_idx], ctx["band_hi"][z_idx]
    t_lo, t_hi = ctx["target_lo"][z_idx], ctx["target_hi"][z_idx]
    safe_both_bounds = bool(np.all((ta_free_1 >= t_lo) & (ta_free_1 <= t_hi)))

    if self.coast_rem[a_idx] > 0:
        if safe_both_bounds and R_occ >= 2:
            # Kiểm tra cả tính có lợi của OFF so với việc V13 chọn hành động khác ở bước hiện tại
            self.coast_rem[a_idx] -= 1
            return self._build_exact_off_sol(ctrl, t_ret_init=self._calc_t_ret_init(ctrl), tw_fut=self.water_min)
        else:
            # Chạm biên dưới HOẶC biên trên → hủy coast ngay lập tức!
            self.coast_rem[a_idx] = 0

    # Nếu V13 bản thân đã chọn OFF thì tôn trọng hoàn toàn V13 (không ép xung vô ích)
    if v13_sol["run"] == 0:
        return v13_sol

    # Bước 1: Chuẩn bị chuỗi OAT, tariff, q_int chung cho horizon tối đa L_max = min(6, R_occ)
    M_cands = [M for M in (1, 2, 3, 5) if (1 + M) <= R_occ]
    if not M_cands:
        return v13_sol
    L_max = 1 + max(M_cands)
    oat_seq = self._forecast_oat_seq(oat_k, L_max, max_delta=4.0)
    we_seq, wh_seq = self._future_tariff_seq(ctx["hour_f"], ctx["day_i"], oat_seq)

    # Tính trước quỹ đạo baseline V13 đầy đủ cho horizon L_max (gồm bước 0 = v13_sol,
    # sau đó rollout chính sách V13 đầy đủ bao gồm OFF candidate hợp lệ + switch_pen + boiler tank)
    base_traj = self._rollout_v13_baseline_full(
        ctrl, v13_sol, L_max, oat_k, oat_seq, water_temp_now, we_seq, wh_seq, ctx
    )

    best_win = None
    for M in M_cands:
        L = 1 + M
        # Biên an toàn tăng theo horizon M và tỷ lệ quy mô tòa nhà V (ngăn hồi quy tòa nhà nhỏ)
        m_coast = self._coast_margin_v_scaled(z_idx, M, ctx)
        t_floor = lo + m_coast
        t_ceil  = hi - m_coast

        # Bước 2: Tính chính xác độ nhạy hậu-ON từng cột (Column-by-Column Jacobian)
        # Xuất phát từ trạng thái sau bước ON cơ sở (ta_post0, tm_post0, te_post0)
        # với coupling thật giữa air, slab (gamma_m), exterior wall (alpha_e) và neighbor graph!
        # Perturb RIÊNG từng zone j ∈ Z_k (+0.5 K trên T_a,j kéo theo dT_m,j = gamma_m,j*0.5, dT_e,j = alpha_e,j*0.5)
        # KHÔNG perturb đồng thời tất cả zone! KHÔNG dùng floor/clipping để ngụy tạo tính khả thi!
        free_base_M = self._rollout_off_from_post_on(ctrl, ta_post0, tm_post0, te_post0, M, oat_seq, ctx)
        diag_sens = self._compute_exact_post_on_diag_sensitivity(ctrl, ta_post0, tm_post0, te_post0, M, oat_seq, ctx)
        # diag_sens[s, j] = dT_a,j(t+1+s) / dT_a,j(t+1) (xét đủ air+slab+wall+interzone coupling)

        # Chỉ các zone sẽ vi phạm biên trong M bước OFF mới cần nạp xung (core ấm giữ d_min!)
        t_req = ta_post0.copy()
        infeasible_sens = False
        for j in range(n_z):
            # Tìm bước tồi tệ nhất đối với biên dưới (heating) hoặc biên trên (cooling)
            req_deltas_h = []
            req_deltas_c = []
            for s in range(M):
                sens_sj = float(diag_sens[s, j])
                def_h = float(t_floor[j] - free_base_M[s, j])
                exc_c = float(free_base_M[s, j] - t_ceil[j])
                if def_h > 0.0:
                    if sens_sj <= 1e-4:
                        infeasible_sens = True
                        break
                    req_deltas_h.append(def_h / sens_sj)
                if exc_c > 0.0:
                    if sens_sj <= 1e-4:
                        infeasible_sens = True
                        break
                    req_deltas_c.append(exc_c / sens_sj)
            if infeasible_sens:
                break
            dh = max(req_deltas_h) if req_deltas_h else 0.0
            dc = max(req_deltas_c) if req_deltas_c else 0.0
            if dh > 0.0 and dc > 0.0:
                infeasible_sens = True  # Cùng 1 zone vừa nóng vừa lạnh trong M bước → bất khả thi
                break
            elif dh > 0.0:
                t_cand_j = ta_post0[j] + dh
                if t_cand_j > hi[j] - m_coast[j]:  # Vượt biên trên để nạp nhiệt → bất khả thi!
                    infeasible_sens = True
                    break
                t_req[j] = t_cand_j
            elif dc > 0.0:
                t_cand_j = ta_post0[j] - dc
                if t_cand_j < lo[j] + m_coast[j]:  # Vượt biên dưới để nạp lạnh → bất khả thi!
                    infeasible_sens = True
                    break
                t_req[j] = t_cand_j
        if infeasible_sens:
            continue  # Loại bỏ ngay M bất khả thi (không clip giả tạo!)

        # Bước 3: Giải hành động ON THỰC TẾ dưới ràng buộc vật lý đầy đủ:
        # - T_w thực tế đầu bước (water_temp_now), C_hyd*(T_w - T_sup), T_dis <= 308.15 K
        # - d_min = 0.10, P_min = 200 Pa, r_max = 0.70, AHU_MAX_FLOW = 20 m^3/s
        # - Flow-weighted T_ret chính xác, chiller billing cuối bước & pump dP thực tế
        pulse_sol = self._solve_executable_pulse_on(ctrl, t_req, oat_k, oat_seq[0], water_temp_now, w_elec, w_heat, ctx)

        # Bước 4: Rollout KIỂM CHỨNG toàn bộ chu kỳ L = 1 + M từ pulse_sol thực tế:
        # - Bước 0: trạng thái & chi phí C/E/G thực tế của pulse_sol (kể cả boiler gas burn & standing loss)
        # - Bước 1..M: u_k = 0 (OFF), kiểm tra CẢ biên dưới VÀ biên trên ở TỪNG bước,
        #   tính đủ boiler standing loss & tank cooldown trong OFF!
        sw_eval = self._verify_switched_cycle_rollout(
            ctrl, pulse_sol, M, oat_k, oat_seq, water_temp_now, we_seq, wh_seq, ctx
        )
        if not sw_eval["feasible_all_steps"]:
            continue  # Bất kỳ bước OFF nào vi phạm [lo, hi] hoặc có comfort regret tăng → loại!

        # Bước 5: So sánh CÙNG HORIZON L = 1 + M với baseline V13 đầy đủ
        # Terminal valuation ΔΨ(x_sw(L), x_base(L)) phân biệt heating/cooling, air/slab/wall/tank
        # và KHÔNG bù trừ thiếu nhiệt giữa các zone (penalize từng zone thiếu riêng lẻ)!
        j_sw_L   = sw_eval["cum_cost_L"] + self._asymmetric_terminal_value(ctrl, sw_eval["end_state"], base_traj["end_state"][L], oat_seq[L - 1], we_seq[L - 1], wh_seq[L - 1], ctx, R_occ - L)
        j_base_L = base_traj["cum_cost"][L]

        # So sánh trực tiếp trên cùng horizon L (có yêu cầu thắng ròng tối thiểu eps_sw = 1.5%)
        rel_gain = (j_base_L - j_sw_L) / max(j_base_L, 1e-9)
        if rel_gain > 0.015:
            # Ưu tiên chu kỳ có mức tiết kiệm mỗi bước (j_base_L - j_sw_L)/L lớn nhất
            gain_per_step = (j_base_L - j_sw_L) / float(L)
            if best_win is None or gain_per_step > best_win["gain_per_step"]:
                best_win = {"M": M, "sol": pulse_sol, "gain_per_step": gain_per_step}

    if best_win is not None:
        self.coast_rem[a_idx] = best_win["M"]
        return best_win["sol"]

    # Không thắng hoặc không khả thi → quay về ĐÚNG action V13!
    return v13_sol
```

---

## 3. Thiết kế chi tiết Task 18.2 — H2 Independent Implementation (`Capacity-Constrained Reachability Preheat`)

### 3.1 Nguyên tắc nghiêm ngặt cho H2
- **Tên gọi trung thực:** *Capacity-Constrained Reachability Preheat* (không tuyên bố là nghiệm Pontryagin minimum-energy chính xác khi hệ đa trạng thái phi tuyến có bồn nước chung, lưu lượng quạt phi tuyến và coupling liên AHU).
- **Chạy độc lập với `she_pooled_id = 0` trước.** Không hardcode `room_26`, building ID, weather ID hay sự cố cụ thể.
- **Lịch và đồng hồ tổng quát:** Xử lý chính xác weekday, Sunday evening (`dow == 6` qua nửa đêm sang Monday `dow == 0`), custom `morning_start_hour` / `comfort_temp_window`, holiday (`empty_holiday` + `comfort_mode_soon` guard khi `mins_to_morning <= 60`), và thời gian qua nửa đêm (`00:00`).
- **Tính nhất quán bồn nước boiler:** Dùng nhiệt độ nước thực tế **đầu bước** $T_w(s)$ để tính công suất thủy lực $Q_{\text{hyd}}(s) = C_{\text{hyd}}[T_w(s) - T_{\text{sup}}(s)]_+$, sau đó mới cập nhật $T_w(s+1)$ bằng đúng phương trình cân bằng nhiệt bồn (`burn - draw - standing_loss`, giới hạn tăng tối đa `+2.5 K/bước` trên boiler và tức thời trên ASHP).
- **Trạng thái liên AHU:** Rollout toàn tòa nhà ở nhánh free-drift nền (cho `ta_coast_traj`) và giữ rõ xấp xỉ ghép chéo (các AHU khác tiến theo nhiệt độ không khí hiện tại/free-drift khi kiểm tra từng AHU, có ghi nhận sai số liên AHU trong evidence).
- **Không break sớm:** Rollout chạy trọn tới đúng deadline `N_rem` (thời điểm bắt đầu comfort) để chắc chắn zone không bị tụt lại dưới `goal_lo` trước deadline do trao đổi với slab/tường lạnh!
- **Xử lý trường hợp bất khả thi ở cả `start-now` và `wait`:** Nếu ngay cả `start-now` toàn công suất cũng không kịp đạt `goal_lo` tại deadline (ví dụ sáng quá lạnh sâu), bật ngay `PRE_SPRINT` toàn công suất khả thi để tối thiểu hóa comfort regret tại deadline và 2 giờ sau đó!

### 3.2 Pseudocode chuẩn xác cho H2 (`_plan_h2_reachability_preheat`)

```python
def _plan_h2_reachability_preheat(self, obs, oat_k, water_temp_now, hour_f, day_i, comfort_now, comfort_soon, empty_holiday, early_departed):
    """
    Chỉ kích hoạt trước giờ bắt đầu comfort (tối đa 6 giờ = 72 bước trước morning_start_hour,
    hỗ trợ qua nửa đêm từ tối Chủ Nhật hoặc đêm ngày thường, tôn trọng holiday & comfort_soon <= 60m).
    """
    mins_to_start = self._compute_mins_to_next_comfort_start(hour_f, day_i, comfort_now, comfort_soon, empty_holiday, early_departed)
    if mins_to_start is None or mins_to_start <= 0.0 or mins_to_start > 360.0:
        return None  # Không nằm trong cửa sổ preheat

    N_rem = max(1, int(math.ceil(mins_to_start / 5.0)))
    oat_seq = self._forecast_oat_seq(oat_k, N_rem + 24, max_delta=8.0)  # Dự phòng thêm 2h sau deadline
    c_lo, c_hi = self.comfort_window
    pre_margin = np.clip(1.25 * self.err_ema, 0.08, float(_TUNE["margin_max"]))
    goal_lo = c_lo + pre_margin

    # Quỹ đạo free-drift toàn tòa nhà (dùng làm biên liên AHU nhất quán)
    ta_bg_traj = self._rollout_building_free_drift(N_rem, oat_seq)

    def rollout_ahu_to_deadline(ctrl, wait_steps, tw_init, prewarm_during_wait):
        """
        Rollout ĐẦY ĐỦ tới đúng bước s = N_rem - 1 (KHÔNG break sớm!).
        Dùng tw ĐẦU BƯỚC cho công suất thủy lực, rồi cập nhật tw theo cân bằng nhiệt bồn thực tế.
        Trả về: (ta_at_deadline, deficit_at_deadline, reached_all_at_deadline)
        """
        zi = ctrl["zone_indices"]
        ta = self.t_air_est[zi].copy()
        tm = self.t_mass_est[zi].copy()
        te = self.te_est[zi].copy()
        tw = float(np.clip(tw_init, self.water_min, self.water_max))

        for s in range(N_rem):
            oat_s = float(oat_seq[min(s, len(oat_seq) - 1)])
            # Công suất thủy lực dùng nhiệt độ nước ĐẦU BƯỚC tw!
            tw_eff_s = self.water_max if self.is_ashp else tw
            q_draw_s = 0.0

            if s < wait_steps:
                ta, tm, te = self._step_ahu_3r3c_off_local(ctrl, ta, tm, te, ta_bg_traj[s], oat_s, eco=True)
            else:
                # Full feasible capacity cho các zone còn dưới goal_lo (có giới hạn không overshoot goal_lo)
                ta, tm, te, q_draw_s = self._step_ahu_3r3c_max_feasible_heat(
                    ctrl, ta, tm, te, ta_bg_traj[s], oat_s, tw_eff_s, goal_lo[zi], eco=True
                )

            # Cập nhật bồn boiler nhất quán với simulator (burn cap +2.5K/step, draw, standing loss)
            if not self.is_ashp:
                q_loss = BOILER_TANK_UA_W_PER_K * max(0.0, tw - oat_s)
                if s >= wait_steps or prewarm_during_wait:
                    # Boiler đốt hướng tới water_max, giới hạn tăng nhiệt tối đa +2.5 K/bước
                    tw_max_step = min(self.water_max, tw + BOILER_HEAT_RATE_K_PER_STEP)
                    tw = tw_max_step
                else:
                    # Boiler tắt hoàn toàn trong bước chờ (tự nguội theo standing loss)
                    tw = max(self.water_min, tw - (q_draw_s + q_loss) * DT_SEC / BOILER_TANK_CAP_J_PER_K)

        deficit = np.maximum(0.0, goal_lo[zi] - ta)
        return ta, deficit, bool(np.all(deficit <= 1e-3))

    # Đánh giá từng AHU: so sánh wait-1-step vs start-now
    ahu_modes = []
    bottleneck_mask = np.zeros(self.num_zones, dtype=bool)
    max_n_req = 0

    for ctrl in self.ahu_controllers:
        zi = ctrl["zone_indices"]
        if len(zi) == 0:
            ahu_modes.append("PRE_WAIT")
            continue

        # 1) Kiểm tra nếu chờ 1 bước (bồn có thể đã bật prewarm nếu cần)
        _, def_wait, ok_wait = rollout_ahu_to_deadline(ctrl, wait_steps=1, tw_init=water_temp_now, prewarm_during_wait=True)
        _, def_now,  ok_now  = rollout_ahu_to_deadline(ctrl, wait_steps=0, tw_init=water_temp_now, prewarm_during_wait=True)

        # 2) Tính N_req thực sự: số bước sprint ít nhất (từ nước nóng T_w_max) để ĐẠT mục tiêu tại deadline
        # Tìm bằng binary search trên w_max ∈ [0, N_rem] (wait tối đa mà vẫn đạt deadline) → N_req = N_rem - w_max
        n_req_k = self._binary_search_true_n_req(ctrl, rollout_ahu_to_deadline, N_rem)
        max_n_req = max(max_n_req, n_req_k)

        # 3) Luật quyết định (xử lý cả trường hợp cả wait lẫn start-now đều không kịp!)
        if (not ok_wait) and (ok_now or float(def_now.sum()) < float(def_wait.sum()) - 1e-4):
            ahu_modes.append("PRE_ACTIVE")
            # Chỉ đánh dấu sưởi các zone thực sự cần (def_wait > 0)
            bottleneck_mask[zi] = def_wait > 1e-3
        else:
            ahu_modes.append("PRE_WAIT")

    # 4) Just-in-Time Boiler Tank Prewarm dựa trên N_req thực tế + số bước làm nóng bồn
    n_blr = 0 if self.is_ashp else int(math.ceil(max(0.0, self.water_max - water_temp_now) / BOILER_HEAT_RATE_K_PER_STEP))
    need_boiler_prewarm = (max_n_req > 0) and (N_rem <= max_n_req + n_blr + 1)
    return ahu_modes, bottleneck_mask, need_boiler_prewarm, max_n_req
```

---

## 4. Thành phần tùy chọn (Task 18.3 — CHỈ MỞ KHI CÓ BẰNG CHỨNG AUDIT)

1. **Pooled Free-Drift ID (`she_pooled_id`):**
   - **Điều kiện mở:** Chỉ kích hoạt nếu Stage 1A của H2 (`she_pooled_id = 0`) cho thấy sai số dự báo reachability rõ rệt tại deadline do chênh lệch tham số nhiệt.
   - **Yêu cầu bắt buộc:** Kiểm tra tính liên tục của cửa sổ free-drift (0 HVAC trên mọi AHU), căn chỉnh trễ sensor/action nhân quả (`T_a[k]` từ `obs[k+1]`), tách tập fit/check nội bộ để xác minh giảm MAE trước khi nhận cập nhật, kiểm tra độ nhạy/identifiability, **KHÔNG gán chung một hệ số cho cả `C_mass` lẫn `C_ext`**, và đồng bộ cleanly với RLS/observer để tránh double correction.
2. **Anti-Phase Multi-AHU Staggering (`she_antiphase`):**
   - **Điều kiện mở:** Chỉ kích hoạt nếu Stage 1A của H1 cho lợi ích thực sự VÀ audit xác nhận các xung ON đồng thời của nhiều AHU làm tăng đáng kể chi phí bơm/boiler chung.
   - **Yêu cầu bắt buộc:** Đánh giá dựa trên **chi phí biên thực tế của bơm + boiler chung** (chênh $\Delta P(\max f_w)$ và `Q_burn`), đồng thời kiểm tra an toàn nhiệt trên **CẢ HAI BIÊN** (`[lo + m_lo, hi - m_hi]`), không dùng số lượng AHU ON làm proxy duy nhất.

---

## 5. Danh sách File & Ngân sách Tài nguyên (Task 18)

| File | Mục đích | Điều kiện tạo / cập nhật |
|---|---|---|
| `ml_rl/eval/task17_audit_archive.py` & `ml_rl/eval/evidence/task17_physics_audit_archive.json` | Lưu trữ tái lập toàn bộ kiểm toán Task 17 (7 ca V13 + MILP + LP + solver status/MIP gap/residuals) | **Task 18.0** |
| `ml_rl/eval/task18_v22_she_mpc.py` | Mã nguồn phát triển & ablation cho `V22 SHE-MPC` (4 cờ độc lập, `0.0` parity khi tắt hết, giữ nguyên `v_13_physics.py`) | **Task 18.1–18.3** |
| `ml_rl/tests/test_task18_v22_she_mpc.py` | Unit & integration tests cho Gate P0, H1, H2, observer delay, holiday/EOD, mock `SmartBuildingsInferenceServer` (`python -I`) | **Task 18.1–18.3** |
| `ml_rl/eval/task18_screen.py` | Runner sàng lọc ghép cặp có atomic checkpoint + `--resume`, 1 worker, RAM guard, báo cáo cả official score lẫn terminal-adjusted score & actual runtime/RSS | **Task 18.4** |
| `ml_rl/eval/evidence/task18_*.json` | Bằng chứng thực nghiệm ngắn gọn có checksum provenance cho mọi Stage | **Task 18.4** |
| `submissions/physics/adaptive_empc/v_22_physics.py` & `submissions/registry.json` | Đóng gói submission Kaggle chính thức & cập nhật registry | **CHỈ KHI VƯỢT TOÀN BỘ GATES P0–P3** |

- **Ngân sách phần cứng cứng:** `workers = 1`, `env.close() + gc.collect()` sau mỗi episode, kiểm tra RAM trống trước mỗi episode, **đo thực tế** `inference_ms_mean / p95 / max` (bắt buộc `mean <= 25 ms/step`) và `peak_rss_mib` (bắt buộc `<= 900 MiB`). Không sử dụng dự toán làm evidence.
