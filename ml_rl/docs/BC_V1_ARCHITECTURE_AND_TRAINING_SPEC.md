# Đặc tả Kiến trúc DeepSets Behavior Cloning V1 (`ml_bc_v1`) & Giao thức Huấn luyện

Tài liệu thiết kế hoàn chỉnh cho mô hình ML độc lập đầu tiên (`ml_bc_v1`), chuẩn bị sẵn trong **Task 1.2** để triển khai huấn luyện bằng PyTorch CPU trong **Task 2.1** và xuất suy luận thuần NumPy trong **Task 2.2**.

---

## 1. Mục tiêu & Ràng buộc thiết kế

- **Độc lập hoàn toàn với Physics Controller:** Không gọi bất kỳ bộ điều khiển vật lý hay MPC nào tại inference.
- **Bất biến kích thước tòa nhà (Scale-Free):** Hỗ trợ mọi tòa nhà có số lượng AHU $K \ge 1$ và số lượng Zone $V \ge 1$ thay đổi linh hoạt thông qua parameter sharing + masked pooling.
- **Đẳng biến hoán vị (Permutation Equivariant):** Hoán vị thứ tự Zone hoặc AHU cho đầu ra tương ứng cho đúng từng thiết bị, đồng thời giữ bất biến đầu ra Plant.
- **Gọn nhẹ cho PyTorch CPU & xuất thuần NumPy:** Toàn bộ mạng chỉ dùng `Linear`, `LayerNorm`, `ReLU`, `tanh` và `mean/max` pooling theo `zone_to_ahu` — dễ xuất thành 1 tệp trọng số `.npz` (~306 KB) chạy suy luận `< 1.5 ms/bước` không cần PyTorch khi nộp Kaggle.

---

## 2. Kiến trúc `ml_bc_v1` (Hierarchical DeepSets Factorized Policy)

Đầu vào tại bước $t$ (chỉ từ `BCBatch.inputs`, tuyệt đối không chứa $r_t$, $a_t$, $o_{t+1}$):
- $x_g \in \mathbb{R}^{25}$ (`obs_global`)
- $x_p \in \mathbb{R}^{12}$ (`obs_plant`)
- $X_a \in \mathbb{R}^{K \times 22}$ (`obs_ahu`, mask $m_a \in \{0,1\}^K$)
- $X_z \in \mathbb{R}^{V \times 20}$ (`obs_zone`, mask $m_z \in \{0,1\}^V$)
- Ánh xạ $\text{ahu}(v) \in \{0, \dots, K-1\}$ (`zone_to_ahu`)

### Luồng tính toán (5 tầng)

```text
  x_g (25) ──► GlobalEncoder ──► h_g (64)
  x_p (12) ──► PlantEncoder  ──► h_p (32)
                                   │
  X_z (V,20) + [h_g, h_p] ──► Shared ZoneEncoder ──► H_z (V, 64)
                                                        │
                     AHU-scoped Mean+Max Pooling (z ∈ Z_k)
                                                        ▼
  X_a (K,22) + PooledZones (K,128) + [h_g, h_p] ──► Shared AHUEncoder ──► H_a (K, 64)
                                                                              │
                                      Building-level Mean+Max Pooling (k=1..K)│
                                                                              ▼
  ┌─────────────────────────────────┬─────────────────────────────────┬───────────────────────────────┐
  │ PlantHead([h_g, h_p, Pool(H_a)])│ Shared AHUHead([h_a, h_g, h_p]) │ Shared ZoneHead([h_z, h_a(v), │
  │  -> 1 logit + 2 tanh ∈ [-1, 1]  │  -> (K, 1 logit + 3 tanh)       │    h_g, h_p]) -> (V, 2 tanh)  │
  └─────────────────────────────────┴─────────────────────────────────┴───────────────────────────────┘
```

### Bảng kích thước & số tham số chính xác

| Khối | Cấu trúc tầng | Chiều vào → ra | Tham số |
|---|---|---|---:|
| `global_encoder` | `Linear(25,64) → LN(64) → ReLU → Linear(64,64) → ReLU` | `25 → 64` | 5.952 |
| `plant_encoder` | `Linear(12,32) → LN(32) → ReLU` | `12 → 32` | 480 |
| `zone_encoder` *(shared)* | `Linear(116,64) → LN(64) → ReLU → Linear(64,64) → ReLU` | `[20+64+32] → 64` | 11.776 |
| `ahu_zone_pool` | Masked Mean + Masked Max trên $\mathcal{Z}_k$ | `(V,64) → (K,128)` | 0 |
| `ahu_encoder` *(shared)* | `Linear(246,64) → LN(64) → ReLU → Linear(64,64) → ReLU` | `[22+128+64+32] → 64` | 20.096 |
| `bldg_ahu_pool` | Masked Mean + Masked Max trên $K$ AHU hợp lệ | `(K,64) → (128,)` | 0 |
| `plant_head` | `Linear(224,64) → LN(64) → ReLU → Linear(64,3)` | `[64+32+128] → 1+2` | 14.723 |
| `ahu_head` *(shared)* | `Linear(160,64) → LN(64) → ReLU → Linear(64,4)` | `[64+64+32] → 1+3` | 10.692 |
| `zone_head` *(shared)* | `Linear(224,64) → LN(64) → ReLU → Linear(64,2)` | `[64+64+64+32] → 2` | 14.658 |
| **Tổng cộng** | — | — | **78.377** (~306 KB fp32) |

---

## 3. Hàm mất mát & Chiến lược cân bằng (`ml_rl/training/losses.py`)

1. **Discrete ON/OFF (`plant_discrete`, `ahu_discrete`):**
   - `BCEWithLogitsLoss(pos_weight=w_pos)` với `w_pos = n_off / n_on` tính **duy nhất trên training subset** (không dùng validation hay Fast Dev).
   - Trên `ahu_discrete`, tính trung bình trên $K_i$ AHU hợp lệ của từng mẫu trước rồi mới lấy trung bình theo batch $B$; padding đóng góp đúng `0.0`.
2. **Continuous Actions (`plant_continuous`, `ahu_continuous`, `zone_continuous`):**
   - Smooth Huber loss ($\delta = 0.25$) với trọng số `w_active = 1.0`, `w_inactive = 0.10`:
     - `plant_continuous`: active khi `plant_discrete == 1`.
     - `ahu_continuous`: active khi `ahu_discrete[k] == 1`.
     - `zone_damper`: active khi AHU phục vụ bật (`ahu_discrete[ahu(v)] == 1`).
     - `zone_reheat`: active khi **cả AHU phục vụ và Plant đều bật**.
   - Giữ `w_inactive = 0.10 > 0` để mô hình vẫn học lệnh nghỉ an toàn khi thiết bị OFF mà không bị ~85% mẫu OFF lấn át gradient điều khiển chủ động.
   - Chuẩn hóa theo từng mẫu trên $V_i$ zone hợp lệ trước khi trung bình theo batch $B$ để tòa nhà 85 zone (`b2`) không chi phối tòa nhà 39 zone (`b1`).
3. **Trọng số tổng hợp:**
   $$\mathcal{L} = 1.0\,\mathcal{L}_{\text{plant,disc}} + 1.0\,\mathcal{L}_{\text{ahu,disc}} + 1.0\,\mathcal{L}_{\text{plant,cont}} + 1.0\,\mathcal{L}_{\text{ahu,cont}} + 1.5\,\mathcal{L}_{\text{zone,cont}}$$

---

## 4. Giao thức Huấn luyện & Checkpoint (Task 2.1)

- **Cấu hình chuẩn (`ml_rl/configs/bc_v1_training.yaml`):** PyTorch CPU (`torch_num_threads=4`), `batch_size=64`, `AdamW(lr=1e-3, weight_decay=1e-4)`, CosineAnnealingLR (`min_lr=1e-5`), `max_epochs=30`, `grad_clip_norm=1.0`, `early_stopping_patience=8`, `seed=42`.
- **Phân tầng đánh giá (chống rò rỉ):**
  1. `internal_val` (`building_train_4`, 5 episodes × 2.016 bước = 10.080 transitions): dùng cho early stopping và chẩn đoán imitation metrics trên tòa nhà chưa thấy trong train.
  2. `fast_dev` (`building_train_7`, `building_train_8`, 4×2.016 bước): dùng để đánh giá **closed-loop control** thực tế (Comfort/Energy/Carbon) — tiêu chí quyết định chất lượng controller.
  3. `strict_final_ood`: tiếp tục khóa cứng.
- **Checkpoint & Resume:** Lưu `last.pt`, `best_val.pt`, `train_state.json` và `metrics_history.jsonl` sau mỗi epoch vào `results/ml_rl_runs/<RUN_ID>/`; kiểm khớp `dataset_manifest_sha256`, `split_manifest_sha256`, `feature_contract_sha256`, `model_config_sha256` trước khi resume.
