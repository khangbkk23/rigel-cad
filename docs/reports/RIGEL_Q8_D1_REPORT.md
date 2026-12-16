# RIGEL-Q8-01 / RIGEL-D1-01: thử cải thiện head (int8 key, readout σ, tầng CMS)

**Task:** owner, 2026-11-26. Làm các mục 1–3 của `rigel_cad_head_plan_01.md`. Nếu mục 3 qua DEV thì làm tiếp tầng CMS (D1).

**Status:** DONE. Mọi stage đã đăng ký đều chạy xong.

**Kết luận một dòng:** RIGEL-CAD v1 vẫn là bản chính thức. Chưa có thay đổi nào qua được trọn quy trình DEV → xác nhận. Hai hướng đáng đi tiếp:
1. Thêm key bằng nén (Q8T đã qua DEV; Q4T, tức key int4, là ứng viên mới).
2. Tách readout: map pixel làm mượt mạnh hơn, điểm ảnh giữ như cũ.

---

## 0. Quy trình và tính toàn vẹn

**Pre-registration.** Mỗi stage đều có bản đăng ký trước khi có kết quả. Hash được ghi vào `results/hope_cad/rigel_q8/PREREG_LEDGER.txt`, và code từ chối chạy nếu file đã đổi.

| File | sha256 (16) | Ghi lúc |
|---|---|---|
| `exps/khang/rigel_q8/PREREG.md` (S1, S2, S3) | 018ebd6d52dcf5c5 | 16:28:35, trước mọi kết quả |
| `exps/khang/rigel_q8/PREREG_AMENDMENT_1.md` (S2: σ đến 24) | cc20a1bbacf3cbf5 | 16:45:55, **sau** khi thấy S2 DEV (σ = 8 nằm ở biên lưới). Owner yêu cầu; FULL chưa chạy |
| `exps/khang/rigel_q8/PREREG_D1.md` (D1) | f57997fc1d9dfd85 | 16:54:27, trước mọi kết quả D1 |

**DEV set.** MVTec AD 2 test_public, giống GG-01: 8 scenario, 1.084 ảnh, mask đã sửa, seed 2711. Số liệu V1/U/F trên tập này đã biết từ GG-01.

**Chính xác (correctness).**
- V1 trùng từng bit với grid AD 2 arm E đã khoá ở mọi stage, trong cả S3 và D1.
- Grid Q8T của D1 trùng từng bit với grid Q8T của S3.
- Lưu rồi nạp lại state cho ra đúng key và W; các quantiser đều idempotent.
- Test: `pytest exps/khang/rigel_q8/test_q8.py` → 7 passed.

**Không động vào:** `rigel_cad/`, các thư mục cũ trong `exps/khang/`, cache canonical. Fit theo task lấy từ cache GG-01 (chỉ đọc).

---

## 1. S1: sai số khi lưu key dạng int8 (không dùng nhãn) → `Q8_GO`

Đo trên 3.925 key V1 cuối và 8 × 4.096 token train AD 2.

| Đo | Giá trị | Ngưỡng GO |
|---|---|---|
| Trung vị \|Δ năng lượng\| / năng lượng | **0,09 %** | ≤ 1 % |
| p99 | **0,54 %** | ≤ 5 % |
| Token đổi key gần nhất | 0,54 % | — |
| cos(key, key int8) nhỏ nhất | 0,9996 | — |
| Idempotent | có | bắt buộc |

int8 gần như không mất gì. Để so sánh: int4 (đo trong D1) có trung vị 11,5 % và p99 60 %, cos nhỏ nhất 0,878.

---

## 2. S2: độ làm mượt σ và điểm ảnh

### 2.1 DEV (AD 2, grid V1 cuối)

**Macro pixel AP theo σ** (đã mở rộng theo amendment 1):

| σ | 2 | 3 | **4 (v1)** | 6 | 8 | 10 | **12** | 14 | 16 | 18 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AP | .2246 | .2313 | .2379 | .2494 | .2572 | .2615 | **.2626** | .2616 | .2587 | .2535 | .2460 | .2276 |

- **Lưới gốc** chọn σ = 8: +0,019, CI [0,014; 0,024] (`S2_DEV.json`).
- **Lưới mở rộng** chọn σ\* = 12: +0,025, CI [0,015; 0,033] (`S2_DEV_A1.json`).
- Ở σ = 12, điểm ảnh tốt nhất là `max` (AUROC 0,6966, so với top-1 % 0,6853): +0,011, CI [0,003; 0,020] → được chọn.
- Tổng so với v1 (σ 4, top-1 %): pixel AP +0,025; image AUROC +0,005, CI chứa 0.

σ\* khác nhau nhiều giữa các scenario: fabric tăng đều đến σ = 24, rice tốt nhất ở σ ≈ 4.

### 2.2 Xác nhận một lần (FULL) trên grid E@8 đã khoá (order a, seed 2711) → **`RO_NOT_CONFIRMED`**

| Dataset | Pixel AP v1 → σ12 + max | Δ [CI95] | Image AUROC v1 → σ12 + max | Δ [CI95] |
|---|---|---|---|---|
| MVTec | 0,5927 → 0,6165 | **+0,0238** [0,0188; 0,0293] | 0,9826 → 0,9752 | −0,0074 [−0,0111; −0,0037] |
| VisA | 0,4603 → 0,4770 | **+0,0167** [0,0103; 0,0231] | 0,9349 → 0,9215 | −0,0134 [−0,0196; −0,0075] |
| MPDD | 0,5082 → 0,5161 | +0,0078 [−0,0021; 0,0163] | 0,9399 → 0,9245 | −0,0154 [−0,0279; −0,0042] |

- Phần pixel AP đạt luật: Δ ≥ 0 trên 3/3 dataset, CI > 0 trên 2/3.
- Phần image AUROC trượt: giảm quá 0,005 trên cả 3 dataset.

**Phân rã AUROC (chẩn đoán, không phải gate):**

| | σ4 + top-1 % | σ4 + max | σ12 + top-1 % | σ12 + max |
|---|---|---|---|---|
| MVTec | **0,9826** | 0,9774 | 0,9785 | 0,9752 |
| VisA | 0,9349 | **0,9383** | 0,9117 | 0,9215 |
| MPDD | **0,9399** | 0,9382 | 0,9171 | 0,9245 |

**Đọc kết quả:**
- **σ lớn giúp map pixel nhưng hại điểm ảnh.** Làm mượt mạnh nâng điểm của vùng normal rộng, nên lỗi nhỏ khó tách ở mức ảnh. Ví dụ MPDD bracket_white: pixel AP 0,061 → 0,034.
- **Ý tưởng readout tách đôi:** map pixel dùng σ = 12, điểm ảnh giữ σ = 4 / top-1 %. Về mặt số học, cách này sẽ cho pixel AP +0,024 / +0,017 / +0,008 mà AUROC giữ nguyên v1.
- **Nhưng đó là chọn sau khi đã thấy FULL.** Nó cần dữ liệu held-out mới để xác nhận (ví dụ một lượt nộp AD 2 v1.1). Không được claim từ bảng này.

**Chi phí của σ:**
- Không thêm state, không thêm thời gian train.
- Riêng bước làm mượt trên GPU: 0,28 → 0,60 ms/ảnh (σ 4 → 12). Trên CPU thì tăng gần tỉ lệ với kích thước kernel.

---

## 3. S3: Q8T (S tam giác + key int8, 9.360 key trong 8 MiB) → **`Q8T_DEV_PASS`**

| Arm | Key | Pixel AP | Image AUROC | FM | Payload (B) | Head (ms/ảnh) |
|---|---|---|---|---|---|---|
| V1 | 3.925 fp16 | 0,2379 | 0,6913 | 0,0148 | 8.388.104 | 2,5 |
| T16 | 4.692 fp16, S tam giác | 0,2516 | 0,6982 | 0,0107 | 8.388.104 | 2,4 |
| Q8 | 7.830 int8 | 0,2577 | 0,6868 | 0,0041 | 8.388.404 | 3,8 |
| **Q8T** | 9.360 int8, S tam giác | **0,2443** | **0,7009** | **0,0063** | 8.388.392 | 4,6 |
| F | 5.461 fp16, Euclid | 0,2025 | 0,6611 | 0,0179 | 8.388.096 | 2,5 |
| F8 | 10.894 int8, Euclid | 0,2197 | 0,6785 | 0,0150 | 8.388.380 | 5,0 |
| U | 19.824 fp16 | 0,2555 | 0,7103 | 0,0013 | 32,8 MB | 6,9 |

**So sánh cặp (Δ pixel AP, CI95):**
- Q8T − V1: **+0,0063** [0,0018; 0,0113]
- Q8T − F8: +0,0246 [0,0188; 0,0345] (tầng chậm vẫn có ích → điều kiện NL đạt)
- T16 − V1: +0,0136; Q8 − V1: +0,0198; **Q8T − Q8: −0,0134**
- U − Q8T: +0,0112

**Gate:** cả G1–G7 đều đạt (`S3_DEV_VERDICT.json`). File state Q8T nặng 8.465.397 B, gồm cả phần overhead của `torch.save`.

**Lưu ý quan trọng:**
- Kết quả không tăng đều theo số key: Q8 (7.830) > T16 (4.692) > Q8T (9.360).
- W của S tam giác và của S đầy đủ lệch nhau chỉ 2·10⁻⁸ (tương đối). Vậy cách lưu S không ảnh hưởng gì; chênh lệch hoàn toàn do việc giữ lại key nào.
- Từng scenario dao động ±0,03–0,05, ví dụ walnuts: Q8 0,468, Q8T 0,417.
- Hệ quả: mức lợi +0,006 trên AD 2 chỉ cỡ độ nhiễu của việc chọn key. CI bootstrap chỉ phản ánh lấy mẫu ảnh, không phản ánh nhiễu này.
- **FULL đã đăng ký** (MVTec / VisA / MPDD, arms V1 / Q8T / F8) nhưng **chưa chạy**: theo PREREG, nó chờ owner yêu cầu.

---

## 4. D1: tầng CMS giữ key bị đẩy ra ở dạng int4 → **`D1_REJECTED_DEV`**

D1 gồm tầng nhanh int8 4.680 key và tầng trung int4 9.336 key, cộng S tam giác; payload 8.388.488 B. Q4T là đối chứng nén đồng đều: một tầng int4 với 18.672 key.

| Arm | Key | Pixel AP | Image AUROC | FM | acq AP | Head (ms/ảnh) |
|---|---|---|---|---|---|---|
| V1 | 3.925 | 0,2379 | 0,6913 | 0,0148 | 0,2461 | 2,7 |
| Q8T | 9.360 | 0,2443 | 0,7009 | 0,0063 | 0,2433 | 4,7 |
| **Q4T** | 18.672 int4 | **0,2575** | 0,7017 | **0,0044** | **0,2576** | 6,9 |
| **D1** | 4.680 + 9.336 | 0,2490 | 0,7009 | 0,0054 | 0,2490 | 6,5 |
| F8 | 10.894 | 0,2197 | 0,6785 | 0,0150 | 0,2315 | 5,0 |
| U | 19.824 | 0,2555 | 0,7103 | 0,0013 | 0,2533 | 6,8 |

**So sánh cặp (Δ pixel AP, CI95):**
- D1 − Q8T: +0,0048 [0,0008; 0,0083] → **G1 trượt** (cần ≥ +0,005).
- **D1 − Q4T: −0,0084** [−0,0122; −0,0047] → **G7 trượt**: cấu trúc phân tầng thua việc nén đồng đều.
- D1 − F8: +0,0294 → G8 đạt.
- Q4T − Q8T: **+0,0132** [0,0093; 0,0172].

**Chẩn đoán:**
- 33–51 % token test lấy key gần nhất từ tầng trung, tức tầng này có được dùng.
- Dù int4 sai số năng lượng lớn (trung vị 11,5 %), Q4T với 18.672 key vẫn ngang hoặc hơn U trên DEV: 0,2575 so với 0,2555, FM 0,0044.

**Đọc theo luật đã đăng ký:**
- Q4T thắng cả D1 lẫn Q8T. Nghĩa là "nén int4 đồng đều là cách lưu tốt hơn", **không phải** "CMS có ích".
- Q4T là ứng viên v1.1 mới. Nó được tìm ra *sau khi xem* DEV, nên **không thể** tự gate trên chính DEV này; chỉ có thể kiểm bằng xác nhận một lần trên MVTec / VisA / MPDD với tiêu chí đăng ký trước.
- Với cách thiết kế hiện tại (chia 50/50, int4 cho tầng trung), hướng CMS tầng ba kết thúc. Không thử thêm biến thể nào sau khi đã thấy kết quả.

---

## 5. Tổng hợp và đề xuất

| Hướng | DEV | FULL | Kết luận |
|---|---|---|---|
| int8 key (S1) | GO | — | Sai số không đáng kể |
| σ = 12 + max (S2) | PASS | **NOT_CONFIRMED** | Pixel AP tăng nhưng image AUROC giảm. Ý tưởng tách đôi readout cần held-out mới |
| Q8T (S3) | **PASS** (+0,006, trong vùng nhiễu chọn key) | chưa chạy (chờ owner) | Có thể |
| D1 CMS (S4) | **REJECTED** | — | Thua Q4T |
| Q4T (phát hiện phụ) | ngang U trên DEV (sau khi xem) | — | Ứng viên mới |

**Đề xuất bước tiếp (chờ owner):** một lần xác nhận FULL duy nhất trên MVTec / VisA / MPDD (order a, seed 2711).
- Arms: V1 (grid đã khoá), Q8T (FULL đã đăng ký), Q4T (đăng ký tiêu chí *trước* khi chạy, công khai rằng nó được tìm ra sau khi xem DEV), F8 và F4 (đối chứng NL cho int4).
- Chi phí khoảng 1–1,5 GPU-h; fit MVTec / VisA đã có trong cache.
- Trên MVTec, đường budget (E@16 − E@8 = +0,025, std nhỏ) cho thấy thêm key có lợi rõ hơn trên AD 2. Đây là chỗ Q8T / Q4T có thể chứng minh giá trị.
- Lưu ý chi phí: head chậm lên theo số key, 2,5 → 6,9 ms/ảnh với 18.672 key. Con số này vẫn nhỏ so với khoảng 50 ms của backbone.

---
