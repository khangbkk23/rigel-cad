# Hình minh họa cho Chương 5 và 6 (RIGEL-FIG-01)

**Nguồn.**
- Sinh lại bằng `bash scripts/make_figures.sh` (ghi vào `results/rigel_cad/figures/`); code ở `exps/khang/rigel_fig_01/figures.py`, từ grid năng lượng đã khoá (cache, chỉ đọc). Riêng MVTec AD 2 dùng state cuối
  `results/rigel_cad/ad2/states/ad2.rigel (không nằm trong repo)` trên token test_public đã cache.
- Không chạy lại luồng học nào.

**Kiểm tra trước khi vẽ.**
- AP cuối của từng nhóm tính lại từ grid phải trùng số đã khoá (sai số < 1e-6).
- AU-PRO 0,05 và SegF1 của 8 kịch bản MVTec AD 2 phải trùng `RESULTS_ad2.json`.
- Mọi hình đều qua hai kiểm tra này.

**Thông số.** Mỗi `.png` (300 dpi, ngang 16 cm) có một `.json` cùng tên, ghi ảnh nào được chọn, AP của ảnh và quy
tắc chọn.

**Cách chọn ảnh.**
- **Hình chính** chọn ảnh rõ nhất để minh họa, không phải ảnh đại diện. Quy tắc như sau:
  - lỗi chiếm 0,5–25 % diện tích ảnh và không chạm mép ảnh;
  - AP ảnh ≥ max(0,5; phân vị 80 của nhóm);
  - trong các ảnh còn lại, chọn bản đồ có độ tương phản cao nhất, tức giá trị trung bình trong vùng lỗi so với phân
    vị 99 ngoài vùng lỗi.
- **Phụ lục** chọn ảnh đại diện theo phân vị P10, P50, P90 của AP ảnh, kèm một ảnh bình thường ở trung vị điểm bất
  thường.
- Chú thích của hình chính phải ghi: "ảnh được chọn để minh họa; ảnh đại diện ở Phụ lục".
- **Thang màu** dùng chung trong mỗi nhóm và mỗi phương án, từ trung vị bản đồ của ảnh bình thường đến phân vị 99,5 của
  ảnh lỗi. Riêng hình diễn biến dùng một thang chung cho mọi chặng trong một hàng.

| Tệp | ID | Vị trí đề xuất | Nội dung | Gợi ý chú thích |
|---|---|---|---|---|
| `dinh_tinh_mvtec.png` | F01 | C5 §Kết quả định tính (`fig:c5_dt_mvtec`, placeholder đã có) | 15 nhóm, mỗi nhóm có ảnh kèm mặt nạ (viền xanh) và bản đồ chồng lên ảnh, FP16 8 MiB, chặng cuối | "Kết quả định vị trên MVTec AD sau tác vụ cuối (FP16, 8 MiB). Mỗi nhóm một ảnh được chọn để minh họa (lỗi nhìn thấy được, bản đồ tương phản cao); ảnh đại diện theo phân vị ở Phụ lục" |
| `dinh_tinh_visa.png` | F02 | `fig:c5_dt_visa` | 12 nhóm VisA | như trên |
| `dinh_tinh_mpdd.png` | F03 | `fig:c5_dt_mpdd` | 6 nhóm MPDD | như trên |
| `dinh_tinh_ad2.png` | F04 | `fig:c5_dt_ad2` | 8 kịch bản. Mỗi kịch bản có ảnh kèm mặt nạ, bản đồ, và mặt nạ sau ngưỡng θ (xanh lá: đúng, đỏ: dương tính sai, xanh dương: bỏ sót) | "…SegF1 ghi trên ô thứ ba là của cả kịch bản. can và sheet metal là hai kịch bản yếu nhất (AU-PRO 0,05 bằng 0,110 và 0,180)" |
| `quy_trinh_readout.png` | F05 | C5 §Kết quả định tính (mới) hoặc C4 §readout | zipper: (a) ảnh → (b) năng lượng 28×28 → (c) nội suy → (d) Gaussian σ = 4 → (e) kích thước gốc kèm mặt nạ | "Quy trình tạo bản đồ bất thường trên một ảnh MVTec AD (zipper, AP ảnh 0,97)" |
| `whitening.png` | F06 | `fig:c5_dt_whitening` (placeholder đã có) | Mỗi bộ dữ liệu có hai nhóm: nhóm có mức lợi whitening lớn nhất và nhóm có mức lợi trung vị. Cùng bộ khóa, chỉ khác phép so khớp: Euclid hay whitening | "…Nhóm được chọn theo hiệu AP cấp nhóm (leather +0,137, pill +0,041, fryum +0,182, pipe fryum +0,077, connector +0,118, metal plate +0,046); ảnh minh họa có hiệu AP ảnh rõ nhất" |
| `dien_bien.png` | F08 | `fig:c5_dt_stage` | Cùng ảnh capsule (MVTec AD) và fryum (VisA), hàng FP16 và hàng Q4T, ở 3 chặng. Bản cũ chỉ có FP16 và 3 bộ dữ liệu: `dien_bien_fp16.png` | **Phải ghi rõ** AP ảnh khác AP nhóm: capsule cấp nhóm 0,592 → 0,472 (FP16), 0,598 → 0,575 (Q4T). Ảnh có mức giảm FP16 lớn nhất, không đại diện |
| `q4t_dinh_tinh.png` | F15 | C5 §Định dạng nén, hoặc C6 §Đánh đổi | Mỗi bộ có nhóm Q4T lợi nhất và nhóm Q4T thiệt nhất, so FP16 với Q4T | "…Lợi nhất: capsule +0,103, cashew +0,052, bracket brown +0,053; thiệt nhất: tile −0,006, pcb2 −0,014, connector −0,019 (AP cấp nhóm)" |
| `pho_tri_rieng.png` | F13 | C6 §Vai trò của bộ nhớ thống kê | (a) Phổ trị riêng của S/n, trước và sau co rút: số điều kiện khoảng 3.000 → 19–26. (b) Phân bố năng lượng đã chuẩn hóa của điểm ảnh lỗi và điểm ảnh bình thường, Euclid so với whitening | "Whitening đẩy điểm ảnh lỗi xa hơn: trung vị z từ 3,09 lên 3,90; tỷ lệ vượt 3σ từ 51,5 % lên 63,0 %. Đổi lại, đuôi của điểm ảnh bình thường dày hơn: tỷ lệ vượt 3σ từ 0,016 % lên 0,26 %" |
| `that_bai.png` | F14 | C6 §Hạn chế | Hai nhóm yếu nhất mỗi bộ (leather, transistor, macaroni2, macaroni1, bracket white, bracket black), mỗi nhóm có ảnh P10 và P50 | Bốn kiểu lỗi đọc được trên hình: lỗi rất nhỏ bị làm mờ (leather), lỗi logic như chân lệch chỗ (transistor), nền có kết cấu gây dương tính sai (macaroni), vật thể mảnh và phản quang (bracket) |
| `dinh_tinh_*_phuluc_*.png` | — | Phụ lục | Ảnh P10, P50, P90 và ảnh bình thường của mọi nhóm | "Ảnh đại diện theo phân vị AP ảnh" |

Các hình F07 (ma trận theo tác vụ), F09 (forest plot), F10 (đường ngân sách), F11 (độ bền) và F12 (thời gian) đã có
trong luận văn dưới dạng pgfplots, nên không xuất thêm.

**Hình bổ sung** (mỗi hình có PNG, PDF và JSON):

- `F07b_chenh_lech`: hiệu Pixel AP E − E4 theo tác vụ × chặng.
- `F09b_doi_chung`: E trừ 4 đối chứng, CI95.
- `F16_dao_dong`: dao động Pixel AP của B1, E4, E.
- `F17_chuoi_27`: chuỗi 27 tác vụ.
- `F18_hai_bo_nho`: tỷ lệ loại mẫu và ΔW.

Toàn bộ số trong các hình này đã được tính lại từ repo và khớp với kết quả đã khoá.
