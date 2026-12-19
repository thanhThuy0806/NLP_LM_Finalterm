# 04. Khung phân loại lỗi (Error Taxonomy) — CIRAG-vi

Tài liệu đầu ra của **Task D3**, dùng làm chuẩn gán nhãn cho **Task D7** (phân tích định tính 60–80 câu sai) và chọn lọc ví dụ cho **Task D8** (Case Study) trên 3 tập dữ liệu: `2WikiMQA` (EN), `ViHERMES` (VI) và `ViDAR` (VI — miền quy chế).

---

## 1. Bảng Taxonomy lỗi (E1–E8)

| Mã | Giai đoạn | Loại lỗi (VI / EN) | Dấu hiệu nhận biết (Tiêu chí gán nhãn) | Ví dụ điển hình (EN / VN) | Hướng cải tiến (Future Work) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E1** | Construction (Retrieval) | **Truy hồi sót tài liệu**<br>*(Retrieval Miss)* | Top-$K$ ($K=10$) văn bản trả về ở vòng $t$ không chứa `doc_id` chứa bằng chứng cần thiết, dù câu truy vấn $a_t$ đã đúng hướng. | Truy vấn đúng tên văn bản quy chế nhưng `bge-m3` xếp Điều luật chứa đáp án nằm ngoài top-10. | Dùng Hybrid Retrieval (BM25 + Dense `bge-m3`) hoặc thêm Cross-Encoder Reranker cho đoạn văn. |
| **E2** | Construction (Triple) | **Trích sai / thiếu bộ ba**<br>*(Triple Extraction Error)* | Văn bản gốc đã nằm trong top-$K$, nhưng bước trích offline (B6) trích thiếu thực thể/quan hệ, gán sai chủ-vị, hoặc không phân giải đại từ (*"này", "đó", "họ"*). | Văn bản ghi *"Quy định này áp dụng từ khóa 2021"*, nhưng triple trích ra là `("Quy định này", "áp dụng từ", "khóa 2021")` làm mất tên văn bản. | Fine-tune bộ trích OpenIE cho miền pháp lý/quy chế, hoặc bổ sung tiêu đề văn bản vào từng câu trước khi trích. |
| **E3** | Construction / ACMG | **Mất điều kiện / ngoại lệ trong quy chế VN**<br>*(Loss of Regulatory Conditions & Exceptions)* | Bộ ba `(S, P, O)` làm rơi rụng các mệnh đề ràng buộc đặc thù của văn bản quy chế (ngưỡng điểm, thời hạn, khóa/ngành áp dụng, *"trừ trường hợp..."*), khiến đáp án bị thiếu ý hoặc sai đối tượng. | ViDAR hỏi chuẩn TOEIC cho khóa 2023 ngành Luật kinh tế, nhưng triple chỉ giữ `("Luật kinh tế", "yêu cầu", "TOEIC 500")` mà bỏ mất vế `"(từ 2021 trở đi: 520)"`. | Tận dụng ACMG leo tầng lên Sentence/Passage sớm hơn đối với câu hỏi có từ khóa điều kiện (*"trừ"*, *"khóa"*, *"từ năm"*). |
| **E4** | Integration ($K_D$) | **Chọn sai nhánh / lọc nhầm nhiễu**<br>*(Wrong Branch / Filtering Error)* | Tập ứng viên $\hat{T}_t$ có chứa bộ ba đúng, nhưng $K_D$ lọc bỏ bộ ba bắc cầu (ra `{"fact": []}` như đã thấy ở test D2) hoặc giữ lại bộ ba nhiễu khiến câu hỏi bước sau $a_{t+1}$ đi lạc hướng. | Giữ nhầm bộ ba về *"đào tạo niên chế"* thay vì *"đào tạo tín chỉ"*, dẫn đến vòng 2 tìm sai điều khoản. | Tăng số lượng và độ đa dạng quỹ đạo Distillation (>500 mẫu), cải thiện prompt few-shot nhấn mạnh giữ bridge facts. |
| **E5** | Integration ($K_D$) | **Thiếu hop cuối / dừng sai thời điểm**<br>*(Missing Final Hop / Premature Stopping)* | $K_D$ xuất `<no question>` quá sớm khi mới giải được 1–2 hop, hoặc lặp lại câu hỏi cũ đến hết $L=4$ bước mà vẫn chưa chạm tới hop cuối cùng. | Câu hỏi 3-hop trên ViHERMES nhưng hệ thống dừng ở bước 2 nên thiếu thông tin về cơ quan thực hiện ở hop 3. | Tăng $L$ linh hoạt theo độ phức tạp câu hỏi; phạt lặp truy vấn (query repetition check) trong vòng lặp ICI. |
| **E6** | Integration / ACMG | **Lỗi parse & sai định dạng**<br>*(Parsing / Format Error)* | Model không xuất đủ 3 thẻ `[[ ## thought ## ]]`, `[[ ## fact_after_filter ## ]]`, `[[ ## question ## ]]`, vỡ cấu trúc JSON, hoặc tự viết lại triple thành câu văn làm trượt ánh xạ provenance (`triple -> sent_id -> doc_id`). | Teacher/Student viết lại `("A", "là", "B")` thành `"A là B"`, khiến bước chiếu ngược không tìm được `sent_id` gốc cho ACMG. | Dùng cơ chế chọn theo chỉ số (`{"fact_ids": [0, 2]}`) hoặc constrained decoding (JSON schema). |
| **E7** | ACMG ($M_R$) | **Lỗi phân tầng ACMG / Ảo giác**<br>*(ACMG Granularity Mismatch / Hallucination)* | Thông tin ở tầng `Triple` chưa đủ nhưng $M_R$ không xuất `Unanswerable` mà tự suy diễn/bịa đáp án; hoặc đã leo lên `Passage` nhưng tổng hợp sai logic (so sánh nhầm năm sinh, tính sai số). | Ở tầng Triple chỉ có 1 vế thông tin, $M_R$ vẫn chốt đáp án thay vì leo lên tầng Sentence/Passage. | Huấn luyện một bộ định tuyến mức chi tiết nhẹ (Lightweight Granularity Router — hướng Future Work của paper gốc). |
| **E8** | Evaluation | **Lỗi chuẩn hóa & False Negative của độ đo**<br>*(Normalization / Metric Artifact)* | Hệ thống trả lời **đúng về ngữ nghĩa**, nhưng bị chấm sai do khác biệt cách viết (số `03` vs `3`, `3,5` vs `3.5`, tên viết tắt `KLTN` vs `khóa luận tốt nghiệp`, hoặc đáp án dài trên ViHERMES/ViDAR bị `Token F1` thấp). | Đáp án chuẩn: *"3 tháng"*, hệ thống trả lời *"03 tháng kể từ ngày có quyết định"* $\rightarrow$ EM = 0, F1 thấp dù đúng hoàn toàn. | Chuẩn hóa Unicode NFC, đồng nhất số/dấu câu trong `eval.py`, và dùng `LLM-as-a-Judge` làm độ đo chính cho tiếng Việt. |

---

## 2. Quy tắc gán nhãn (Áp dụng cho Task D7)

1. **Nguyên tắc Root Cause (Lỗi gốc đầu tiên):** Nếu một câu hỏi mắc nhiều lỗi dây chuyền (ví dụ: `E2` trích sai triple $\rightarrow$ `E4` chọn sai nhánh $\rightarrow$ `E7` trả lời sai), chỉ điền **1 mã lỗi chính** (`primary_error_code`) cho lỗi xảy ra **sớm nhất** trong pipeline để tổng tỷ lệ phân bố lỗi bằng 100%. Các lỗi kéo theo ghi vào cột `secondary_error_code`.
2. **Tách riêng E8 (Metric Artifact):** Luôn tách các câu hệ thống trả lời đúng về ngữ nghĩa nhưng bị `EM/F1` chấm thấp vào nhóm **E8**. Số liệu này dùng để biện minh trực tiếp trong báo cáo cho việc nhóm bổ sung `LLM-as-a-Judge` trên tiếng Việt.
3. **Đánh dấu Case Study cho Task D8:** Khi soi lỗi, nếu gặp câu hỏi điển hình (ví dụ: Baseline sai nhưng CIRAG đúng nhờ ACMG leo tầng, hoặc lỗi đặc thù `E3` của quy chế VN), đánh dấu `yes` ở cột `good_for_case_study` để rút nhanh vào báo cáo.

---

## 3. Kế hoạch lấy mẫu cho bước D7 (60–80 câu sai)

Lấy mẫu ngẫu nhiên có phân tầng từ tập các câu dự đoán sai của hệ thống chính (`cirag_student`):
- **`2WikiMQA` (EN):** 20–25 câu sai (`EM = 0`).
- **`ViHERMES` (VI):** 20–25 câu sai (`judge_score = 0` hoặc `F1 < 0.4`).
- **`ViDAR` (VI):** 20–30 câu sai (`judge_score = 0` hoặc `F1 < 0.4`, ưu tiên soi kỹ nhóm lỗi `E3`).

---

## 4. Hướng dẫn dùng file `error_analysis_template.csv`

- Điền kết quả soi lỗi vào file `error_analysis_template.csv` (xóa 3 dòng ví dụ mẫu `EX_01`–`EX_03` trước khi thống kê).
- Ý nghĩa các cột chính:
  - `primary_error_code`: Chỉ điền đúng 1 mã trong `{E1, E2, E3, E4, E5, E6, E7, E8}`.
  - `secondary_error_code`: Để trống nếu không có lỗi kéo theo.
  - `granularity_used`: Lấy từ prediction output (`triple`, `sentence`, `document`, `default`).
  - `good_for_case_study`: `yes` hoặc `no`.

---

## 5. Checklist

- [x] Chốt bảng Error Taxonomy E1–E8 (đủ 2 ngôn ngữ VI/EN cho báo cáo)
- [x] Tạo file mẫu `error_analysis_template.csv`
- [ ] (Task D7) Lấy mẫu 60–80 câu sai từ kết quả `cirag_student` và gán nhãn
- [ ] (Task D7) Tổng hợp bảng tỷ lệ % từng loại lỗi E1–E8 theo từng dataset
- [ ] (Task D8) Chọn 2–3 Case Study tiêu biểu từ các dòng `good_for_case_study = yes`