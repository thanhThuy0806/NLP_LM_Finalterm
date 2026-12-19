# 02b. Khảo sát mã nguồn tham khảo (B2)

Tổng hợp khảo sát mã nguồn chính thức của CIRAG (kết hợp báo cáo đối chiếu mục 7 của C) và các repo baseline (KiRAG, IRCoT) nhằm xác định thành phần tái sử dụng và phần nhóm cần tự cài đặt trên hạ tầng GPU T4 miễn phí.

## 1. Bảng so sánh các mã nguồn tham khảo

| Repo | Thành phần tái sử dụng / tham khảo được | Thành phần cần tự sửa / viết mới |
|---|---|---|
| **CIRAG** (`github.com/52566rz/CIRAG`) | - Luồng vòng lặp ICI (`src/cirag/CIRAG.py:740-781`)<br>- Cơ chế parse output bằng regex `\[\[ ## (\w+) ## \]\]` + `ast.literal_eval()` và khớp ngược triple ứng viên bằng `difflib.get_close_matches()` (`rerank_genedata_sllm.py`)<br>- Prompt filter tiếng Anh (`prompt/prompts/filter.json`)<br>- Điều kiện dừng `<no question>` và `it = 4` | - Không có file LICENSE cấp repository (chỉ có header Apache 2.0 ở vài file dependency)<br>- **Không có mã nguồn ACMG và logic từ chối `Unanswerable`** $\rightarrow$ nhóm tự cài đặt `acmg.py` theo Mục 3.4 & Appendix A.3 của paper<br>- Không có prompt tiếng Việt $\rightarrow$ nhóm tự Việt hóa (A6)<br>- Đổi backend gọi LLM sang `HFBackend` 4-bit (`src/cirag/llm/backend.py`) và kiểm soát độ dài lịch sử `old_message` để tránh OOM trên T4 |
| **KiRAG** (`github.com/jyfang6/kirag`) | - Cấu trúc `BGERetriever` kết hợp dense retrieval<br>- Cơ chế trích và lưu cache triple offline (`cached_kg_triples_file`)<br>- Luồng mở rộng chuỗi triple tuyến tính 1 nhánh mỗi bước cho Baseline 2 (`irag_greedy.py`) | - Bản gốc yêu cầu huấn luyện riêng `Reasoning Chain Aligner`. Để so sánh công bằng và tiết kiệm quota GPU, Baseline 2 giữ cơ chế greedy 1 triple/bước nhưng dùng trực tiếp backbone `Qwen2.5-7B-Instruct 4-bit` + retriever BGE chung của nhóm |
| **IRCoT** (`github.com/StonyBrookNLP/ircot`) | - Cách dựng corpus cho tập `2WikiMultiHopQA`<br>- Bộ 3 hệ thống đối chứng chuẩn: `No-retrieval`, `NativeRAG` (truy hồi 1 lần), và `iRAG` lặp đa bước | - Mã nguồn gốc phụ thuộc framework cũ `CommaQA`, Elasticsearch và OpenAI Codex. Nhóm cài gọn cả 3 baseline vào `src/cirag/baselines/` dùng chung `FAISS` và `HFBackend` |

## 2. Chốt 7 mục đối chiếu repo CIRAG (Mục 7 của `02_cirag_pseudocode.md`)

- [x] **Truy cập, license, khả năng chạy lại:** Truy cập được, có hướng dẫn chạy trong `README.md`, nhưng không có LICENSE cấp repo và thiếu phần ACMG $\rightarrow$ chỉ kế thừa logic ICI, không chạy nguyên xi repo gốc.
- [x] **`a_1` có bằng `x` không:** **Đúng** (`query1 = query` ở vòng đầu tại `CIRAG.py:740`, từ vòng 2 trở đi mới cập nhật `query1 = addtional_query`).
- [x] **Parse Integration & `fact_after_filter`:** Tách field bằng regex `\[\[ ## (\w+) ## \]\]`, parse list triple bằng `ast.literal_eval()`, validate bằng Pydantic và đối chiếu lại tập ứng viên bằng `difflib.get_close_matches()`. Nhóm giữ lại mẹo `get_close_matches()` để chống lỗi mất provenance khi model 7B sinh lệch ký tự.
- [x] **Nối `T̂_t` và `T̃_t` vào prompt:** Vòng 1 đưa `query + fact_before_filter`; các vòng sau nối tiếp assistant message (`thought`, `fact_after_filter`, `question`) và user message (`fact_before_filter` mới) vào `old_message`. Repo không cắt độ dài $\rightarrow$ nhóm cần giới hạn lịch sử / `max_new_tokens` nếu gần chạm ngưỡng VRAM T4.
- [x] **Mẫu từ chối ở ACMG:** Không tồn tại trong repo gốc $\rightarrow$ nhóm tự cài theo paper, kiểm tra chuỗi `Unanswerable` (không phân biệt hoa thường) và mặc định trả về đáp án mức `document` nếu cả 3 tầng đều từ chối.
- [x] **Dừng sớm & cumulative set:** Dừng khi gặp `<no question>` hoặc đủ `it = 4` vòng. Tập `top_k_facts_new` được cộng dồn (chỉ append triple chưa có) và giữ nguyên khi dừng sớm.
- [x] **Prompt tiếng Việt:** Repo không có $\rightarrow$ nhóm tự dịch kèm ví dụ few-shot quy chế VN (A6) và giữ nguyên thẻ `<no question>`, `Unanswerable` để dùng chung parser.
