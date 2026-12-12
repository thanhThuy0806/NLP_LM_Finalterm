# 03. Kế hoạch Trajectory Distillation thu nhỏ (QLoRA trên Kaggle 2×T4)

Nguồn: mục 3.5, công thức 7–8, Appendix B.4 và C.3 của paper.

## 1. Paper làm gì

- **Teacher** (Qwen-max) chạy vòng ICI trên tập train, sinh **quỹ đạo** ξ = {(y_t, o_{t+1})}, trong đó y_t = (r_t, T̃_t, a_{t+1}) là quyết định Integration (lý do, triple lõi, query tiếp theo), o_{t+1} = T̂_{t+1} là kết quả retriever trả về (công thức 7).
- **Student** (Qwen2.5-7B-Instruct) được fine-tune để dự đoán y_t, điều kiện trên x, I và lịch sử τ_<t. Observation o chỉ là **ngữ cảnh**, không là mục tiêu học (công thức 8), nghĩa là chỉ tính loss trên y_t.
- Thiết lập paper: 3000 quỹ đạo từ train của HotpotQA, 2Wiki, MuSiQue; LoRA rank 64, 2 epoch, batch 2, lr 2e-4; 4 GPU A6000 48GB trong khoảng 3 giờ.
- Độ nhạy theo số quỹ đạo (Appendix C.3, bảng 8, đánh giá trên 100 câu): 1000 quỹ đạo → F1 2Wiki 63.2; 2000 → 65.9; 3000 → 67.6; 4000 → 68.4. Tức là 1000 quỹ đạo đã cho kết quả khá, lợi ích giảm dần sau 3000.
- Ablation w/o TD (bảng 2): bỏ distillation làm F1 giảm rõ (2Wiki 68.1 → 59.7, MuSiQue 40.9 → 33.1). Đây là kết quả nhóm muốn kiểm chứng ở quy mô nhỏ.

## 2. Kế hoạch của nhóm (thu nhỏ)

| Hạng mục | Paper | Nhóm |
|---|---|---|
| Teacher | Qwen-max (API) | Qwen2.5-14B-Instruct 4-bit chạy trên Kaggle (hoặc API nếu có ngân sách) |
| Student | Qwen2.5-7B-Instruct | Giữ nguyên, nạp 4-bit |
| Số quỹ đạo | 3000 | **500** (dự phòng mở rộng đến 1000 nếu còn quota) |
| Phương pháp | LoRA, rank 64 | **QLoRA** nf4, rank **16–32** (khởi điểm 16, alpha 32) |
| Epoch | 2 | **2** |
| Learning rate | 2e-4 | 2e-4 |
| Phần cứng | 4× A6000 48GB | Kaggle 2× T4 16GB |

Điểm cần lưu ý: teacher nhóm (14B) yếu hơn Qwen-max, nên chất lượng quỹ đạo thấp hơn. Bù bằng **lọc quỹ đạo** (mục 4). Báo cáo ghi rõ đây là khác biệt so với paper.

## 3. Dữ liệu train

- Lấy từ **train split** của HotpotQA, 2Wiki, MuSiQue, **tách riêng hoàn toàn** khỏi subset đánh giá (kiểm tra bằng id; lưu danh sách id train ở `data/splits/train_ids.json`).
- 500 câu train, trộn đều ba tập (khoảng 170 mỗi tập). Nếu có train tiếng Việt thì thêm một phần nhỏ; nếu không có, ghi nhận student chỉ học từ EN và đánh giá chuyển ngữ ở tập VN.
- Corpus truy hồi cho train: dựng như subset đánh giá (cách IRCoT) từ chính các câu train này.

## 4. Quy trình

1. **Sinh quỹ đạo (D3):** chạy ICI với teacher 14B trên 500 câu train, cache triple từ B. Lưu mỗi bước (x, T̂_1, H, T̂_t, y_t) ra `outputs/trajectories/teacher.jsonl`, ghi nối từng dòng.
2. **Lọc (D4), rejection sampling:** giữ quỹ đạo thỏa cả ba điều kiện:
   - đúng format (parse được thought, triple, query ở mọi bước),
   - kết thúc bằng `<no question>` hoặc đạt L,
   - đáp án ACMG cuối khớp gold (EM hoặc F1 cao).
   Ghi lại tỉ lệ giữ lại. Nếu còn dưới khoảng 300 quỹ đạo thì tăng số câu train lên.
3. **Dựng SFT (D4):** mỗi quỹ đạo thành một hội thoại nhiều lượt: lượt người dùng chứa (I, x, T̂_1, lịch sử, ứng viên T̂_t), lượt trợ lý chứa y_t. **Chỉ tính loss trên lượt trợ lý** (che token của observation) để khớp công thức 8.
4. **Huấn luyện (D5):** QLoRA trên một T4, xem cấu hình bên dưới.
5. **Bàn giao (D6):** lưu adapter, README cách nạp (`PeftModel.from_pretrained`), ghi số bước và loss cuối.

## 5. Cấu hình QLoRA (khởi điểm)

```yaml
quantization: nf4, double_quant: true, compute_dtype: float16   # T4: không dùng bf16
lora: {r: 16, alpha: 32, dropout: 0.05,
       target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]}
train: {epochs: 2, lr: 2e-4, scheduler: cosine, warmup_ratio: 0.03,
        per_device_batch: 1, grad_accum: 8,        # batch hiệu dụng 8
        max_seq_len: 4096, gradient_checkpointing: true, fp16: true,
        optim: paged_adamw_8bit, save_steps: 50, logging_steps: 10}
```

Quy tắc điều chỉnh:
- OOM → giảm `max_seq_len` (cắt bớt lịch sử cũ), giữ batch 1, tăng `grad_accum`.
- Loss không giảm hoặc nhảy → hạ lr còn 1e-4, kiểm tra mask loss.
- Dư VRAM/thời gian → thử rank 32.
- `fp16` đôi khi mất ổn định; nếu loss thành NaN thì giảm lr và bật `max_grad_norm=1.0`.

## 6. Cách dùng hai GPU của Kaggle

- **Phương án khuyến nghị:** huấn luyện trên GPU 0, đồng thời GPU 1 chạy việc khác (ví dụ sinh thêm quỹ đạo hoặc đánh giá baseline). Không cần DDP.
- DDP qua `accelerate` có thể nhân đôi tốc độ nhưng dễ lỗi trên Kaggle, chỉ thử khi đã có bản chạy ổn một GPU.
- Lưu checkpoint mỗi 50 bước ra `/kaggle/working` rồi `Save Version`. Nếu session ngắt thì tiếp tục bằng `resume_from_checkpoint`.

## 7. Đánh giá student (để so sánh với paper)

| So sánh | Mục đích |
|---|---|
| Student đã distill vs 7B chưa distill (w/o TD) | Kiểm chứng bảng 2 của paper |
| Student vs teacher 14B | Xem khoảng cách còn lại |
| Phân bố granularity có/không TD | Kiểm chứng hình 5 (tỉ lệ triple giảm khi bỏ TD) |
| Chi phí: số lần gọi, latency | Chứng minh lợi ích hiệu quả |
| Tập VN | Xem student học từ EN có chuyển sang VN không |

Ngoài ra, nếu còn quota, huấn luyện thêm bản 250 quỹ đạo để vẽ **đường cong độ nhạy theo số quỹ đạo** (nhỏ hơn bảng 8 của paper).

## 8. Rủi ro và phương án dự phòng

| Rủi ro | Phương án |
|---|---|
| Teacher 14B sinh quá chậm | Giảm xuống 300 quỹ đạo, hoặc dùng API cho teacher |
| Quỹ đạo sau lọc quá ít | Nới điều kiện lọc (chấp nhận F1 ≥ ngưỡng) và ghi vào báo cáo |
| Hết quota GPU trước khi train xong | Dùng checkpoint gần nhất; báo cáo số bước thực tế |
| Student không cải thiện | Vẫn hợp lệ: dùng error analysis giải thích (teacher yếu, ít dữ liệu, lệch ngôn ngữ), đưa vào Future Work |

## 9. Checklist

- [ ] Đọc xong mục 3.5, công thức 7–8, Appendix B.4, C.3
- [ ] Chốt teacher, danh sách id train (không trùng subset đánh giá)
- [ ] Viết xong định dạng SFT (che loss ngoài y_t)
- [ ] Thử huấn luyện 20 bước trên Kaggle T4 để đo thời gian mỗi bước, ngoại suy tổng giờ cần
- [ ] Ghi quyết định vào `docs/decisions.md`
