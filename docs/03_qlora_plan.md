# 03. Kế hoạch Trajectory Distillation thu nhỏ (QLoRA trên Kaggle 2×T4)

Nguồn: mục 3.5, công thức 7–8, Appendix B.4 và C.3 của paper.

## 1. Paper làm gì

- **Teacher** (Qwen-max) chạy vòng ICI trên tập train, sinh **quỹ đạo** $\xi = \{(y_t, o_{t+1})\}$, trong đó $y_t = (r_t, \tilde{T}_t, a_{t+1})$ là quyết định Integration (lý do, triple lõi, query tiếp theo), $o_{t+1} = \hat{T}_{t+1}$ là kết quả retriever trả về (công thức 7).
- **Student** (Qwen2.5-7B-Instruct) được fine-tune để dự đoán $y_t$, điều kiện trên $x, I$ và lịch sử $\tau_{<t}$. Observation $o$ chỉ là **ngữ cảnh**, không là mục tiêu học (công thức 8), nghĩa là chỉ tính loss trên $y_t$.
- Thiết lập paper: 3000 quỹ đạo từ train của HotpotQA, 2Wiki, MuSiQue; LoRA rank 64, 2 epoch, batch 2, lr $2\times 10^{-4}$; 4 GPU A6000 48GB trong khoảng 3 giờ.
- Độ nhạy theo số quỹ đạo (Appendix C.3, bảng 8, đánh giá trên 100 câu): 1000 quỹ đạo $\rightarrow$ F1 2Wiki 63.2; 2000 $\rightarrow$ 65.9; 3000 $\rightarrow$ 67.6; 4000 $\rightarrow$ 68.4.
- Ablation w/o TD (bảng 2): bỏ distillation làm F1 giảm rõ (2Wiki 68.1 $\rightarrow$ 59.7, MuSiQue 40.9 $\rightarrow$ 33.1). Đây là kết quả nhóm muốn kiểm chứng ở quy mô nhỏ.

## 2. Kế hoạch của nhóm (thu nhỏ — 100% GPU miễn phí)

| Hạng mục      | Paper               | Nhóm (Phương án 2)                                                |
| ------------- | ------------------- | ----------------------------------------------------------------- |
| Teacher       | Qwen-max (API)      | `Qwen/Qwen2.5-14B-Instruct` 4-bit NF4 trên Kaggle 2×T4            |
| Student       | Qwen2.5-7B-Instruct | Giữ nguyên, nạp 4-bit NF4                                         |
| Số quỹ đạo    | 3000                | **500** (250 EN + 250 VN; mở rộng nếu còn quota)                  |
| Phương pháp   | LoRA, rank 64       | **QLoRA** nf4, rank **16** (alpha 32; tránh overfit trên 500 mẫu) |
| Epoch         | 2                   | **2**                                                             |
| Learning rate | $2\times 10^{-4}$   | $2\times 10^{-4}$                                                 |
| Phần cứng     | 4× A6000 48GB       | Kaggle 2× T4 16GB (100% miễn phí)                                 |

Điểm cần lưu ý: teacher nhóm (14B) yếu hơn Qwen-max và số quỹ đạo ít hơn, nên bù bằng **lọc quỹ đạo chất lượng** (mục 4). Báo cáo ghi rõ đây là khác biệt so với paper.

## 3. Dữ liệu train (500 câu song ngữ EN + VN)

- **Thành phần:** 500 câu lấy từ tập train tách biệt hoàn toàn với Eval (nhận từ A3, A5):
  - **250 câu EN** từ `2WikiMQA` (train split). Corpus truy hồi dựng theo cách IRCoT từ chính các câu train này.
  - **250 câu VN** từ `ViHERMES` (lọc `hop_level` 2–3). Dùng chung **corpus 998 văn bản** có sẵn của ViHERMES.
- **Kiểm tra không rò rỉ (Zero Leakage):**
  - Với `2WikiMQA`: kiểm tra trùng theo `id`.
  - Với `ViHERMES`: file gốc có cột `id` lặp lại (`q1, q2, q3`), do đó bắt buộc kiểm tra không trùng theo **cả unique ID mới tạo lẫn `source_tuple_id`** giữa tập train và eval.
  - Lưu danh sách ID đã chốt tại `data/splits/train_ids.json`.

## 4. Quy trình (Đồng bộ Checklist v2)

1. **Sinh quỹ đạo (D4):** chạy ICI với Teacher 14B trên 500 câu train, dùng cache triple từ B. Lưu từng dòng ra `outputs/trajectories/teacher_raw.jsonl`.
2. **Lọc quỹ đạo (D5 — Rejection Sampling):** giữ quỹ đạo thỏa cả 3 điều kiện:
   - Đúng format (parse được `thought`, `fact_after_filter`, `question` ở mọi bước).
   - Kết thúc sạch bằng `<no question>` hoặc đạt $L=4$.
   - Đáp án ACMG cuối đạt chuẩn:
     - **2WikiMQA (EN):** khớp `EM` hoặc `Token F1` cao.
     - **ViHERMES (VN):** đáp án dài nên bỏ EM, lọc theo **`Token F1 >= 0.4`** hoặc dùng chính **Teacher 14B chấm LLM-as-a-Judge (`score = 1`)**.
   - Ghi lại tỉ lệ giữ lại. Nếu sau lọc còn dưới ~300 quỹ đạo, nới nhẹ ngưỡng F1/Judge hoặc sinh bù thêm mẫu.
3. **Dựng dữ liệu SFT & Che loss (D5 — `build_sft.py`):** chuyển mỗi quỹ đạo thành hội thoại đa lượt ChatML: lượt `user` chứa $(I, x, \hat{T}_1, \text{lịch sử}, \hat{T}_t)$, lượt `assistant` chứa $y_t$. **Mask `label = -100` toàn bộ token ngoài lượt `assistant`** (che observation) để khớp công thức 8.
4. **Huấn luyện QLoRA (D6 — `train_qlora.py`):** chạy trên 1 GPU T4 theo cấu hình mục 5.
5. **Bàn giao (D6):** lưu LoRA adapter, viết hướng dẫn nạp (`PeftModel.from_pretrained`), ghi số bước, VRAM đỉnh và loss cuối.

## 5. Cấu hình QLoRA (khởi điểm cho 1× T4 16GB)

```yaml
quantization: nf4, double_quant: true, compute_dtype: float16   # T4 không hỗ trợ bf16 native
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
train:
  epochs: 2
  lr: 2e-4
  scheduler: cosine
  warmup_ratio: 0.05
  per_device_batch: 1
  grad_accum: 8          # Effective batch size = 8
  max_seq_len: 2048      # Khởi điểm an toàn cho 1x T4 (tăng 3072 nếu dư VRAM)
  gradient_checkpointing: true
  fp16: true
  optim: paged_adamw_8bit
  save_steps: 50
  logging_steps: 10
```

Quy tắc điều chỉnh:

- OOM $\rightarrow$ giảm `max_seq_len` xuống 1536, giữ batch 1, tăng `grad_accum`.
- Loss nhảy hoặc NaN với `fp16` $\rightarrow$ hạ `lr` xuống `1e-4`, bật `max_grad_norm=1.0`, kiểm tra lại mask loss.
- Dư VRAM/thời gian $\rightarrow$ thử tăng `max_seq_len=3072` trước khi nghĩ đến rank 32.

## 6. Cách dùng hai GPU của Kaggle

- **Phương án khuyến nghị:** huấn luyện trên GPU 0 (`CUDA_VISIBLE_DEVICES=0`), đồng thời GPU 1 chạy việc khác (sinh thêm quỹ đạo hoặc đánh giá). Không cần DDP để tránh lỗi thiết lập trên Kaggle.
- Lưu checkpoint mỗi 50 bước ra `/kaggle/working` rồi `Save Version`. Nếu session ngắt thì tiếp tục bằng `resume_from_checkpoint`.

## 7. Đánh giá Student (để so sánh với paper)

| So sánh                                        | Mục đích                                                                                                                   |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Student đã distill vs 7B chưa distill (w/o TD) | Kiểm chứng bảng 2 của paper trên cả EN và VN                                                                               |
| Student vs Teacher 14B                         | Đo khoảng cách hiệu năng còn lại                                                                                           |
| Phân bố granularity có/không TD                | Kiểm chứng hình 5 (tỉ lệ dừng ở triple giảm khi bỏ TD)                                                                     |
| Chi phí: số lần gọi LLM, latency               | Chứng minh lợi ích tốc độ của Student 7B                                                                                   |
| Khái quát sang tập **ViDAR**                   | Kiểm tra khả năng chuyển miền (Student học trên 2WikiMQA + ViHERMES, đánh giá trên quy chế ViDAR chưa từng thấy lúc train) |

## 8. Rủi ro và phương án dự phòng

| Rủi ro                             | Phương án                                                                                                               |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Teacher 14B sinh quá chậm          | Giảm xuống 300–400 quỹ đạo hoặc chia đều cho 4 tài khoản Kaggle chạy song song                                          |
| Quỹ đạo sau lọc quá ít (< 300)     | Nới điều kiện lọc (hạ ngưỡng F1 cho ViHERMES) và ghi rõ tỉ lệ lọc vào báo cáo                                           |
| Hết quota GPU trước khi train xong | Dùng checkpoint gần nhất; báo cáo số bước thực tế                                                                       |
| Student cải thiện ít               | Vẫn hợp lệ: dùng error analysis giải thích (teacher 14B, số lượng 500 mẫu so với bảng 8 của paper), đưa vào Limitations |

## 9. Ghi nhận đầu ra Task D2 (Điền sau khi chạy test)

- **Notebook Teacher 14B (Kaggle 2×T4):** `notebooks/test_teacher_14b.ipynb`
  - Teacher model : Qwen/Qwen2.5-14B-Instruct (4-bit NF4)
  - Thời gian nạp model : 268.4s
  - Tốc độ trung bình : EN=6.88 tok/s | VI=7.87 tok/s
  - Độ trễ trung bình/bước: 17.20s
  - Format chuẩn 3 thẻ : EN=True | VI=True
  - Peak VRAM : {'GPU_0': {'alloc_GB': 3.32, 'peak_GB': 4.31}, 'GPU_1': {'alloc_GB': 5.98, 'peak_GB': 6.63}}
  - Ngoại suy 500 quỹ đạo (~2.5 bước/câu): ~5.97 giờ GPU Kaggle

- **Train Split 500 câu:** `data/splits/train_500.jsonl`

=== AUDIT: 2WikiMQA (EN) ===
Train: 250 (unique IDs: 250, unique Qs: 250)
Eval : 200 (unique IDs: 200, unique Qs: 200)
[1] Trùng ID : 0
[2] Trùng Question : 0
[3] Trùng doc_id ngữ cảnh: 2 / 486 eval docs
=== AUDIT: ViHERMES (VI) ===
Train: 250 (unique IDs: 250, unique Qs: 250)
Eval : 200 (unique IDs: 200, unique Qs: 200)
[1] Trùng ID : 0
[2] Trùng Question : 0
[3] Trùng doc_id ngữ cảnh: 153 / 309 eval docs

=== AUDIT TASK D4: teacher_trajectories.jsonl ===
Tổng số quỹ đạo : 500 / 500
Phân bố ngôn ngữ: {'en': 250, 'vi': 250}
Số câu bị thiếu : 0
Đúng format 3 thẻ ở mọi bước : 500/500
Kết thúc bằng <no question> : 266/500
Dự kiến qua lọc sơ bộ D5 : EN=207/250 | VI=111/250 | Tổng=318

=== TRAINING SUMMARY (D6) ===
{
"base_model": "Qwen/Qwen2.5-7B-Instruct",
"train_file": "/content/drive/MyDrive/CIRAG/sft_d5/sft_train.jsonl",
"num_train_samples": 324,
"lora_r": 16,
"lora_alpha": 32,
"lora_dropout": 0.05,
"learning_rate": 0.0002,
"epochs": 2.0,
"effective_batch_size": 8,
"max_seq_len": 2560,
"global_steps": 82,
"train_loss": 0.1836,
"peak_vram_gb": 13.9,
"runtime_seconds": 4967.63,
"final_adapter_dir": "/content/drive/MyDrive/CIRAG/student_qwen7b_qlora/final_adapter"
}

## 10. Checklist

- [x] Đọc xong mục 3.5, công thức 7–8, Appendix B.4, C.3
- [x] Chạy test Teacher 14B trên Kaggle 2×T4 và điền số liệu mục 9
- [x] Chốt train split 500 câu (kiểm tra 0 trùng lặp với Eval)
- [x] Chạy `build_sft.py --make_dummy` để kiểm chứng dựng SFT & che loss
- [ ] Chạy `train_qlora.py --max_steps 20` trên dữ liệu giả để đo VRAM và tốc độ/bước
