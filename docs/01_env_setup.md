# 01. Thiết lập môi trường Kaggle và Colab, đo hiệu năng

Mục tiêu: cả nhóm chạy được Qwen2.5-7B-Instruct và Qwen2.5-14B-Instruct (4-bit) trên Kaggle (2×T4, tổng 32GB) và Colab (T4), có số đo thực tế để ước lượng thời gian chạy các bước sau.

## 1. Phần cứng và hệ quả

| | Kaggle | Colab (miễn phí) |
|---|---|---|
| GPU | 2× T4, mỗi card 16GB | 1× T4, khoảng 15GB dùng được |
| Hai GPU | Là hai thiết bị riêng, **không** gộp thành 32GB liền | Không áp dụng |

Hệ quả cho cả đồ án:
- **T4 không hỗ trợ bf16 và FlashAttention-2.** Luôn dùng `fp16` và `attn_implementation="sdpa"` (đã đặt sẵn trong `configs/default.yaml`).
- **Một model 4-bit nên nằm trọn trên một GPU.** Qwen2.5-7B 4-bit cần khoảng 5–6GB, 14B 4-bit khoảng 9–10GB cho trọng số, cộng KV cache và activation. Chia model qua hai GPU (`device_map="auto"`) chạy được nhưng thường chậm hơn vì truyền dữ liệu giữa hai card.
- **Cách dùng hai GPU hiệu quả:** mỗi GPU một việc độc lập (ví dụ GPU0 chạy teacher 14B sinh quỹ đạo, GPU1 chạy 7B trích triple), hoặc chia dữ liệu làm hai nửa.
- Các số trên là ước lượng lý thuyết. **Hãy dùng số đo thật** ở mục 4.

## 2. Chuẩn bị trên Kaggle

1. Tạo notebook mới, `Settings → Accelerator → GPU T4 x2`, bật **Internet**.
2. Tạo Hugging Face token (chỉ cần quyền đọc), lưu vào `Add-ons → Secrets` tên `HF_TOKEN`.
3. Đọc secret trong notebook:
   ```python
   from kaggle_secrets import UserSecretsClient
   import os; os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
   ```
4. File chỉ giữ lại nếu nằm trong `/kaggle/working`. Lưu cache triple, quỹ đạo, adapter ở đó rồi **`Save Version`** hoặc tải ra Drive trước khi session kết thúc.
5. Cache model Hugging Face (`~/.cache/huggingface`) mất khi session mới. Tải lại mỗi lần (7B khoảng vài GB, 14B gần gấp đôi). Nếu thấy chậm, tải trước thành Kaggle Dataset.
6. Kiểm tra hạn mức GPU hằng tuần và giới hạn thời lượng session trong trang Kaggle của bạn. Hạn mức có thể thay đổi nên đừng lên kế hoạch theo con số nhớ trước.

## 3. Chuẩn bị trên Colab

1. `Runtime → Change runtime type → T4 GPU`.
2. Mount Drive để lưu kết quả:
   ```python
   from google.colab import drive; drive.mount("/content/drive")
   ```
   Lưu `outputs/` vào `/content/drive/MyDrive/cirag-vi/outputs/` (tạo symlink hoặc đổi `paths.outputs` trong config).
3. Colab ngắt session bất ngờ. Luôn ghi nối từng dòng (`append_jsonl`) và đặt checkpoint training mỗi 50–100 bước.

## 4. Đo tốc độ và VRAM

Chạy `notebooks/00_env_benchmark.ipynb` trên **cả Kaggle và Colab**. Notebook sẽ:
- Tải từng model ở 4-bit nf4, fp16.
- Với mỗi cấu hình, đo thời gian token đầu tiên (prefill), tốc độ sinh (token/giây), VRAM đỉnh trên từng GPU, ở batch 1 và 4 với prompt dài khoảng 1500 token (mô phỏng prompt Integration có lịch sử).
- Ghi kết quả ra `outputs/benchmarks/env_benchmark_<nền_tảng>.json`.

Điền kết quả vào bảng dưới (B làm, copy từ notebook):

| Nền tảng | Model | GPU | Batch | Prefill (s) | Token/giây | VRAM đỉnh (GB) |
|---|---|---|---|---|---|---|
| Kaggle | Qwen2.5-7B-Instruct 4bit | 1 | 1 | 1.71 | 16.0 | gpu0=6.01 |
| Kaggle | Qwen2.5-7B-Instruct 4bit | 1 | 4 | 6.89 | 23.7 | gpu0=8.42 |
| Kaggle | Qwen2.5-14B-Instruct 4bit | 1 | 1 | 4.34 | 7.1 | gpu0=10.62 |
| Kaggle | Qwen2.5-14B-Instruct 4bit | 1 | 4 | OOM | - | - |
| Kaggle | Qwen2.5-14B-Instruct 4bit | 2 (auto) | 1 | 3.92 | 7.7 | gpu0=5.42, gpu1=6.24 |
| Kaggle | Qwen2.5-14B-Instruct 4bit | 2 (auto) | 4 | 15.58 | 11.8 | gpu0=8.91, gpu1=9.79 |
| Colab | Qwen2.5-7B-Instruct 4bit | 1 | 1 | 1.14 | 16.5 | gpu0=5.57 |
| Colab | Qwen2.5-7B-Instruct 4bit | 1 | 4 | 4.23 | 43.0 | gpu0=6.37 |
| Colab | Qwen2.5-14B-Instruct 4bit | 1 | 1 | 2.37 | 9.4 | gpu0=9.86 |
| Colab | Qwen2.5-14B-Instruct 4bit | 1 | 4 | 8.09 | 20.7 | gpu0=11.18 |


### Dùng số đo để ước lượng thời gian

- **Trích triple (bước nặng nhất):** số lần gọi LLM ≈ 2 × số doc trong corpus (một lần NER, một lần trích triple). Thời gian ≈ (số lần gọi × số token sinh trung bình) / token/giây. Với corpus vài nghìn doc, nếu token/giây ở batch 1 quá thấp thì: dùng batch lớn hơn, rút ngắn prompt, hoặc thử vLLM với checkpoint AWQ (`Qwen/Qwen2.5-7B-Instruct-AWQ`).
- **Chạy CIRAG:** mỗi câu khoảng L lần Integration (tối đa 4) cộng 1.2 đến 1.6 lần ACMG theo paper (Appendix C.4). Nhân với số câu để biết cần bao nhiêu giờ GPU.

## 5. Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `CUDA out of memory` | Giảm batch, giảm `max_new_tokens`, cắt bớt lịch sử, đảm bảo model nằm trên một GPU và GPU kia không bị giữ |
| `bf16 is not supported` | Đổi sang `torch.float16` |
| Cảnh báo `flash_attn` | Bỏ qua, giữ `sdpa` |
| Tải model chậm hoặc 401 | Kiểm tra `HF_TOKEN`, bật Internet |
| Output rác với fp16 | Hiếm, thử giảm batch hoặc dùng AWQ |
| Session ngắt mất kết quả | Ghi nối jsonl và lưu ra Drive hoặc `Save Version` định kỳ |

## 6. Checklist hoàn thành

- [ ] Cả 4 người chạy được notebook benchmark ở ít nhất một nền tảng
- [x] Bảng mục 4 đã điền cho Kaggle và Colab
- [x] Ghi vào `docs/decisions.md` cấu hình chạy được chọn (batch, GPU nào làm gì)

