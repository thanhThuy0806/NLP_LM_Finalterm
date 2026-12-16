# Nhật ký quyết định

| Ngày | Quyết định | Lý do | Người ghi |
|---|---|---|---|
| 12/12 | Backbone: Qwen2.5-7B-Instruct 4-bit; teacher: Qwen2.5-14B-Instruct 4-bit | Chạy được trên Kaggle 2×T4 và Colab T4 | |
| 17/12 | Cấu hình chạy: ưu tiên `batch=4` cho trích triple/inference (Colab T4 đạt 43.8 tok/s cho 7B và 20.7 tok/s cho 14B không OOM; Kaggle 2xT4 chạy song song 7B `batch=4` 23.7 tok/s/GPU hoặc 14B `2gpu_auto` `batch=4` 11.8 tok/s) | Dựa trên số đo thực tế từ B1 (`docs/01_env_setup.md`); Colab nhanh và tiết kiệm VRAM hơn nhờ stack PyTorch/CUDA mới hơn, còn Kaggle lợi thế chạy song song 2 GPU | Vy (B) |
| 17/12 | Kế thừa logic ICI từ repo CIRAG nhưng tự cài toàn bộ ACMG (`Unanswerable`) và 3 baseline dùng chung `FAISS` + `HFBackend` | Khảo sát B2 (`docs/02_code_survey.md`): repo gốc CIRAG không có code ACMG/prompt VN; repo KiRAG cần train Aligner riêng; repo IRCoT dùng stack cũ | Vy (B) |

