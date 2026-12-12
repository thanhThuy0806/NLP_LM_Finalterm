# CIRAG-vi: Multi-hop QA với iRAG dựa trên triple (đồ án LM)

Bài tham khảo: CIRAG (ACL 2026, `aclanthology.org/2026.acl-long.1203`). Thời gian: 06/12 – 30/12/2026.
Nhóm 4 người: A (Data, Eval), B (Retrieval, Triple, Baseline), C (CIRAG), D (Distillation, Phân tích).

## Cấu trúc thư mục

```
cirag-vi/
├── README.md
├── requirements.txt
├── configs/default.yaml        # tham số duy nhất cho mọi script (K=10, N=30, L=4, ...)
├── docs/
│   ├── 01_env_setup.md         # môi trường Kaggle/Colab + bảng đo tốc độ, VRAM
│   ├── 02_cirag_pseudocode.md  # pseudo-code ICI + ACMG, đối chiếu repo CIRAG
│   ├── 03_qlora_plan.md        # kế hoạch distillation thu nhỏ
│   └── schema.md               # định dạng file input/output dùng chung
├── notebooks/                  # notebook chạy trên Kaggle/Colab (gọi code trong src/)
│   └── 00_env_benchmark.ipynb
├── src/cirag/
│   ├── data/        (A)        # subset, corpus
│   ├── eval/        (A)        # EM, F1, Recall@k
│   ├── llm/         (B)        # backend LLM 4-bit dùng chung
│   ├── retrieval/   (B)        # index, retriever, rerank triple
│   ├── triples/     (B)        # trích triple + cache
│   ├── baselines/   (B)        # no-retrieval, NativeRAG, iRAG greedy
│   ├── ici_acmg/    (C)        # construction, integration, ici_loop, acmg
│   ├── distill/     (D)        # quỹ đạo teacher, SFT, QLoRA
│   ├── analysis/    (D)        # error analysis, bảng và hình
│   └── utils/                  # io, seed, log
├── scripts/                    # điểm vào: 01_build_data ... 07_evaluate
├── prompts/                    # prompt (chép từ Appendix A của paper)
├── data/                       # KHÔNG commit (raw/, processed/{en,vi}/, splits/)
├── outputs/                    # KHÔNG commit (triples_cache/, predictions/, trajectories/, adapters/, logs/, benchmarks/)
├── tests/
└── report/                     # figures/, tables/ (bản Overleaf nằm trên Overleaf)
```

## Quy ước làm việc

1. **Mỗi người chỉ sửa thư mục của mình** (ghi trong ngoặc). Muốn đổi giao diện giữa các module thì báo trong nhóm chat trước.
2. **Nhánh git:** `main` luôn chạy được. Mỗi người làm trên nhánh `a/…`, `b/…`, `c/…`, `d/…`, tạo pull request và có 1 người xem lại trước khi merge.
3. **Không commit file lớn** (dữ liệu, cache triple, adapter, checkpoint). Chia sẻ qua Google Drive hoặc Kaggle Dataset, ghi đường dẫn vào `docs/decisions.md`.
4. **Mọi kết quả chạy** xuất ra `outputs/predictions/<hệ_thống>__<dataset>.jsonl` theo `docs/schema.md`, để A chấm bằng cùng một script.
5. **Ghi nối từng dòng** (`append_jsonl`) khi chạy dài, để session Kaggle/Colab bị ngắt vẫn chạy tiếp được.
6. **Cố định seed** (42) và lưu danh sách id subset trong `data/splits/`.
7. **Ghi lại mọi quyết định** (đổi tham số, đổi model, cắt phạm vi) vào `docs/decisions.md` kèm ngày và lý do. Đây là nguồn viết phần Method và Limitations.

## Cách chạy trên Kaggle/Colab

```python
!git clone <repo-url> cirag-vi && cd cirag-vi && pip -q install -r requirements.txt
import sys; sys.path.append("cirag-vi/src")
from cirag.llm.backend import HFBackend
```
Chi tiết ở `docs/01_env_setup.md`.
