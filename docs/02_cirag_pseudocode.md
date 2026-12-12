# 02. Pseudo-code CIRAG (ICI + ACMG) và tham số mặc định

Nguồn: mục 3 và 4.3 của paper CIRAG, Appendix A–B. Phần **[Cần đối chiếu repo]** là chi tiết paper không nêu rõ; B2 kiểm tra repo `github.com/52566rz/CIRAG` (chú thích 1 của paper) để xác nhận. Nếu repo không dùng được thì nhóm chọn theo mặc định ghi ở đây và ghi vào `docs/decisions.md`.

## 1. Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| x | Câu hỏi gốc |
| a_t | Query ở vòng t (a_1 = x **[Cần đối chiếu repo]**) |
| R | Retriever (cũng dùng để rerank triple) |
| K | Số document truy hồi mỗi vòng |
| N | Số triple ứng viên giữ lại mỗi vòng sau rerank |
| L | Số vòng tối đa |
| T̂_t | Tập triple ứng viên vòng t |
| T̃_t | Tập triple lõi sau khi Integration lọc |
| K_D | Model Integration (Qwen2.5-7B, sau distillation là student) |
| M_R | Model sinh đáp án ở ACMG |
| C, S, D | Tập tích lũy: triple, sentence, document |
| H_<t | Lịch sử các vòng trước |

## 2. Tham số mặc định (chốt)

| Tham số | Giá trị | Nguồn |
|---|---|---|
| K (doc mỗi vòng) | **10** | Paper 4.3, Appendix B.4 |
| N (triple ứng viên) | **30** | Appendix B.4, C.2 (độ nhạy thấp, biến động dưới 2%) |
| L (vòng tối đa) | **4** | Paper 4.3, hình 7 (đạt bình ổn từ L=4) |
| Giải mã | greedy, temperature 0 | Appendix B.4 |
| Mức cascade | triple → sentence → document | Mục 3.4 |
| Câu từ chối | `Unanswerable` | Mục 3.4, Appendix A.3 |
| Retriever EN | bge-small-en-v1.5 | Paper 4.3 |
| Retriever VN | bge-m3 (lựa chọn của nhóm, paper không có VN) | Quyết định nhóm |

Bước trích triple ở Construction **chạy offline và cache** (paper 5.5) để giảm latency.

## 3. Luồng tổng thể

```
Offline:  corpus ──► [NER → triple LLM] ──► triple_cache[doc_id] = [(s, r, o, sent_id)]

Online (mỗi câu hỏi x):
    ICI:   lặp t = 1..L:
              Construction  → T̂_t (+ provenance)
              Integration   → (r_t, T̃_t, a_{t+1})
              cập nhật C, S, D
              dừng nếu a_{t+1} rỗng
    ACMG:  thử triple → sentence → document; dùng đáp án đầu tiên không bị từ chối
```

## 4. Pseudo-code

### 4.1 Construction phase (công thức trong mục 3.3)

```
function CONSTRUCT(a_t, R, triple_cache, K, N):
    D_t ← R.topk(a_t, K)                          # K document
    S_t ← split_sentences(D_t)                    # tập câu, đánh số k
    cand ← []
    for each doc d_j in D_t:
        for each (triple, sent_k) in triple_cache[d_j]:   # lấy từ cache; thiếu thì trích online
            cand.append(triple, provenance = (j, k))
    T̂_t ← R.rank_by_similarity(cand, a_t)[:N]     # rerank, giữ top-N
    M_D[i] ← j ;  M_S[i] ← k   cho mỗi triple i trong T̂_t
    return D_t, S_t, T̂_t, M_D, M_S
```

### 4.2 Integration phase (công thức 1 và 2)

```
function INTEGRATE(x, T̂_1, I, H_<t, T̂_t):
    prompt ← build(I, x, T̂_1, H_<t, T̂_t)          # I = prompt hình 11, Appendix A.2
    out ← K_D.generate(prompt)                    # greedy
    (r_t, T̃_t, a_{t+1}) ← parse(out)              # thought, fact_after_filter, question
    if a_{t+1} == "<no question>": a_{t+1} ← ∅
    return r_t, T̃_t, a_{t+1}
```
`H_<t = {(r_i, T̃_i, a_{i+1}, T̂_{i+1})} với i < t`. Model phải bám câu hỏi gốc x (không chỉ query hiện tại) để giữ nhất quán.

### 4.3 Vòng lặp ICI (công thức 3 và 4)

```
function ICI(x, R, K_D, triple_cache, K, N, L):
    C ← ∅ ; S ← ∅ ; D ← ∅ ; H ← []
    a_1 ← x                                       # [Cần đối chiếu repo]
    T̂_1 ← None
    for t in 1..L:
        D_t, S_t, T̂_t, M_D, M_S ← CONSTRUCT(a_t, R, triple_cache, K, N)
        if t == 1: T̂_1 ← T̂_t
        r_t, T̃_t, a_next ← INTEGRATE(x, T̂_1, I, H, T̂_t)
        S̃_t ← { s_k ∈ S_t : (i,k) ∈ M_S, τ_i ∈ T̃_t }       # chiếu triple lõi về câu
        D̃_t ← { d_j ∈ D_t : (i,j) ∈ M_D, τ_i ∈ T̃_t }       # chiếu triple lõi về document
        C ← C ∪ T̃_t ;  S ← S ∪ S̃_t ;  D ← D ∪ D̃_t
        H.append((r_t, T̃_t, a_next, T̂_{t+1}))     # T̂_{t+1} có được ở vòng sau
        if a_next == ∅: break
        a_{t+1} ← a_next
    return C, S, D, H
```

### 4.4 ACMG (công thức 5 và 6)

```
function ACMG(x, C, S, D):
    for g in [triple, sentence, document]:
        ctx ← {triple: C, sentence: S, document: D}[g]
        a ← M_R.generate(prompt_g(x, ctx))        # prompt hình 12; trả "Unanswerable" nếu thiếu
        if a is not refusal:                      # Suf(a) = 1
            return a, g
    return a_document, "default"                  # không mức nào đủ: dùng đáp án mức document
```

### 4.5 Điểm vào

```
function CIRAG(x):
    C, S, D, H ← ICI(x, ...)
    return ACMG(x, C, S, D)
```

## 5. Dữ liệu trung gian cần lưu (cho phân tích)

Mỗi câu lưu: `steps` (query, thought, core_triples, next_query theo từng vòng), `granularity`, `n_llm_calls`, `latency_s` (schema ở `docs/schema.md`). Đây là nguyên liệu cho phân bố granularity (kiểu hình 3), đo chi phí và error analysis.

## 6. Ước lượng số lần gọi LLM mỗi câu

- Integration: tối đa L = 4 lần (thường ít hơn vì dừng sớm).
- ACMG: trung bình 1.2 đến 1.6 lần theo paper (Appendix C.4).
- Tổng khoảng 3 đến 6 lần gọi LLM mỗi câu. Với 300 câu EN là khoảng 1000 đến 1800 lần gọi, chưa kể trích triple offline.

## 7. Đối chiếu repo CIRAG (B2 và C cùng làm)

- [ ] Repo còn truy cập được, có license, có code chạy lại được hay chỉ là khung
- [ ] a_1 có đúng bằng x không
- [ ] Hàm parse output Integration và định dạng `fact_after_filter` xử lý thế nào
- [ ] Cách nối T̂_t hiện tại và T̂_1 vào prompt (độ dài tối đa, cắt bớt thế nào)
- [ ] Mẫu từ chối ở ACMG khớp bằng chuỗi nào (`Unanswerable` đủ chưa)
- [ ] Lúc dừng sớm, cumulative set được giữ nguyên hay lọc lại
- [ ] Prompt tiếng Việt: repo có bản nào không (nếu không, nhóm tự dịch và ghi `docs/decisions.md`)

## 8. Khác biệt có chủ đích so với paper (ghi vào báo cáo)

- Subset nhỏ hơn (300 đến 500 câu so với 1000), LLM 4-bit trên T4.
- Student distill từ teacher Qwen2.5-14B-Instruct 4-bit thay vì Qwen-max.
- Thêm tập tiếng Việt với retriever đa ngữ.
