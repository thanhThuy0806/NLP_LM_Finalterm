"""
[Task D4] CLI sinh 500 quỹ đạo Teacher -> outputs/trajectories/teacher_trajectories.jsonl

Ví dụ chạy trên Kaggle 2x T4:
  # Chạy thử 5 câu đầu (sanity test):
  python scripts/05_gen_trajectories.py --limit 5

  # Chạy riêng 250 câu EN hoặc 250 câu VI (tiện chia 2 tài khoản Kaggle):
  python scripts/05_gen_trajectories.py --lang en --output outputs/trajectories/teacher_en.jsonl
  python scripts/05_gen_trajectories.py --lang vi --output outputs/trajectories/teacher_vi.jsonl

  # Chạy trọn bộ 500 câu (tự động resume nếu ngắt session):
  python scripts/05_gen_trajectories.py --lang all --output outputs/trajectories/teacher_trajectories.jsonl
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import yaml

# Đảm bảo import được src/cirag và prompts/
ROOT = Path(__file__).resolve().parents[1]
for p in [str(ROOT / "src"), str(ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from cirag.distill.gen_trajectories import generate_trajectories_for_items
from cirag.llm.backend import HFBackend
from cirag.retrieval.retriever import Retriever
from cirag.triples.cache import load_cache


def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="[Task D4] Generate Teacher ICI trajectories.")
    parser.add_argument("--config", default="configs/default.yaml", help="File cấu hình chung")
    parser.add_argument("--train_split", default="data/splits/train_500.jsonl", help="Tập train 500 câu từ D2")
    parser.add_argument("--teacher_model", default="Qwen/Qwen2.5-14B-Instruct", help="Model Teacher 4-bit")
    parser.add_argument("--lang", choices=["all", "en", "vi"], default="all")
    parser.add_argument("--start", type=int, default=0, help="Chỉ số bắt đầu (chia lô)")
    parser.add_argument("--end", type=int, default=None, help="Chỉ số kết thúc (chia lô)")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu để test nhanh")
    parser.add_argument("--en_corpus", default="data/processed/en/2wikimqa_corpus.jsonl")
    parser.add_argument("--vi_corpus", default="data/processed/vi/vihermes_corpus.jsonl")
    parser.add_argument("--en_cache", default="outputs/triples_cache/2wikimqa.jsonl")
    parser.add_argument("--vi_cache", default="outputs/triples_cache/vihermes.jsonl")
    parser.add_argument("--en_retriever", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--vi_retriever", default="BAAI/bge-m3")
    parser.add_argument("--output", default="outputs/trajectories/teacher_trajectories.jsonl")
    parser.add_argument("--skip_final_answer", action="store_true", help="Bỏ qua sinh đáp án cuối nếu chỉ cần ICI")
    args = parser.parse_args()

    # 1. Đọc cấu hình
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}
    cfg.setdefault("retrieval", {}).setdefault("K", 10)
    cfg.setdefault("ici", {}).setdefault("N", 30)
    cfg.setdefault("ici", {}).setdefault("L", 4)

    # 2. Đọc train_500.jsonl và cắt lát theo --lang / --start / --end / --limit
    all_items = load_jsonl(args.train_split)
    if args.lang != "all":
        all_items = [r for r in all_items if r.get("lang", "en").lower() == args.lang]
    all_items = all_items[args.start : args.end]
    if args.limit is not None:
        all_items = all_items[: args.limit]

    en_items = [r for r in all_items if r.get("lang", "en").lower() == "en"]
    vi_items = [r for r in all_items if r.get("lang", "en").lower() == "vi"]
    print(f"[D4] Tổng câu cần xử lý: {len(all_items)} (EN={len(en_items)}, VI={len(vi_items)})")

    # 3. Nạp Teacher 14B 4-bit dùng chung cho cả 2 ngôn ngữ
    print(f"[D4] Đang nạp Teacher: {args.teacher_model} (4-bit NF4)...")
    backend = HFBackend(model_id=args.teacher_model, device_map="auto")

    # 4. Chạy tuần tự từng ngôn ngữ để giải phóng VRAM retriever (tránh OOM trên T4)
    lang_jobs = [
        ("en", en_items, args.en_corpus, args.en_cache, args.en_retriever, "prompts/integration.txt"),
        ("vi", vi_items, args.vi_corpus, args.vi_cache, args.vi_retriever, "prompts/prompts_vn.py"),
    ]

    for lang_code, subset, corpus_path, cache_path, ret_model, prompt_ref in lang_jobs:
        if not subset:
            continue
        print(f"\n================ BẮT ĐẦU NGÔN NGỮ: {lang_code.upper()} ({len(subset)} câu) ================")
        if not os.path.exists(cache_path):
            print(f"[CẢNH BÁO] Chưa tìm thấy triple cache tại {cache_path} — sẽ chạy online hoặc bị chậm!")
        triple_cache = load_cache(cache_path)
        print(f"[D4] Đã nạp {len(triple_cache)} doc từ triple cache: {cache_path}")

        corpus = load_jsonl(corpus_path)
        retriever = Retriever(model_name=ret_model, corpus=corpus, device="cpu")

        run_cfg = dict(cfg)
        run_cfg["prompts"] = dict(cfg.get("prompts") or {})
        run_cfg["prompts"]["integration"] = prompt_ref

        stats = generate_trajectories_for_items(
            items=subset,
            retriever=retriever,
            backend=backend,
            triple_cache=triple_cache,
            cfg=run_cfg,
            output_path=args.output,
            run_final_answer=not args.skip_final_answer,
        )
        print(f"[D4 - {lang_code.upper()}] Hoàn tất: {stats}")

        # Giải phóng retriever trước khi chuyển sang ngôn ngữ tiếp theo
        del retriever, corpus, triple_cache
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    print(f"\n[OK] Đã hoàn tất sinh quỹ đạo Teacher -> {args.output}")


if __name__ == "__main__":
    main()
