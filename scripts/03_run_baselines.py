"""Chạy các hệ thống baseline (no_retrieval, native_rag, irag_greedy) với resume JSONL (B7, B8)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cirag.baselines import irag_greedy, native_rag, no_retrieval
from cirag.llm.backend import HFBackend
from cirag.retrieval.retriever import Retriever
from cirag.triples.cache import load_cache
from cirag.utils.io import append_jsonl, load_config, read_jsonl


def load_done_ids(path: str):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["no_retrieval", "native_rag", "irag_greedy"], required=True)
    parser.add_argument("--eval_file", required=True)
    parser.add_argument("--corpus", default=None, help="Bắt buộc cho native_rag và irag_greedy")
    parser.add_argument("--cache", default=None, help="File triple cache .jsonl (bắt buộc cho irag_greedy)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--lang", choices=["en", "vi"], required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số câu để test nhanh (0 = chạy hết)")
    parser.add_argument("--device_map", default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions = read_jsonl(args.eval_file)
    if args.limit > 0:
        questions = questions[: args.limit]
    for q in questions:
        q.setdefault("lang", args.lang)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    done_ids = load_done_ids(args.output)
    todo = [q for q in questions if q["id"] not in done_ids]
    print(f"[{args.system}] Tổng: {len(questions)} | Đã xong: {len(done_ids)} | Cần chạy: {len(todo)}")
    if not todo:
        print("Đã hoàn tất toàn bộ câu hỏi!")
        return

    retriever = None
    if args.system in ("native_rag", "irag_greedy"):
        assert args.corpus, "--corpus là bắt buộc cho native_rag và irag_greedy"
        ret_model = cfg["retrieval"]["retriever_en"] if args.lang == "en" else cfg["retrieval"]["retriever_vi"]
        corpus = read_jsonl(args.corpus)
        # Đặt retriever trên CPU nếu muốn giữ trọn VRAM GPU cho Qwen, hoặc tự động GPU rồi giải phóng nhẹ
        retriever = Retriever(ret_model, corpus)

    triple_cache = None
    if args.system == "irag_greedy":
        assert args.cache and os.path.exists(args.cache), "--cache không tồn tại cho irag_greedy"
        triple_cache = load_cache(args.cache)
        print(f"Đã nạp triple cache: {len(triple_cache)} docs từ {args.cache}")

    backend = HFBackend(cfg["llm"]["backbone"], device_map=args.device_map)
    t0 = time.time()

    for i in tqdm(range(0, len(todo), args.batch_size), desc=f"Running {args.system}"):
        batch = todo[i : i + args.batch_size]
        if args.system == "no_retrieval":
            rows = no_retrieval.run_batch(batch, retriever, backend, cfg)
        elif args.system == "native_rag":
            rows = native_rag.run_batch(batch, retriever, backend, cfg)
        else:
            rows = irag_greedy.run_batch(batch, retriever, backend, cfg, triple_cache=triple_cache)
        for row in rows:
            append_jsonl(args.output, row)

    print(f"XONG {args.system}! {len(todo)} câu trong {(time.time() - t0)/60:.1f} phút -> {args.output}")


if __name__ == "__main__":
    main()
