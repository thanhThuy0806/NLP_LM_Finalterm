"""Trích triple offline theo lô + hỗ trợ lấy tập doc của 20 câu mẫu (B5) và chia shard (B6)."""

import argparse
import os
import sys
import time
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cirag.llm.backend import HFBackend
from cirag.retrieval.retriever import Retriever
from cirag.triples.cache import load_cache, save_cache_entry
from cirag.triples.extract import extract_triples_batch
from cirag.utils.io import load_config, read_jsonl


def select_sample_docs(corpus, eval_path, n_questions, retriever_model, k=10):
    """Chọn toàn bộ doc liên quan (supporting + top-K retrieved) của n_questions câu mẫu."""
    questions = read_jsonl(eval_path)[:n_questions]
    retriever = Retriever(retriever_model, corpus)
    target_ids = set()
    for q in tqdm(questions, desc=f"Thu thập doc cho {len(questions)} câu mẫu"):
        for sup in q.get("supporting", []):
            if "doc_id" in sup:
                target_ids.add(sup["doc_id"])
        for d in retriever.topk(q["question"], k=k):
            target_ids.add(d["doc_id"])
    selected = [d for d in corpus if d["doc_id"] in target_ids]
    print(f"Đã chọn {len(selected)}/{len(corpus)} doc phủ đủ {len(questions)} câu mẫu (supporting + top-{k}).")
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="Đường dẫn file *_corpus.jsonl")
    parser.add_argument("--output", required=True, help="Đường dẫn file cache đầu ra .jsonl")
    parser.add_argument("--lang", choices=["en", "vi"], required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--checkpoint_every", type=int, default=50)
    parser.add_argument("--eval_file", default=None, help="Chỉ truyền khi chạy mẫu B5")
    parser.add_argument("--sample_questions", type=int, default=0, help="Số câu mẫu (VD: 20)")
    parser.add_argument("--shard_id", type=int, default=0, help="Chỉ số lô (0..num_shards-1) cho B6")
    parser.add_argument("--num_shards", type=int, default=1, help="Tổng số lô chia song song (VD: 4)")
    parser.add_argument("--device_map", default="cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    corpus = read_jsonl(args.corpus)

    if args.eval_file and args.sample_questions > 0:
        ret_model = cfg["retrieval"]["retriever_en"] if args.lang == "en" else cfg["retrieval"]["retriever_vi"]
        docs = select_sample_docs(corpus, args.eval_file, args.sample_questions, ret_model, k=cfg["retrieval"]["K"])
    else:
        docs = [d for i, d in enumerate(corpus) if i % args.num_shards == args.shard_id]
        print(f"Shard {args.shard_id}/{args.num_shards}: {len(docs)}/{len(corpus)} docs")

    cache = load_cache(args.output)
    todo = [d for d in docs if d["doc_id"] not in cache]
    print(f"Đã có trong cache: {len(docs) - len(todo)} | Cần trích mới: {len(todo)}")
    if not todo:
        print("Hoàn tất! Không còn doc nào cần trích.")
        return

    backend = HFBackend(cfg["llm"]["backbone"], device_map=args.device_map)
    t0 = time.time()
    processed = 0
    total_triples = 0

    for i in tqdm(range(0, len(todo), args.batch_size), desc="Trích triple"):
        batch_docs = todo[i : i + args.batch_size]
        batch_triples = extract_triples_batch(
            backend, batch_docs, lang=args.lang, max_new_tokens=cfg["llm"].get("max_new_tokens", 512)
        )
        for doc, items in zip(batch_docs, batch_triples):
            save_cache_entry(args.output, doc["doc_id"], items)
            total_triples += len(items)
        processed += len(batch_docs)
        if processed % args.checkpoint_every < args.batch_size:
            elapsed = time.time() - t0
            print(f"[Checkpoint] {processed}/{len(todo)} docs | {total_triples} triples | {elapsed/60:.1f} phút")

    print(f"XONG! {processed} docs -> {total_triples} triples trong {(time.time()-t0)/60:.1f} phút -> {args.output}")


if __name__ == "__main__":
    main()
