from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip()


def _split_sentences_vi(text: str) -> list[str]:
    text = _nfc(re.sub(r"\s+", " ", text))
    if not text:
        return []
    parts = re.split(r"(?<=[.!?;:])\s+", text)
    return [_nfc(p) for p in parts if _nfc(p)]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _chunk_words(text: str, min_words: int = 250, max_words: int = 350) -> list[str]:
    text = _nfc(re.sub(r"\s+", " ", text))
    if not text:
        return []
    sents = _split_sentences_vi(text)
    chunks, cur, cur_wc = [], [], 0
    for s in sents:
        wc = len(s.split())
        if cur and (cur_wc + wc > max_words and cur_wc >= min_words):
            chunks.append(_nfc(" ".join(cur)))
            cur, cur_wc = [s], wc
        else:
            cur.append(s)
            cur_wc += wc
    if cur:
        chunks.append(_nfc(" ".join(cur)))
    return chunks


def _graph_to_article_texts(g_data: dict) -> dict[int | None, tuple[str, str]]:
    doc_meta = g_data.get("document") or {}
    doc_title = _nfc(doc_meta.get("title") or g_data.get("doc_id") or "")
    by_article: dict[int | None, list[str]] = {}

    for art in g_data.get("articles") or []:
        art_num = art.get("number")
        art_title = _nfc(art.get("title") or "")
        header = f"Điều {art_num}: {art_title}".strip(": ") if art_num is not None else art_title
        parts = [header] if header else []

        for cl in art.get("clauses") or []:
            cl_num = _nfc(cl.get("number") or "")
            cl_content = _nfc(cl.get("content") or "")
            line = f"{cl_num} {cl_content}".strip() if cl_num else cl_content
            if line:
                parts.append(line)
            for pt in cl.get("points") or []:
                pt_txt = _nfc(pt.get("content") or pt.get("text") or "") if isinstance(pt, dict) else _nfc(pt)
                if pt_txt:
                    parts.append(f"- {pt_txt}")

        if parts:
            by_article.setdefault(art_num, []).append("\n".join(parts))

    return {k: (doc_title, "\n\n".join(v)) for k, v in by_article.items()}


def build_vidar(
    vidar_dir: Path,
    out_dir: Path,
    splits_dir: Path,
    seed: int = 42,
    n_eval: int = 200,
    only_approved: bool = False,
) -> dict:
    rng = random.Random(seed)
    qa_path = vidar_dir / "qa" / "qa_approved.json"
    graph_dir = vidar_dir / "graph"

    qa_raw = json.loads(qa_path.read_text(encoding="utf-8"))
    items = qa_raw.get("items") or []
    if only_approved:
        items = [it for it in items if (it.get("verification") or {}).get("final_verdict") == "approve"]

    corpus_rows: list[dict] = []
    source_to_chunk_ids: dict[str, list[str]] = {}
    article_to_chunk_ids: dict[tuple[str, int | None], list[str]] = {}

    for g_path in sorted(graph_dir.glob("*.json")):
        g_data = json.loads(g_path.read_text(encoding="utf-8"))
        src_doc_id = _nfc(g_data.get("doc_id") or g_path.stem)
        art_map = _graph_to_article_texts(g_data)

        for art_num, (doc_title, art_text) in art_map.items():
            chunks = _chunk_words(art_text, min_words=250, max_words=350)
            for idx, ch_text in enumerate(chunks):
                chunk_id = f"{src_doc_id}__art{art_num if art_num is not None else 'na'}_c{idx}"
                title = f"{doc_title} (Điều {art_num})" if art_num is not None else doc_title
                corpus_rows.append({
                    "doc_id": chunk_id,
                    "source_doc_id": src_doc_id,
                    "article": art_num,
                    "title": _nfc(title),
                    "sentences": _split_sentences_vi(ch_text),
                    "text": ch_text,
                })
                source_to_chunk_ids.setdefault(src_doc_id, []).append(chunk_id)
                article_to_chunk_ids.setdefault((src_doc_id, art_num), []).append(chunk_id)

    corpus_by_id = {r["doc_id"]: r for r in corpus_rows}

    indices = list(range(len(items)))
    rng.shuffle(indices)
    selected = [items[i] for i in indices[: min(n_eval, len(items))]]

    eval_records: list[dict] = []
    for i, item in enumerate(selected, start=1):
        question = _nfc(item.get("question", ""))
        ans = _nfc(item.get("answer_abstractive") or item.get("answer_extractive") or "")
        answers = [ans] if ans else []
        ev_span = _nfc(item.get("answer_extractive") or "").lower()

        supporting, seen_docs = [], set()
        for src in item.get("sources") or []:
            src_doc_id = _nfc(src.get("doc_id") or "")
            art_num = src.get("article")
            cand_ids = article_to_chunk_ids.get((src_doc_id, art_num)) or source_to_chunk_ids.get(src_doc_id) or []
            for cid in cand_ids:
                if cid in seen_docs:
                    continue
                seen_docs.add(cid)
                sents = corpus_by_id[cid]["sentences"]
                sent_ids = [s_idx for s_idx, s in enumerate(sents) if ev_span and (s.lower() in ev_span or ev_span in s.lower())]
                supporting.append({"doc_id": cid, "sent_ids": sent_ids})

        eval_records.append({
            "id": f"vidar_eval_{i:04d}",
            "orig_id": _nfc(item.get("id", f"item_{i}")),
            "question": question,
            "answers": answers,
            "lang": "vi",
            "supporting": supporting,
        })

    _write_jsonl(out_dir / "vidar_eval.jsonl", eval_records)
    _write_jsonl(out_dir / "vidar_corpus.jsonl", corpus_rows)

    splits_dir.mkdir(parents=True, exist_ok=True)
    with open(splits_dir / "vidar_ids.json", "w", encoding="utf-8") as f:
        json.dump(
            {"seed": seed, "n_total_qa": len(items), "eval_orig_ids": [r["orig_id"] for r in eval_records]},
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "eval": len(eval_records),
        "corpus": len(corpus_rows),
        "empty_supporting": sum(1 for r in eval_records if not r["supporting"]),
    }
