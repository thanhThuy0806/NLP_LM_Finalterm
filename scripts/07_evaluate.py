"""Chấm điểm tổng hợp tất cả file prediction trong outputs/predictions/."""

import argparse
import csv
from pathlib import Path
from cirag.eval.evaluate import evaluate

GOLD_PATHS = {
    "2wikimqa": Path("data/processed/en/2wikimqa_eval.jsonl"),
    "vihermes": Path("data/processed/vi/vihermes_eval.jsonl"),
    "vidar": Path("data/processed/vi/vidar_eval.jsonl"),
}


def fmt(val):
    return "-" if val is None else f"{val:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Đánh giá tổng hợp các file prediction JSONL.")
    parser.add_argument("--pred_dir", default="outputs/predictions", help="Thư mục chứa <system>__<dataset>.jsonl")
    parser.add_argument("--out_dir", default="report/tables", help="Thư mục xuất bảng điểm")
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for pred_file in sorted(pred_dir.glob("*__*.jsonl")):
        stem = pred_file.stem
        if "__" not in stem:
            continue
        system, dataset = stem.split("__", 1)
        gold_path = GOLD_PATHS.get(dataset)
        if not gold_path or not gold_path.exists():
            print(f"[SKIP] Không tìm thấy gold cho dataset '{dataset}' ({pred_file.name})")
            continue

        res = evaluate(pred_file, gold_path)
        rows.append({
            "dataset": dataset,
            "system": system,
            "n": res["n"],
            "EM": res["EM"],
            "F1": res["F1"],
            "R@3": res["R@3"],
            "R@5": res["R@5"],
            "avg_llm_calls": res["avg_llm_calls"],
            "avg_latency_s": res["avg_latency_s"],
            "granularity_dist": str(res["granularity_dist"]) if res["granularity_dist"] else "",
        })

    if not rows:
        raise SystemExit(f"Không tìm thấy file prediction hợp lệ nào trong {pred_dir}")

    rows.sort(key=lambda r: (r["dataset"], r["system"]))

    # 1. Xuất CSV
    csv_path = out_dir / "eval_summary.csv"
    fieldnames = ["dataset", "system", "n", "EM", "F1", "R@3", "R@5", "avg_llm_calls", "avg_latency_s", "granularity_dist"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # 2. Xuất Markdown + in màn hình
    md_lines = [
        "| Dataset | System | N | EM (%) | F1 (%) | R@3 (%) | R@5 (%) | Avg Calls | Latency (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['dataset']} | {r['system']} | {r['n']} | {fmt(r['EM'])} | {fmt(r['F1'])} | "
            f"{fmt(r['R@3'])} | {fmt(r['R@5'])} | {fmt(r['avg_llm_calls'])} | {fmt(r['avg_latency_s'])} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path = out_dir / "eval_summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    print("\n=== KẾT QUẢ ĐÁNH GIÁ TỔNG HỢP ===\n")
    print(md_text)
    print(f"Đã lưu:\n- {csv_path}\n- {md_path}")


if __name__ == "__main__":
    main()