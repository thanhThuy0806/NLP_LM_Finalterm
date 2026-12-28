"""Task D7: Lấy mẫu lỗi phân tầng, thống kê Taxonomy E1-E8 và xuất Case Study EN + VN."""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from cirag.eval.evaluate import evaluate

GOLD_PATHS = {
    "2wikimqa": Path("data/processed/en/2wikimqa_eval.jsonl"),
    "vihermes": Path("data/processed/vi/vihermes_eval.jsonl"),
    "vidar": Path("data/processed/vi/vidar_eval.jsonl"),
}

VALID_CODES = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

CSV_COLUMNS = [
    "sample_idx", "dataset", "question_id", "question", "gold_answer", "pred_answer",
    "system", "granularity_used", "num_steps", "em_or_f1", "judge_score",
    "primary_error_code", "secondary_error_code", "root_cause_note", "good_for_case_study",
]


def _is_wrong(sample: dict, dataset: str, f1_threshold: float = 0.4) -> bool:
    if dataset == "2wikimqa":
        return sample["em"] < 1.0
    return sample["f1"] < f1_threshold


def _format_trace_block(idx_label: str, dataset: str, main_s: dict, base_s: dict | None, main_sys: str, base_sys: str) -> str:
    lines = [
        f"### {idx_label} | `{dataset}` | `{main_s['id']}`",
        f"- **Question:** {main_s['question']}",
        f"- **Gold Answer:** {' / '.join(main_s['gold_answers'])}",
        f"- **Gold Doc IDs:** `{main_s['gold_doc_ids']}`",
        f"- **[{main_sys}] Pred:** {main_s['pred']}",
        f"- **[{main_sys}] Metrics:** EM={main_s['em']:.2f}, F1={main_s['f1']:.2f}, R@5={main_s['r5']}, Granularity=`{main_s['granularity']}`",
        f"- **[{main_sys}] Retrieved Docs:** `{main_s['retrieved_doc_ids']}`",
    ]
    if main_s.get("steps"):
        lines.append(f"- **[{main_sys}] ICI Steps ({len(main_s['steps'])}):**")
        for st in main_s["steps"]:
            lines.append(
                f"  - Step {st.get('t')}: query=`{st.get('query')}` | "
                f"core_triples={st.get('core_triples')} | next_query=`{st.get('next_query')}`"
            )
            if st.get("thought"):
                lines.append(f"    - thought: {str(st['thought'])[:350]}")
    if base_s is not None:
        lines.extend([
            f"- **[{base_sys}] Pred:** {base_s['pred']}",
            f"- **[{base_sys}] Metrics:** EM={base_s['em']:.2f}, F1={base_s['f1']:.2f}, R@5={base_s['r5']}",
        ])
    lines.append("\n---\n")
    return "\n".join(lines)


def cmd_sample(args):
    rng = random.Random(args.seed)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    trace_blocks = ["# D7 Trace Dump — Soi lỗi để gán nhãn E1–E8\n"]
    win_blocks = ["# Ứng viên Case Study thành công (Target thắng Baseline)\n"]
    counter = 1

    for dataset, gold_path in GOLD_PATHS.items():
        target_file = pred_dir / f"{args.target_system}__{dataset}.jsonl"
        base_file = pred_dir / f"{args.baseline_system}__{dataset}.jsonl" if args.baseline_system else None

        if not target_file.exists():
            print(f"[WARN] Thiếu file {target_file}, bỏ qua {dataset}.")
            continue

        target_eval = evaluate(target_file, gold_path, return_details=True)
        target_map = {s["id"]: s for s in target_eval["per_sample"]}

        base_map = {}
        if base_file and base_file.exists():
            base_eval = evaluate(base_file, gold_path, return_details=True)
            base_map = {s["id"]: s for s in base_eval["per_sample"]}

        both_wrong, base_wins, target_wins = [], [], []
        for qid, ts in target_map.items():
            t_wrong = _is_wrong(ts, dataset, args.vi_f1_threshold)
            bs = base_map.get(qid)
            b_wrong = _is_wrong(bs, dataset, args.vi_f1_threshold) if bs else True

            if t_wrong and not b_wrong:
                base_wins.append((ts, bs))
            elif t_wrong and b_wrong:
                both_wrong.append((ts, bs))
            elif not t_wrong and b_wrong and bs is not None:
                target_wins.append((ts, bs))

        rng.shuffle(base_wins)
        rng.shuffle(both_wrong)
        rng.shuffle(target_wins)

        # Ưu tiên tối đa 40% từ nhóm Baseline thắng Target để bắt lỗi đặc thù của Target, phần còn lại lấy Both Wrong
        n_base_win = min(len(base_wins), max(1, int(args.per_dataset * 0.4))) if base_map else 0
        chosen = base_wins[:n_base_win]
        need_more = args.per_dataset - len(chosen)
        chosen.extend(both_wrong[:need_more])
        if len(chosen) < args.per_dataset:
            chosen.extend(base_wins[n_base_win : n_base_win + (args.per_dataset - len(chosen))])

        print(
            f"[{dataset}] Tổng câu={len(target_map)} | BothWrong={len(both_wrong)} | "
            f"BaseWins={len(base_wins)} | TargetWins={len(target_wins)} -> Lấy {len(chosen)} câu lỗi"
        )

        for ts, bs in chosen:
            idx_label = f"S_{counter:03d}"
            counter += 1
            score = ts["em"] if dataset == "2wikimqa" else ts["f1"]
            csv_rows.append({
                "sample_idx": idx_label,
                "dataset": dataset,
                "question_id": ts["id"],
                "question": ts["question"],
                "gold_answer": ts["gold_answers"][0] if ts["gold_answers"] else "",
                "pred_answer": ts["pred"],
                "system": args.target_system,
                "granularity_used": ts["granularity"] or "",
                "num_steps": len(ts["steps"]) if ts.get("steps") else "",
                "em_or_f1": f"{score:.2f}",
                "judge_score": "",
                "primary_error_code": "",
                "secondary_error_code": "",
                "root_cause_note": "",
                "good_for_case_study": "no",
            })
            trace_blocks.append(
                _format_trace_block(idx_label, dataset, ts, bs, args.target_system, args.baseline_system or "")
            )

        # Lưu top 8 câu Target thắng Baseline mỗi tập để chọn Case Study thành công
        for i, (ts, bs) in enumerate(target_wins[:8], 1):
            win_blocks.append(
                _format_trace_block(f"WIN_{dataset.upper()}_{i:02d}", dataset, ts, bs, args.target_system, args.baseline_system)
            )

    csv_path = out_dir / "d7_to_label.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)

    (out_dir / "d7_trace_dump.md").write_text("\n".join(trace_blocks), encoding="utf-8")
    (out_dir / "d7_cirag_wins.md").write_text("\n".join(win_blocks), encoding="utf-8")

    print(f"\nĐã xuất {len(csv_rows)} mẫu cần gán nhãn:")
    print(f"- {csv_path}")
    print(f"- {out_dir / 'd7_trace_dump.md'}")
    print(f"- {out_dir / 'd7_cirag_wins.md'}")


def cmd_summarize(args):
    labeled_path = Path(args.labeled_csv)
    tables_dir = Path(args.tables_dir)
    figures_dir = Path(args.figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(labeled_path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if not str(r.get("sample_idx", "")).startswith("EX_")]

    valid_rows = []
    for r in rows:
        code = (r.get("primary_error_code") or "").strip().upper()
        if code not in VALID_CODES:
            print(f"[WARN] Bỏ qua dòng {r.get('sample_idx')}: mã lỗi '{code}' chưa hợp lệ.")
            continue
        r["primary_error_code"] = code
        valid_rows.append(r)

    if not valid_rows:
        raise SystemExit("Không có dòng nào đã gán nhãn hợp lệ (E1–E8).")

    datasets = sorted({r["dataset"] for r in valid_rows})
    counts_by_ds = {ds: Counter() for ds in datasets}
    total_counts = Counter()

    for r in valid_rows:
        counts_by_ds[r["dataset"]][r["primary_error_code"]] += 1
        total_counts[r["primary_error_code"]] += 1

    # 1. Xuất bảng CSV + Markdown
    stats_csv = tables_dir / "d7_error_stats.csv"
    header = ["error_code"] + [f"{ds}_n" for ds in datasets] + [f"{ds}_pct" for ds in datasets] + ["total_n", "total_pct"]
    md_lines = [
        "| Mã lỗi | " + " | ".join(f"{ds} (n / %)" for ds in datasets) + " | Tổng (n / %) |",
        "| :--- | " + " | ".join(":---:" for _ in datasets) + " | :---: |",
    ]

    with open(stats_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for code in VALID_CODES:
            row_n = [counts_by_ds[ds][code] for ds in datasets]
            row_pct = [
                round(100.0 * counts_by_ds[ds][code] / max(1, sum(counts_by_ds[ds].values())), 1)
                for ds in datasets
            ]
            tot_n = total_counts[code]
            tot_pct = round(100.0 * tot_n / len(valid_rows), 1)
            writer.writerow([code] + row_n + row_pct + [tot_n, tot_pct])
            cells = [f"{n} ({p:.1f}%)" for n, p in zip(row_n, row_pct)]
            md_lines.append(f"| **{code}** | " + " | ".join(cells) + f" | **{tot_n} ({tot_pct:.1f}%)** |")

    md_path = tables_dir / "d7_error_stats.md"
    md_text = "\n".join(md_lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\n=== THỐNG KÊ LỖI D7 (N={len(valid_rows)}) ===\n")
    print(md_text)

    # 2. Vẽ biểu đồ cột chồng theo dataset
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
        x = np.arange(len(datasets))
        bottom = np.zeros(len(datasets))
        colors = plt.cm.tab10.colors

        for i, code in enumerate(VALID_CODES):
            vals = np.array([
                100.0 * counts_by_ds[ds][code] / max(1, sum(counts_by_ds[ds].values()))
                for ds in datasets
            ])
            ax.bar(x, vals, bottom=bottom, width=0.52, label=code, color=colors[i % len(colors)])
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=11)
        ax.set_ylabel("Tỷ lệ lỗi (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"Phân bố lỗi theo Taxonomy E1–E8 (N={len(valid_rows)})")
        ax.legend(title="Mã lỗi", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        fig_path = figures_dir / "d7_error_distribution.png"
        plt.savefig(fig_path)
        plt.close()
        print(f"Đã lưu biểu đồ: {fig_path}")
    except ImportError:
        print("[INFO] Chưa cài matplotlib, bỏ qua bước vẽ biểu đồ.")


def cmd_export_cases(args):
    labeled_path = Path(args.labeled_csv)
    pred_dir = Path(args.pred_dir)
    out_path = Path(args.out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(labeled_path, encoding="utf-8-sig") as f:
        selected = [
            r for r in csv.DictReader(f)
            if (r.get("good_for_case_study") or "").strip().lower() == "yes"
            and not str(r.get("sample_idx", "")).startswith("EX_")
        ]

    if not selected:
        raise SystemExit("Chưa có dòng nào được đánh dấu good_for_case_study = yes.")

    cache_eval = {}
    lines = ["# Bộ Case Study EN + VN (Task D7 / D8)\n"]
    for idx, r in enumerate(selected, 1):
        ds, sys_name, qid = r["dataset"], r["system"], r["question_id"]
        key = (sys_name, ds)
        if key not in cache_eval:
            pfile = pred_dir / f"{sys_name}__{ds}.jsonl"
            cache_eval[key] = (
                {s["id"]: s for s in evaluate(pfile, GOLD_PATHS[ds], return_details=True)["per_sample"]}
                if pfile.exists() else {}
            )
        detail = cache_eval[key].get(qid)
        lines.extend([
            f"## Case {idx}: `{ds}` — `{qid}` (Lỗi chính: **{r['primary_error_code']}**)",
            f"- **Question:** {r['question']}",
            f"- **Gold Answer:** {r['gold_answer']}",
            f"- **System (`{sys_name}`) Answer:** {r['pred_answer']} (Granularity: `{r['granularity_used']}`)",
            f"- **Phân tích nguyên nhân gốc:** {r['root_cause_note']}",
        ])
        if detail and detail.get("steps"):
            lines.append("- **Chuỗi suy luận ICI:**")
            for st in detail["steps"]:
                lines.append(f"  - **Step {st.get('t')}** | Query: `{st.get('query')}`")
                lines.append(f"    - Core Triples: `{st.get('core_triples')}`")
                lines.append(f"    - Next Query: `{st.get('next_query')}`")
        lines.append("\n---\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Đã xuất {len(selected)} Case Study ra: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Task D7 Error Analysis CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sample = sub.add_parser("sample", help="Lấy mẫu phân tầng 60-80 câu sai để gán nhãn")
    p_sample.add_argument("--pred_dir", default="outputs/predictions")
    p_sample.add_argument("--out_dir", default="outputs/analysis")
    p_sample.add_argument("--target_system", default="cirag_student", help="Hệ thống chính cần soi lỗi (vd: cirag_student hoặc irag_greedy)")
    p_sample.add_argument("--baseline_system", default="irag_greedy", help="Baseline đối chiếu")
    p_sample.add_argument("--per_dataset", type=int, default=24, help="Số câu lỗi mỗi dataset (24 x 3 = 72 câu)")
    p_sample.add_argument("--vi_f1_threshold", type=float, default=0.40)
    p_sample.add_argument("--seed", type=int, default=42)

    p_sum = sub.add_parser("summarize", help="Thống kê tỷ lệ E1-E8 và vẽ biểu đồ")
    p_sum.add_argument("--labeled_csv", default="outputs/analysis/d7_labeled.csv")
    p_sum.add_argument("--tables_dir", default="report/tables")
    p_sum.add_argument("--figures_dir", default="report/figures")

    p_case = sub.add_parser("export-cases", help="Xuất bộ Case Study từ các dòng good_for_case_study=yes")
    p_case.add_argument("--labeled_csv", default="outputs/analysis/d7_labeled.csv")
    p_case.add_argument("--pred_dir", default="outputs/predictions")
    p_case.add_argument("--out_md", default="report/tables/d7_case_studies.md")

    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args)
    elif args.cmd == "summarize":
        cmd_summarize(args)
    elif args.cmd == "export-cases":
        cmd_export_cases(args)


if __name__ == "__main__":
    main()