import json
from collections import Counter
from pathlib import Path

# 1. Đường dẫn file (sửa lại theo vị trí thực tế của bạn)
EN_FILE    = Path("teacher_trajectories_en.jsonl")
VI_FILE    = Path("teacher_trajectories_vi.jsonl")
SPLIT_FILE = Path("data/splits/train_500.jsonl")  # để đối chiếu thiếu câu nào không
OUT_FILE   = Path("outputs/trajectories/teacher_trajectories.jsonl")
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# 2. Đọc & gộp (khử trùng theo id)
merged = {}
for p in [EN_FILE, VI_FILE]:
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                merged[row["id"]] = row

# Sắp xếp gọn theo (lang, id) và ghi ra file chuẩn D4
ordered_rows = sorted(merged.values(), key=lambda r: (r.get("lang", ""), r["id"]))
with open(OUT_FILE, "w", encoding="utf-8") as out:
    for r in ordered_rows:
        out.write(json.dumps(r, ensure_ascii=False) + "\n")

# 3. Audit độ đầy đủ & schema
print(f"=== AUDIT TASK D4: {OUT_FILE} ===")
print(f"Tổng số quỹ đạo : {len(ordered_rows)} / 500")
print(f"Phân bố ngôn ngữ: {dict(Counter(r['lang'] for r in ordered_rows))}")

if SPLIT_FILE.exists():
    expected_ids = {json.loads(l)["id"] for l in open(SPLIT_FILE, encoding="utf-8") if l.strip()}
    missing_ids = sorted(expected_ids - set(merged.keys()))
    print(f"Số câu bị thiếu : {len(missing_ids)}", missing_ids[:10] if missing_ids else "")

# 4. Kiểm tra định dạng 3 thẻ & ước lượng tỷ lệ qua lọc D5
required_tags = ("[[ ## thought ## ]]", "[[ ## fact_after_filter ## ]]", "[[ ## question ## ]]")
valid_fmt, stop_clean = 0, 0
pass_en, pass_vi = 0, 0

for r in ordered_rows:
    steps = r.get("steps") or []
    if steps and all(all(tag in st.get("teacher_output", "") for tag in required_tags) for st in steps):
        valid_fmt += 1
    if steps and "<no question>" in steps[-1].get("teacher_output", "").lower():
        stop_clean += 1
    if r["lang"] == "en" and (r.get("em", 0) >= 1.0 or r.get("f1", 0) >= 0.6):
        pass_en += 1
    if r["lang"] == "vi" and r.get("f1", 0) >= 0.4:
        pass_vi += 1

print(f"Đúng format 3 thẻ ở mọi bước : {valid_fmt}/{len(ordered_rows)}")
print(f"Kết thúc bằng <no question>  : {stop_clean}/{len(ordered_rows)}")
print(f"Dự kiến qua lọc sơ bộ D5     : EN={pass_en}/250 | VI={pass_vi}/250 | Tổng={pass_en + pass_vi}")