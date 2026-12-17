"""Bộ prompt tiếng Việt cho A6 bám sát cấu trúc Figure 9–12 (NER+Triple gộp, Integration, ACMG).
Giữ nguyên các marker/tag như `Thought: `, `Answer: `, `[[ ## ... ## ]]`, `<no question>` và `Unanswerable`.
"""

# ---------------------------------------------------------------------------
# 1. NER + Triple gộp (trích xuất thực thể và bộ ba quan hệ RDF từ văn bản quy chế)
# ---------------------------------------------------------------------------
PROMPT_NER_TRIPLE_VN = """Bạn là hệ thống trích xuất thực thể có tên (NER) và bộ ba quan hệ đồ thị tri thức (RDF triples) từ đoạn văn bản quy chế tiếng Việt.

Phần 1 - Trích xuất thực thể:
Trích xuất các thực thể có tên quan trọng từ đoạn văn bản. Trả về đúng định dạng JSON:
{"named entities": ["thực thể 1", "thực thể 2", ...]}

Phần 2 - Trích xuất bộ ba quan hệ:
Xây dựng danh sách bộ ba quan hệ từ đoạn văn bản và danh sách thực thể, trả về đúng định dạng JSON:
{"triples": [["chủ thể", "quan hệ", "tân ngữ"], ...]}
Lưu ý bắt buộc:
- Mỗi bộ ba nên chứa ít nhất một, tốt nhất là hai thực thể có tên trong danh sách thực thể của đoạn văn bản.
- Phân giải rõ ràng các đại từ (như "này", "đó", "họ", "đơn vị này") về đúng thực thể cụ thể để đảm bảo rõ nghĩa.

Ví dụ:
Đoạn văn: Sinh viên hệ chính quy phải tích lũy tối thiểu 120 tín chỉ để đủ điều kiện xét tốt nghiệp. Quy định này áp dụng cho khóa tuyển sinh từ năm 2024 tại trường.
Danh sách thực thể: {"named entities": ["sinh viên hệ chính quy", "120 tín chỉ", "năm 2024"]}
Bộ ba quan hệ: {"triples": [["sinh viên hệ chính quy", "cần tích lũy tối thiểu", "120 tín chỉ"], ["điều kiện xét tốt nghiệp", "yêu cầu tích lũy", "120 tín chỉ"], ["quy định tích lũy tối thiểu 120 tín chỉ", "áp dụng cho khóa từ", "năm 2024"]]}

Đầu vào:
Tiêu đề: {document_title}
Văn bản: {document_text}

Đầu ra:
Danh sách thực thể:
Bộ ba quan hệ:"""


# ---------------------------------------------------------------------------
# 2. Integration Phase (thu thập & lọc facts theo vòng lặp tới khi đủ thông tin)
# ---------------------------------------------------------------------------
PROMPT_INTEGRATION_VN = """Nhiệm vụ của bạn là lặp qua các bước thu thập dữ kiện (facts) để giải quyết câu hỏi gốc cho đến khi có đủ thông tin.
Bạn phải tiếp tục theo chuỗi bước lặp như sau:
[[ ## fact_before_filter ## ]]{fact_before_filter}[[ ## thought ## ]]{thought}[[ ## fact_after_filter ## ]]{fact_after_filter}[[ ## question ## ]]{question}

Trong mỗi bước:
- Ở mục [[ ## fact_before_filter ## ]], đây là tập các dữ kiện cần được lọc để giải quyết vấn đề trước đó.
- Ở mục [[ ## thought ## ]], chỉ sử dụng thông tin từ các dữ kiện trước khi lọc, phân tích ngắn gọn mức độ đóng góp của từng dữ kiện đối với vấn đề, và liệt kê các dữ kiện hữu ích. Dựa trên phân tích đó, xác định xem bài toán gốc đã giải quyết được chưa; nếu chưa, phân tích thông tin còn thiếu và đặt câu hỏi tiếp theo.
- Ở mục [[ ## fact_after_filter ## ]], nếu không có dữ kiện liên quan nào, trả về danh sách rỗng: {"fact": []}
- Ở mục [[ ## question ## ]], dùng các dữ kiện đã lọc để đề xuất vấn đề tiếp theo cần giải quyết. Nếu các dữ kiện thu thập được ở các vòng trước đã đủ để trả lời câu hỏi gốc, xuất <no question> làm điểm kết thúc để dừng vòng lặp.

Ví dụ:
[[ ## Original Query ## ]]: Sinh viên bị xử lý học vụ thế nào nếu điểm trung bình học kỳ dưới 1,00?
[[ ## fact_before_filter ## ]]: Sinh viên có điểm trung bình học kỳ dưới 1,00 bị cảnh báo học vụ; Điểm rèn luyện được đánh giá cuối học kỳ.
[[ ## thought ## ]]: Dữ kiện đầu tiên cho biết điểm trung bình học kỳ dưới 1,00 dẫn đến cảnh báo học vụ, trực tiếp trả lời câu hỏi gốc. Dữ kiện về điểm rèn luyện không liên quan trực tiếp. Đã đủ thông tin để giải quyết câu hỏi gốc.
[[ ## fact_after_filter ## ]]: {"fact": ["Sinh viên có điểm trung bình học kỳ dưới 1,00 bị cảnh báo học vụ"]}
[[ ## question ## ]]: <no question>

Đầu vào bước thứ i:
[[ ## Original Query ## ]]: {query}
[[ ## fact_before_filter ## ]]: {fact_before_filter}
[[ ## historical_context ## ]]: {historical_context}

Đầu ra bước thứ i:
[[ ## thought ## ]]:
[[ ## fact_after_filter ## ]]:
[[ ## question ## ]]:"""


# ---------------------------------------------------------------------------
# 3. ACMG - Triple Level (suy luận từ các bộ ba quan hệ)
# ---------------------------------------------------------------------------
PROMPT_ACMG_TRIPLE_VN = """Bạn là trợ lý đọc hiểu chuyên sâu. Nhiệm vụ của bạn là phân tích cẩn thận các bộ ba quan hệ (triples) và trích xuất thông tin hữu ích để trả lời câu hỏi tương ứng.
Phần phản hồi của bạn bắt đầu sau "Thought: ", nơi bạn trình bày từng bước lập luận mạch lạc để đi tới kết luận.
Nếu thông tin được cung cấp không thể trả lời câu hỏi, hãy xuất Unanswerable.
Kết thúc bằng "Answer: " để đưa ra câu trả lời ngắn gọn, dứt khoát, không diễn giải thêm.

Ví dụ:
Triples: ("điều 12", "quy định về", "thời hạn nộp hồ sơ"), ("thời hạn nộp hồ sơ", "là", "trước ngày 20 hàng tháng"), ("điều 12", "thuộc", "quy chế đào tạo")
Query: Thời hạn nộp hồ sơ theo quy định tại Điều 12 là khi nào?
Thought: Bộ ba ("điều 12", "quy định về", "thời hạn nộp hồ sơ") cho biết Điều 12 quy định về thời hạn nộp hồ sơ. Bộ ba ("thời hạn nộp hồ sơ", "là", "trước ngày 20 hàng tháng") cho biết thời hạn này là trước ngày 20 hàng tháng. Do đó, đáp án là trước ngày 20 hàng tháng.
Answer: Trước ngày 20 hàng tháng.

Ví dụ không đủ thông tin:
Triples: ("điều 5", "quy định về", "đăng ký học phần")
Query: Mức lệ phí đăng ký học lại là bao nhiêu?
Thought: Các bộ ba chỉ đề cập đến việc Điều 5 quy định về đăng ký học phần, không có thông tin nào về mức lệ phí đăng ký học lại.
Answer: Unanswerable

Đầu vào:
Triples: {triples}
Query: {query}

Đầu ra:
Thought:"""


# ---------------------------------------------------------------------------
# 4. ACMG - Sentence / Passage Level (đồng bộ định dạng Thought: / Answer: / Unanswerable)
# ---------------------------------------------------------------------------
PROMPT_ACMG_SENTENCE_VN = """Bạn là trợ lý đọc hiểu chuyên sâu. Nhiệm vụ của bạn là phân tích câu văn bản quy chế được cung cấp để trả lời câu hỏi một cách chính xác.
Phần phản hồi bắt đầu sau "Thought: ", phân tích từng bước căn cứ trong câu để đi tới kết luận.
Nếu câu không chứa đủ thông tin để trả lời câu hỏi, hãy xuất Unanswerable.
Kết thúc bằng "Answer: " với câu trả lời ngắn gọn, dứt khoát, không diễn giải thêm.

Ví dụ:
Sentence: Sinh viên được phép bảo lưu kết quả học tập tối đa hai học kỳ trong toàn khóa học.
Query: Số học kỳ tối đa sinh viên có thể bảo lưu kết quả học tập là bao nhiêu?
Thought: Câu quy chế nêu rõ sinh viên được phép bảo lưu kết quả học tập tối đa hai học kỳ trong toàn khóa học.
Answer: Hai học kỳ.

Đầu vào:
Sentence: {sentence}
Query: {query}

Đầu ra:
Thought:"""


PROMPT_ACMG_PASSAGE_VN = """Bạn là trợ lý đọc hiểu chuyên sâu. Nhiệm vụ của bạn là phân tích đoạn văn bản quy chế được cung cấp, liên kết các ý liên quan để trả lời câu hỏi.
Phần phản hồi bắt đầu sau "Thought: ", trình bày lập luận dựa trên các chi tiết trong đoạn văn.
Nếu đoạn văn không đủ thông tin để trả lời câu hỏi, hãy xuất Unanswerable.
Kết thúc bằng "Answer: " với câu trả lời ngắn gọn, dứt khoát, không diễn giải thêm.

Ví dụ:
Passage: Sinh viên đăng ký trễ hạn so với lịch của phòng đào tạo sẽ nộp đơn kèm minh chứng hợp lệ. Trường hợp không có lý do chính đáng sẽ không được giải quyết bổ sung.
Query: Sinh viên đăng ký trễ hạn không có lý do chính đáng thì được xử lý thế nào?
Thought: Đoạn văn cho biết trường hợp đăng ký trễ hạn mà không có lý do chính đáng sẽ không được giải quyết bổ sung.
Answer: Không được giải quyết bổ sung.

Đầu vào:
Passage: {passage}
Query: {query}

Đầu ra:
Thought:"""


PROMPTS_VN = {
    "ner_triple": PROMPT_NER_TRIPLE_VN,
    "integration": PROMPT_INTEGRATION_VN,
    "acmg_triple": PROMPT_ACMG_TRIPLE_VN,
    "acmg_sentence": PROMPT_ACMG_SENTENCE_VN,
    "acmg_passage": PROMPT_ACMG_PASSAGE_VN,
}
