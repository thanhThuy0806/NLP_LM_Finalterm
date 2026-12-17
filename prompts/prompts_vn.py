"""Bộ 4 prompt tiếng Việt cho A6 (NER+Triple gộp, Integration, ACMG Triple/Sentence/Passage).
Giữ nguyên tag `<no question>` và `Unanswerable` để dùng chung parser với pipeline EN.
"""

# ---------------------------------------------------------------------------
# 1. NER + Triple gộp (trích xuất thực thể và bộ ba quan hệ từ văn bản quy chế)
# ---------------------------------------------------------------------------
PROMPT_NER_TRIPLE_VN = """Bạn là hệ thống trích xuất thực thể (NER) và bộ ba quan hệ (Triple: chủ thể | quan hệ | tân ngữ) từ văn bản quy chế/pháp lý tiếng Việt.
Yêu cầu:
- Trích xuất các thực thể quan trọng (Tên cơ quan, văn bản, đối tượng, quy định, thời hạn, mức điểm, điều kiện...).
- Lập danh sách các bộ ba quan hệ phản ánh chính xác nội dung câu văn.
- Không suy diễn ngoài văn bản.
- Xuất đúng định dạng:
  Entities: [thực thể 1, thực thể 2, ...]
  Triples:
  - (chủ thể | quan hệ | tân ngữ)

Ví dụ:
Văn bản: "Sinh viên phải đăng ký tối thiểu 12 tín chỉ trong mỗi học kỳ chính, trừ học kỳ cuối khóa."
Entities: [Sinh viên, 12 tín chỉ, học kỳ chính, học kỳ cuối khóa]
Triples:
- (Sinh viên | phải đăng ký tối thiểu | 12 tín chỉ)
- (quy định tối thiểu 12 tín chỉ | áp dụng cho | học kỳ chính)
- (quy định tối thiểu 12 tín chỉ | ngoại trừ | học kỳ cuối khóa)

Văn bản cần xử lý:
"{text}"

Kết quả:"""


# ---------------------------------------------------------------------------
# 2. Integration (tích hợp, hợp nhất tri thức / câu trả lời từ nhiều nguồn)
# ---------------------------------------------------------------------------
PROMPT_INTEGRATION_VN = """Bạn là hệ thống tích hợp thông tin từ nhiều đoạn văn bản quy chế tiếng Việt để trả lời câu hỏi đa chặng.
Yêu cầu:
- Tổng hợp các dữ kiện liên quan từ tất cả các đoạn ngữ cảnh được cung cấp.
- Nếu thông tin giữa các đoạn không đủ để trả lời chắc chắn, trả về đúng chuỗi: Unanswerable
- Không tự bịa thêm thông tin ngoài ngữ cảnh.

Ví dụ:
Câu hỏi: "Sinh viên bị cảnh báo học vụ khi nào?"
Ngữ cảnh:
- [Đoạn 1] Sinh viên có điểm trung bình học kỳ dưới 1,00 sẽ bị cảnh báo học vụ.
- [Đoạn 2] Điểm rèn luyện được đánh giá định kỳ vào cuối mỗi học kỳ.
Kết quả: Sinh viên bị cảnh báo học vụ khi có điểm trung bình học kỳ dưới 1,00.

Câu hỏi: "Mức học phí cho chương trình chất lượng cao năm 2030 là bao nhiêu?"
Ngữ cảnh:
- [Đoạn 1] Sinh viên phải hoàn thành nghĩa vụ học phí trước tuần thi cuối kỳ.
Kết quả: Unanswerable

Câu hỏi: "{question}"
Ngữ cảnh:
{contexts}
Kết quả:"""


# ---------------------------------------------------------------------------
# 3. ACMG - Triple (sinh câu hỏi từ bộ ba quan hệ)
# ---------------------------------------------------------------------------
PROMPT_ACMG_TRIPLE_VN = """Dựa trên bộ ba quan hệ (chủ thể | quan hệ | tân ngữ) trích từ văn bản quy chế, hãy tạo một câu hỏi tiếng Việt ngắn gọn, rõ ràng mà đáp án chính là thông tin trong bộ ba đó.
- Nếu bộ ba không đủ nghĩa hoặc không thể tạo câu hỏi tự nhiên, xuất đúng tag: <no question>

Ví dụ:
Triple: (Sinh viên | bị buộc thôi học nếu | vắng thi quá 3 lần không phép)
Câu hỏi: Sinh viên sẽ bị xử lý thế nào nếu vắng thi quá 3 lần không phép?

Triple: (Điều 5 | đề cập đến | nội dung chung)
Câu hỏi: <no question>

Triple: {triple}
Câu hỏi:"""


# ---------------------------------------------------------------------------
# 4. ACMG - Sentence (sinh câu hỏi từ một câu quy chế)
# ---------------------------------------------------------------------------
PROMPT_ACMG_SENTENCE_VN = """Dựa trên một câu trong văn bản quy chế tiếng Việt, hãy tạo một câu hỏi cụ thể, tự nhiên và có thể trả lời trực tiếp từ câu đó.
- Nếu câu không chứa thông tin đáng hỏi (ví dụ: câu tiêu đề chung chung, lời mở đầu), xuất đúng tag: <no question>

Ví dụ:
Câu: "Thời gian tối đa để hoàn thành chương trình đào tạo cử nhân là 6 năm."
Câu hỏi: Thời gian tối đa để hoàn thành chương trình đào tạo cử nhân là bao lâu?

Câu: "Quy chế này có hiệu lực kể từ ngày ký."
Câu hỏi: <no question>

Câu: "{sentence}"
Câu hỏi:"""


# ---------------------------------------------------------------------------
# 5. ACMG - Passage (sinh câu hỏi suy luận từ cả đoạn quy chế)
# ---------------------------------------------------------------------------
PROMPT_ACMG_PASSAGE_VN = """Dựa trên đoạn văn bản quy chế tiếng Việt dưới đây, hãy tạo một câu hỏi đòi hỏi đọc hiểu (ưu tiên kết nối nhiều ý trong đoạn nếu có).
- Nếu đoạn văn không có thông tin cụ thể để đặt câu hỏi, xuất đúng tag: <no question>

Ví dụ:
Đoạn văn: "Sinh viên muốn đăng ký khóa luận tốt nghiệp phải tích lũy ít nhất 110 tín chỉ và không còn nợ học phần bắt buộc nào. Hồ sơ đăng ký nộp về văn phòng khoa trước ngày 15 của tháng đầu học kỳ."
Câu hỏi: Để đủ điều kiện và hoàn tất đăng ký khóa luận tốt nghiệp, sinh viên cần đáp ứng điều kiện học tập nào và nộp hồ sơ trước thời hạn nào?

Đoạn văn: "Các điều khoản thi hành và trách nhiệm của các phòng ban liên quan."
Câu hỏi: <no question>

Đoạn văn:
"{passage}"
Câu hỏi:"""


PROMPTS_VN = {
    "ner_triple": PROMPT_NER_TRIPLE_VN,
    "integration": PROMPT_INTEGRATION_VN,
    "acmg_triple": PROMPT_ACMG_TRIPLE_VN,
    "acmg_sentence": PROMPT_ACMG_SENTENCE_VN,
    "acmg_passage": PROMPT_ACMG_PASSAGE_VN,
}
