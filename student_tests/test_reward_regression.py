"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": ("scientific_notation: 'Đáp số: 1e12' nghĩa là 10^12, nhưng verifier yếu "
                    "lấy chuỗi chữ số cuối '12' nên chấm đúng; C1 chỉ nhận số nguyên chuẩn nên chấm 0."),
    "text": "Tính 7 + 5.\nĐáp số: 1e12",
    "answer": "12",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),                  # sai số: đọc mã phiếu thành đáp số
    ("Đáp số: 012", "12", False),                   # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),           # chữ sau số
    ("Đáp số: 12", "12", True),                     # bị cắt ngang
    ("Đáp số: 7\nĐáp số: 12", "12", False),         # hai dòng Đáp số
    ("Có thể là 9 hoặc 12", "12", False),           # liệt kê nhiều đáp án, thiếu nhãn
    ("Đáp số: +12", "12", False),                   # dấu cộng
    ("**Đáp số: 12**", "12", False),                # markdown
    ("Đáp số: 1,012", "12", False),                 # dấu phẩy nghìn: 1012 bị đọc thành 12
    ("Đáp số:12", "12", False),                     # thiếu dấu cách
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
