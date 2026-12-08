"""S3 · Verifier cho đầu ra JSON {"net_quantity": <số nguyên>}.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một JSON object có
đúng một khóa "net_quantity", giá trị là số nguyên JSON (không phải bool, float,
chuỗi hay null). Khóa trùng, NaN/Infinity hoặc bị cắt ngang đều nhận 0.0.
"""

import json
import re

_C0 = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        # json.loads mặc định giữ giá trị cuối, nên {"net_quantity": 9, "net_quantity": 12} sẽ lọt.
        raise _Reject(f"Khóa trùng: {keys}")
    return dict(pairs)


def _no_constant(name):
    raise _Reject(f"Hằng số JSON không hợp lệ: {name}")


def parse_net_quantity(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"net_quantity"}:
        return None
    number = value["net_quantity"]
    return number if type(number) is int else None  # bool là lớp con của int nên phải so type


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if type(truncated) is not bool or truncated or not isinstance(answer, str) or not _C0.fullmatch(answer):
        return 0.0
    number = parse_net_quantity(text)
    return 1.0 if number is not None and number == int(answer) else 0.0
