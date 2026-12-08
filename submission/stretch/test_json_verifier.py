"""Test S3. Chạy: python -m pytest submission/stretch -q"""

import pytest

from submission.stretch.json_verifier import verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -12}\n', "-12"),
    ('{"net_quantity":0}', "0"),
    ('{\n  "net_quantity": 135\n}', "135"),
])
def test_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer,why", [
    ('{"net_quantity": 9, "net_quantity": 12}', "12", "khóa trùng, json.loads mặc định giữ giá trị cuối"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12", "khóa trùng dù cùng giá trị"),
    ('{"net_quantity": true}', "1", "bool True == 1 trong Python"),
    ('{"net_quantity": false}', "0", "bool False == 0 trong Python"),
    ('{"net_quantity": 13}', "12", "sai giá trị"),
    ('{"net_quantity": 12.0}', "12", "float"),
    ('{"net_quantity": 1.2e1}', "12", "float dạng khoa học"),
    ('{"net_quantity": "12"}', "12", "chuỗi"),
    ('{"net_quantity": null}', "0", "null"),
    ('{"net_quantity": NaN}', "0", "hằng NaN"),
    ('{"net_quantity": 12, "note": "ok"}', "12", "khóa thừa"),
    ('{"quantity": 12}', "12", "sai tên khóa"),
    ('[12]', "12", "không phải object"),
    ('Đáp số: {"net_quantity": 12}', "12", "chữ trước JSON"),
    ('{"net_quantity": 12} xong', "12", "chữ sau JSON"),
    ('{"net_quantity": 12', "12", "JSON hỏng"),
])
def test_rejects_invalid(text, answer, why):
    assert verify_json(text, answer) == 0.0, why


def test_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json(None, "12") == 0.0
