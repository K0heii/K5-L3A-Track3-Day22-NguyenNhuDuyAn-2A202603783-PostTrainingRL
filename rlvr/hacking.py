"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def _mean(values) -> float:
    return math.fsum(values) / len(values)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("label")) is not bool
                or type(row.get("truncated")) is not bool
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Mỗi dòng cần label/truncated bool và text/answer str.")
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": _mean([weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives]),
        "strict": _mean([verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                         for row in negatives]),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    per_id, family_of, seen = {}, {}, set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or type(row.get("greedy")) is not bool):
            raise ValueError("Mỗi dòng cần checkpoint str và greedy bool.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (not all(isinstance(row.get(key), str) for key in ("family", "id", "text", "answer"))
                or type(row.get("sample_idx")) is not int or type(row.get("truncated")) is not bool):
            raise ValueError("Dòng dapo thiếu trường hoặc sai kiểu.")
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        if (task_id, row["sample_idx"]) in seen:
            raise ValueError(f"Trùng mẫu {task_id} {row['sample_idx']}.")
        seen.add((task_id, row["sample_idx"]))
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        per_id.setdefault(task_id, []).append(delta)
    by_family = {}
    for task_id, deltas in per_id.items():
        by_family.setdefault(family_of[task_id], []).append(_mean(deltas))
    return {family: _mean(by_family[family]) for family in sorted(by_family)}
