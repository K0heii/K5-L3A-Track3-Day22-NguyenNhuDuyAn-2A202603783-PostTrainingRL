"""S4 · Biến thể objective Dr. GRPO (Liu và cộng sự, 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai chuẩn hóa gây thiên lệch của GRPO:
1. Advantage chỉ trừ trung bình nhóm, không chia std (scale="none"), nên nhóm
   gần như toàn đúng hoặc toàn sai không bị phóng đại.
2. Loss chia cho hằng số B * max_len thay vì độ dài từng completion, nên mọi
   token có cùng trọng số; completion sai mà dài không bị "phạt nhẹ" hơn
   completion sai mà ngắn. TRL gọi biến thể này là loss_type="dr_grpo".
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    return group_advantages(rewards, G, scale="none")[0]


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len.")
    aggregate_loss(per_token, mask, "dapo")  # tái dùng kiểm tra hình dạng, kiểu và mask của CP2
    if not per_token:
        return 0.0
    kept = math.fsum(x for row, bits in zip(per_token, mask) for x, b in zip(row, bits) if b)
    return kept / (len(per_token) * max_len)
