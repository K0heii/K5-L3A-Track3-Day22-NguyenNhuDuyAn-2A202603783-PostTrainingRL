"""Test S4, mọi giá trị mong đợi được tính tay trong comment. Chạy: python -m pytest submission/stretch -q"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss


def test_toy_aggregation_three_ways():
    # Token giữ lại: [-1] và [1, 1, 1] (token 5 bị mask). B = 2, max_len = 4.
    # GRPO:    mean(-1/1, 3/3) = mean(-1, 1) = 0.0
    # DAPO:    (-1 + 3) / 4 token = 0.5
    # Dr.GRPO: (-1 + 3) / (2 * 4) = 0.25
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_loss(tokens, mask, 4) == 0.25


def test_token_weight_does_not_depend_on_length():
    # Đổi một token từ 0 thành 1 rồi xem loss tăng bao nhiêu (= trọng số của token đó).
    # Completion ngắn dài 1, completion dài dài 3, B = 2, max_len = 4.
    # GRPO: token ngắn nặng 1/(2*1) = 0.5, token dài nặng 1/(2*3) = 1/6  -> thiên lệch độ dài.
    # Dr.GRPO: mọi token nặng 1/(2*4) = 0.125.
    mask = [[1], [1, 1, 1]]
    base = [[0.0], [0.0, 0.0, 0.0]]
    short_bump = [[1.0], [0.0, 0.0, 0.0]]
    long_bump = [[0.0], [1.0, 0.0, 0.0]]
    assert aggregate_loss(short_bump, mask, "grpo") - aggregate_loss(base, mask, "grpo") == pytest.approx(0.5)
    assert aggregate_loss(long_bump, mask, "grpo") - aggregate_loss(base, mask, "grpo") == pytest.approx(1 / 6)
    assert dr_grpo_loss(short_bump, mask, 4) == pytest.approx(0.125)
    assert dr_grpo_loss(long_bump, mask, 4) == pytest.approx(0.125)


def test_advantage_without_std():
    # [1, 0, 0, 1]: mean 0.5 -> Dr.GRPO cho [0.5, -0.5, -0.5, 0.5];
    # GRPO chia thêm std mẫu sqrt(1/3) ≈ 0.5774 -> ±0.8659.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    assert group_advantages([1, 0, 0, 1], 4)[0][0] == pytest.approx(0.5 / (3 ** -0.5 + 1e-4))


def test_std_normalization_inflates_rare_success():
    # Bài khó: 1 đúng trên 8. mean = 0.125, std mẫu = sqrt((0.875² + 7·0.125²)/7) = sqrt(0.125) ≈ 0.35355.
    # GRPO: 0.875 / (0.35355 + 1e-4) ≈ 2.4742 (đúng giá trị thấy trong trace pack_damage-0116, ngược dấu).
    # Dr.GRPO: 0.875, cùng thang với một bài 4/8 đúng (0.5).
    rewards = [1, 0, 0, 0, 0, 0, 0, 0]
    assert group_advantages(rewards, 8)[0][0] == pytest.approx(2.4742, abs=1e-4)
    assert dr_grpo_advantages(rewards, 8)[0] == pytest.approx(0.875)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0, 2.0]], [[1, 1]], 1)  # dài hơn max_len
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[2]], 4)  # mask ngoài 0/1
    assert dr_grpo_loss([], [], 4) == 0.0
