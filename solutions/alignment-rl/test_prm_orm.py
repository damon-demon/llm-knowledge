import math

import pytest

from prm_orm import first_error, mc_step_labels, prm_aggregate

# 本页图里的例子：5 步的解答，第 3 步算错
SCORES = [0.95, 0.90, 0.20, 0.30, 0.25]
SUCCESS = [7, 6, 1, 0, 0]


def test_hard_labels_call_a_step_correct_if_any_rollout_succeeds():
    hard, soft = mc_step_labels(SUCCESS, 8)
    assert hard == [1, 1, 1, 0, 0]  # 第 3 步算错了，但 8 次里碰巧答对 1 次，硬标签判成对
    assert soft == [0.875, 0.75, 0.125, 0.0, 0.0]
    assert soft[2] < 0.5


def test_mc_labels_can_go_up_again_after_a_failed_step():
    hard, soft = mc_step_labels([8, 0, 3], 8)  # 续写有噪声：后面的步骤可能比前面的成功率高
    assert hard == [1, 0, 1]
    assert soft == [1.0, 0.0, 0.375]
    assert mc_step_labels([2, 1], 4)[1] == [0.5, 0.25]  # n 不是 8 时也按 n 算比例


def test_aggregations_of_the_example():
    assert prm_aggregate(SCORES, "min") == 0.20
    assert math.isclose(prm_aggregate(SCORES, "prod"), 0.95 * 0.90 * 0.20 * 0.30 * 0.25)
    assert math.isclose(prm_aggregate(SCORES, "prod"), 0.012825)
    assert prm_aggregate(SCORES, "last") == 0.25
    assert prm_aggregate(SCORES) == 0.20  # 默认取 min
    with pytest.raises(ValueError):
        prm_aggregate(SCORES, "mean")


def test_the_product_penalises_long_solutions_and_min_does_not():
    short, long = [0.9] * 3, [0.9] * 12
    assert prm_aggregate(short, "min") == prm_aggregate(long, "min") == 0.9
    assert prm_aggregate(long, "prod") < prm_aggregate(short, "prod")
    assert math.isclose(prm_aggregate(long, "prod"), 0.9**12)


def test_first_error_finds_the_wrong_step():
    assert first_error(SCORES) == 2
    assert first_error(SCORES, threshold=0.1) == -1
    assert first_error([0.9, 0.6, 0.4]) == 2
    assert first_error([0.9, 0.5]) == -1  # 正好等于阈值不算出错
