import math
import statistics

import pytest
import torch

from ppo_dpo_grpo import grpo_advantages
from rlvr import as_number, is_equiv, last_boxed, normalize, verify


def test_last_boxed_matches_nested_braces_and_takes_the_last_box():
    assert last_boxed(r"所以答案是 \boxed{\frac{1}{2}}。") == r"\frac{1}{2}"
    assert last_boxed(r"先写 \boxed{3}，改成 \boxed{4}") == "4"
    assert last_boxed("答案是 4") is None
    assert last_boxed(r"\boxed{\frac{1}{2}") is None  # 没闭合


def test_normalize_strips_formatting():
    assert normalize(r" $\dfrac{1}{2}$. ") == r"\frac{1}{2}"
    assert normalize(r"\left( 1, 2 \right)") == "(1,2)"
    assert normalize(r"\leftarrow") != normalize(r"\rightarrow")
    assert normalize(r"\leftarrow") == r"\leftarrow"


def test_equivalent_forms_of_the_same_number():
    assert as_number(r"\frac{1}{2}") == as_number("0.5") == as_number("1/2")
    assert is_equiv("0.5", r"\frac{1}{2}")
    assert is_equiv(r"-\frac{3}{4}", "-0.75")
    assert is_equiv("x + 1", "x+1")  # 不是数，规范化后逐字相等
    assert not is_equiv("2", "3")
    assert as_number("x+1") is None
    assert as_number("1e5") is None  # 不接受指数写法（见 as_number 里的 ⚠️）
    assert as_number("1/0") is None
    assert as_number(".5") == as_number("0.5")


def test_verify_scores_one_for_a_correct_boxed_answer_and_zero_otherwise():
    assert verify(r"……所以面积是 \boxed{\dfrac{1}{2}}", "0.5") == 1.0
    assert verify(r"……所以面积是 \boxed{3}", "0.5") == 0.0
    assert verify("……所以面积是 0.5", "0.5") == 0.0  # 答案对了，但没有答案框
    assert verify(r"\boxed{\frac{1}{0}}", "2") == 0.0  # 分母是 0：判错，不报错


def test_a_false_negative_the_rules_do_not_know_sqrt():
    # 数学上相等，规则判错：policy 会学到迎合标准答案写法的偏好（和对错无关）
    assert verify(r"\boxed{\sqrt{4}}", "2") == 0.0


def test_a_false_positive_from_hedging_unless_one_answer_is_required():
    hedge = r"可能是 \boxed{3}，也可能是 \boxed{4}"
    assert verify(hedge, "4", one_answer=False) == 1.0  # 只看最后一个答案框：没给出确定答案也判对（误判），但不比只写 \boxed{4} 多得分
    assert verify(hedge, "4") == 0.0
    assert verify(hedge, "3", one_answer=False) == 0.0


def test_group_advantages_of_binary_rewards_from_the_page():
    # 推导一节的例子：同一道题 8 个回答、对 2 个（p = 0.25），奖励是 0/1
    r = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    p, mean, pop = 0.25, statistics.fmean(r), statistics.pstdev(r)
    assert (1 - mean) / pop == pytest.approx(math.sqrt((1 - p) / p)) == pytest.approx(math.sqrt(3))  # 1.732
    assert (0 - mean) / pop == pytest.approx(-math.sqrt(p / (1 - p))) == pytest.approx(-1 / math.sqrt(3))  # -0.577
    # ppo-dpo-grpo 的 grpo_advantages 用 torch.std 的默认（样本标准差，除以 G - 1）
    adv = grpo_advantages(torch.tensor([r]))[0]
    assert adv[0].item() == pytest.approx(1.620, abs=5e-4)
    assert adv[2].item() == pytest.approx(-0.540, abs=5e-4)
    assert adv.sum().item() == pytest.approx(0.0, abs=1e-6)
