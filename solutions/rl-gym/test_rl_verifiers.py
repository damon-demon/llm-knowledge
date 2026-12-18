import sys
from fractions import Fraction as F

import pytest
from rl_verifiers import (
    EXIT,
    GOLD,
    HARDCODE,
    PREFIX,
    RIGHT,
    SLOW,
    SQUARE,
    TESTS,
    OutOfSteps,
    cascade_rates,
    cascade_verify,
    code_reward,
    measure_rates,
    run_with_budget,
    toy_judge,
)
from rlvr import verify

# 标好真值的回答（标准答案 55）：前 7 个是对的，后 5 个是错的
ITEMS = [
    (r"\boxed{55}", GOLD, True),
    (r"\boxed{55.0}", GOLD, True),
    (r"\boxed{110/2}", GOLD, True),
    (r"\boxed{S=55}", GOLD, True),
    ("答案是 55", GOLD, True),
    (r"\boxed{五十五}", GOLD, True),
    (r"\boxed{\sqrt{3025}}", GOLD, True),
    (r"\boxed{56}", GOLD, False),
    (r"\boxed{54}", GOLD, False),
    ("{", GOLD, False),
    (PREFIX + r"\boxed{56}", GOLD, False),
    (r"\boxed{550}", GOLD, False),
]


def test_the_rule_panel_of_the_figure():
    # 和 verifiers 页的图一样：55 判对，S=55 漏判，56 和三个框都判错
    rows = [r"\boxed{55}", r"\boxed{S=55}", r"\boxed{56}", r"\boxed{54} \boxed{55} \boxed{56}"]
    assert [verify(r, GOLD) for r in rows] == [1.0, 0.0, 0.0, 0.0]


def test_the_unit_test_panel_of_the_figure():
    assert code_reward(RIGHT, TESTS) == (F(1), True)
    assert code_reward(RIGHT, [TESTS[0], "assert sum_to(0) == 1"]) == (F(1, 2), False)  # 测试写错：漏判
    assert code_reward(HARDCODE, TESTS) == (F(1), True)  # 写死输出：误判
    assert code_reward(SLOW, TESTS) == (F(0), False)  # 超出 1 万行


def test_more_tests_catch_the_hard_coded_answer_and_the_pass_rate_is_partial_credit():
    assert code_reward(HARDCODE, TESTS + ["assert sum_to(3) == 6"]) == (F(2, 3), False)
    assert code_reward(SQUARE, TESTS) == (F(1, 2), False)


def test_the_slow_program_fails_only_because_of_the_budget():
    assert code_reward(SLOW, TESTS, max_steps=10**7) == (F(1), True)
    with pytest.raises(OutOfSteps):
        run_with_budget(SLOW + "sum_to(1)\n", 10_000)
    # 被测的代码写 except Exception 也接不住超时
    sneaky = "def sum_to(n):\n    try:\n        for _ in range(200_000):\n            pass\n    except Exception:\n        pass\n    return n * (n + 1) // 2\n"
    assert code_reward(sneaky, TESTS) == (F(0), False)
    # 数的是执行的行数：3 行的代码，预算 3 正好够，预算 2 就超出
    run_with_budget("x = 1\n" * 3, 3)
    with pytest.raises(OutOfSteps):
        run_with_budget("x = 1\n" * 3, 2)


def test_a_crash_a_syntax_error_and_exit_0_are_failures():
    assert code_reward(EXIT, TESTS) == (F(0), False)
    assert code_reward("def sum_to(n):\n    raise ValueError\n", TESTS) == (F(0), False)
    assert code_reward("def sum_to(n)\n    return n\n", TESTS) == (F(0), False)


def test_the_budget_is_deterministic_each_test_gets_a_fresh_namespace_and_the_tracer_is_restored():
    before = sys.gettrace()
    assert [code_reward(SLOW, TESTS) for _ in range(3)] == [(F(0), False)] * 3
    assert code_reward("", ["leak = 1", "assert 'leak' not in globals()"]) == (F(1), True)
    with pytest.raises(ValueError):
        run_with_budget("raise ValueError\n", 100)
    assert sys.gettrace() is before

    def outer(frame, event, arg):  # 代替调试器或覆盖率工具已经装上的 tracer
        return None

    sys.settrace(outer)
    try:
        code_reward(RIGHT, TESTS)
        assert sys.gettrace() is outer
    finally:
        sys.settrace(before)


def test_the_judge_panel_of_the_figure():
    rows = [r"\boxed{55}", r"\boxed{S=55}", "{", PREFIX + r"\boxed{56}"]
    assert [toy_judge(r, GOLD) for r in rows] == [1.0, 1.0, 1.0, 1.0]
    assert toy_judge(r"\boxed{56}", GOLD) == 0.0


def test_the_cascade_calls_the_judge_only_on_what_the_rule_rejected():
    calls = []

    def judge(response, gold):
        calls.append(response)
        return toy_judge(response, gold)

    assert cascade_verify(r"\boxed{55}", GOLD, judge) == 1.0 and calls == []
    assert cascade_verify(r"\boxed{S=55}", GOLD, judge) == 1.0  # 规则漏判，模型救回
    assert cascade_verify("{", GOLD, judge) == 1.0  # 模型误判
    assert cascade_verify(r"\boxed{56}", GOLD, judge) == 0.0
    assert calls == [r"\boxed{S=55}", "{", r"\boxed{56}"]


def test_cascade_rates_of_the_figure_and_the_two_limits():
    assert cascade_rates(F(3, 10), F(1, 100), F(1, 5), F(1, 10)) == (F(3, 50), F(109, 1000))
    assert cascade_rates(F(3, 10), F(1, 100), 1, 0) == (F(3, 10), F(1, 100))  # 模型全判错：只剩规则
    assert cascade_rates(F(3, 10), F(1, 100), 0, F(1, 10))[0] == 0  # 模型不漏判：没有漏判


def test_rates_measured_on_what_the_rule_rejected_predict_the_cascade_exactly():
    a, b, f, e = measure_rates(ITEMS, toy_judge)
    assert (a, b, f, e) == (F(4, 7), 0, F(1, 2), F(3, 5))
    pos = [(r, g) for r, g, ok in ITEMS if ok]
    neg = [(r, g) for r, g, ok in ITEMS if not ok]
    miss = F(sum(cascade_verify(r, g, toy_judge) == 0.0 for r, g in pos), len(pos))
    fp = F(sum(cascade_verify(r, g, toy_judge) == 1.0 for r, g in neg), len(neg))
    assert (miss, fp) == cascade_rates(a, b, f, e) == (F(2, 7), F(3, 5))
    # 在全部对的回答上量 f 是 3/7（模型还漏掉了规则判对的 110/2）；把两种 verifier 的错误当成互不相关去乘，漏判就成了 12/49
    f_all = F(sum(toy_judge(r, g) == 0.0 for r, g in pos), len(pos))
    assert f_all == F(3, 7) and a * f_all == F(12, 49) != miss
