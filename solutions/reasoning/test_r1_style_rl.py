import pytest

from r1_style_rl import format_reward, language_consistency, r1_reasoning_reward, r1_zero_reward, split_think

GOOD = "<think>先算 23×10 = 230，再算 23×7 = 161。</think> 答案是 \\boxed{391}"


def test_split_think_returns_the_reasoning_and_the_answer():
    assert split_think(GOOD) == ("先算 23×10 = 230，再算 23×7 = 161。", "答案是 \\boxed{391}")
    assert split_think("  \n<think>a</think>b") == ("a", "b")  # 开头的空白不算


@pytest.mark.parametrize(
    "response",
    [
        "答案是 \\boxed{391}",  # 缺两个标签
        "<think>先算乘法 答案是 \\boxed{391}",  # 缺 </think>
        "先算乘法</think> \\boxed{391}",  # 缺 <think>
        "<think>a<think>b</think> \\boxed{391}",  # <think> 重复
        "<think>a</think> b </think>",  # </think> 重复
        "</think>a<think> \\boxed{391}",  # 顺序颠倒
        "好的。<think>a</think> \\boxed{391}",  # <think> 前面还有字
    ],
)
def test_broken_tags_cannot_be_split_and_get_no_format_reward(response):
    assert split_think(response) is None
    assert format_reward(response) == 0.0


def test_format_reward_needs_both_parts_to_be_non_empty():
    assert format_reward(GOOD) == 1.0
    assert format_reward("<think></think> \\boxed{391}") == 0.0
    assert format_reward("<think>先算乘法</think>   ") == 0.0


def test_language_consistency_is_the_share_of_target_language_words():
    assert language_consistency("先算乘法，再相加") == 1.0
    assert language_consistency("先算 the product") == pytest.approx(0.5)  # 2 个汉字、2 个英文词
    assert language_consistency("先算 the product", target="en") == pytest.approx(0.5)
    assert language_consistency("first multiply, then add", target="zh") == 0.0
    assert language_consistency("first multiply, then add", target="en") == 1.0


def test_language_consistency_gives_nothing_when_there_are_no_words():
    assert language_consistency("23×10=230, 230+161=391") == 0.0
    assert language_consistency("") == 0.0


def test_r1_zero_reward_adds_accuracy_and_format():
    assert r1_zero_reward(GOOD, "391") == 2.0
    assert r1_zero_reward(GOOD, "390") == 1.0  # 格式对，答案错
    assert r1_zero_reward("答案是 \\boxed{391}", "391") == 0.0  # 没有标签：拆不开就不判答案


def test_r1_zero_reward_only_looks_for_the_answer_after_the_reasoning():
    boxed_inside = "<think>答案是 \\boxed{391}</think> 见上"
    assert format_reward(boxed_inside) == 1.0
    assert r1_zero_reward(boxed_inside, "391") == 1.0  # 只有格式分：答案框写在推理里不算


def test_r1_reasoning_reward_adds_language_consistency_instead_of_format():
    assert r1_reasoning_reward(GOOD, "391") == 2.0
    mixed = "<think>先算 the product</think> \\boxed{391}"
    assert r1_reasoning_reward(mixed, "391") == pytest.approx(1.5)
    assert r1_reasoning_reward(mixed, "391", target="en") == pytest.approx(1.5)
    assert r1_reasoning_reward("\\boxed{391}", "391") == 0.0
    assert r1_reasoning_reward("<think>答案是 \\boxed{391}</think> 见上", "391") == pytest.approx(0.75)  # 答案框写在推理里不算，只剩语言一致性：3 个汉字、1 个英文词 boxed
