import numpy as np
import pytest

from tool_use_rl import (
    INVALID,
    FakeRetriever,
    exact_match,
    f1,
    loss_mask,
    masked_pg_loss,
    normalize_answer,
    parse_turn,
    rollout,
    tokenize,
)

# 和 src/lib/tool-use-rl.ts 的 TR_ROLLOUTS 一样：图里三个面板的每一段，1 是策略写的，0 是工具返回的
PANELS = {
    "search": [
        ("<think>先查作者</think><search>呐喊 作者</search>", 1),
        ("<information>《呐喊》是鲁迅的小说集。</information>", 0),
        ("<search>鲁迅 出生</search>", 1),
        ("<information>鲁迅生于 1881 年。</information>", 0),
        ("<answer>1881</answer>", 1),
    ],
    "retool": [
        ("<think>写代码数一下</think><code>print(len([n for n in range(1, 101) if n % 3 == 0 or n % 5 == 0]))</code>", 1),
        ("<interpreter>47</interpreter>", 0),
        ("<think>33 + 20 − 6 = 47，对得上</think>\\boxed{47}", 1),
    ],
    "zero": [
        ("<search>呐喊 作者</search>", 1),
        ("<information>《呐喊》是一部小说集。</information>", 0),
        ("<search>呐喊 作者 出生</search>", 1),
        ("<information>《呐喊》的作者鲁迅生于 1881 年。</information>", 0),
        ("<answer>1881 年</answer>", 1),
    ],
}
DOCS = {"呐喊 作者": "《呐喊》是鲁迅的小说集。", "鲁迅 出生": "鲁迅生于 1881 年。"}
SCRIPT = [text for text, who in PANELS["search"] if who == 1]


def test_tokens_follow_the_figure_rule_and_counts():
    assert tokenize("<search>呐喊 作者</search>") == ["<search>", "呐", "喊", "作", "者", "</search>"]
    assert tokenize("range(1, 101) if n_2") == ["range", "(", "1", ",", "101", ")", "if", "n_2"]
    counts = {k: [len(tokenize(t)) for t, _ in segs] for k, segs in PANELS.items()}
    assert counts == {"search": [12, 14, 6, 9, 3], "retool": [42, 3, 18], "zero": [6, 13, 8, 16, 4]}
    sums = {k: (int(loss_mask(s).sum()), int((1 - loss_mask(s)).sum())) for k, s in PANELS.items()}
    assert sums == {"search": (21, 23), "retool": (60, 3), "zero": (18, 29)}


def test_normalisation_exact_match_and_f1():
    assert normalize_answer("The  Answer, 1881!") == "answer 1881"
    assert normalize_answer("an apple a day") == "apple day"
    assert exact_match("Lu Xun.", "lu xun") == 1
    assert exact_match("1881 年", "1881") == 0
    assert f1("1881 年", "1881") == pytest.approx(2 / 3)
    assert f1("1881 1881", "1881") == pytest.approx(2 / 3)  # 重复的词只配上一次
    assert f1("1881", "1881 1881") == pytest.approx(2 / 3)
    assert f1("1881 1881", "1881 1881") == 1.0
    assert f1("1882", "1881") == 0.0
    assert f1("1881", "1881") == 1.0
    assert f1("The 1881!", "1881") == 1.0  # F1 也先规范化
    assert exact_match("lu xun", "Lu Xun.") == 1  # 标准答案也规范化


def test_parse_turn_needs_one_closed_call_at_the_end():
    assert parse_turn("<think>先查作者</think><search>呐喊 作者</search>") == ("search", "呐喊 作者")
    assert parse_turn("<answer> 1881 </answer>\n") == ("answer", "1881")
    assert parse_turn("<search>鲁迅 出生") == ("invalid", "")  # 没闭合
    assert parse_turn("<search>鲁迅 出生</search><search>鲁迅") == ("invalid", "")  # 第二个没闭合
    assert parse_turn("<search>鲁迅<search>鲁迅 出生</search>") == ("invalid", "")  # 第一个没闭合
    assert parse_turn("<search>a</search><answer>b</answer>") == ("invalid", "")  # 两个调用
    assert parse_turn("<search>鲁迅 出生</answer>") == ("invalid", "")  # 标签对不上
    assert parse_turn("<search>鲁迅 出生</search> 然后再说") == ("invalid", "")  # 调用后面还有字
    assert parse_turn("我觉得是 1881") == ("invalid", "")


def test_rollout_rebuilds_the_search_panel_and_gets_the_reward():
    segs, reward = rollout(SCRIPT, FakeRetriever(DOCS), "1881")
    assert segs == PANELS["search"]
    assert reward == 1
    _, wrong = rollout(SCRIPT[:2] + ["<answer>1882</answer>"], FakeRetriever(DOCS), "1881")
    assert wrong == 0


def test_rollout_handles_misses_invalid_turns_and_the_turn_budget():
    segs, reward = rollout(["<search>鲁迅 生日</search>", "<search>鲁迅", "<answer>1881</answer>"], FakeRetriever(DOCS), "1881")
    assert segs[1] == ("<information>没有找到。</information>", 0)
    assert segs[3] == (f"<information>{INVALID}</information>", 0)
    assert reward == 1  # 格式不对的一轮只占预算，不结束 episode
    cut, r = rollout(SCRIPT, FakeRetriever(DOCS), "1881", max_turns=2)
    assert len(cut) == 4 and r == 0  # 第 3 轮的答案超出了预算
    none, r = rollout(SCRIPT[:2], FakeRetriever(DOCS), "1881")
    assert len(none) == 4 and r == 0  # 没给答案就结束


def test_masked_loss_has_no_gradient_on_retrieved_tokens():
    segs, reward = rollout(SCRIPT, FakeRetriever(DOCS), "1881")
    mask = loss_mask(segs)
    assert mask.tolist() == [1.0] * 12 + [0.0] * 14 + [1.0] * 6 + [0.0] * 9 + [1.0] * 3
    rng = np.random.default_rng(0)
    logp = -rng.uniform(0.1, 3.0, size=mask.size)
    adv = 0.75
    assert masked_pg_loss(logp, adv, mask) == pytest.approx(-adv * logp[mask == 1].mean())
    eps = 1e-6
    grad = np.array([(masked_pg_loss(logp + eps * np.eye(mask.size)[i], adv, mask) - masked_pg_loss(logp - eps * np.eye(mask.size)[i], adv, mask)) / (2 * eps) for i in range(mask.size)])
    assert np.allclose(grad[mask == 0], 0.0, atol=1e-9, rtol=0)
    assert np.allclose(grad[mask == 1], -adv / mask.sum(), atol=1e-6, rtol=0)
