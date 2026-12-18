import math

import pytest

from rl_env_interface import (
    ANSWER,
    LOGP,
    ONE_TURN,
    QUESTION,
    TURNS,
    VOCAB,
    CalcEnv,
    ScriptedPolicy,
    Tokenizer,
    calc,
    replay_logprobs,
    rollout,
    value_target,
)

TOK = Tokenizer()


def run(turns=TURNS, max_turns=3):
    policy = ScriptedPolicy(turns, TOK)
    return policy, rollout(policy, CalcEnv(max_turns=max_turns), TOK)


def masked_sum(out):
    return sum(lp for lp, m in zip(out["logps"], out["mask"]) if m)


def test_longest_match_tokenizer():
    assert [VOCAB[i] for i in TOK.encode("<answer>126</answer>")] == ["<answer>", "126", "</answer>"]
    assert [VOCAB[i] for i in TOK.encode(QUESTION)] == ["(", "17", "+", "25", ")", "×", "3", "=?"]
    assert TOK.decode(TOK.encode("<result>42</result>")) == "<result>42</result>"
    with pytest.raises(ValueError):
        TOK.encode("7")
    assert set(LOGP) == set(VOCAB)


def test_calculator_precedence_and_errors():
    assert calc("17+25") == 42 and calc("42×3") == 126 and calc("(17+25)×3") == 126
    assert calc("2+3×4") == 14
    assert calc("17+") is None and calc("(17") is None and calc("") is None
    assert calc("17+25)") is None and calc("42×") is None


def test_step_returns_the_five_values():
    env = CalcEnv(max_turns=3)
    assert env.reset() == (QUESTION, {})
    assert env.step("<calc>17+25</calc>") == ("<result>42</result>", 0.0, False, False, {"turn": 1})
    assert env.step("<answer>126</answer>")[:4] == ("", 1.0, True, False)
    env.reset()
    assert env.step("<answer>125</answer>")[:4] == ("", 0.0, True, False)
    env.reset()
    assert env.step("17+25")[:4] == ("", 0.0, True, False)


def test_turn_limit_truncates_and_an_answer_on_the_last_turn_terminates():
    env = CalcEnv(max_turns=2)
    env.reset()
    env.step("<calc>17+25</calc>")
    assert env.step("<calc>42×3</calc>")[:4] == ("<result>126</result>", 0.0, False, True)
    env.reset()  # reset 把轮数清零
    assert env.step("<calc>17+25</calc>")[:4] == ("<result>42</result>", 0.0, False, False)
    assert env.step("<answer>126</answer>")[:4] == ("", 1.0, True, False)


def test_three_turn_rollout_masks_the_prompt_and_observations_only():
    _, out = run()
    text = QUESTION + "<calc>17+25</calc><result>42</result><calc>42×3</calc><result>126</result><answer>126</answer>"
    assert TOK.decode(out["ids"]) == text
    assert len(out["ids"]) == len(out["mask"]) == len(out["logps"]) == 28
    # 题目 8、a₀ 5、o₁ 3、a₁ 5、o₂ 3、a₂ 4
    assert out["mask"] == [0] * 8 + [1] * 5 + [0] * 3 + [1] * 5 + [0] * 3 + [1] * 4
    assert [VOCAB[i] for i in out["ids"][-4:]] == list(TURNS[2])  # 采样时的 12、6 原样留着
    assert out["rewards"] == [0.0, 0.0, 1.0]
    assert (out["terminated"], out["truncated"]) == (True, False)
    assert math.isclose(masked_sum(out), -3.9, rel_tol=0, abs_tol=1e-12)


def test_turn_limit_two_keeps_the_last_observation():
    _, out = run(max_turns=2)
    assert (out["terminated"], out["truncated"]) == (False, True)
    assert out["rewards"] == [0.0, 0.0]
    assert out["mask"][-3:] == [0, 0, 0] and TOK.decode(out["ids"][-3:]) == "<result>126</result>"
    assert (sum(out["mask"]), len(out["mask"]) - sum(out["mask"])) == (10, 14)
    assert math.isclose(masked_sum(out), -2.2, rel_tol=0, abs_tol=1e-12)


def test_single_turn_is_one_step_and_terminated():
    _, out = run(ONE_TURN, max_turns=1)
    assert out["rewards"] == [1.0] and (out["terminated"], out["truncated"]) == (True, False)
    assert out["mask"] == [0] * 8 + [1] * 3
    assert math.isclose(masked_sum(out), -3.0, rel_tol=0, abs_tol=1e-12)


def test_replay_with_recorded_ids_matches_and_retokenising_does_not():
    policy, out = run()
    assert replay_logprobs(policy, out["ids"], out["mask"]) == out["logps"]
    last = out["ids"][-4:]
    retok = TOK.encode(TOK.decode(last))
    assert [VOCAB[i] for i in retok] == ["<answer>", ANSWER, "</answer>"] and retok != last
    a, b = sum(policy.logprob(i) for i in last), sum(policy.logprob(i) for i in retok)
    assert math.isclose(a, -1.7, rel_tol=0, abs_tol=1e-12) and math.isclose(b, -3.0, rel_tol=0, abs_tol=1e-12)
    assert round(math.exp(b - a), 2) == 0.27


def test_value_target_bootstraps_only_when_not_terminated():
    assert value_target(1.0, 123.0, 0.9, terminated=True) == 1.0
    assert math.isclose(value_target(0.0, 0.5, 0.9, terminated=False), 0.45, rel_tol=0, abs_tol=1e-12)
    # 截断写成终止时目标是 0，比 0.45 低：reward 都不小于 0 时价值被估低
    assert value_target(0.0, 0.5, 0.9, terminated=True) < value_target(0.0, 0.5, 0.9, terminated=False)
