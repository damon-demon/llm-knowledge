import itertools
import random

import pytest

from self_consistency import f2r, group_answers, majority_vote, pass_at_n, vote_accuracy, weighted_vote


def sampler(p, q, rng):
    """每次以概率 p 给正确答案 42、以概率 q 给同一个错误答案 41，其余每次给一个没出现过的答案。"""
    fresh = itertools.count(1000)

    def sample():
        u = rng.random()
        if u < p:
            return "42"
        if u < p + q:
            return "41"
        return str(next(fresh))

    return sample


def test_group_answers_merges_equivalent_forms_in_order_of_first_appearance():
    groups = group_answers(["0.5", r"\frac{1}{2}", "2", None, "1/2"])
    assert groups == [["0.5", [0, 1, 4]], ["2", [2]]]
    assert group_answers([None, None]) == []


def test_majority_vote_counts_equivalent_answers_together_and_breaks_ties_by_first_appearance():
    assert majority_vote(["2", "0.5", r"\dfrac{1}{2}", "2", "1/2"]) == "0.5"
    assert majority_vote(["5", "3", "4", "4", "3"]) == "3"  # 3 和 4 都是 2 票，3 先出现
    assert majority_vote(["4", "3", "3", "4"]) == "4"
    assert majority_vote([None, "7"]) == "7"
    assert majority_vote([None]) is None


def test_weighted_vote_adds_weights_per_answer_and_can_overrule_the_majority():
    answers = ["3", "3", "4"]
    assert weighted_vote(answers, [0.1, 0.2, 0.9]) == "4"
    assert weighted_vote(answers, [1.0, 1.0, 1.0]) == majority_vote(answers)
    assert weighted_vote(["0.5", "1/2", "2"], [0.3, 0.3, 0.5]) == "0.5"  # 0.5 那组合计 0.6


def test_f2r_stops_at_the_first_repeat():
    seq = iter(["1", "2", "3", "2", "1"])
    assert f2r(lambda: next(seq)) == ("2", 4)
    seq = iter(["0.5", "7", r"\frac{1}{2}"])
    assert f2r(lambda: next(seq)) == (r"\frac{1}{2}", 3)
    seq = iter([None, None, "8", "8"])
    assert f2r(lambda: next(seq)) == ("8", 4)  # 没取到答案的两条不算重复
    seq = iter(["1", "2", "3"])
    assert f2r(lambda: next(seq), max_samples=3) == ("1", 3)  # 到上限还没重复：退回多数投票


def test_f2r_matches_the_exact_formula():
    p, q, trials = 0.3, 0.2, 5000
    rng = random.Random(0)
    runs = [f2r(sampler(p, q, rng)) for _ in range(trials)]
    a = p / (p + q)
    acc = sum(ans == "42" for ans, _ in runs) / trials
    mean_n = sum(n for _, n in runs) / trials
    assert a * a * (3 - 2 * a) == pytest.approx(0.648)
    assert (2 + 2 * a * (1 - a)) / (p + q) == pytest.approx(4.96)
    assert acc == pytest.approx(0.648, abs=0.02)
    assert mean_n == pytest.approx(4.96, abs=0.15)


def test_vote_accuracy_small_cases_and_where_it_goes():
    assert vote_accuracy(0.3, 0.2, 1) == pytest.approx(0.3)
    assert vote_accuracy(0.3, 0.2, 2) == pytest.approx(0.3)  # 两票不同时随机挑，和只采 1 条一样
    assert vote_accuracy(0.3, 0.2, 3) == pytest.approx(0.351)
    up = [vote_accuracy(0.3, 0.2, n) for n in (5, 10, 20, 40)]
    assert up == sorted(up) and up[-1] == pytest.approx(0.8155, abs=1e-4)
    down = [vote_accuracy(0.3, 0.4, n) for n in (10, 20, 40)]
    assert down == sorted(down, reverse=True) and down[-1] == pytest.approx(0.2242, abs=1e-4)
    assert vote_accuracy(0.3, 0.3, 40) == pytest.approx(0.5)


def test_vote_accuracy_matches_monte_carlo_with_first_seen_ties():
    # 精确公式里平票随机挑，majority_vote 里先出现的赢；各次采样独立同分布时两者的准确率一样
    p, q, n, trials = 0.3, 0.2, 10, 5000
    rng = random.Random(1)
    hits = 0
    for _ in range(trials):
        sample = sampler(p, q, rng)
        hits += majority_vote([sample() for _ in range(n)]) == "42"
    assert vote_accuracy(p, q, n) == pytest.approx(0.6576, abs=1e-4)
    assert hits / trials == pytest.approx(vote_accuracy(p, q, n), abs=0.02)


def test_pass_at_n_is_the_ceiling_with_a_perfect_verifier():
    assert pass_at_n(0.3, 1) == pytest.approx(0.3)
    assert pass_at_n(0.3, 10) == pytest.approx(1 - 0.7**10)
    for n in (3, 10, 40):
        assert vote_accuracy(0.3, 0.2, n) <= pass_at_n(0.3, n)
