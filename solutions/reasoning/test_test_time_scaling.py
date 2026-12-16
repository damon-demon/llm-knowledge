import itertools
import random

import pytest

from test_time_scaling import allocate_budget, coverage


def brute_force(ps, budget):
    """枚举所有把 budget 个样本分给各题的方法，返回 coverage 最大的值。"""
    best = 0.0
    for ns in itertools.product(range(budget + 1), repeat=len(ps)):
        if sum(ns) == budget:
            best = max(best, coverage(ps, ns))
    return best


def test_coverage_is_the_expected_number_of_problems_solved():
    assert coverage([0.9, 0.1], [1, 1]) == pytest.approx(1.0)
    assert coverage([0.9, 0.1], [2, 8]) == pytest.approx(0.99 + 1 - 0.9**8)
    assert coverage([0.5], [0]) == 0


def test_greedy_matches_brute_force():
    rng = random.Random(0)
    for _ in range(30):
        ps = [round(rng.random(), 2) for _ in range(3)]
        budget = rng.randint(1, 8)
        ns = allocate_budget(ps, budget)
        assert sum(ns) == budget
        assert coverage(ps, ns) == pytest.approx(brute_force(ps, budget))


def test_uniform_allocation_is_not_optimal():
    ps, budget = [0.9, 0.1], 10
    assert allocate_budget(ps, budget) == [2, 8]
    assert coverage(ps, [2, 8]) == pytest.approx(1.5595, abs=1e-4)
    assert coverage(ps, [5, 5]) == pytest.approx(1.4095, abs=1e-4)
    assert brute_force(ps, budget) == pytest.approx(coverage(ps, [2, 8]))


def test_hopeless_and_certain_problems_get_almost_nothing():
    ns = allocate_budget([0.0, 1.0, 0.3], 6)
    assert ns[0] == 0  # 怎么采都不会对
    assert ns[1] == 1  # 一条就够
    assert ns == [0, 1, 5]
