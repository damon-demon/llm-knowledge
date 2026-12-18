import math
from functools import lru_cache

import numpy as np
import pytest

from exploration_bandits import (
    MEANS,
    argmax,
    auer_bound,
    average_regret,
    beta_sample,
    gamma_sample,
    lai_robbins,
    regret,
    run_bandit,
    thompson_bernoulli,
    ucb1,
)
from mulberry32 import mulberry32


@lru_cache(maxsize=None)
def figure_average(strategy, param):
    """图里的平均：种子 1 到 50 的 50 次运行，每次 5000 步（几条测试共用，只算一次）。"""
    return average_regret(strategy, param, 50)


def test_argmax_breaks_ties_at_the_lowest_index_and_ucb_pulls_each_arm_once_first():
    assert argmax([0, 0, 0, 0, 0]) == 0
    assert argmax([0.1, 0.3, 0.3, 0.2, 0]) == 1
    N, S = [0] * 5, [0] * 5
    for t in range(5):
        assert ucb1(N, S, t) == t
        N[t] = 1
    S[0] = 1
    assert ucb1(N, S, 5) == 0  # 每只都拉过一次，探索项一样，样本均值大的赢
    arms, N = run_bandit("ucb", 1.0, 2, T=5)
    assert arms == [0, 1, 2, 3, 4] and N == [1, 1, 1, 1, 1]


def test_thompson_sampling_reads_successes_and_failures_from_the_counts():
    rng = mulberry32(5)
    N = [100] * 5
    assert {thompson_bernoulli(N, [0, 0, 0, 0, 100], rng) for _ in range(50)} == {4}
    assert {thompson_bernoulli(N, [100, 0, 0, 0, 0], rng) for _ in range(50)} == {0}


def test_greedy_from_estimates_of_0_never_leaves_the_first_arm():
    for seed in (1, 2, 3):
        arms, N = run_bandit("eps", 0.0, seed)
        assert N == [5000, 0, 0, 0, 0]
        assert regret(arms)[-1] == pytest.approx(4000)


def test_with_one_arm_there_is_nothing_to_regret():
    for strategy, param in (("eps", 0.1), ("ucb", 1.0), ("ts", 0.0)):
        arms, N = run_bandit(strategy, param, 1, means=(0.5,), T=200)
        assert N == [200]
        assert np.all(regret(arms, means=(0.5,)) == 0)


def test_the_gamma_and_beta_samples_have_the_right_mean_and_variance():
    rng = mulberry32(2026)
    g = np.array([gamma_sample(rng, 3) for _ in range(20000)])
    assert g.mean() == pytest.approx(3, abs=0.05)
    b = np.array([beta_sample(rng, 2, 5) for _ in range(20000)])
    assert b.mean() == pytest.approx(2 / 7, abs=0.005)
    assert b.var() == pytest.approx(10 / (49 * 8), abs=0.0015)


def test_the_first_runs_are_the_figure_s_first_runs():
    # 和 src/lib/exploration-bandits.ts 同样的随机数、同样的取法，种子 1 的第一次运行逐步一致
    assert regret(run_bandit("eps", 0.1, 1)[0])[-1] == pytest.approx(283.4)
    assert regret(run_bandit("ucb", 1.0, 1)[0])[-1] == pytest.approx(146.6)
    arms, N = run_bandit("ts", 0.0, 1)
    assert regret(arms)[100] == pytest.approx(8.8)
    assert regret(arms)[-1] == pytest.approx(17.6)
    assert N == [6, 12, 12, 4, 4966]
    # c = 0：每只拉一次以后只看样本均值。第一轮只有 μ = 0.3 那只得了 1，之后一直拉它
    arms, N = run_bandit("ucb", 0.0, 1)
    assert N == [1, 4996, 1, 1, 1]
    assert regret(arms)[-1] == pytest.approx(2999)


def test_regret_adds_the_gap_of_the_arm_pulled_from_0():
    r = regret([4, 0, 3, 4])
    assert r == pytest.approx([0, 0, 0.8, 1.0, 1.0])
    arms, N = run_bandit("ts", 0.0, 3, T=500)
    steps = np.round(np.diff(regret(arms)), 10)
    assert set(steps) <= {round(0.9 - m, 10) for m in MEANS}
    assert sum(N) == 500


def test_the_averages_of_the_figure_for_epsilon_greedy_and_ucb1():
    eps = figure_average("eps", 0.1)
    ucb = figure_average("ucb", 1.0)
    assert [round(eps[t], 1) for t in (100, 5000)] == [24.1, 222.7]
    assert [round(ucb[t], 1) for t in (100, 5000)] == [20.5, 122.9]


def test_fixed_epsilon_grows_linearly_and_ucb1_logarithmically():
    eps = figure_average("eps", 0.1)
    ucb = figure_average("ucb", 1.0)
    # ε = 0.1 时每步有 ε 的概率均匀乱拉，期望多付 ε · (Σ Δ_a) / K = 0.1 · 2.0 / 5 = 0.04
    assert (eps[5000] - eps[2000]) / 3000 == pytest.approx(0.04, abs=0.005)
    assert eps[5000] / eps[500] > 4
    assert ucb[5000] / ucb[500] < 2.5


def test_a_smaller_epsilon_is_slower_at_first_and_loses_less_later():
    small, large = figure_average("eps", 0.05), figure_average("eps", 0.1)
    assert small[100] > large[100] + 10
    assert small[5000] < large[5000] - 30


def test_thompson_sampling_beats_ucb1_on_the_first_five_runs():
    # Thompson sampling 在 Python 里慢（每步 10 次 Gamma 抽样），只跑 5 次、1000 步；图里 50 次运行的平均由 Vitest 锁
    ts = average_regret("ts", 0.0, 5, T=1000)
    ucb = average_regret("ucb", 1.0, 5, T=1000)
    assert ts[-1] < ucb[-1] / 3


def test_the_bound_of_auer_et_al_and_the_lai_robbins_constant():
    assert auer_bound(100) == pytest.approx(392.344, abs=1e-3)
    assert auer_bound(5000) == pytest.approx(718.346, abs=1e-3)
    assert lai_robbins() == pytest.approx(3.1208, abs=1e-4)
    gaps = [0.9 - m for m in MEANS[:-1]]
    assert auer_bound(math.e) == pytest.approx(8 * sum(1 / d for d in gaps) + (1 + math.pi**2 / 3) * sum(gaps))
