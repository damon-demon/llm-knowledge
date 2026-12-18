from itertools import product
from math import exp, factorial, log

import numpy as np
import pytest

from importance_sampling import (
    PI,
    R,
    behaviour,
    chi2,
    ess,
    full_trajectory_is,
    ordinary_is,
    per_decision_is,
    trajectory_weights,
    truncate_weights,
    truncated_is,
    weighted_is,
)

# 图里「偏移」滑块的取值，和 src/lib/importance-sampling.ts 的 IMP_S 一样
S_GRID = [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
C_GRID = [round(1 + 0.05 * i, 2) for i in range(41)]


def counts(N, K):
    """把 N 个样本分给 K 个回答的所有次数组合。"""
    if K == 1:
        return [(N,)]
    return [(c,) + rest for c in range(N, -1, -1) for rest in counts(N - c, K - 1)]


def exact(estimator, mu, N, f=R, **kw):
    """N 个样本独立地从 μ 采：估计只和每个回答被采到的次数有关，按次数枚举，返回精确的期望和方差。"""
    rho = PI / mu
    items = []
    for c in counts(N, len(mu)):
        ys = np.repeat(np.arange(len(mu)), c)
        p = factorial(N) * np.prod([m**n / factorial(n) for m, n in zip(mu, c)])
        items.append((p, estimator(rho[ys], f[ys], **kw)))
    mean = sum(p * v for p, v in items)
    return mean, sum(p * (v - mean) ** 2 for p, v in items)


def test_chi2_of_the_figure():
    assert chi2(PI, behaviour(0)) == pytest.approx(0, abs=1e-15)
    assert chi2(PI, behaviour(1)) == pytest.approx(1.12, abs=1e-12)
    assert chi2(PI, behaviour(0.5)) == pytest.approx(0.7 / 3, abs=1e-12)
    assert chi2(PI, behaviour(0.05)) == pytest.approx(0.004023, abs=1e-6)
    for s in S_GRID:
        mu = behaviour(s)
        rho = PI / mu
        assert chi2(PI, mu) == pytest.approx(mu @ rho**2 - 1, abs=1e-12)
        assert chi2(PI, mu) == pytest.approx(np.sum((PI - mu) ** 2 / mu), abs=1e-12)


@pytest.mark.parametrize("s", [0.05, 0.5, 1])
@pytest.mark.parametrize("N", [1, 2, 5])
def test_ordinary_is_is_unbiased_for_every_shift_and_sample_size(s, N):
    mu = behaviour(s)
    mean, var = exact(ordinary_is, mu, N)
    assert mean == pytest.approx(0.6, abs=1e-12)
    assert var == pytest.approx((PI**2 / mu @ R**2 - 0.36) / N, abs=1e-12)


def test_unbiasedness_needs_mu_positive_wherever_pi_times_f_is_not_zero():
    mu = np.array([0.7, 0.3, 0.0])  # 行为策略从不采 y₃
    seen = mu > 0

    def one_sample_mean(f):
        return sum(mu[a] * ordinary_is(np.array([PI[a] / mu[a]]), np.array([f[a]])) for a in np.flatnonzero(seen))

    assert one_sample_mean(R) == pytest.approx(0.0, abs=1e-12)  # E_π[R] = 0.6，全部漏掉
    f = np.array([1.0, 1.0, 0.0])  # f 在 y₃ 上是 0：支撑条件满足
    assert one_sample_mean(f) == pytest.approx(PI @ f, abs=1e-12)


def test_when_mu_equals_pi_every_estimate_is_the_plain_average():
    f = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    rho = np.ones_like(f)
    for est in (ordinary_is(rho, f), weighted_is(rho, f), truncated_is(rho, f, 1.0)):
        assert est == pytest.approx(f.mean(), abs=1e-15)
    assert ess(rho) == pytest.approx(len(f), abs=1e-12)


def test_weighted_is_is_biased_but_consistent():
    mu = behaviour(0.5)
    means = {N: exact(weighted_is, mu, N)[0] for N in [1, 2, 5, 10, 20, 50]}
    assert means[1] == pytest.approx(mu @ R, abs=1e-12)  # 一个样本时就是 f 本身：E_μ[R] = 0.4
    assert means[2] == pytest.approx(0.500364, abs=1e-6)
    assert means[10] == pytest.approx(0.583169, abs=1e-6)
    bias = [abs(means[N] - 0.6) for N in [1, 2, 5, 10, 20, 50]]
    assert all(b2 < b1 for b1, b2 in zip(bias, bias[1:]))
    assert bias[-1] < 0.004
    # 方差比普通的小：10 个样本时 0.0283，普通的是 0.054
    assert exact(weighted_is, mu, 10)[1] == pytest.approx(0.028297, abs=1e-6)
    assert exact(ordinary_is, mu, 10)[1] == pytest.approx(0.054, abs=1e-12)


def test_truncation_only_cuts_the_weights_above_c():
    np.testing.assert_allclose(truncate_weights(np.array([1 / 3, 1.0, 1.5]), 1.2), [1 / 3, 1.0, 1.2])
    mu = behaviour(0.5)
    rho = PI / mu
    for C, m, v in [(1.0, 0.4, 0.24), (1.2, 0.48, 0.3456), (1.5, 0.6, 0.54), (3.0, 0.6, 0.54)]:
        mean, var = exact(truncated_is, mu, 1, C=C)
        assert mean == pytest.approx(m, abs=1e-12)
        assert var == pytest.approx(v, abs=1e-12)
        # 少掉的正好是 E_μ[(ρ − C)₊ R]
        assert 0.6 - mean == pytest.approx(mu @ (np.maximum(rho - C, 0) * R), abs=1e-12)
    ys = np.array([0, 2, 2, 1, 2, 0])
    assert truncated_is(rho[ys], R[ys], 1e9) == ordinary_is(rho[ys], R[ys])


def test_with_ten_samples_the_best_c_is_inside_the_range():
    def best(s):
        mse = [exact(truncated_is, behaviour(s), 1, C=C) for C in C_GRID]
        mse = [(m - 0.6) ** 2 + v / 10 for m, v in mse]
        return C_GRID[int(np.argmin(mse))], min(mse)

    assert best(0.5) == (1.3, pytest.approx(0.04696, abs=1e-12))
    assert all(best(s)[0] == 1.0 for s in (0.01, 0.05, 0.15)) and best(0.2)[0] == 1.05
    assert best(1)[0] == 2.15
    assert best(1)[1] == pytest.approx(0.10286, abs=1e-12)


def test_effective_sample_size():
    assert ess(np.ones(8)) == pytest.approx(8, abs=1e-12)
    assert ess(np.array([0.0, 0.0, 5.0, 0.0])) == pytest.approx(1, abs=1e-12)
    assert ess(np.array([1.0, 1.0, 2.0])) == pytest.approx(16 / 6, abs=1e-12)
    w = np.array([0.2, 1.0, 3.0, 0.5])
    assert ess(3 * w) == pytest.approx(ess(w), abs=1e-12)
    # 样本很多时有效样本量的比例趋于 1/E_μ[ρ²] = 1/(1 + χ²)；固定种子，只查范围
    mu = behaviour(0.5)
    ys = np.random.default_rng(0).choice(3, size=200_000, p=mu)
    assert abs(ess((PI / mu)[ys]) / len(ys) - 1 / (1 + chi2(PI, mu))) < 0.005


def test_the_second_moment_of_a_product_of_t_independent_steps_is_1_plus_chi2_to_the_t():
    mu = behaviour(0.5)
    rho = PI / mu
    T = 3
    first = second = 0.0
    for seq in product(range(3), repeat=T):
        p = np.prod(mu[list(seq)])
        w = trajectory_weights(rho[list(seq)][None, :])[0]
        np.testing.assert_allclose(w, np.cumprod(rho[list(seq)]))
        first += p * w[-1]
        second += p * w[-1] ** 2
    assert first == pytest.approx(1, abs=1e-12)
    assert second == pytest.approx((1 + chi2(PI, mu)) ** T, abs=1e-12)
    # 图里 s = 0.05：1000 步的方差 54.4、有效样本量的比例 1.8%，降到一半时 T = 172.6
    c = chi2(PI, behaviour(0.05))
    assert (1 + c) ** 1000 - 1 == pytest.approx(54.42, abs=0.01)
    assert (1 + c) ** -1000 == pytest.approx(0.0180, abs=1e-4)
    assert log(2) / log(1 + c) == pytest.approx(172.64, abs=0.01)


def test_the_lognormal_example_of_the_page():
    # 每个 token 的 log ρ 是均值 −σ²/2、标准差 σ 的正态：E[ρ] = 1，1 + χ² = E[ρ²] = e^{σ²}
    sigma, T = 0.05, 1000
    assert exp(T * sigma**2) - 1 == pytest.approx(11.18, abs=0.01)
    assert exp(-T * sigma**2) == pytest.approx(0.0821, abs=1e-4)
    # 固定种子模拟 100 个 token（1000 个 token 时乘积的尾巴太重，样本方差不稳定），只查范围
    lr = np.random.default_rng(0).normal(-(sigma**2) / 2, sigma, size=(50_000, 100))
    w = trajectory_weights(np.exp(lr))[:, -1]
    assert abs(w.mean() - 1) < 0.02
    assert abs(w.var() - (exp(100 * sigma**2) - 1)) < 0.02


def test_per_decision_and_full_trajectory_weights():
    mu = behaviour(0.5)
    rho = PI / mu
    for T, var_full, var_pd in [(2, 2.4, 1.65), (3, 6.861, 3.631)]:
        stats = {"full": [0.0, 0.0], "pd": [0.0, 0.0]}
        for seq in product(range(3), repeat=T):
            p = np.prod(mu[list(seq)])
            rh, rw = rho[list(seq)][None, :], R[list(seq)][None, :]
            for k, est in (("full", full_trajectory_is), ("pd", per_decision_is)):
                v = est(rh, rw)
                stats[k][0] += p * v
                stats[k][1] += p * v * v
        for k, var in (("full", var_full), ("pd", var_pd)):
            assert stats[k][0] == pytest.approx(0.6 * T, abs=1e-12)  # 都对 E_π[Σ rₜ] 无偏
            assert stats[k][1] - stats[k][0] ** 2 == pytest.approx(var, abs=1e-9)
    # 只有最后一步有奖励（LLM 的结果奖励）时，两种估计在每条轨迹上都一样
    for seq in product(range(3), repeat=3):
        rh = rho[list(seq)][None, :]
        rw = np.array([[0.0, 0.0, R[seq[-1]]]])
        assert per_decision_is(rh, rw) == pytest.approx(full_trajectory_is(rh, rw), abs=1e-12)
    # 多条轨迹时按条平均：(0, 2) 整条和逐步都是 0.5；(2, 2) 整条 2.25 × 2 = 4.5，逐步 1.5 + 2.25 = 3.75
    seqs = np.array([[0, 2], [2, 2]])
    assert full_trajectory_is(rho[seqs], R[seqs]) == pytest.approx(2.5, abs=1e-12)
    assert per_decision_is(rho[seqs], R[seqs]) == pytest.approx(2.125, abs=1e-12)
