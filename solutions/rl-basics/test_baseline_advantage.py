import numpy as np
import pytest

from baseline_advantage import (
    PI,
    R,
    counts,
    gradient,
    group_moments,
    loo_advantages,
    mean_advantages,
    moments,
    optimal_baseline,
    score,
    std_advantages,
)
from mulberry32 import mulberry32

GRAD = np.array([-0.12, -0.09, 0.14, 0.07])


def test_the_figure_policy_its_score_and_the_exact_gradient():
    np.testing.assert_allclose(score(PI, 2), [-0.4, -0.3, 0.8, -0.1])
    n2 = [score(PI, a) @ score(PI, a) for a in range(4)]
    np.testing.assert_allclose(n2, [0.5, 0.7, 0.9, 1.1])  # 1 − 2π_a + Σπ²
    np.testing.assert_allclose(gradient(), GRAD, atol=1e-15)
    np.testing.assert_allclose(gradient(), PI * (R - PI @ R), atol=1e-15)


@pytest.mark.parametrize("b", [-0.2, 0.0, 0.3, 0.5, 1.0])
def test_a_constant_baseline_keeps_the_expectation(b):
    mean, _ = moments(PI, R, b)
    np.testing.assert_allclose(mean, GRAD, atol=1e-12)


def test_the_variance_is_a_parabola_with_its_minimum_at_b_star_not_at_the_mean_reward():
    bs = optimal_baseline(PI, R)
    assert bs == pytest.approx(0.29 / 0.7, abs=1e-12)
    assert moments(PI, R, 0.0)[1] == pytest.approx(0.243, abs=1e-12)
    assert moments(PI, R, 0.3)[1] == pytest.approx(0.132, abs=1e-12)
    assert round(moments(PI, R, bs)[1], 4) == 0.1229
    for b in (-0.2, 0.0, 0.3, 0.7, 1.0):
        # 多出来的方差是 E‖∇log π‖² (b − b*)²，E‖∇log π‖² = 0.7
        assert moments(PI, R, b)[1] - moments(PI, R, bs)[1] == pytest.approx(0.7 * (b - bs) ** 2, abs=1e-12)
    grid = np.linspace(-0.2, 1.0, 601)
    assert min(moments(PI, R, b)[1] for b in grid) >= moments(PI, R, bs)[1] - 1e-12


def test_with_two_actions_b_star_swaps_the_probabilities_and_the_mean_reward_can_be_worse_than_nothing():
    pi, r = np.array([0.8, 0.2]), np.array([1.0, 0.0])
    assert optimal_baseline(pi, r) == pytest.approx(0.2, abs=1e-12)
    assert moments(pi, r, 0.2)[1] == pytest.approx(0.0, abs=1e-12)
    assert moments(pi, r, 0.0)[1] == pytest.approx(0.0128, abs=1e-12)
    assert moments(pi, r, 0.8)[1] == pytest.approx(0.1152, abs=1e-12)
    for p1, r1, r2 in [(0.3, 0.5, 2.0), (0.6, -1.0, 1.0), (0.9, 0.2, 0.7)]:
        pi, r = np.array([p1, 1 - p1]), np.array([r1, r2])
        assert optimal_baseline(pi, r) == pytest.approx((1 - p1) * r1 + p1 * r2, abs=1e-12)


def test_a_baseline_that_depends_on_the_answer_changes_the_expectation():
    # b(y₃) = 0.5，其余 0：期望少了 0.5 × π(y₃) × ∇log π(y₃)
    mean = sum(p * (R[a] - (0.5 if a == 2 else 0.0)) * score(PI, a) for a, p in enumerate(PI))
    np.testing.assert_allclose(mean, GRAD - 0.5 * 0.2 * score(PI, 2), atol=1e-12)
    assert not np.allclose(mean, GRAD)


def test_leave_one_out_and_the_group_mean_differ_by_exactly_g_minus_1_over_g():
    np.testing.assert_allclose(loo_advantages(np.array([1.0, 0, 0, 0])), [1, -1 / 3, -1 / 3, -1 / 3])
    np.testing.assert_allclose(mean_advantages(np.array([1.0, 0, 0, 0])), [0.75, -0.25, -0.25, -0.25])
    for r in ([1.0, 0.0], [1.0, 1.0, 0.0], [0.2, 0.5, 0.8, 1.5, 0.0]):
        r = np.array(r)
        G = len(r)
        np.testing.assert_allclose(mean_advantages(r), (G - 1) / G * loo_advantages(r), atol=1e-15)


def test_the_counts_and_their_multinomial_weights():
    assert len(counts(8, 4)) == 165
    assert counts(2, 4)[0] == (2, 0, 0, 0)
    assert all(sum(c) == 5 for c in counts(5, 4))
    for G in (2, 3, 8):
        # 不减 baseline：期望是 ∇J，方差是单条的 1/G
        mean, var = group_moments(PI, R, G, lambda r: r)
        np.testing.assert_allclose(mean, GRAD, atol=1e-12)
        assert var == pytest.approx(0.243 / G, abs=1e-12)


@pytest.mark.parametrize("G", range(2, 9))
def test_leave_one_out_is_unbiased_and_the_group_mean_is_a_rescaled_copy(G):
    loo_mean, loo_var = group_moments(PI, R, G, loo_advantages)
    mean_mean, mean_var = group_moments(PI, R, G, mean_advantages)
    f = (G - 1) / G
    np.testing.assert_allclose(loo_mean, GRAD, atol=1e-12)
    np.testing.assert_allclose(mean_mean, f * GRAD, atol=1e-12)
    assert mean_var == pytest.approx(f * f * loo_var, abs=1e-12)
    # 留一的 baseline 本身有噪声：G × 方差 = b = E[R] 时的方差 + (Var(R)·E‖∇log π‖² + ‖∇J‖²)/(G − 1)
    assert G * loo_var == pytest.approx(0.132 + (0.21 * 0.7 + GRAD @ GRAD) / (G - 1), abs=1e-12)


def test_the_curves_of_the_figure():
    loo = [round(G * group_moments(PI, R, G, loo_advantages)[1], 4) for G in range(2, 9)]
    mean = [round(G * group_moments(PI, R, G, mean_advantages)[1], 4) for G in range(2, 9)]
    assert loo == [0.326, 0.229, 0.1967, 0.1805, 0.1708, 0.1643, 0.1597]
    assert mean == [0.0815, 0.1018, 0.1106, 0.1155, 0.1186, 0.1207, 0.1223]
    assert loo[0] > 0.243 > loo[1]  # G = 2 时留一比不减 baseline 还差，G = 3 起更好


def test_dividing_by_the_std_rescales_with_binary_rewards_and_turns_the_direction_otherwise():
    for G, c in ((2, 0.7071), (4, 1.4156), (8, 1.836)):
        mean, _ = group_moments(PI, R, G, std_advantages)
        k = mean @ GRAD / (GRAD @ GRAD)
        assert round(k, 4) == c
        np.testing.assert_allclose(mean, k * GRAD, atol=1e-12)  # reward 只有 0 和 1：方向不变，只改长短
    R2 = np.array([0.2, 0.5, 0.8, 1.5])
    g2 = gradient(PI, R2)
    mean, _ = group_moments(PI, R2, 2, std_advantages)
    assert round(mean @ g2 / np.linalg.norm(mean) / np.linalg.norm(g2), 3) == 0.948
    np.testing.assert_allclose(std_advantages(np.array([0.2, 0.2, 0.2])), 0.0)


def test_sampled_groups_agree_with_the_enumeration():
    # 用 mulberry32 固定种子 2026 采 20000 组、每组 4 条，样本平均离精确的期望不到 0.01
    rng = mulberry32(2026)
    cdf = np.cumsum(PI)
    loo, mean = np.zeros(4), np.zeros(4)
    n = 20000
    for _ in range(n):
        ys = [int(min(np.searchsorted(cdf, rng(), side="right"), 3)) for _ in range(4)]
        for adv, acc in ((loo_advantages, loo), (mean_advantages, mean)):
            A = adv(R[ys])
            acc += sum(A[i] * score(PI, a) for i, a in enumerate(ys)) / 4
    assert np.abs(loo / n - GRAD).max() < 0.01
    assert np.abs(mean / n - 0.75 * GRAD).max() < 0.01
