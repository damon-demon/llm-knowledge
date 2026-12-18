from itertools import product

import numpy as np
import pytest
import torch

from actor_critic import (
    START,
    T,
    TERMINAL,
    actor_critic,
    best_n,
    chain_curves,
    chain_error,
    critic_step,
    n_step_advantages,
    pick,
    softmax,
    td0_critic,
    td_errors,
)
from mdp_bellman import GAMMA, gridworld, policy_evaluation, token_tree, uniform_value, value_iteration
from mulberry32 import mulberry32
from ppo_clip_gae import gae

REWARDS = np.array([0.3, -0.2, 0.0, 1.0, 0.5])
VALUES = np.array([0.4, 0.1, -0.3, 0.6, 0.2, 0.0])  # 最后一个是回合结束以后的 V = 0


def torch_gae(rewards, values, gamma, lam):
    """ppo_clip_gae.gae 要 (B, T) 的张量、只含回合里的 V，最后一步之后的 V 取 0。"""
    r = torch.tensor(rewards, dtype=torch.float64)[None]
    v = torch.tensor(values[:-1], dtype=torch.float64)[None]
    adv, _ = gae(r, v, torch.ones_like(r), gamma=gamma, lam=lam)
    return adv[0].numpy()


def test_td_errors_are_gae_with_lambda_0_and_one_step_advantages():
    delta = td_errors(REWARDS, VALUES, 0.9)
    np.testing.assert_allclose(delta[0], 0.3 + 0.9 * 0.1 - 0.4)
    np.testing.assert_allclose(delta, torch_gae(REWARDS, VALUES, 0.9, 0.0), atol=1e-12)
    np.testing.assert_allclose(n_step_advantages(REWARDS, VALUES, 1, 0.9), delta, atol=1e-12)


@pytest.mark.parametrize("n", [5, 6, 100])
def test_n_steps_to_the_end_is_the_monte_carlo_return_minus_v_and_gae_with_lambda_1(n):
    g = 0.9
    mc = np.array([sum(g**i * REWARDS[t + i] for i in range(5 - t)) for t in range(5)])
    adv = n_step_advantages(REWARDS, VALUES, n, g)
    np.testing.assert_allclose(adv, mc - VALUES[:-1], atol=1e-12)
    np.testing.assert_allclose(adv, torch_gae(REWARDS, VALUES, g, 1.0), atol=1e-12)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95])
def test_gae_is_the_lambda_weighted_average_of_the_n_step_advantages(lam):
    # 有限长时，权重 (1 − λ)λ^{n−1} 给 n = 1 到 L − t − 1，剩下的 λ^{L−t−1} 都给到结尾为止的那一个
    g, L = 0.9, len(REWARDS)
    A = {n: n_step_advantages(REWARDS, VALUES, n, g) for n in range(1, L + 1)}
    mix = np.array([sum((1 - lam) * lam ** (n - 1) * A[n][t] for n in range(1, L - t)) + lam ** (L - t - 1) * A[L - t][t] for t in range(L)])
    np.testing.assert_allclose(mix, torch_gae(REWARDS, VALUES, g, lam), atol=1e-12)


def test_the_three_step_example_of_the_comparison_question():
    # 本页对比题：reward (0, 0, 1)、γ = 1、critic 给 0.6、0.3、0.9，回合结束以后是 0
    r, v = np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.3, 0.9, 0.0])
    np.testing.assert_allclose(td_errors(r, v, 1.0), [-0.3, 0.6, 0.1], atol=1e-12)
    assert [n_step_advantages(r, v, n, 1.0)[0] for n in (1, 2, 3)] == pytest.approx([-0.3, 0.3, 0.4])
    assert torch_gae(r, v, 1.0, 0.5)[0] == pytest.approx(0.025)
    assert 0.5 * -0.3 + 0.25 * 0.3 + 0.25 * 0.4 == pytest.approx(0.025)


def test_with_the_true_values_every_n_gives_the_advantage_in_expectation():
    # mdp-bellman 页那棵词表 {a, b}、长度 3 的树，均匀策略：第一个 token 选 a，后面两个 token 按策略枚举
    tree = token_tree()
    V = lambda node: uniform_value(node)  # noqa: E731
    adv = V(tree["a"]) - V(tree)  # A(根, a) = 0.45 − 0.4625
    assert adv == pytest.approx(-0.0125)
    for n in (1, 2, 3):
        est = []
        for x, y in product("ab", repeat=2):
            values = np.array([V(tree), V(tree["a"]), V(tree["a"][x]), 0.0])
            rewards = np.array([0.0, 0.0, tree["a"][x][y]])
            est.append(n_step_advantages(rewards, values, n, 1.0)[0])
        assert np.mean(est) == pytest.approx(adv, abs=1e-12)
    # critic 在第 2 层高估 0.1：n = 2 的期望跟着偏 0.1，n = 1 和 n = 3 不受影响
    est = {n: [] for n in (1, 2, 3)}
    for x, y in product("ab", repeat=2):
        values = np.array([V(tree), V(tree["a"]), V(tree["a"][x]) + 0.1, 0.0])
        rewards = np.array([0.0, 0.0, tree["a"][x][y]])
        for n in est:
            est[n].append(n_step_advantages(rewards, values, n, 1.0)[0])
    assert np.mean(est[1]) == pytest.approx(adv)
    assert np.mean(est[2]) == pytest.approx(adv + 0.1)
    assert np.mean(est[3]) == pytest.approx(adv)


@pytest.mark.parametrize("offset, sigma", [(0.0, 0.0), (1.0, 1.0), (0.3, 1.7), (2.0, 0.4)])
def test_the_chain_bias_and_variance_have_the_closed_forms(offset, sigma):
    for n in range(1, T + 1):
        bias, var = chain_error(n, offset, sigma)
        w = (T - n) / T
        assert bias == pytest.approx(w * offset, abs=1e-12)
        assert var == pytest.approx(n / 4 + w * w * sigma * sigma, abs=1e-12)
    # n = 8 是蒙特卡洛回报：不用 critic，无偏，方差 8/4
    assert chain_error(T, offset, sigma) == pytest.approx((0.0, 2.0), abs=1e-12)


def test_the_figure_numbers_and_the_best_n():
    mse = chain_curves(1.0, 1.0)[2]
    np.testing.assert_allclose(mse, [1.78125, 1.625, 1.53125, 1.5, 1.53125, 1.625, 1.78125, 2.0], atol=1e-12)
    np.testing.assert_allclose(chain_curves(0.0, 0.0)[2], 0.25 * np.arange(1, 9), atol=1e-12)
    assert [best_n(0, 0), best_n(0, 1), best_n(1, 1), best_n(2, 2)] == [1, 1, 4, 7]
    assert chain_curves(2.0, 2.0)[2][6] == pytest.approx(1.875)
    # critic 差时 TD 目标比蒙特卡洛回报还差
    assert chain_curves(2.0, 2.0)[2][0] == pytest.approx(6.375)
    # Δ² + σ² = 3.2 时 n = 5 和 6 的 MSE 都是 1.7，取小的
    assert chain_curves(0.8, 1.6)[2][4:6] == pytest.approx([1.7, 1.7])
    assert best_n(0.8, 1.6) == 5
    assert best_n(1.6, 0.8) == 5


def test_critic_step_moves_v_towards_the_td_target():
    V = np.array([0.5, 2.0, 0.0])
    delta = critic_step(V, 0, 1.0, 1, False, 0.9, 0.1)
    assert delta == pytest.approx(1.0 + 0.9 * 2.0 - 0.5)
    assert V[0] == pytest.approx(0.5 + 0.1 * 2.3)
    # 回合结束时不用 V(s′) 自举
    V = np.array([0.5, 2.0, 0.0])
    assert critic_step(V, 0, 1.0, 1, True, 0.9, 0.1) == pytest.approx(0.5)


def test_td0_with_a_fixed_policy_converges_to_policy_evaluation():
    # 抽动作：u 落在累积概率的边界上取右边那一档，超出最后一档（概率之和因浮点误差略小于 1）时取最后一个
    assert pick(np.array([0.25, 0.25, 0.5]), 0.25) == 1
    assert pick(np.array([0.3, 0.3]), 0.7) == 1
    P, r = gridworld()
    uniform = np.full((16, 4), 0.25)
    exact = policy_evaluation(P, r, uniform, GAMMA)
    V = td0_critic(uniform, 5000, mulberry32(2026), 0.02)
    live = [s for s in range(16) if s not in TERMINAL]
    assert np.abs(V - exact)[live].max() < 0.1
    assert V[START] == pytest.approx(exact[START], abs=0.05)


def test_actor_critic_learns_a_policy_close_to_optimal():
    P, r = gridworld()
    best, _ = value_iteration(P, r, GAMMA)
    uniform = policy_evaluation(P, r, np.full((16, 4), 0.25), GAMMA)
    theta, V = actor_critic(2000, mulberry32(2026))
    learned = policy_evaluation(P, r, np.array([softmax(z) for z in theta]), GAMMA)
    assert uniform[START] == pytest.approx(-0.4136, abs=1e-4)
    assert best[START] == pytest.approx(0.2975, abs=1e-4)
    assert 0.28 < learned[START] <= best[START] + 1e-9
    # critic 跟着 actor 走，评估的是当前的策略
    assert V[START] == pytest.approx(learned[START], abs=0.05)
