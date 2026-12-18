from functools import lru_cache

import numpy as np
import pytest

from mulberry32 import mulberry32
from td_q_learning import (
    GOAL,
    START,
    cliff_step,
    epsilon_greedy,
    greedy_path,
    lambda_returns,
    max_bias,
    mc_episode,
    normal,
    offline_td_lambda,
    td0_episode,
    td_control,
    td_lambda_episode,
    walk_episode,
    walk_run,
)

V0 = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0])
EP = [3, 4, 3, 4, 5, 6]  # 种子 1 的第一个回合，和 src/lib/td-q-learning.ts 的单元测试一样
R = [0.0, 0.0, 0.0, 0.0, 1.0]


@lru_cache(maxsize=None)
def curve(method, eta, lam=0.0):
    return walk_run(method, eta, lam)


def f3(x):
    return f"{x:.3f}"


def test_an_episode_starts_at_c_moves_one_state_at_a_time_and_ends_at_either_end():
    assert walk_episode(mulberry32(1)) == (EP, R)
    rng = mulberry32(2026)
    for _ in range(200):
        states, rewards = walk_episode(rng)
        assert states[0] == 3 and states[-1] in (0, 6)
        assert all(abs(b - a) == 1 for a, b in zip(states, states[1:]))
        assert rewards == [1.0 if s == 6 else 0.0 for s in states[1:]]


def test_the_three_updates_on_the_first_episode():
    assert np.allclose(mc_episode(V0, EP, R, 0.1), [0, 0.5, 0.5, 0.6, 0.6, 0.55, 0])
    assert np.allclose(mc_episode(V0, [3, 2, 1, 0], [0.0] * 3, 0.1), [0, 0.45, 0.45, 0.45, 0.5, 0.5, 0])
    assert np.allclose(td0_episode(V0, EP, R, 0.1), [0, 0.5, 0.5, 0.5, 0.5, 0.55, 0])
    assert np.allclose(td0_episode(V0, [3, 2, 1, 0], [0.0] * 3, 0.1), [0, 0.45, 0.5, 0.5, 0.5, 0.5, 0])
    W = td_lambda_episode(V0, EP, R, 0.1, 0.8)  # 最后一步的迹：C 1.0496、D 1.312、E 1
    assert W[3] == pytest.approx(0.55248) and W[4] == pytest.approx(0.5656) and W[5] == pytest.approx(0.55)
    assert W[0] == 0 and W[6] == 0


def test_the_curves_of_the_figure_and_the_first_run():
    c, first = curve("td", 0.1)
    assert [f3(c[k]) for k in (0, 10, 100)] == ["0.236", "0.128", "0.054"]
    assert [f"{v:.2f}" for v in first[100]] == ["0.19", "0.39", "0.54", "0.68", "0.85"]
    assert [f3(v) for v in first[10]] == ["0.315", "0.461", "0.495", "0.547", "0.684"]
    assert [f3(curve("mc", 0.02)[0][k]) for k in (10, 100)] == ["0.196", "0.081"]
    assert f3(curve("trace", 0.1, 0.8)[0][100]) == "0.094"


def test_td_lambda_at_lambda_0_is_td_0_exactly():
    assert np.array_equal(curve("trace", 0.1, 0.0)[0], curve("td", 0.1)[0])
    rng = mulberry32(5)
    V = V0.copy()
    for _ in range(50):
        states, rewards = walk_episode(rng)
        assert np.array_equal(td_lambda_episode(V, states, rewards, 0.1, 0.0), td0_episode(V, states, rewards, 0.1))
        V = td0_episode(V, states, rewards, 0.1)


def test_lambda_returns_are_the_mc_return_at_1_and_the_one_step_target_at_0():
    V = np.array([0.0, 0.1, 0.3, 0.6, 0.2, 0.9, 0.0])
    states, rewards = [3, 2, 3, 4, 5, 6], [0.0, 0.0, 0.0, 0.0, 1.0]
    assert np.allclose(lambda_returns(V, states, rewards, 1.0), [1, 1, 1, 1, 1])
    assert np.allclose(lambda_returns(V, states, rewards, 0.0), [V[2], V[3], V[4], V[5], 1.0])
    # λ = 0.5、最后两步手算：G_4 = 1，G_3 = 0 + 0.5 × V(E) + 0.5 × 1 = 0.95
    G = lambda_returns(V, states, rewards, 0.5)
    assert G[4] == pytest.approx(1.0) and G[3] == pytest.approx(0.95)
    assert G[2] == pytest.approx(0.5 * V[4] + 0.5 * 0.95)


def test_the_forward_and_backward_views_give_the_same_offline_update():
    rng = mulberry32(11)
    V = np.array([0.0, 0.2, 0.7, 0.4, 0.1, 0.8, 0.0])
    for lam in (0.0, 0.3, 0.8, 1.0):
        for _ in range(30):
            states, rewards = walk_episode(rng)
            G = lambda_returns(V, states, rewards, lam)
            forward = V.copy()
            for s, g in zip(states[:-1], G):
                forward[s] += 0.1 * (g - V[s])
            assert np.allclose(offline_td_lambda(V, states, rewards, 0.1, lam), forward, atol=1e-12)
    states, rewards = walk_episode(mulberry32(1))
    assert np.allclose(offline_td_lambda(V, states, rewards, 0.1, 1.0), mc_episode(V, states, rewards, 0.1))


def test_the_cliff_moves_and_falls():
    assert cliff_step(START, 3) == (START, -100.0, False)
    assert cliff_step(START, 0) == ((2, 0), -1.0, False)
    assert cliff_step((2, 11), 1) == (GOAL, -1.0, True)
    assert cliff_step((0, 0), 0) == ((0, 0), -1.0, False)
    # 并列取编号小的；ε = 1 时每个动作都会被探索到
    q = np.array([-1.0, 0.3, 0.3, 0.2])
    assert [epsilon_greedy(q, 0.0, mulberry32(s)) for s in range(1, 6)] == [1] * 5
    rng = mulberry32(4)
    assert set(epsilon_greedy(q, 1.0, rng) for _ in range(400)) == {0, 1, 2, 3}


def test_q_learning_learns_the_path_along_the_cliff_and_sarsa_the_safe_path():
    Q_q, tot_q = td_control("q", 500, mulberry32(1))
    Q_s, tot_s = td_control("sarsa", 500, mulberry32(1))
    g_q, path_q = greedy_path(Q_q)
    g_s, path_s = greedy_path(Q_s)
    assert g_q == -13.0 and {r for r, _ in path_q} == {2, 3}  # 紧贴悬崖的最短路
    assert g_s == -17.0 and 0 in {r for r, _ in path_s}  # 绕到最上面一行
    # 一边探索一边学（ε = 0.1）时，SARSA 每个回合拿到的 reward 反而更多：Q-learning 学的路一失手就掉下去
    assert np.mean(tot_s[100:]) > np.mean(tot_q[100:]) + 10


def test_the_max_of_two_noisy_zeros_is_sigma_over_root_pi_and_the_double_estimate_is_unbiased():
    rng = mulberry32(3)
    sigma, n = 2.0, 20000
    a = np.array([[sigma * normal(rng) for _ in range(2)] for _ in range(n)])
    b = np.array([[sigma * normal(rng) for _ in range(2)] for _ in range(n)])
    assert a.max(axis=1).mean() == pytest.approx(sigma / np.sqrt(np.pi), abs=0.03 * sigma)
    pick = a.argmax(axis=1)
    assert abs(b[np.arange(n), pick].mean()) < 0.03 * sigma  # 用 a 挑、用独立的 b 估：期望是挑出来的那个动作的真值 0


def test_q_learning_overestimates_and_double_q_learning_does_not():
    def left_rate(double):
        acc = np.zeros(100)
        for run in range(100):
            acc += np.array(max_bias(double, 100, mulberry32(run + 1)), dtype=float)
        return acc / 100

    q, dq = left_rate(False), left_rate(True)
    # 最优策略只在 ε 探索时往左，比例是 ε / 2 = 0.05
    assert q[25:].mean() > 0.45
    assert dq[25:].mean() < 0.2
    assert q[25:].mean() > dq[25:].mean() + 0.3
    assert dq[25:].mean() > 0.08  # 只更新一组时另一组一直是 0，只在探索时往左（ε / 2）
