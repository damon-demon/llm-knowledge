import numpy as np
import pytest
from mdp_bellman import policy_evaluation
from reward_shaping import (
    BONUS,
    GOAL,
    START,
    changed_states,
    discounted,
    distance,
    grid,
    optimal_actions,
    potential_shaping,
    repeatable_bonus,
    rollout,
)

P, R, TERM = grid()
D = distance()
# 两个手写的势函数（目标上都是 0）：一个起伏不定，一个只在中间的 (2, 2) 有一个高峰
WAVY = np.array([(7 * s) % 11 - 5 for s in range(25)], dtype=float)
WAVY[GOAL] = 0.0
PEAK = np.zeros(25)
PEAK[12] = 5.0


def solve(r, gamma):
    return optimal_actions(P, r, gamma)


def pi(best):
    # 并列时取靠前的动作，写成 policy_evaluation 要的 π(a|s)
    return np.eye(4)[best.argmax(axis=1)]


def test_the_grid_of_the_figure():
    assert P.sum(axis=2).tolist() == [[1.0] * 4] * 25
    assert R.sum() == 3  # 从 (0, 1)、(0, 3)、(1, 2) 走进目标
    assert [D[START], D[BONUS], D[GOAL]] == [4, 4, 0]
    V, _, best = solve(R, 0.9)
    assert V[START] == pytest.approx(0.9**3, abs=1e-12)
    assert rollout(P, best, START, TERM) == [22, 17, 12, 7, 2]
    # 左下角往上和往右一样好：并列的都算最优
    assert best[20].tolist() == [True, False, False, True]


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
@pytest.mark.parametrize("name", ["distance", "wavy", "peak"])
def test_a_potential_keeps_every_optimal_action_and_shifts_q_by_minus_phi(name, gamma):
    phi = {"distance": -0.2 * D, "wavy": WAVY, "peak": PEAK}[name]
    V0, Q0, best0 = solve(R, gamma)
    V, Q, best = solve(potential_shaping(P, R, phi, gamma, TERM), gamma)
    assert changed_states(best, best0, TERM) == []
    np.testing.assert_allclose(Q - Q0, -phi[:, None] * np.ones((1, 4)), rtol=0, atol=1e-9)
    np.testing.assert_allclose(V - V0, -phi, rtol=0, atol=1e-9)


def test_the_figure_potential_adds_minus_phi_of_the_start():
    V, _, best = solve(potential_shaping(P, R, -0.2 * D, 0.9, TERM), 0.9)
    assert V[START] == pytest.approx(0.729 + 0.8, abs=1e-9)
    assert rollout(P, best, START, TERM) == [22, 17, 12, 7, 2]


def walk(actions):
    s, states = START, [START]
    for a in actions:
        s = int(P[s, a].argmax())
        states.append(s)
    return states


@pytest.mark.parametrize("actions", [[0, 0, 0, 0], [2, 0, 3, 3, 1, 0, 0, 2, 0], [1, 1, 2, 2, 0, 3, 0]])
def test_the_discounted_sum_of_the_shaping_terms_telescopes_to_its_two_ends(actions):
    gamma = 0.9
    states = walk(actions)
    for phi in (-0.2 * D, WAVY, PEAK):
        F = potential_shaping(P, R, phi, gamma, TERM) - R
        terms = [F[s, a] for s, a in zip(states, actions)]
        T = len(actions)
        assert discounted(terms, gamma) == pytest.approx(gamma**T * phi[states[-1]] - phi[START], abs=1e-12)
    # 第一条走到了目标，原来的回报只有最后一步的 1
    assert discounted([R[s, a] for s, a in zip(walk([0, 0, 0, 0]), [0, 0, 0, 0])], gamma) == pytest.approx(gamma**3)


def test_a_repeatable_bonus_changes_the_optimal_policy():
    gamma = 0.9
    V0, _, best0 = solve(R, gamma)
    # 0.15：奖励格旁边的 (3, 0) 和 (4, 1) 改走经过它的那条最短路，起点还是直接往上
    _, _, best = solve(repeatable_bonus(P, R, BONUS, 0.15), gamma)
    assert changed_states(best, best0, TERM) == [15, 21]
    assert rollout(P, best, START, TERM) == [22, 17, 12, 7, 2]
    # 0.2 > γ²(1 − γ²) = 0.1539：起点第 2 步走到奖励格，之后在它和上面一格之间来回，再也不去目标
    V, _, best = solve(repeatable_bonus(P, R, BONUS, 0.2), gamma)
    assert len(changed_states(best, best0, TERM)) == 14
    assert rollout(P, best, START, TERM) == [22, 17, BONUS, 11, BONUS]
    assert V[START] == pytest.approx(gamma * 0.2 / (1 - gamma**2), abs=1e-9)
    # 按原来的 reward 算，这个策略的回报是 0
    assert policy_evaluation(P, R, pi(best), gamma)[START] == pytest.approx(0.0, abs=1e-12)
    assert policy_evaluation(P, R, pi(best0), gamma)[START] == pytest.approx(0.729, abs=1e-12)


def test_the_gamma_in_the_shaping_term_must_be_the_discount():
    # 附加项写成 Φ(s′) − Φ(s)、折扣却是 0.9：等于每走到 (2, 2) 多给 (1 − γ)·5 = 0.5，可以反复领
    gamma = 0.9
    _, _, best0 = solve(R, gamma)
    _, _, best = solve(potential_shaping(P, R, PEAK, 1.0, TERM), gamma)
    assert len(changed_states(best, best0, TERM)) == 14
    assert rollout(P, best, START, TERM) == [22, 17, 12, 7, 12]


def test_phi_of_the_terminal_state_must_be_zero_when_the_episode_ends_there():
    # Φ(目标) = −5：走进目标那一步多出 γ·(−5)，绕开目标反而更好
    gamma = 0.9
    phi = np.zeros(25)
    phi[GOAL] = -5.0
    _, _, best0 = solve(R, gamma)
    _, _, best = solve(potential_shaping(P, R, phi, gamma, TERM), gamma)
    assert GOAL not in rollout(P, best, START, TERM)
    assert len(changed_states(best, best0, TERM)) == 24


def test_ties_count_as_one_set_of_optimal_actions():
    _, _, best0 = solve(R, 0.9)
    _, _, best = solve(repeatable_bonus(P, R, BONUS, 0.15), 0.9)
    # (4, 1)：不加时往上、往右一样好；有奖励格以后只剩往上，第一个最优动作没变，集合变了
    assert best0[21].tolist() == [True, False, False, True]
    assert best[21].tolist() == [True, False, False, False]
    # 终止状态的最优动作集合变了也不算
    b0 = np.zeros((25, 4), dtype=bool)
    b0[:, 0] = True
    b1 = b0.copy()
    b1[GOAL] = [False, True, False, False]
    b1[START, 3] = True
    assert changed_states(b1, b0, TERM) == [START]
