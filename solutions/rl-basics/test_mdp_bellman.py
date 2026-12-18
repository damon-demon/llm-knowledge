import itertools

import numpy as np
import pytest

from mdp_bellman import (
    GAMMA,
    GOAL,
    LEAF,
    TRAP,
    backward_induction,
    greedy,
    gridworld,
    move,
    policy_evaluation,
    policy_iteration,
    token_tree,
    uniform_value,
    value_iteration,
)

P, R = gridworld()
INNER = [s for s in range(16) if s not in (GOAL, TRAP)]


def fmt(x):
    return f"{x:.3f}"


def test_the_grid_moves_stay_inside_slip_to_both_sides_and_the_terminal_cells_absorb():
    assert move(0, 0) == 0 and move(0, 3) == 1 and move(15, 1) == 15
    assert np.allclose(P.sum(axis=2), 1.0)
    assert P[2, 3, GOAL] == pytest.approx(0.8) and P[2, 3, 2] == pytest.approx(0.1) and P[2, 3, 6] == pytest.approx(0.1)
    assert R[2, 3] == pytest.approx(0.792)
    assert P[GOAL, 0, GOAL] == 1.0 and R[TRAP].tolist() == [0.0] * 4


def test_v1_and_v2_are_synchronous_sweeps_from_zero():
    _, h = value_iteration(P, R, GAMMA)
    assert h[0].tolist() == [0.0] * 16
    assert h[1][2] == pytest.approx(0.792)
    assert np.allclose(h[1][[s for s in INNER if s != 2]], -0.04)  # 陷阱左边那格也选一个滑不进陷阱的方向
    assert h[2][1] == pytest.approx(0.52304) and h[2][6] == pytest.approx(0.43064)
    assert h[2][0] == pytest.approx(-0.076) and h[2][15] == pytest.approx(-0.076)


def test_the_figure_readouts_residual_error_and_the_gamma_k_bound():
    V, h = value_iteration(P, R, GAMMA, tol=1e-13)
    err0 = np.max(np.abs(h[0] - V))
    got = [(fmt(np.max(np.abs(h[k] - h[k - 1]))), fmt(np.max(np.abs(h[k] - V))), fmt(GAMMA**k * err0)) for k in (1, 2, 5)]
    assert fmt(err0) == "0.928"
    assert got == [("0.792", "0.789", "0.835"), ("0.563", "0.673", "0.752"), ("0.283", "0.461", "0.548")]
    assert [fmt(V[s]) for s in (0, 1, 2, 4, 11, 12, 15)] == ["0.597", "0.749", "0.928", "0.488", "0.204", "0.297", "0.238"]
    _, h6 = value_iteration(P, R, GAMMA, tol=1e-6)
    assert len(h6) - 1 == 24  # 残差第一次小于 1e−6 是第 24 轮


def test_the_error_contracts_by_gamma_every_sweep():
    V, h = value_iteration(P, R, GAMMA, tol=1e-13)
    e = [np.max(np.abs(x - V)) for x in h[:41]]
    for k in range(1, 41):
        assert e[k] <= GAMMA * e[k - 1] + 1e-12
        assert e[k] <= GAMMA**k * e[0] + 1e-12


def test_value_iteration_and_policy_iteration_agree_on_the_figure_policy():
    V_vi, _ = value_iteration(P, R, GAMMA, tol=1e-13)
    V_pi, pol, iters = policy_iteration(P, R, GAMMA)
    assert np.allclose(V_vi, V_pi, atol=1e-10)
    assert greedy(P, R, V_vi, GAMMA)[INNER].tolist() == pol[INNER].tolist() == [3, 3, 3, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2]
    assert iters == 3  # 从「全部往上」出发：改 10 格、改 5 格、不再变
    _, h = value_iteration(P, R, GAMMA)
    assert greedy(P, R, h[5], GAMMA)[INNER].tolist() == pol[INNER].tolist()  # 对 V5 贪心已经是最优策略
    assert greedy(np.ones((1, 2, 1)), np.zeros((1, 2)), np.zeros(1), GAMMA).tolist() == [0]  # 两个动作的 Q 一样大，取编号小的


def test_policy_evaluation_is_the_fixed_point_of_the_bellman_expectation_equation():
    for pi in (np.full((16, 4), 0.25), np.eye(4)[[3] * 16], np.eye(4)[[1, 2, 0, 0] * 4]):
        V = policy_evaluation(P, R, pi, GAMMA)
        W = np.zeros(16)
        for _ in range(2000):
            W = (pi * (R + GAMMA * P @ W)).sum(axis=1)
        assert np.allclose(V, W, atol=1e-10)


def test_policy_improvement_never_makes_any_state_worse():
    pi = np.full((16, 4), 0.25)
    for _ in range(4):
        V = policy_evaluation(P, R, pi, GAMMA)
        new = np.eye(4)[greedy(P, R, V, GAMMA)]
        V_new = policy_evaluation(P, R, new, GAMMA)
        assert np.all(V_new >= V - 1e-12)
        pi = new
    assert np.allclose(V_new, value_iteration(P, R, GAMMA, tol=1e-13)[0], atol=1e-10)


def test_backward_induction_on_the_figure_tree():
    assert backward_induction(token_tree()) == (0.9, "abb")
    assert backward_induction(token_tree()["b"]) == (0.7, "ba")
    assert fmt(uniform_value(token_tree()["a"])) == "0.450"
    assert fmt(uniform_value(token_tree()["b"])) == "0.475"
    assert token_tree()["a"]["b"]["a"] == LEAF[2]
    assert backward_induction({"a": 0.5, "b": 0.5}) == (0.5, "a")  # 并列时取先出现的 token


def _tree(vocab, depth, reward, prefix=""):
    if len(prefix) == depth:
        return reward(prefix)
    return {t: _tree(vocab, depth, reward, prefix + t) for t in vocab}


def test_backward_induction_equals_brute_force_with_gamma_one():
    for vocab, depth, mult in (("ab", 3, 7), ("xyz", 4, 5), ("abcd", 3, 13)):
        def reward(seq, mult=mult, vocab=vocab):
            i = sum(vocab.index(t) * len(vocab) ** j for j, t in enumerate(seq))
            return ((i * mult) % 17) / 16

        best = max(reward("".join(s)) for s in itertools.product(vocab, repeat=depth))
        v, seq = backward_induction(_tree(vocab, depth, reward))
        assert v == best and reward(seq) == best and len(seq) == depth
